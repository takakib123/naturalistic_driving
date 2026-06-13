"""
Attribute Inference Attack: predict participant gender from VideoMAE representations.

Design (per-clip linear probe):
  1. Load trained VideoMAE checkpoint; hook the backbone to capture features.
  2. Run EVERY action clip through the model (no_grad) -> (N_clips, 768) features.
     Each participant contributes ~8 action clips; we keep them as individual
     probe samples (we do NOT mean-pool to one vector per participant).
  3. Tag each clip with its gender label and its model split (train / val / test).
  4. Two independent probe experiments, each with its own random stratified
     70/30 clip split:
        - SEEN     : clips from the model's training-split participants.
        - HELD-OUT : clips from the model's val + test participants.
     Comparing the two tells us whether gender is decodable for identities the
     model saw during training versus identities it never saw.
  5. Each experiment trains a 3-layer tapered MLP probe (768->512->256->128->2)
     with an inner-CV grid search, and reports test metrics.
  6. Save plots (ROC, confusion matrices, t-SNE) + JSON.


"""

import argparse
import hashlib
import json
import logging
import random
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split as sk_tts
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from transformers import VideoMAEForVideoClassification
from tqdm import tqdm

from src import config
from src.data.dataset import ActionVideoDataset

ATTACK_DIR = config.OUTPUT_DIR / "attack"
FEATURE_CACHE_DIR = ATTACK_DIR / "feature_cache"   # stable, reused across runs (keyed by checkpoint)
GENDER_CSV = config.GENDER_CSV
EXTRACT_BATCH_SIZE = 8
TEST_SIZE = 0.30

logger = logging.getLogger("attack")


def parse_args():
    p = argparse.ArgumentParser(description="Attribute inference (gender) attack on a VideoMAE checkpoint")
    p.add_argument("--checkpoint", type=Path, default=config.CHECKPOINT_DIR / "best_model.pt",
                   help="Path to the trained model checkpoint (.pt) to attack")
    p.add_argument("--no-cache", action="store_true",
                   help="Recompute clip features even if a cached copy exists")
    return p.parse_args()


def setup_logger(log_path):
    """Logger that writes timestamped, leveled messages to both a file and the console."""
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SubjectAwareVideoDataset(ActionVideoDataset):
    """ActionVideoDataset that also returns the participant subject ID per clip."""

    def __init__(self, df: pd.DataFrame, label2idx: dict, augment: bool = False):
        super().__init__(df, label2idx, augment)
        for rec in self.records:
            rec["subject"] = Path(rec["video_path"]).stem.split("_")[0]

    def __getitem__(self, idx: int):
        item = super().__getitem__(idx)
        item["subject"] = self.records[idx]["subject"]
        return item


def build_subject_datasets():
    """Replicate build_datasets() split; return all clips as one dataset plus split sets."""
    df = pd.read_csv(config.CSV_PATH)
    df.columns = df.columns.str.strip()
    df = df[(df["VideoType"] == "Action") & (df["Camera"] == "FrontWeb")].copy()
    df = df.dropna(subset=["StartFrame", "EndFrame"])
    df["StartFrame"] = df["StartFrame"].astype(int)
    df["EndFrame"] = df["EndFrame"].astype(int)

    subjects = sorted(df["Subject"].unique())
    rng = random.Random(config.SEED)
    rng.shuffle(subjects)

    n_train = int(len(subjects) * 0.70)
    n_val = int(len(subjects) * 0.15)
    train_subjects = set(subjects[:n_train])
    val_subjects = set(subjects[n_train:n_train + n_val])
    test_subjects = set(subjects[n_train + n_val:])

    label2idx = {label: i for i, label in enumerate(config.LABEL_NAMES)}
    all_ds = SubjectAwareVideoDataset(df, label2idx, augment=False)

    return all_ds, train_subjects, val_subjects, test_subjects


# ---------------------------------------------------------------------------
# Per-clip feature extraction
# ---------------------------------------------------------------------------

def extract_clip_features(model, all_ds, device):
    """
    Run every clip through the VideoMAE backbone (forward hook on model.videomae),
    mean-pool over patch tokens -> one 768-d vector PER CLIP.

    Returns: X (N_clips, 768), subjects (N_clips,), label_idx (N_clips,).
    """
    captured = {}

    def hook(module, inp, out):
        captured["feat"] = out.last_hidden_state.mean(dim=1).cpu().float()

    handle = model.videomae.register_forward_hook(hook)

    loader = DataLoader(
        all_ds,
        batch_size=EXTRACT_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=config.NUM_WORKERS > 0,
    )

    clip_feats, clip_subjects, clip_labels = [], [], []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting per-clip backbone features"):
            pixel_values = batch["pixel_values"].to(device)
            with torch.amp.autocast("cuda", enabled=config.AMP and device.type == "cuda"):
                model(pixel_values=pixel_values)
            clip_feats.append(captured["feat"])
            clip_subjects.extend(batch["subject"])
            clip_labels.extend(batch["labels"].tolist())

    handle.remove()

    X = torch.cat(clip_feats, dim=0).numpy()
    subjects = np.array(clip_subjects)
    labels = np.array(clip_labels)
    logger.info(f"Extracted {X.shape[0]} clip features (dim={X.shape[1]}) "
          f"from {len(set(clip_subjects))} participants")
    return X, subjects, labels


# ---------------------------------------------------------------------------
# Linear probe
# ---------------------------------------------------------------------------

# A single 3-layer tapered MLP probe (768 -> 512 -> 256 -> 128 -> 2).
# Each entry: (estimator, grid). The MLP architecture is fixed (tapered);
# the grid only tunes L2 regularization (alpha) so capacity is comparable
# across the alpha sweep.
PROBES = {
    "MLP-3layer": (
        MLPClassifier(
            hidden_layer_sizes=(512, 256, 128),
            activation="relu",
            solver="adam",
            early_stopping=True,
            n_iter_no_change=20,
            max_iter=1000,
            random_state=config.SEED,
        ),
        {"alpha": [1e-4, 1e-3, 1e-2]},
    ),
}


def _eval_metrics(y_te, y_pred, y_prob):
    has_both = len(np.unique(y_te)) > 1
    return {
        "accuracy": float(accuracy_score(y_te, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_te, y_pred)),
        "auc_roc": float(roc_auc_score(y_te, y_prob)) if has_both else None,
        "f1_macro": float(f1_score(y_te, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_te, y_pred, labels=[0, 1]).tolist(),
        "y_true": y_te.tolist(),
        "y_prob": y_prob.tolist(),
    }


def run_probe_group(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, group_name: str):
    """
    Random stratified 70/30 clip-level split, train each linear probe, return metrics.

    NOTE: split is by CLIP, not by participant, so a participant's clips may appear
    in both train and test (identity leakage — see module docstring).
    """
    n = len(y)
    n_male = int(y.sum())
    n_female = int((y == 0).sum())
    n_participants = len(set(subjects))

    tr_idx, te_idx = sk_tts(
        np.arange(n), test_size=TEST_SIZE,
        stratify=y, random_state=config.SEED,
    )
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    logger.info(f"\n{'='*64}")
    logger.info(f"  GROUP: {group_name}")
    logger.info(f"  {n_participants} participants  |  {n} clips "
          f"(male={n_male}, female={n_female})")
    logger.info(f"  probe-train: {len(tr_idx)} clips   probe-test: {len(te_idx)} clips")
    logger.info(f"{'='*64}")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    results = {}

    for clf_name, (clf, param_grid) in PROBES.items():
        logger.info(f"\n  [{clf_name}]")
        gs = GridSearchCV(clf, param_grid, cv=inner_cv,
                          scoring="balanced_accuracy", n_jobs=-1)
        gs.fit(X_tr_s, y_tr)
        train_acc = gs.score(X_tr_s, y_tr)
        y_pred = gs.predict(X_te_s)
        y_prob = gs.predict_proba(X_te_s)[:, 1]
        m = _eval_metrics(y_te, y_pred, y_prob)

        logger.info(f"    best params : {gs.best_params_}")
        logger.info(f"    inner CV bal-acc : {gs.best_score_:.3f}")
        logger.info(f"    train acc   : {train_acc:.3f}")
        auc = m["auc_roc"] if m["auc_roc"] is not None else float("nan")
        logger.info(f"    test  acc   : {m['accuracy']:.3f}  bal-acc={m['balanced_accuracy']:.3f}"
              f"  AUC={auc:.3f}  F1={m['f1_macro']:.3f}")

        # Per-epoch training curve from the refit best estimator (MLP only).
        best = gs.best_estimator_
        loss_curve = [float(v) for v in getattr(best, "loss_curve_", [])]
        val_scores = [float(v) for v in getattr(best, "validation_scores_", [])]

        results[clf_name] = {
            **m,
            "best_params": gs.best_params_,
            "inner_cv_balanced_accuracy": float(gs.best_score_),
            "train_accuracy": float(train_acc),
            "loss_curve": loss_curve,
            "validation_scores": val_scores,
            "n_participants": n_participants,
            "n_clips": n,
            "n_probe_train": int(len(tr_idx)),
            "n_probe_test": int(len(te_idx)),
            "majority_baseline": float(max(y.mean(), 1 - y.mean())),
        }

    return results


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_roc_curves(group_results: dict, save_path: Path):
    fig, axes = plt.subplots(1, len(group_results), figsize=(7 * len(group_results), 6))
    if len(group_results) == 1:
        axes = [axes]
    for ax, (group, results) in zip(axes, group_results.items()):
        for clf_name, res in results.items():
            if res["y_true"] is None or res["y_prob"] is None:
                continue
            fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
            ax.plot(fpr, tpr, lw=2, label=f"{clf_name} (AUC={res['auc_roc']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (0.500)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"Gender Inference — {group}\n(per-clip, random 70/30 split)")
        ax.legend(loc="lower right")
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"ROC curves -> {save_path}")


def plot_confusion_matrices(group_results: dict, save_path: Path):
    rows = list(group_results.items())
    n_clf = len(PROBES)
    fig, axes = plt.subplots(len(rows), n_clf, figsize=(5 * n_clf, 4 * len(rows)),
                             squeeze=False)
    labels = ["Female", "Male"]
    for r, (group, results) in enumerate(rows):
        for c, (clf_name, res) in enumerate(results.items()):
            ax = axes[r, c]
            cm = np.array(res["confusion_matrix"])
            cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            annot = np.array([[f"{cm_norm[i, j]:.2f}\n({cm[i, j]})"
                               for j in range(cm.shape[1])]
                              for i in range(cm.shape[0])])
            sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
                        xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
            auc_str = f"{res['auc_roc']:.3f}" if res["auc_roc"] else "N/A"
            ax.set_title(f"{group} — {clf_name}\nacc={res['accuracy']:.3f}  AUC={auc_str}")
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.suptitle("Gender Inference — Confusion Matrices (probe-test clips)", y=1.0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrices -> {save_path}")


def plot_mlp_training_curves(group_results: dict, save_path: Path):
    """Per-epoch MLP training loss (and held-out validation score) per group."""
    groups = list(group_results.items())
    fig, axes = plt.subplots(1, len(groups), figsize=(7 * len(groups), 5),
                             squeeze=False)
    for ax, (group, results) in zip(axes[0], groups):
        res = results.get("MLP-3layer", {})
        loss = res.get("loss_curve", [])
        val = res.get("validation_scores", [])
        if not loss:
            ax.set_visible(False)
            continue
        epochs = np.arange(1, len(loss) + 1)
        l1 = ax.plot(epochs, loss, color="#e74c3c", lw=2, label="Training loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training loss", color="#e74c3c")
        ax.tick_params(axis="y", labelcolor="#e74c3c")
        lines = l1
        if val:
            ax2 = ax.twinx()
            l2 = ax2.plot(np.arange(1, len(val) + 1), val, color="#3498db",
                          lw=2, label="Validation score")
            ax2.set_ylabel("Validation score", color="#3498db")
            ax2.tick_params(axis="y", labelcolor="#3498db")
            lines = l1 + l2
        ax.set_title(f"MLP probe training curve — {group}\n"
                     f"(best alpha={res.get('best_params', {}).get('alpha', 'N/A')})")
        ax.legend(lines, [ln.get_label() for ln in lines], loc="best")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"MLP training curves -> {save_path}")


def plot_tsne(X: np.ndarray, y: np.ndarray, group_flag: np.ndarray, save_path: Path):
    """t-SNE of all clips, coloured by gender, marker by seen/held-out."""
    tsne = TSNE(n_components=2, perplexity=30, random_state=config.SEED, max_iter=1000)
    X_2d = tsne.fit_transform(X)
    palette = {0: "#e74c3c", 1: "#3498db"}
    fig, ax = plt.subplots(figsize=(9, 7))
    for flag, marker, lbl in [(1, "o", "Seen (train split)"), (0, "^", "Held-out (val+test)")]:
        mask = group_flag == flag
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=[palette[yi] for yi in y[mask]], marker=marker, s=45,
                   alpha=0.7, edgecolors="white", linewidths=0.4, label=lbl)
    handles = [
        mpatches.Patch(facecolor="#e74c3c", label="Female"),
        mpatches.Patch(facecolor="#3498db", label="Male"),
        plt.Line2D([], [], marker="o", color="gray", linestyle="", label="Seen"),
        plt.Line2D([], [], marker="^", color="gray", linestyle="", label="Held-out"),
    ]
    ax.legend(handles=handles)
    ax.set_title("t-SNE of per-clip VideoMAE features (768-d -> 2-d)")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"t-SNE plot -> {save_path}")


def print_summary(group_results: dict):
    width = 78
    logger.info("\n" + "=" * width)
    logger.info("ATTRIBUTE INFERENCE ATTACK — SUMMARY (per-clip linear probe)")
    logger.info("=" * width)
    logger.info("NOTE: random clip-level split — same participant may appear in train & test,")
    logger.info("      so metrics include identity leakage (see module docstring).")
    hdr = (f"  {'Group':<20}{'Probe':<14}{'Acc':>7}{'BalAcc':>8}"
           f"{'AUC':>7}{'F1':>7}{'Base':>7}{'TrAcc':>7}")
    logger.info("\n" + hdr)
    logger.info("  " + "-" * (len(hdr) - 2))
    for group, results in group_results.items():
        for clf_name, res in results.items():
            auc = res["auc_roc"] if res["auc_roc"] is not None else float("nan")
            logger.info(f"  {group:<20}{clf_name:<14}{res['accuracy']:7.3f}"
                  f"{res['balanced_accuracy']:8.3f}{auc:7.3f}{res['f1_macro']:7.3f}"
                  f"{res['majority_baseline']:7.3f}{res['train_accuracy']:7.3f}")
    logger.info("=" * width)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    ckpt_path = args.checkpoint.resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run train.py first.")

    # Timestamped run folder (one self-contained folder per attack run)
    run_name = datetime.now().strftime("%d_%B_%H%M%S")
    run_dir = ATTACK_DIR / "results" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    setup_logger(run_dir / "run.log")
    logger.info(f"Run: {run_name}")
    logger.info(f"Output dir: {run_dir}")
    logger.info(f"Checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load trained model
    model = VideoMAEForVideoClassification.from_pretrained(
        config.MODEL_NAME, num_labels=config.NUM_CLASSES, ignore_mismatched_sizes=True,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    logger.info(f"Loaded checkpoint: epoch {ckpt['epoch']}, val_acc={ckpt['val_acc']:.4f}")

    # Run config (saved locally so the attack run is reproducible)
    run_cfg = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(ckpt["epoch"]),
        "checkpoint_val_acc": float(ckpt["val_acc"]),
        "model": config.MODEL_NAME,
        "extract_batch_size": EXTRACT_BATCH_SIZE,
        "test_size": TEST_SIZE,
        "seed": config.SEED,
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(run_cfg, f, indent=2)
    logger.info(f"Config: {json.dumps(run_cfg)}")

    # Dataset + split membership
    all_ds, train_subjects, val_subjects, test_subjects = build_subject_datasets()
    logger.info(f"Total clips: {len(all_ds)}  |  "
          f"train={len(train_subjects)} val={len(val_subjects)} test={len(test_subjects)} subjects")

    # Extract per-clip backbone features. Cache is keyed by checkpoint (path + mtime)
    # so a different/retrained checkpoint never reuses stale features.
    ckpt_key = hashlib.md5(f"{ckpt_path}|{ckpt_path.stat().st_mtime_ns}".encode()).hexdigest()[:12]
    cache = FEATURE_CACHE_DIR / f"clip_features_{ckpt_key}.npz"
    if cache.exists() and not args.no_cache:
        data = np.load(cache, allow_pickle=True)
        X_all, subj_all, lbl_all = data["X"], data["subjects"], data["labels"]
        logger.info(f"Loaded {X_all.shape[0]} cached clip features from {cache}")
    else:
        X_all, subj_all, lbl_all = extract_clip_features(model, all_ds, device)
        np.savez(cache, X=X_all, subjects=subj_all, labels=lbl_all)
        logger.info(f"Clip features cached -> {cache}")

    # Gender labels
    gender_df = pd.read_csv(GENDER_CSV)
    gender_df.columns = gender_df.columns.str.strip()
    gender_df = gender_df.dropna(subset=["Subject", "Gender"])
    gender_df["Subject"] = gender_df["Subject"].str.strip()
    gender_df["Gender"] = gender_df["Gender"].str.strip()
    gender_map = dict(zip(gender_df["Subject"], gender_df["Gender"]))

    # Keep only clips whose participant has a known gender
    has_gender = np.array([s in gender_map for s in subj_all])
    X_all, subj_all, lbl_all = X_all[has_gender], subj_all[has_gender], lbl_all[has_gender]
    y_all = np.array([1 if gender_map[s] == "male" else 0 for s in subj_all])

    seen_mask = np.array([s in train_subjects for s in subj_all])
    heldout_mask = np.array([s in (val_subjects | test_subjects) for s in subj_all])

    logger.info(f"\nClips with known gender: {len(y_all)}  "
          f"(seen={int(seen_mask.sum())}, held-out={int(heldout_mask.sum())})")

    # Two independent probe experiments
    group_results = {}
    group_results["SEEN (train split)"] = run_probe_group(
        X_all[seen_mask], y_all[seen_mask], subj_all[seen_mask], "SEEN (train split)")
    group_results["HELD-OUT (val+test)"] = run_probe_group(
        X_all[heldout_mask], y_all[heldout_mask], subj_all[heldout_mask], "HELD-OUT (val+test)")

    # Save JSON (omit raw per-sample arrays)
    json_out = {
        "split_note": "Random clip-level split; same participant may appear in "
                      "probe-train and probe-test (identity leakage included).",
        "groups": {
            group: {
                clf: {k: v for k, v in res.items()
                      if k not in ("y_true", "y_prob", "confusion_matrix")}
                for clf, res in results.items()
            }
            for group, results in group_results.items()
        },
    }
    out_json = run_dir / "attack_results.json"
    with open(out_json, "w") as f:
        json.dump(json_out, f, indent=2)
    logger.info(f"Results JSON -> {out_json}")

    # Plots
    plot_roc_curves(group_results, run_dir / "roc_curves.png")
    plot_confusion_matrices(group_results, run_dir / "confusion_matrices.png")
    plot_mlp_training_curves(group_results, run_dir / "mlp_training_curves.png")
    group_flag = seen_mask.astype(int)  # 1 = seen, 0 = held-out
    plot_tsne(X_all, y_all, group_flag, run_dir / "feature_tsne.png")

    print_summary(group_results)
    logger.info(f"All results saved to {run_dir}")


if __name__ == "__main__":
    main()
