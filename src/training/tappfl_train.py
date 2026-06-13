"""TAPPFL: task-agnostic privacy-preserving federated learning for naturalistic driving.

Adversarially adapts the VideoMAE backbone (Feature Extractor f_Theta) so its 768-d
representation z = f_Theta(x) conceals a sensitive attribute u (participant gender, K=2)
while retaining task-relevant information about the input x. Only the backbone is
communicated / FedAvg'd; the action head (decoder) stays frozen and is used only for
offline utility evaluation.

Three networks:
  f_Theta  VideoMAE backbone           FEDERATED (FedAvg of backbone weights)
  g_Psi    privacy adversary (MLP)     federation-SHARED, never communicated
  h_Omega  JSD MI estimator (critic)   federation-SHARED, never communicated

Because each client is one participant and every participant has a single gender, a
strictly per-client adversary would only ever see one class and could not learn. We
therefore keep ONE shared g_Psi / h_Omega, persisted across rounds and updated
sequentially as clients are visited; across clients they see both genders, so even a
single-gender client batch yields a meaningful adversarial FE gradient. The FE remains
the only FedAvg'd component, so subject-per-client realism is preserved.

Run:
    python -m src.training.tappfl_train                                   # full run (30 rounds)
    python -m src.training.tappfl_train --rounds 2 --no-wandb             # quick smoke test
    python -m src.training.tappfl_train --lambda 0.0                      # privacy-only sanity check

Artifacts are written to a fresh timestamped folder under outputs/TAPPFL_results/.
"""

import argparse
import json
import logging
import random
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.data.dataset import build_tappfl_datasets, warm_frame_cache
# Reuse model construction and offline-eval helpers from the existing pipeline.
from src.training.train import build_model, wandb
from src.evaluation.evaluate import predict, compute_metrics, plot_confusion_matrix


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

class PrivacyNet(nn.Module):
    """g_Psi: predicts the sensitive attribute u from the representation z."""

    def __init__(self, d_z: int = 768, k: int = 2, p_drop: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z, 256), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(128, k),
        )

    def forward(self, z):
        return self.net(z)


class MIEstimator(nn.Module):
    """h_Omega: two-stream JSD critic T(x, z) -> R^K (caller indexes column u)."""

    def __init__(self, d_x: int, d_z: int = 768, k: int = 2, d_hidden: int = 256):
        super().__init__()
        self.x_enc = nn.Linear(d_x, d_hidden)
        self.z_enc = nn.Linear(d_z, d_hidden)
        self.joint = nn.Sequential(
            nn.Linear(2 * d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, k),
        )

    def forward(self, x, z):
        hx = F.relu(self.x_enc(x))
        hz = F.relu(self.z_enc(z))
        return self.joint(torch.cat([hx, hz], dim=1))


# ---------------------------------------------------------------------------
# FE encoding / MI helpers
# ---------------------------------------------------------------------------

def _amp_enabled(device):
    return config.AMP and device.type == "cuda"


def encode(model, x):
    """z = f_Theta(x): mean-pooled VideoMAE backbone features (B, 768). Gradients flow."""
    out = model.videomae(pixel_values=x)
    return out.last_hidden_state.mean(dim=1)


def make_x_flat(x, pool: int):
    """Pooled-pixel surrogate of the video: temporal mean + spatial avg-pool -> flatten.
    x: (B, T, C, H, W) -> (B, C*pool*pool). Computed without gradient (data side)."""
    with torch.no_grad():
        frame = x.mean(dim=1)                                  # (B, C, H, W)
        pooled = F.adaptive_avg_pool2d(frame, (pool, pool))    # (B, C, pool, pool)
        return pooled.flatten(1).float()                       # (B, C*pool*pool)


def jsd_mi(h, x_flat, z, u, x_tilde):
    """JSD lower bound on I(x; z | u) (<= 0). u indexes the critic's per-class output."""
    idx = torch.arange(z.size(0), device=z.device)
    t_pos = h(x_flat, z)[idx, u]          # joint   p(x, z)
    t_neg = h(x_tilde, z)[idx, u]         # marginal p(x) p(z), x_tilde = roll(x_flat, 1)
    return torch.mean(-F.softplus(-t_pos)) - torch.mean(F.softplus(t_neg))


# ---------------------------------------------------------------------------
# Per-client TAPPFL training (shared g / h updated in place)
# ---------------------------------------------------------------------------

def client_train(model, loader, g, h, opt_g, opt_h, lam, device, args,
                 ce_eval, ce_smooth, logger, client_id):
    """Run one client's local TAPPFL step. FE was already reloaded from Theta_global by the
    caller. Trains the FE in place and updates the SHARED g / h in place. Returns a dict of
    per-client diagnostics (loss components, grad norms, adversary accuracy) for monitoring."""
    pool = config.TAPPFL_X_POOL
    amp = _amp_enabled(device)
    fe_params = [p for p in model.parameters() if p.requires_grad]
    fe_opt = torch.optim.AdamW(fe_params, lr=config.TAPPFL_LR_INIT, weight_decay=config.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # ── Adversary warm-up (FE frozen) ── precompute z once since f_Theta does not change.
    model.eval()
    z_warm, u_warm = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch["pixel_values"].to(device)
            with torch.amp.autocast("cuda", enabled=amp):
                z = encode(model, x).float()
            z_warm.append(z)
            u_warm.append(batch["gender"].to(device))
    z_warm = torch.cat(z_warm)
    u_warm = torch.cat(u_warm)

    g.train()
    warmup_loss_first = warmup_loss_last = 0.0
    for w in range(config.W_WARMUP):
        opt_g.zero_grad()
        loss = ce_smooth(g(z_warm), u_warm)
        loss.backward()
        nn.utils.clip_grad_norm_(g.parameters(), config.TAPPFL_CLIP)
        opt_g.step()
        if w == 0:
            warmup_loss_first = float(loss.item())
        warmup_loss_last = float(loss.item())

    # ── Main loop ──
    model.train()
    g.train()
    h.train()
    acc = {"l_total": 0.0, "l_priv": 0.0, "l_jsd": 0.0, "jsd_mi": 0.0,
           "fe_norm": 0.0, "g_norm": 0.0, "h_norm": 0.0,
           "adv_correct": 0, "adv_seen": 0, "n": 0}
    for batch in loader:
        x = batch["pixel_values"].to(device)
        u = batch["gender"].to(device)
        x_flat = make_x_flat(x, pool)
        x_tilde = torch.roll(x_flat, shifts=1, dims=0)

        # Step A: update f_Theta (gradients flow through g and h into the backbone).
        fe_opt.zero_grad()
        with torch.amp.autocast("cuda", enabled=amp):
            z = encode(model, x)
            logits_priv = g(z)
            l_priv = ce_eval(logits_priv, u)                           # unsmoothed CE
            l_jsd = -jsd_mi(h, x_flat, z, u, x_tilde)                  # >= 0
            l_total = -lam * l_priv + (1.0 - lam) * l_jsd
        scaler.scale(l_total).backward()
        scaler.unscale_(fe_opt)
        fe_norm = nn.utils.clip_grad_norm_(fe_params, config.TAPPFL_CLIP)  # pre-clip total norm
        scaler.step(fe_opt)
        scaler.update()

        z_det = z.detach().float()
        # Adversary accuracy on this client (current shared g, before its B-updates).
        acc["adv_correct"] += int((logits_priv.detach().argmax(1) == u).sum().item())
        acc["adv_seen"] += int(u.size(0))

        # Step B: update g_Psi (FE frozen). K_ADV steps on stop_grad(z).
        g_norm_sum = 0.0
        for _ in range(config.K_ADV_STEPS):
            z_b = _stopgrad_z(model, x, amp) if args.recompute_z else z_det
            opt_g.zero_grad()
            loss_g = ce_smooth(g(z_b), u)                               # smoothed CE
            loss_g.backward()
            g_norm_sum += float(nn.utils.clip_grad_norm_(g.parameters(), config.TAPPFL_CLIP))
            opt_g.step()

        # Step C: update h_Omega (FE frozen). 1 step on stop_grad(z).
        z_c = _stopgrad_z(model, x, amp) if args.recompute_z else z_det
        opt_h.zero_grad()
        loss_h = -jsd_mi(h, x_flat, z_c, u, x_tilde)
        loss_h.backward()
        h_norm = nn.utils.clip_grad_norm_(h.parameters(), config.TAPPFL_CLIP)
        opt_h.step()

        acc["l_total"] += float(l_total.item())
        acc["l_priv"] += float(l_priv.item())
        acc["l_jsd"] += float(l_jsd.item())
        acc["jsd_mi"] += float((-l_jsd).item())                        # report jsd_MI (<= 0)
        acc["fe_norm"] += float(fe_norm)
        acc["g_norm"] += g_norm_sum / max(config.K_ADV_STEPS, 1)
        acc["h_norm"] += float(h_norm)
        acc["n"] += 1

    n = max(acc["n"], 1)
    stats = {
        "L_total": acc["l_total"] / n,
        "L_priv": acc["l_priv"] / n,
        "L_JSD": acc["l_jsd"] / n,
        "jsd_MI": acc["jsd_mi"] / n,
        "fe_grad_norm": acc["fe_norm"] / n,
        "g_grad_norm": acc["g_norm"] / n,
        "h_grad_norm": acc["h_norm"] / n,
        "adv_train_acc": acc["adv_correct"] / max(acc["adv_seen"], 1),
        "warmup_g_loss_first": warmup_loss_first,
        "warmup_g_loss_last": warmup_loss_last,
        "n_steps": acc["n"],
    }
    logger.info(f"    client {client_id}: L_total={stats['L_total']:.4f} "
                f"L_priv={stats['L_priv']:.4f} jsd_MI={stats['jsd_MI']:.4f} "
                f"adv_acc={stats['adv_train_acc']:.3f} ({acc['n']} steps)")
    return stats


def _stopgrad_z(model, x, amp):
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=amp):
            return encode(model, x).float()


# ---------------------------------------------------------------------------
# Federated aggregation (backbone weights only; classifier frozen/identical)
# ---------------------------------------------------------------------------

def fedavg_aggregate(model, global_state, client_loaders, client_weights, selected,
                     g, h, opt_g, opt_h, lam, device, args, ce_eval, ce_smooth, logger):
    """One federated round: train each selected client from `global_state` (updating the
    shared g / h in place), then load the sample-weighted average of FE weights into `model`.
    Returns {client_id: (L_total, jsd_MI)}."""
    total = sum(client_weights[c] for c in selected)
    accum = {k: torch.zeros_like(v, dtype=torch.float32, device="cpu")
             for k, v in global_state.items() if v.is_floating_point()}

    client_stats = {}
    for client_id in selected:
        model.load_state_dict(global_state)
        stats = client_train(model, client_loaders[client_id], g, h, opt_g, opt_h, lam,
                             device, args, ce_eval, ce_smooth, logger, client_id)
        client_stats[client_id] = stats

        frac = client_weights[client_id] / total
        sd = model.state_dict()
        for k in accum:
            accum[k].add_(sd[k].detach().float().cpu(), alpha=frac)

    new_state = {}
    for k, v in global_state.items():
        new_state[k] = accum[k].to(v.dtype) if v.is_floating_point() else v.clone()
    model.load_state_dict(new_state)
    return client_stats


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate_attr_acc(model, g, loader, device):
    """Gender-classification of the shared adversary on the global FE over held-out subjects.
    Lower (toward 1/K) is better -> used for checkpoint selection. Returns a metrics dict."""
    amp = _amp_enabled(device)
    model.eval()
    g.eval()
    preds, labels = [], []
    for batch in loader:
        x = batch["pixel_values"].to(device)
        u = batch["gender"].to(device)
        with torch.amp.autocast("cuda", enabled=amp):
            z = encode(model, x).float()
        preds.append(g(z).argmax(dim=1).cpu())
        labels.append(u.cpu())
    g.train()
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    return {
        "attr_acc": float(accuracy_score(labels, preds)),
        "attr_balanced_acc": float(balanced_accuracy_score(labels, preds)),
    }


@torch.no_grad()
def extract_z_u(model, dataset, device):
    """Frozen-FE representations + gender labels + subject ids for the linear-probe privacy
    eval. Iterates with shuffle=False so subjects align with `dataset.records`."""
    amp = _amp_enabled(device)
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False,
                        num_workers=config.NUM_WORKERS, pin_memory=True)
    model.eval()
    Z, U = [], []
    for batch in loader:
        x = batch["pixel_values"].to(device)
        with torch.amp.autocast("cuda", enabled=amp):
            z = encode(model, x).float()
        Z.append(z.cpu())
        U.append(batch["gender"])
    subjects = np.array([r["subject"] for r in dataset.records])
    return torch.cat(Z).numpy(), torch.cat(U).numpy(), subjects


def linear_probe_gender(Z, U, subjects, seed):
    """Membership-inference linear probe: train logistic regression on frozen z to predict
    gender. The split is grouped BY SUBJECT so a participant's clips never span train/test
    (otherwise the probe memorizes identity instead of measuring gender decodability).
    probe_acc ~ majority / 1-K means attribute-agnostic (ideal privacy)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr, te = next(gss.split(Z, U, groups=subjects))
    note = None
    if len(np.unique(U[te])) < 2:
        note = "probe-test subjects are single-gender; accuracy is not informative."
    scaler = StandardScaler().fit(Z[tr])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(scaler.transform(Z[tr]), U[tr])
    pred = clf.predict(scaler.transform(Z[te]))
    return {
        "probe_accuracy": float(accuracy_score(U[te], pred)),
        "probe_balanced_accuracy": float(balanced_accuracy_score(U[te], pred)),
        "majority_baseline": float(max(U.mean(), 1 - U.mean())),
        "chance": 1.0 / config.TAPPFL_K,
        "n_probe_train": int(len(tr)),
        "n_probe_test": int(len(te)),
        "n_test_subjects": int(len(np.unique(subjects[te]))),
        "split": "grouped by subject",
        "note": note,
    }


def run_eval(model, test_ds, test_loader, device, seed):
    """Full offline eval on held-out test clips: privacy (subject-grouped linear probe) +
    utility (frozen-decoder action accuracy). Returns (privacy_dict, utility_dict)."""
    Z, U, subj = extract_z_u(model, test_ds, device)
    privacy = linear_probe_gender(Z, U, subj, seed)
    y_pred, y_true = predict(model, test_loader, device)
    utility = compute_metrics(y_true, y_pred, list(config.LABEL_NAMES))
    return privacy, utility


# ---------------------------------------------------------------------------
# wandb diagnostics
# ---------------------------------------------------------------------------

def log_round_diagnostics(rnd, client_stats, val_metrics, best_val_attr_acc, lam, device):
    """Push per-round TAPPFL training dynamics to W&B: loss components, adversarial-game
    signals, gradient norms, warm-up curves, per-client spread, and the validation proxy."""
    means = lambda k: float(np.mean([s[k] for s in client_stats.values()]))
    chance = 1.0 / config.TAPPFL_K
    log = {
        "round": rnd,
        "train/lambda": lam,
        # ── loss components (L_total = -lambda*L_priv + (1-lambda)*L_JSD) ──
        "train/L_total": means("L_total"),
        "train/L_priv": means("L_priv"),                       # adversary CE seen by FE (higher = more confused)
        "train/L_JSD": means("L_JSD"),                         # utility loss (>=0; lower = more retained MI)
        "train/jsd_MI": means("jsd_MI"),                       # MI estimate (<=0; toward 0 as h converges)
        "train/adv_term": -lam * means("L_priv"),              # privacy contribution to L_total
        "train/util_term": (1.0 - lam) * means("L_JSD"),       # utility contribution to L_total
        # ── adversarial game ──
        "train/adv_train_acc": means("adv_train_acc"),         # g_Psi accuracy on client clips (the attacker)
        "train/warmup_g_loss_first": means("warmup_g_loss_first"),
        "train/warmup_g_loss_last": means("warmup_g_loss_last"),
        # ── gradient norms (pre-clip; clip = TAPPFL_CLIP) ──
        "train/fe_grad_norm": means("fe_grad_norm"),
        "train/g_grad_norm": means("g_grad_norm"),
        "train/h_grad_norm": means("h_grad_norm"),
        # ── validation privacy proxy (lower toward chance = more private) ──
        "val/attr_acc": val_metrics["attr_acc"],
        "val/attr_balanced_acc": val_metrics["attr_balanced_acc"],
        "val/best_attr_acc": min(best_val_attr_acc, val_metrics["attr_acc"]),
        "val/attr_acc_minus_chance": val_metrics["attr_acc"] - chance,
    }
    # Per-client spread on the most informative signals.
    for k in ("L_total", "jsd_MI", "adv_train_acc"):
        vals = [s[k] for s in client_stats.values()]
        log[f"train/{k}_std"] = float(np.std(vals))
        log[f"client_{k}/histogram"] = wandb.Histogram(vals)
    if device.type == "cuda":
        log["sys/gpu_mem_gb"] = torch.cuda.memory_reserved(device) / 1e9
    wandb.log(log)


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="TAPPFL privacy-preserving federated training")
    p.add_argument("--rounds", type=int, default=config.TAPPFL_ROUNDS)
    p.add_argument("--lambda", dest="lam", type=float, default=config.TRADEOFF_LAMBDA,
                   help="Privacy<->utility trade-off (1=utility only, 0=privacy only)")
    p.add_argument("--client-fraction", type=float, default=1.0,
                   help="Fraction of clients sampled each round (1.0 = full participation)")
    p.add_argument("--init-checkpoint", type=Path, default=None,
                   help="FE/decoder init (.pt). Default: latest federated best_model.pt")
    p.add_argument("--mi-pretrain-epochs", type=int, default=0,
                   help="Centralized warm-up epochs for h_Omega before round 1 (0 = skip)")
    p.add_argument("--eval-every", type=int, default=5,
                   help="Run + log the held-out privacy probe & utility every N rounds "
                        "(0 = only at the end). Gives the privacy/utility trade-off curve.")
    p.add_argument("--recompute-z", action="store_true",
                   help="Recompute stop-grad z in adversary/MI steps (strict spec; slower)")
    p.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
    return p.parse_args()


def setup_logger(log_path):
    logger = logging.getLogger("tappfl")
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


def find_init_checkpoint(args):
    if args.init_checkpoint is not None:
        return args.init_checkpoint.resolve()
    cands = list(config.FED_OUTPUT_DIR.glob("*/checkpoints/best_model.pt"))
    if cands:
        return max(cands, key=lambda p: p.stat().st_mtime).resolve()
    fallback = config.CHECKPOINT_DIR / "best_model.pt"
    return fallback.resolve()


def freeze_decoder(model):
    """Freeze the action head (decoder); keep the backbone (FE) trainable."""
    for p in model.classifier.parameters():
        p.requires_grad_(False)


def mi_pretrain(model, client_loaders, h, opt_h, epochs, device, logger):
    """Optional centralized warm start for h_Omega with f_Theta frozen (spec section 6)."""
    pool = config.TAPPFL_X_POOL
    amp = _amp_enabled(device)
    model.eval()
    h.train()
    loaders = list(client_loaders.values())
    for ep in range(1, epochs + 1):
        tot, n = 0.0, 0
        for loader in loaders:
            for batch in loader:
                x = batch["pixel_values"].to(device)
                u = batch["gender"].to(device)
                x_flat = make_x_flat(x, pool)
                x_tilde = torch.roll(x_flat, shifts=1, dims=0)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp):
                    z = encode(model, x).float()
                opt_h.zero_grad()
                loss = -jsd_mi(h, x_flat, z, u, x_tilde)
                loss.backward()
                nn.utils.clip_grad_norm_(h.parameters(), config.TAPPFL_CLIP)
                opt_h.step()
                tot += float(loss.item())
                n += 1
        logger.info(f"  MI pretrain epoch {ep}/{epochs}: mean -jsd_MI={tot / max(n, 1):.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = datetime.now().strftime("%d_%B_%H%M%S")
    run_dir = config.TAPPFL_OUTPUT_DIR / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(run_dir / "train.log")
    logger.info(f"TAPPFL run: {run_name}")
    logger.info(f"Output dir: {run_dir}")
    logger.info(f"Device: {device}")

    # Data: gender-aware per-client (subject) datasets + centralized held-out val/test.
    client_datasets, val_ds, test_ds, label2idx = build_tappfl_datasets()
    client_ids = sorted(client_datasets.keys())
    logger.info(f"Clients: {len(client_ids)} | val clips: {len(val_ds)} | test clips: {len(test_ds)}")

    client_loaders = {
        cid: DataLoader(ds, batch_size=config.FL_CLIENT_BATCH_SIZE, shuffle=True,
                        num_workers=config.NUM_WORKERS, pin_memory=True, persistent_workers=False)
        for cid, ds in client_datasets.items()
    }
    client_weights = {cid: len(ds) for cid, ds in client_datasets.items()}

    all_records = ([r for ds in client_datasets.values() for r in ds.records]
                   + list(val_ds.records) + list(test_ds.records))
    warm_frame_cache(all_records, workers=config.CACHE_WARM_WORKERS)

    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS, pin_memory=True,
                            persistent_workers=config.NUM_WORKERS > 0)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                             num_workers=config.NUM_WORKERS, pin_memory=True,
                             persistent_workers=config.NUM_WORKERS > 0)

    # Model: FE backbone + frozen decoder, initialized from a trained checkpoint.
    model = build_model(config.NUM_CLASSES).to(device)
    init_ckpt = find_init_checkpoint(args)
    if init_ckpt.exists():
        ckpt = torch.load(init_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info(f"Initialized FE/decoder from {init_ckpt} "
                    f"(epoch {ckpt.get('epoch', '?')}, val_acc={ckpt.get('val_acc', float('nan')):.4f})")
    else:
        logger.warning(f"No init checkpoint at {init_ckpt}; starting from pretrained VideoMAE backbone.")
    freeze_decoder(model)

    # Shared privacy net g_Psi and MI estimator h_Omega (never reset, never communicated).
    d_x = 3 * config.TAPPFL_X_POOL ** 2
    g = PrivacyNet(d_z=768, k=config.TAPPFL_K).to(device)
    h = MIEstimator(d_x=d_x, d_z=768, k=config.TAPPFL_K).to(device)
    adv_lr = config.TAPPFL_LR_INIT * config.ADV_LR_MULT
    opt_g = torch.optim.AdamW(g.parameters(), lr=adv_lr, weight_decay=config.WEIGHT_DECAY)
    opt_h = torch.optim.AdamW(h.parameters(), lr=config.TAPPFL_LR_INIT, weight_decay=config.WEIGHT_DECAY)

    # Global gender class weights (shared adversary sees both classes across clients).
    pooled_gender = np.array([r["gender"] for ds in client_datasets.values() for r in ds.records])
    gw = compute_class_weight("balanced", classes=np.arange(config.TAPPFL_K), y=pooled_gender)
    gender_weights = torch.FloatTensor(gw).to(device)
    ce_eval = nn.CrossEntropyLoss(weight=gender_weights)
    ce_smooth = nn.CrossEntropyLoss(weight=gender_weights, label_smoothing=config.LABEL_SMOOTH)
    logger.info(f"Pooled gender counts: female={int((pooled_gender == 0).sum())}, "
                f"male={int((pooled_gender == 1).sum())} | class weights={gw.tolist()}")

    n_per_round = max(1, round(args.client_fraction * len(client_ids)))
    tappfl_cfg = {
        "algorithm": "TAPPFL",
        "rounds": args.rounds,
        "lambda": args.lam,
        "client_fraction": args.client_fraction,
        "clients_per_round": n_per_round,
        "num_clients": len(client_ids),
        "k_adv_steps": config.K_ADV_STEPS,
        "adv_lr_mult": config.ADV_LR_MULT,
        "w_warmup": config.W_WARMUP,
        "lr_init": config.TAPPFL_LR_INIT,
        "grad_clip": config.TAPPFL_CLIP,
        "label_smoothing": config.LABEL_SMOOTH,
        "x_pool": config.TAPPFL_X_POOL,
        "x_dim": d_x,
        "sensitive_attr": "gender",
        "k_classes": config.TAPPFL_K,
        "mi_pretrain_epochs": args.mi_pretrain_epochs,
        "eval_every": args.eval_every,
        "recompute_z": args.recompute_z,
        "init_checkpoint": str(init_ckpt),
        "shared_adversary": "single g_Psi/h_Omega updated sequentially across clients "
                            "(subject-per-client => single-gender clients)",
        "client_batch_size": config.FL_CLIENT_BATCH_SIZE,
        "model": config.MODEL_NAME,
        "num_classes": config.NUM_CLASSES,
        "seed": config.SEED,
        "val_clips": len(val_ds),
        "test_clips": len(test_ds),
    }
    with open(run_dir / "tappfl_config.json", "w") as f:
        json.dump(tappfl_cfg, f, indent=2)
    logger.info(f"Config: {json.dumps(tappfl_cfg)}")

    use_wandb = not args.no_wandb
    if use_wandb:
        wandb.init(project="ndv-action-tappfl", name=run_name, config=tappfl_cfg)
        # Use the federated round as the x-axis for every panel (instead of the internal
        # _step counter, which otherwise leaves panels showing "no data for _step").
        wandb.define_metric("round")
        wandb.define_metric("*", step_metric="round")

    if args.mi_pretrain_epochs > 0:
        logger.info(f"Centralized MI pretraining for {args.mi_pretrain_epochs} epochs...")
        mi_pretrain(model, client_loaders, h, opt_h, args.mi_pretrain_epochs, device, logger)

    # Lower attribute accuracy is better -> track the minimum.
    best_val_attr_acc = float("inf")
    history = []
    sample_rng = random.Random(config.SEED)

    logger.info(f"Starting TAPPFL: {args.rounds} rounds x {n_per_round}/{len(client_ids)} "
                f"clients/round | lambda={args.lam}")

    for rnd in tqdm(range(1, args.rounds + 1), desc="TAPPFL rounds"):
        selected = (client_ids if n_per_round >= len(client_ids)
                    else sample_rng.sample(client_ids, n_per_round))

        global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        client_stats = fedavg_aggregate(
            model, global_state, client_loaders, client_weights, selected,
            g, h, opt_g, opt_h, args.lam, device, args, ce_eval, ce_smooth, logger,
        )
        mean_total = float(np.mean([s["L_total"] for s in client_stats.values()]))
        mean_jsd = float(np.mean([s["jsd_MI"] for s in client_stats.values()]))
        mean_adv = float(np.mean([s["adv_train_acc"] for s in client_stats.values()]))

        val_metrics = validate_attr_acc(model, g, val_loader, device)
        val_attr_acc = val_metrics["attr_acc"]
        logger.info(f"Round {rnd}/{args.rounds} | L_total={mean_total:.4f} | "
                    f"jsd_MI={mean_jsd:.4f} | adv_acc={mean_adv:.3f} | "
                    f"val_attr_acc={val_attr_acc:.4f} (chance={1.0 / config.TAPPFL_K:.3f})")

        round_rec = {"round": rnd, "L_total": mean_total, "jsd_MI": mean_jsd,
                     "adv_train_acc": mean_adv, "val_attr_acc": val_attr_acc,
                     "val_attr_balanced_acc": val_metrics["attr_balanced_acc"]}

        if use_wandb:
            log_round_diagnostics(rnd, client_stats, val_metrics, best_val_attr_acc, args.lam, device)

        # Periodic held-out privacy probe + utility -> the trade-off curve over training.
        if args.eval_every > 0 and (rnd % args.eval_every == 0 or rnd == args.rounds):
            model.eval()
            privacy, utility = run_eval(model, test_ds, test_loader, device, config.SEED)
            logger.info(f"  [eval r{rnd}] privacy probe acc={privacy['probe_accuracy']:.4f} "
                        f"(majority={privacy['majority_baseline']:.3f}) | "
                        f"utility action acc={utility['accuracy']:.4f}")
            round_rec["probe_accuracy"] = privacy["probe_accuracy"]
            round_rec["utility_accuracy"] = utility["accuracy"]
            if use_wandb:
                wandb.log({"round": rnd,
                           "privacy/probe_accuracy": privacy["probe_accuracy"],
                           "privacy/probe_balanced_accuracy": privacy["probe_balanced_accuracy"],
                           "privacy/probe_acc_minus_majority":
                               privacy["probe_accuracy"] - privacy["majority_baseline"],
                           "utility/test_accuracy": utility["accuracy"]})

        history.append(round_rec)

        # Checkpoint format matches train.py so attack_inference.py / evaluate.py consume it.
        ckpt = {"epoch": rnd, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": {}, "val_acc": val_attr_acc,
                "g_state_dict": g.state_dict(), "h_state_dict": h.state_dict()}
        torch.save(ckpt, ckpt_dir / "last_model.pt")
        if val_attr_acc < best_val_attr_acc:
            best_val_attr_acc = val_attr_acc
            torch.save(ckpt, ckpt_dir / "best_model.pt")
            logger.info(f"  ** New best val_attr_acc={best_val_attr_acc:.4f} — checkpoint saved")

    with open(run_dir / "round_history.json", "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training complete. Best val_attr_acc={best_val_attr_acc:.4f}")

    # Load best (most private) global FE for final evaluation.
    best_path = ckpt_dir / "best_model.pt"
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])
        logger.info(f"Loaded best checkpoint (round {best_ckpt['epoch']}, "
                    f"val_attr_acc={best_ckpt['val_acc']:.4f}) for evaluation")
    model.eval()

    # ── Final held-out evaluation: privacy (subject-grouped probe) + utility (action acc) ──
    privacy, utility = run_eval(model, test_ds, test_loader, device, config.SEED)
    logger.info(f"Privacy linear probe (held-out, subject-grouped): "
                f"acc={privacy['probe_accuracy']:.4f} bal_acc={privacy['probe_balanced_accuracy']:.4f} "
                f"(majority={privacy['majority_baseline']:.3f}, chance={privacy['chance']:.3f})")
    if privacy["note"]:
        logger.warning(f"  Privacy probe caveat: {privacy['note']}")
    logger.info(f"Utility action test accuracy: {utility['accuracy']:.4f}")
    logger.info("\n" + utility["report"])

    metrics = {
        "privacy": privacy,
        "utility": {k: v for k, v in utility.items() if k != "report"},
        "best_val_attr_acc": best_val_attr_acc,
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    y_pred, y_true = predict(model, test_loader, device)
    plot_confusion_matrix(y_true, y_pred, list(config.LABEL_NAMES), run_dir / "confusion_matrix.png")

    if use_wandb:
        wandb.summary["final/privacy_probe_accuracy"] = privacy["probe_accuracy"]
        wandb.summary["final/privacy_probe_balanced_accuracy"] = privacy["probe_balanced_accuracy"]
        wandb.summary["final/utility_test_accuracy"] = utility["accuracy"]
        wandb.summary["final/best_val_attr_acc"] = best_val_attr_acc
        wandb.log({"final/confusion_matrix": wandb.plot.confusion_matrix(
            preds=y_pred.tolist(), y_true=y_true.tolist(), class_names=list(config.LABEL_NAMES))})
        wandb.finish()

    logger.info(f"For the full attribute-inference analysis, run:\n"
                f"  python -m src.evaluation.attack_inference --checkpoint {best_path}")
    logger.info(f"All results saved to {run_dir}")


if __name__ == "__main__":
    main()
