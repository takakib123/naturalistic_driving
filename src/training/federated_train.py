"""Federated training for naturalistic-driving action classification.

Each participant is treated as a separate client that trains locally on only its own clips.
A central server aggregates client weights via FedAvg into a global model, which is evaluated on
held-out participants. The participant split reuses the centralized 70/15/15 split
(clients / central-val / test), so results are directly comparable to train.py.

Run:
    python -m src.training.federated_train
    python -m src.training.federated_train --rounds 2 --local-epochs 1 --no-wandb   # quick smoke test

All artifacts are written to a fresh timestamped folder under outputs/FL_results/.
"""

import argparse
import json
import logging
import random
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src import config
from src.data.dataset import build_federated_datasets, warm_frame_cache
# Reuse model / optimizer / loss / eval helpers from the centralized pipeline.
from src.training.train import build_model, build_optimizer, compute_class_weights, grad_norm, evaluate, wandb
from src.evaluation.evaluate import predict, compute_metrics, plot_confusion_matrix


def parse_args():
    p = argparse.ArgumentParser(description="Federated (FedAvg) training")
    p.add_argument("--rounds", type=int, default=config.FL_ROUNDS)
    p.add_argument("--local-epochs", type=int, default=config.FL_LOCAL_EPOCHS)
    p.add_argument("--client-fraction", type=float, default=config.FL_CLIENT_FRACTION,
                   help="Fraction of clients sampled each round (1.0 = full participation)")
    p.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
    return p.parse_args()


def setup_logger(log_path):
    logger = logging.getLogger("federated")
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


def local_train(model, loader, criterion, device, local_epochs, logger, client_id):
    """Train the model in place on one client's data. Returns the mean local loss."""
    optimizer = build_optimizer(model)
    scaler = torch.amp.GradScaler("cuda", enabled=config.AMP and device.type == "cuda")

    model.train()
    running_loss, n_steps = 0.0, 0
    for _ in range(local_epochs):
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=config.AMP and device.type == "cuda"):
                outputs = model(pixel_values=pixel_values)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            n_steps += 1

    mean_loss = running_loss / max(n_steps, 1)
    logger.info(f"    client {client_id}: local_loss={mean_loss:.4f} ({n_steps} steps)")
    return mean_loss


def fedavg_aggregate(model, global_state, client_loaders, client_weights, selected,
                     criterion, device, local_epochs, logger):
    """Run one federated round in place: train each selected client from `global_state`,
    then load the sample-count-weighted average of client weights into `model`.
    Returns a dict {client_id: local_loss} for this round.
    """
    total = sum(client_weights[c] for c in selected)

    # Running weighted sum of client float params (CPU, fp32) — keeps only one client in memory.
    accum = {k: torch.zeros_like(v, dtype=torch.float32, device="cpu")
             for k, v in global_state.items() if v.is_floating_point()}

    client_losses = {}
    for client_id in selected:
        model.load_state_dict(global_state)
        loss = local_train(model, client_loaders[client_id], criterion, device,
                           local_epochs, logger, client_id)
        client_losses[client_id] = loss

        frac = client_weights[client_id] / total
        sd = model.state_dict()
        for k in accum:
            accum[k].add_(sd[k].detach().float().cpu(), alpha=frac)

    # Cast back to original dtypes; non-float buffers (none in VideoMAE) keep the global value.
    new_state = {}
    for k, v in global_state.items():
        new_state[k] = accum[k].to(v.dtype) if v.is_floating_point() else v.clone()
    model.load_state_dict(new_state)

    return client_losses


def log_client_losses(rnd, client_losses, use_wandb):
    """Push per-client loss monitoring figures to W&B for the round."""
    if not use_wandb:
        return
    losses = list(client_losses.values())
    log = {f"client_loss/{cid}": loss for cid, loss in client_losses.items()}
    # Distribution of local losses across clients this round + spread statistics.
    log["client_loss/histogram"] = wandb.Histogram(losses)
    log["client_loss/mean"] = float(np.mean(losses))
    log["client_loss/min"] = float(np.min(losses))
    log["client_loss/max"] = float(np.max(losses))
    log["client_loss/std"] = float(np.std(losses))
    # Per-round bar chart of each client's loss (a fresh figure each round).
    table = wandb.Table(data=[[cid, loss] for cid, loss in sorted(client_losses.items())],
                        columns=["client", "loss"])
    log[f"client_loss/bar_round_{rnd}"] = wandb.plot.bar(
        table, "client", "loss", title=f"Client local loss — round {rnd}")
    wandb.log(log, step=rnd)


def main():
    args = parse_args()

    # Reproducibility (matches train.py)
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Timestamped run folder (one separate folder per run/model)
    run_name = datetime.now().strftime("%d_%B_%H%M%S")
    run_dir = config.FED_OUTPUT_DIR / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(run_dir / "train.log")
    logger.info(f"Federated run: {run_name}")
    logger.info(f"Output dir: {run_dir}")
    logger.info(f"Device: {device}")

    # Data: per-client training datasets + centralized val/test
    client_datasets, val_ds, test_ds, label2idx = build_federated_datasets()
    client_ids = sorted(client_datasets.keys())
    logger.info(f"Clients: {len(client_ids)} | val clips: {len(val_ds)} | test clips: {len(test_ds)}")

    # One DataLoader per client, built once and reused every round.
    client_loaders = {
        cid: DataLoader(
            ds, batch_size=config.FL_CLIENT_BATCH_SIZE, shuffle=True,
            num_workers=config.NUM_WORKERS, pin_memory=True, persistent_workers=False,
        )
        for cid, ds in client_datasets.items()
    }
    client_weights = {cid: len(ds) for cid, ds in client_datasets.items()}

    # Pre-decode every clip once (parallel) so rounds are GPU-bound, not video-decode bound.
    all_records = ([r for ds in client_datasets.values() for r in ds.records]
                   + list(val_ds.records) + list(test_ds.records))
    warm_frame_cache(all_records, workers=config.CACHE_WARM_WORKERS)

    val_loader = DataLoader(
        val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True, persistent_workers=config.NUM_WORKERS > 0,
    )
    test_loader = DataLoader(
        test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
        num_workers=config.NUM_WORKERS, pin_memory=True, persistent_workers=config.NUM_WORKERS > 0,
    )

    # Model + global loss (class weights from pooled client label distribution — histograms only)
    model = build_model(config.NUM_CLASSES).to(device)
    pooled = SimpleNamespace(records=[r for ds in client_datasets.values() for r in ds.records])
    class_weights = compute_class_weights(pooled).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    n_per_round = max(1, round(args.client_fraction * len(client_ids)))
    fl_cfg = {
        "algorithm": "FedAvg",
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "client_fraction": args.client_fraction,
        "clients_per_round": n_per_round,
        "num_clients": len(client_ids),
        "client_batch_size": config.FL_CLIENT_BATCH_SIZE,
        "lr_backbone": config.LR_BACKBONE,
        "lr_head": config.LR_HEAD,
        "weight_decay": config.WEIGHT_DECAY,
        "grad_clip": config.GRAD_CLIP,
        "amp": config.AMP,
        "lr_schedule": "constant (fresh AdamW per client each round; no cosine warmup)",
        "model": config.MODEL_NAME,
        "num_classes": config.NUM_CLASSES,
        "num_frames": config.NUM_FRAMES,
        "image_size": config.IMAGE_SIZE,
        "video_type": config.DATA_VIDEO_TYPE,
        "camera": config.DATA_CAMERA,
        "seed": config.SEED,
        "val_clips": len(val_ds),
        "test_clips": len(test_ds),
    }
    with open(run_dir / "fl_config.json", "w") as f:
        json.dump(fl_cfg, f, indent=2)
    logger.info(f"Config: {json.dumps(fl_cfg)}")

    use_wandb = not args.no_wandb
    if use_wandb:
        wandb.init(project="ndv-action-federated", name=run_name, config=fl_cfg)

    # Federated rounds
    best_val_acc = 0.0
    history = []
    sample_rng = random.Random(config.SEED)

    logger.info(f"Starting federated training: {args.rounds} rounds x {args.local_epochs} local "
                f"epochs x {n_per_round}/{len(client_ids)} clients/round")

    for rnd in tqdm(range(1, args.rounds + 1), desc="FL rounds"):
        if n_per_round >= len(client_ids):
            selected = client_ids
        else:
            selected = sample_rng.sample(client_ids, n_per_round)

        global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        client_losses = fedavg_aggregate(
            model, global_state, client_loaders, client_weights, selected,
            criterion, device, args.local_epochs, logger,
        )
        train_loss = float(np.mean(list(client_losses.values())))
        log_client_losses(rnd, client_losses, use_wandb)

        val_loss, val_acc, per_class_acc, _, _, _ = evaluate(model, val_loader, criterion, device)

        logger.info(f"Round {rnd}/{args.rounds} | train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")

        history.append({"round": rnd, "train_loss": train_loss,
                        "val_loss": val_loss, "val_acc": val_acc,
                        "client_losses": client_losses})

        if use_wandb:
            log = {"round": rnd, "train/loss": train_loss, "val/loss": val_loss,
                   "val/accuracy": val_acc, "val/best_accuracy": max(best_val_acc, val_acc),
                   **per_class_acc}
            if device.type == "cuda":
                log["sys/gpu_mem_gb"] = torch.cuda.memory_reserved(device) / 1e9
            wandb.log(log, step=rnd)

        ckpt = {"epoch": rnd, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": {}, "val_acc": val_acc}
        torch.save(ckpt, ckpt_dir / "last_model.pt")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(ckpt, ckpt_dir / "best_model.pt")
            logger.info(f"  ** New best val_acc={best_val_acc:.4f} — checkpoint saved")

    with open(run_dir / "round_history.json", "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training complete. Best val_acc={best_val_acc:.4f}")

    # Final test evaluation with the best global model
    best_path = ckpt_dir / "best_model.pt"
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])
        logger.info(f"Loaded best checkpoint (round {best_ckpt['epoch']}, "
                    f"val_acc={best_ckpt['val_acc']:.4f}) for testing")
    model.eval()

    y_pred, y_true = predict(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred, list(config.LABEL_NAMES))
    logger.info(f"Test accuracy: {metrics['accuracy']:.4f}")
    logger.info("\n" + metrics["report"])

    metrics_to_save = {k: v for k, v in metrics.items() if k != "report"}
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics_to_save, f, indent=2)
    plot_confusion_matrix(y_true, y_pred, list(config.LABEL_NAMES), run_dir / "confusion_matrix.png")

    if use_wandb:
        wandb.log({"test/accuracy": metrics["accuracy"]})
        wandb.finish()

    logger.info(f"All results saved to {run_dir}")


if __name__ == "__main__":
    main()
