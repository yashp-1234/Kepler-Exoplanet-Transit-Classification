# ============================================================
# train.py
# Unified training script for all three approaches.
# Usage:
#   python src/training/train.py --approach 1
#   python src/training/train.py --approach 2
#   python src/training/train.py --approach 3
# ============================================================

import os
import sys
import csv
import time
import logging
import argparse
import numpy as np
from pathlib import Path
from copy import deepcopy

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── Fix path ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.dataset import get_dataloaders
from training.losses import get_loss_fn
from training.metrics import compute_metrics, find_optimal_threshold, evaluate_loader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)


# ── Model factory ─────────────────────────────────────────────
def build_model(approach: int, config: dict):
    if approach == 1:
        from models.approach1_cnn import build_approach1
        return build_approach1(config)
    elif approach == 2:
        from models.approach2_hybrid import build_approach2
        return build_approach2(config)
    elif approach == 3:
        from models.approach3_multiview import build_approach3
        return build_approach3(config)
    else:
        raise ValueError(f"Invalid approach: {approach}")


# ── Training loop ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, loss_fn, device,
                    grad_clip: float = 1.0) -> float:
    model.train()
    total_loss = 0.0
    n_batches  = 0
    for batch in loader:
        optimizer.zero_grad()
        batch_d = {k: v.to(device) for k, v in batch.items()
                   if isinstance(v, torch.Tensor)}
        logits = model(batch_d)
        loss   = loss_fn(logits, batch_d["label"].float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(n_batches, 1)


def validate(model, loader, loss_fn, device) -> tuple:
    model.eval()
    total_loss = 0.0
    n_batches  = 0
    with torch.no_grad():
        for batch in loader:
            batch_d = {k: v.to(device) for k, v in batch.items()
                       if isinstance(v, torch.Tensor)}
            logits = model(batch_d)
            loss   = loss_fn(logits, batch_d["label"].float())
            total_loss += loss.item()
            n_batches  += 1
    return total_loss / max(n_batches, 1)


def train(
    approach:      int   = 1,
    epochs:        int   = 100,
    batch_size:    int   = 64,
    lr:            float = 1e-3,
    weight_decay:  float = 1e-4,
    patience:      int   = 15,
    loss_name:     str   = "focal",
    focal_gamma:   float = 2.0,
    focal_alpha:   float = 0.25,
    seed:          int   = 42,
    num_workers:   int   = 0,
    device_name:   str   = "auto",
    processed_dir: Path  = None,
    results_dir:   Path  = None,
    config:        dict  = None,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Device Detection ──────────────────────────────────────
    if device_name == "auto":
        device = "cpu"
        if torch.cuda.is_available():
            try:
                # Test whether device compute capability is supported by current CUDA kernels
                t = torch.zeros(1, 1, 10, device="cuda")
                conv = torch.nn.Conv1d(1, 1, 3).to("cuda")
                _ = conv(t)
                device = "cuda"
            except Exception:
                log.warning("CUDA is detected, but device compute capability is newer than current PyTorch CUDA kernels. Using CPU.")
                device = "cpu"
    else:
        device = device_name

    log.info(f"Using device: {device}")
    log.info(f"Training Approach {approach}...")

    if processed_dir is None:
        processed_dir = PROJECT_ROOT / "data" / "processed"
    if results_dir is None:
        results_dir = PROJECT_ROOT / "results"

    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(
        processed_dir=processed_dir,
        approach=approach,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    # ── Model ────────────────────────────────────────────────
    model = build_model(approach, config or {}).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model parameters: {n_params:,}")

    # ── Loss, Optimizer, Scheduler ───────────────────────────
    loss_fn = get_loss_fn(loss_name, gamma=focal_gamma, alpha=focal_alpha)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    # ── Training ─────────────────────────────────────────────
    best_val_prauc  = 0.0
    best_state      = None
    patience_count  = 0
    history         = []

    log.info(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>10} {'Val ROC-AUC':>12} {'Val PR-AUC':>11}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss   = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        # Full metrics every 5 epochs (or last epoch)
        if epoch % 5 == 0 or epoch == epochs:
            val_logits, val_labels = evaluate_loader(model, val_loader, device, approach)
            val_metrics = compute_metrics(val_labels, val_logits)
            roc = val_metrics["roc_auc"]
            pra = val_metrics["pr_auc"]

            log.info(
                f"{epoch:6d} {train_loss:12.4f} {val_loss:10.4f} "
                f"{roc:12.4f} {pra:11.4f}  [{time.time()-t0:.1f}s]"
            )
            history.append({
                "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, **val_metrics
            })

            # Early stopping on PR-AUC
            if pra > best_val_prauc:
                best_val_prauc = pra
                best_state     = deepcopy(model.state_dict())
                patience_count = 0
                torch.save(best_state, ckpt_dir / f"approach{approach}_best.pt")
                log.info(f"  [+] New best PR-AUC: {pra:.4f} -- checkpoint saved.")
            else:
                patience_count += 1
                if patience_count >= (patience // 5):
                    log.info(f"Early stopping at epoch {epoch}.")
                    break
        else:
            log.info(f"{epoch:6d} {train_loss:12.4f} {val_loss:10.4f}  [{time.time()-t0:.1f}s]")
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

    # ── Save history ─────────────────────────────────────────
    if history:
        hist_file = metrics_dir / f"approach{approach}_history.csv"
        keys = history[-1].keys()
        with open(hist_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history)
        log.info(f"History saved to {hist_file}")

    # ── Final test evaluation ─────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)

    # Find optimal threshold on validation set
    val_logits, val_labels = evaluate_loader(model, val_loader, device, approach)
    val_probs = 1.0 / (1.0 + np.exp(-val_logits))
    best_thresh, _ = find_optimal_threshold(val_labels, val_probs, metric="f1")
    log.info(f"Optimal threshold (val F1): {best_thresh:.3f}")

    test_logits, test_labels = evaluate_loader(model, test_loader, device, approach)
    test_metrics = compute_metrics(test_labels, test_logits, threshold=best_thresh)

    log.info("\n" + "="*60)
    log.info(f"APPROACH {approach} -- TEST SET RESULTS")
    log.info("="*60)
    for k, v in test_metrics.items():
        if isinstance(v, float):
            log.info(f"  {k:20s}: {v:.4f}")
        else:
            log.info(f"  {k:20s}: {v}")

    # Save test metrics
    import json
    with open(metrics_dir / f"approach{approach}_test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    log.info(f"\nTest metrics saved to {metrics_dir / f'approach{approach}_test_metrics.json'}")
    return model, test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train exoplanet classifier")
    parser.add_argument("--approach",      type=int,   default=1,     help="1, 2, or 3")
    parser.add_argument("--epochs",        type=int,   default=100)
    parser.add_argument("--batch-size",    type=int,   default=64)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--weight-decay",  type=float, default=1e-4)
    parser.add_argument("--patience",      type=int,   default=15)
    parser.add_argument("--loss",          type=str,   default="focal",
                        choices=["focal", "weighted_bce"])
    parser.add_argument("--focal-gamma",   type=float, default=2.0)
    parser.add_argument("--focal-alpha",   type=float, default=0.25)
    parser.add_argument("--device",        type=str,   default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed",          type=int,   default=42)
    parser.add_argument("--num-workers",   type=int,   default=0)
    args = parser.parse_args()

    train(
        approach     = args.approach,
        epochs       = args.epochs,
        batch_size   = args.batch_size,
        lr           = args.lr,
        weight_decay = args.weight_decay,
        patience     = args.patience,
        loss_name    = args.loss,
        focal_gamma  = args.focal_gamma,
        focal_alpha  = args.focal_alpha,
        device_name  = args.device,
        seed         = args.seed,
        num_workers  = args.num_workers,
    )
