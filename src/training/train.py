# ============================================================
# train.py
# Unified training script for legacy models and the controlled DR25 model.
# Usage:
#   python src/training/train.py --approach 1
#   python src/training/train.py --approach 2
#   python src/training/train.py --approach 3
# ============================================================

import os
import sys
import csv
import json
import time
import logging
import argparse
import numpy as np
from pathlib import Path
from copy import deepcopy

import yaml
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

# ── Fix path ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.dataset import (
    get_dataloaders,
    get_or_create_split,
    load_processed_data,
    standardize_scalar_features,
)
from models.controlled_cnn import (
    VARIANT_VIEWS,
    variant_uses_centroids,
    variant_uses_scalars,
)
from training.losses import get_loss_fn
from training.metrics import (
    compute_metrics,
    evaluate_loader,
    load_checkpoint_weights,
    select_threshold_on_validation,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

TRAIN_DEFAULTS = {
    "epochs": 100,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 15,
    "loss": "focal",
    "focal_gamma": 2.0,
    "focal_alpha": 0.25,
    "seed": 42,
    "split_seed": 42,
    "eval_every": 1,
    "num_workers": 0,
}


def validate_final_results_dir(results_dir: Path, seed: int) -> Path:
    """Require the exact final-results directory for the selected seed."""
    expected = (PROJECT_ROOT / "results" / "final_dr25" / f"seed{seed}").resolve()
    target = Path(results_dir).resolve()
    if target != expected:
        raise ValueError(f"--results-dir must be exactly {expected}, got {target}")
    return target


# ── Model factory ─────────────────────────────────────────────
def build_model(approach: int, config: dict):
    if approach == 0:
        from models.baseline_dual_view_cnn import build_baseline_dual_view
        return build_baseline_dual_view(config)
    if approach == 1:
        from models.approach1_cnn import build_approach1
        return build_approach1(config)
    elif approach == 2:
        from models.approach2_hybrid import build_approach2
        return build_approach2(config)
    elif approach == 3:
        from models.approach3_multiview import build_approach3
        return build_approach3(config)
    elif approach == 4:
        from models.controlled_cnn import build_controlled_cnn
        return build_controlled_cnn(config)
    else:
        raise ValueError(f"Invalid approach: {approach}")


def select_device(device_name: str) -> str:
    """Device priority for --device auto: CUDA (if functional), Apple MPS, CPU."""
    if device_name == "auto":
        if torch.cuda.is_available():
            try:
                t = torch.zeros(1, 1, 10, device="cuda")
                conv = torch.nn.Conv1d(1, 1, 3).to("cuda")
                _ = conv(t)
                del t, conv
                return "cuda"
            except Exception:
                log.warning(
                    "CUDA is detected, but device compute capability is newer "
                    "than current PyTorch CUDA kernels. Trying MPS/CPU."
                )
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device_name == "cuda":
        if not torch.cuda.is_available():
            log.warning("CUDA requested but not available. Falling back to auto.")
            return select_device("auto")
        return "cuda"
    if device_name == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        log.warning("MPS requested but not available. Falling back to CPU.")
        return "cpu"
    return "cpu"


def _pick(cli_value, yaml_value, default):
    if cli_value is not None:
        return cli_value
    if yaml_value is not None:
        return yaml_value
    return default


def load_yaml_config(path) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"YAML config must be a mapping: {path}")
    return cfg


def resolve_run_config(args, yaml_cfg: dict) -> dict:
    yaml_cfg = yaml_cfg or {}
    model_cfg = dict(yaml_cfg.get("model") or {})
    if getattr(args, "variant", None) is not None:
        model_cfg["variant"] = args.variant
    train_cfg = dict(yaml_cfg.get("training") or {})

    unused = {k: v for k, v in yaml_cfg.items() if k not in ("model", "training")}
    if unused:
        log.warning(f"YAML contains unused top-level keys (still logged): {list(unused)}")

    resolved_training = {
        "epochs": int(_pick(args.epochs, train_cfg.get("epochs"), TRAIN_DEFAULTS["epochs"])),
        "batch_size": int(_pick(args.batch_size, train_cfg.get("batch_size"), TRAIN_DEFAULTS["batch_size"])),
        "lr": float(_pick(args.lr, train_cfg.get("lr"), TRAIN_DEFAULTS["lr"])),
        "weight_decay": float(_pick(args.weight_decay, train_cfg.get("weight_decay"), TRAIN_DEFAULTS["weight_decay"])),
        "patience": int(_pick(args.patience, train_cfg.get("patience"), TRAIN_DEFAULTS["patience"])),
        "loss": str(_pick(args.loss, train_cfg.get("loss"), TRAIN_DEFAULTS["loss"])),
        "focal_gamma": float(_pick(args.focal_gamma, train_cfg.get("focal_gamma"), TRAIN_DEFAULTS["focal_gamma"])),
        "focal_alpha": float(_pick(args.focal_alpha, train_cfg.get("focal_alpha"), TRAIN_DEFAULTS["focal_alpha"])),
        "seed": int(_pick(args.seed, train_cfg.get("seed"), TRAIN_DEFAULTS["seed"])),
        "split_seed": int(_pick(getattr(args, "split_seed", None), train_cfg.get("split_seed"), TRAIN_DEFAULTS["split_seed"])),
        "eval_every": int(_pick(args.eval_every, train_cfg.get("eval_every"), TRAIN_DEFAULTS["eval_every"])),
        "num_workers": int(_pick(args.num_workers, None, TRAIN_DEFAULTS["num_workers"])),
        "device": args.device,
        "approach": args.approach,
        "yaml_training": train_cfg,
    }
    return {
        "model": model_cfg,
        "training": resolved_training,
        "yaml": yaml_cfg,
        "config_path": str(args.config) if args.config else None,
        "processed_dir": args.processed_dir,
        "results_dir": args.results_dir,
    }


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


def save_checkpoint_bundle(path: Path, bundle: dict) -> None:
    torch.save(bundle, path)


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
    split_seed:    int   = 42,
    num_workers:   int   = 0,
    device_name:   str   = "auto",
    processed_dir: Path  = None,
    results_dir:   Path  = None,
    config:        dict  = None,
    eval_every:    int   = 1,
    resolved_config: dict = None,
    force: bool = False,
    run_name: str = None,
    validation_only: bool = False,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass

    device = select_device(device_name)
    log.info(f"Using device: {device}")
    log.info(f"Training Approach {approach}...")

    if processed_dir is None:
        processed_dir = PROJECT_ROOT / "data" / "processed"
    else:
        processed_dir = Path(processed_dir)
    if results_dir is None:
        results_dir = PROJECT_ROOT / "results"
    else:
        results_dir = Path(results_dir)

    artifact_name = run_name or f"approach{approach}"
    if not artifact_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("run_name may contain only letters, numbers, '-' and '_'")
    ckpt_dir = results_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = dict(config or {})
    resolved_config = resolved_config or {
        "model": model_cfg,
        "training": {
            "approach": approach,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "patience": patience,
            "loss": loss_name,
            "seed": seed,
            "eval_every": eval_every,
            "device": device,
        },
    }
    resolved_config = json.loads(json.dumps(resolved_config, default=str))
    resolved_config.setdefault("training", {})["device_resolved"] = device
    log.info("Resolved configuration:\n%s", json.dumps(resolved_config, indent=2))

    config_json_path = ckpt_dir / f"{artifact_name}_resolved_config.json"
    expected_artifacts = [
        ckpt_dir / f"{artifact_name}_best.pt",
        metrics_dir / f"{artifact_name}_test_metrics.json",
    ]
    if any(path.exists() for path in expected_artifacts) and not force:
        raise FileExistsError(
            f"Artifacts for run {artifact_name!r} already exist in {results_dir}; pass --force"
        )
    with open(config_json_path, "w") as f:
        json.dump(resolved_config, f, indent=2)
    log.info(f"Saved resolved configuration to {config_json_path}")

    # ── Data ─────────────────────────────────────────────────
    variant = model_cfg.get("variant") if approach == 4 else None
    train_loader, val_loader, test_loader = get_dataloaders(
        processed_dir=processed_dir,
        approach=approach,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        split_seed=split_seed,
        use_weighted_sampler=(
            False if (approach == 4 or "final_dr25" in processed_dir.parts) else None
        ),
        include_centroid=variant_uses_centroids(variant) if variant else False,
    )

    arrays = load_processed_data(processed_dir)
    split = get_or_create_split(
        processed_dir, arrays["kepids"], arrays["labels"], seed=split_seed
    )
    if variant and variant_uses_centroids(variant):
        audit_path = processed_dir / "centroid_audit.json"
        if audit_path.is_file():
            resolved_config["centroid_preprocessing"] = json.loads(audit_path.read_text())
    if variant and variant_uses_scalars(variant):
        if "scalar_features" not in arrays:
            raise ValueError(
                f"{variant} requires scalar_features.npy; run "
                "python -m src.data.enrich_dr25_scalars first"
            )
        _, scalar_stats = standardize_scalar_features(
            arrays["scalar_features"], split["train_idx"]
        )
        names_path = processed_dir / "scalar_feature_names.json"
        resolved_config["scalar_preprocessing"] = {
            **scalar_stats,
            "feature_names": json.loads(names_path.read_text()) if names_path.is_file() else None,
            "fit_partition": "train only",
        }
        with open(config_json_path, "w") as f:
            json.dump(resolved_config, f, indent=2)

    # ── Model ────────────────────────────────────────────────
    model = build_model(approach, model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model parameters: {n_params:,}")

    # ── Loss, Optimizer, Scheduler ───────────────────────────
    loss_fn = get_loss_fn(loss_name, gamma=focal_gamma, alpha=focal_alpha)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if approach == 4:
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    # ── Training ─────────────────────────────────────────────
    best_val_prauc  = -1.0
    best_state      = None
    best_epoch      = None
    patience_count  = 0
    history         = []
    ckpt_path = ckpt_dir / f"{artifact_name}_best.pt"

    log.info(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>10} {'Val ROC-AUC':>12} {'Val PR-AUC':>11}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss   = validate(model, val_loader, loss_fn, device)
        should_eval = (epoch % max(eval_every, 1) == 0) or (epoch == epochs)
        if should_eval:
            val_logits, val_labels = evaluate_loader(model, val_loader, device, approach)
            val_metrics = compute_metrics(val_labels, val_logits)
            roc = val_metrics["roc_auc"]
            pra = val_metrics["pr_auc"]
            if approach == 4:
                scheduler.step(pra)
            else:
                scheduler.step()

            log.info(
                f"{epoch:6d} {train_loss:12.4f} {val_loss:10.4f} "
                f"{roc:12.4f} {pra:11.4f}  [{time.time()-t0:.1f}s]"
            )
            history.append({
                "epoch": epoch, "train_loss": train_loss,
                "val_loss": val_loss, **val_metrics
            })

            if pra > best_val_prauc:
                best_val_prauc = pra
                best_state     = deepcopy(model.state_dict())
                best_epoch     = epoch
                patience_count = 0
                bundle = {
                    "model_state_dict": best_state,
                    "approach": approach,
                    "best_epoch": best_epoch,
                    "best_val_pr_auc": best_val_prauc,
                    "resolved_config": resolved_config,
                    "seed": seed,
                }
                save_checkpoint_bundle(ckpt_path, bundle)
                with open(config_json_path, "w") as f:
                    json.dump(resolved_config, f, indent=2)
                log.info(f"  [+] New best PR-AUC: {pra:.4f} at epoch {epoch} -- checkpoint saved.")
            else:
                patience_count += 1
                if patience_count >= patience:
                    log.info(
                        f"Early stopping at epoch {epoch} after {patience} "
                        "consecutive validation evaluations without improvement."
                    )
                    break
        else:
            if approach != 4:
                scheduler.step()
            log.info(f"{epoch:6d} {train_loss:12.4f} {val_loss:10.4f}  [{time.time()-t0:.1f}s]")
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

    # ── Save history ─────────────────────────────────────────
    if history:
        hist_file = metrics_dir / f"{artifact_name}_history.csv"
        keys = []
        for row in history:
            for k in row:
                if k not in keys:
                    keys.append(k)
        with open(hist_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history)
        log.info(f"History saved to {hist_file}")

    # ── Restore best checkpoint before test evaluation ───────
    if ckpt_path.exists():
        state_dict, meta = load_checkpoint_weights(ckpt_path, map_location=device)
        model.load_state_dict(state_dict)
        if meta is not None:
            best_epoch = meta.get("best_epoch", best_epoch)
            best_val_prauc = meta.get("best_val_pr_auc", best_val_prauc)
        log.info(f"Restored best checkpoint (epoch={best_epoch}, val PR-AUC={best_val_prauc})")
    elif best_state is not None:
        model.load_state_dict(best_state)

    # Find optimal threshold on validation set (never on test labels)
    val_logits, val_labels = evaluate_loader(model, val_loader, device, approach)
    val_probs = 1.0 / (1.0 + np.exp(-val_logits))
    if validation_only:
        best_thresh, _ = select_threshold_on_validation(
            val_labels, val_probs, test_labels=None, metric="f1"
        )
        val_metrics = compute_metrics(val_labels, val_logits, threshold=best_thresh)
        val_metrics["best_epoch"] = int(best_epoch) if best_epoch is not None else None
        val_metrics["best_val_pr_auc"] = float(best_val_prauc) if best_val_prauc is not None else None
        val_metrics["validation_only"] = True
        validation_path = metrics_dir / f"{artifact_name}_validation_metrics.json"
        with open(validation_path, "w") as f:
            json.dump(val_metrics, f, indent=2)
        log.info("Validation-only metrics saved to %s; test loader was not evaluated", validation_path)
        return model, val_metrics

    test_logits_tmp, test_labels_tmp = evaluate_loader(model, test_loader, device, approach)
    best_thresh, _ = select_threshold_on_validation(
        val_labels, val_probs, test_labels=test_labels_tmp, metric="f1"
    )
    log.info(f"Optimal threshold (val F1): {best_thresh:.3f}")

    test_logits, test_labels = test_logits_tmp, test_labels_tmp
    test_metrics = compute_metrics(test_labels, test_logits, threshold=best_thresh)
    test_metrics["best_epoch"] = int(best_epoch) if best_epoch is not None else None
    test_metrics["best_val_pr_auc"] = float(best_val_prauc) if best_val_prauc is not None else None

    log.info("\n" + "="*60)
    log.info(f"APPROACH {approach} -- TEST SET RESULTS")
    log.info("="*60)
    for k, v in test_metrics.items():
        if isinstance(v, float):
            log.info(f"  {k:20s}: {v:.4f}")
        else:
            log.info(f"  {k:20s}: {v}")

    metrics_path = metrics_dir / f"{artifact_name}_test_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(test_metrics, f, indent=2)

    test_probs = 1.0 / (1.0 + np.exp(-test_logits))
    test_preds = (test_probs >= best_thresh).astype(int)
    np.savez(
        pred_dir / f"{artifact_name}_test.npz",
        labels=np.asarray(test_labels),
        logits=np.asarray(test_logits),
        probabilities=np.asarray(test_probs),
        predictions=np.asarray(test_preds),
        threshold=np.asarray(best_thresh),
        test_indices=np.asarray(split["test_idx"]),
        test_kepids=np.asarray(split["test_kepids"]),
    )

    log.info("\nTest metrics saved to %s", metrics_path)
    return model, test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train exoplanet classifier")
    parser.add_argument("--approach", type=int, default=1, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--config",        type=str,   default=None)
    parser.add_argument("--processed-dir", type=str,   default=None)
    parser.add_argument("--results-dir",   type=str,   default=None)
    parser.add_argument("--eval-every",    type=int,   default=None)
    parser.add_argument("--epochs",        type=int,   default=None)
    parser.add_argument("--batch-size",    type=int,   default=None)
    parser.add_argument("--lr",            type=float, default=None)
    parser.add_argument("--weight-decay",  type=float, default=None)
    parser.add_argument("--patience",      type=int,   default=None)
    parser.add_argument("--loss",          type=str,   default=None,
                        choices=["focal", "weighted_bce", "bce"])
    parser.add_argument("--focal-gamma",   type=float, default=None)
    parser.add_argument("--focal-alpha",   type=float, default=None)
    parser.add_argument("--device",        type=str,   default="auto",
                        choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--seed",          type=int,   default=None)
    parser.add_argument("--split-seed",    type=int,   default=None)
    parser.add_argument("--num-workers",   type=int,   default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--variant", type=str, default=None,
        choices=sorted(VARIANT_VIEWS),
    )
    parser.add_argument("--confirm-train", action="store_true")
    parser.add_argument(
        "--validation-only", action="store_true",
        help="Tune on train/validation data without evaluating the test loader",
    )
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Replace only this run's artifacts inside the selected final seed")
    args = parser.parse_args()

    if args.debug:
        log.setLevel(logging.DEBUG)

    if args.force and args.approach != 4:
        raise ValueError("--force is reserved for controlled final-DR25 runs")

    yaml_cfg = load_yaml_config(args.config) if args.config else {}
    if args.config:
        log.info(f"Loaded YAML config from {args.config}:\n{json.dumps(yaml_cfg, indent=2, default=str)}")
    resolved = resolve_run_config(args, yaml_cfg)
    tcfg = resolved["training"]

    processed_dir = Path(args.processed_dir) if args.processed_dir else PROJECT_ROOT / "data" / "processed"
    results_dir = Path(args.results_dir) if args.results_dir else PROJECT_ROOT / "results"
    final_dr25_run = "final_dr25" in processed_dir.parts or "final_dr25" in results_dir.parts
    if final_dr25_run and not args.confirm_train:
        raise SystemExit("Final DR25 training requires --confirm-train")
    if final_dr25_run and tcfg["loss"] != "focal":
        raise ValueError("Final DR25 neural comparisons require focal loss")
    if args.approach == 4:
        validate_final_results_dir(results_dir, tcfg["seed"])
    resolved["processed_dir"] = str(processed_dir)
    resolved["results_dir"] = str(results_dir)

    train(
        approach     = args.approach,
        epochs       = tcfg["epochs"],
        batch_size   = tcfg["batch_size"],
        lr           = tcfg["lr"],
        weight_decay = tcfg["weight_decay"],
        patience     = tcfg["patience"],
        loss_name    = tcfg["loss"],
        focal_gamma  = tcfg["focal_gamma"],
        focal_alpha  = tcfg["focal_alpha"],
        device_name  = args.device,
        seed         = tcfg["seed"],
        split_seed   = tcfg["split_seed"],
        num_workers  = tcfg["num_workers"],
        processed_dir= processed_dir,
        results_dir  = results_dir,
        config       = resolved["model"],
        eval_every   = tcfg["eval_every"],
        resolved_config=resolved,
        force=args.force,
        run_name=args.run_name,
        validation_only=args.validation_only,
    )
