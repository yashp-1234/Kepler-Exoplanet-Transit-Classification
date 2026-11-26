import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import (
    get_dataloaders,
    get_or_create_split,
    load_processed_data,
    make_weighted_sampler,
    verify_no_kepid_overlap,
)
from models.approach1_cnn import build_approach1
from models.baseline_dual_view_cnn import build_baseline_dual_view
from training.metrics import (
    compute_metrics,
    extract_state_dict,
    load_checkpoint_weights,
    select_threshold_on_validation,
)
from training.train import build_model


PROCESSED = ROOT / "data" / "processed"
REQUIRED_METRIC_KEYS = {
    "roc_auc",
    "pr_auc",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "tp",
    "fp",
    "tn",
    "fn",
    "threshold",
}


@pytest.fixture(scope="module")
def processed():
    data = load_processed_data(PROCESSED)
    assert "labels" in data and "kepids" in data
    return data


@pytest.fixture(scope="module")
def split(processed):
    return get_or_create_split(PROCESSED, processed["kepids"], processed["labels"], seed=42)


def test_kepid_partitions_do_not_overlap(processed, split):
    verify_no_kepid_overlap(
        processed["kepids"], split["train_idx"], split["val_idx"], split["test_idx"]
    )
    train_k = set(np.unique(processed["kepids"][split["train_idx"]]))
    val_k = set(np.unique(processed["kepids"][split["val_idx"]]))
    test_k = set(np.unique(processed["kepids"][split["test_idx"]]))
    assert not (train_k & val_k)
    assert not (train_k & test_k)
    assert not (val_k & test_k)
    assert len(split["train_idx"]) == 99
    assert len(split["val_idx"]) == 21
    assert len(split["test_idx"]) == 20


def test_saved_split_reloads_identical_indices(processed, split):
    again = get_or_create_split(PROCESSED, processed["kepids"], processed["labels"], seed=42)
    np.testing.assert_array_equal(split["train_idx"], again["train_idx"])
    np.testing.assert_array_equal(split["val_idx"], again["val_idx"])
    np.testing.assert_array_equal(split["test_idx"], again["test_idx"])
    np.testing.assert_array_equal(split["train_kepids"], again["train_kepids"])
    np.testing.assert_array_equal(split["val_kepids"], again["val_kepids"])
    np.testing.assert_array_equal(split["test_kepids"], again["test_kepids"])


def test_plain_cnn_returns_one_logit_per_example():
    model = build_baseline_dual_view({"dropout": 0.0})
    model.eval()
    batch = {
        "global_view": torch.randn(5, 1, 2001),
        "local_view": torch.randn(5, 1, 201),
    }
    with torch.no_grad():
        out = model(batch)
    assert out.shape == (5,)


def test_approach1_returns_one_logit_per_example():
    model = build_approach1({"dropout": 0.0})
    model.eval()
    batch = {
        "global_view": torch.randn(3, 1, 2001),
        "local_view": torch.randn(3, 1, 201),
    }
    with torch.no_grad():
        out = model(batch)
    assert out.shape == (3,)
    assert build_model(0, {}) is not None
    assert build_model(1, {}) is not None


def test_dataloader_consumes_all_99_training_examples(processed):
    train_loader, _, _ = get_dataloaders(
        PROCESSED, approach=0, batch_size=32, num_workers=0, seed=42
    )
    assert train_loader.drop_last is False
    n_seen = 0
    for batch in train_loader:
        n_seen += batch["label"].shape[0]
    assert n_seen == 99

    labels = processed["labels"]
    split = get_or_create_split(PROCESSED, processed["kepids"], labels, seed=42)
    sampler = make_weighted_sampler(labels[split["train_idx"]])
    dummy = torch.arange(99)
    loader = DataLoader(dummy, batch_size=32, sampler=sampler, drop_last=False)
    n = sum(len(b) for b in loader)
    assert n == 99


def test_compute_metrics_returns_required_keys():
    labels = np.array([0, 0, 1, 1, 1])
    logits = np.array([-1.0, 0.2, 0.8, 2.0, -0.3])
    metrics = compute_metrics(labels, logits, threshold=0.5)
    assert REQUIRED_METRIC_KEYS.issubset(metrics.keys())


def test_validation_threshold_selection_ignores_test_labels():
    val_labels = np.array([0, 0, 1, 1, 1, 0, 1])
    val_probs = np.array([0.1, 0.4, 0.6, 0.9, 0.55, 0.2, 0.7])
    test_a = np.array([1, 1, 1, 1])
    test_b = np.array([0, 0, 0, 0])
    t1, _ = select_threshold_on_validation(val_labels, val_probs, test_labels=test_a)
    t2, _ = select_threshold_on_validation(val_labels, val_probs, test_labels=test_b)
    t3, _ = select_threshold_on_validation(val_labels, val_probs, test_labels=None)
    assert t1 == t2 == t3


def test_new_and_legacy_checkpoint_formats(tmp_path):
    model = build_baseline_dual_view({})
    raw = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    legacy_path = tmp_path / "legacy.pt"
    new_path = tmp_path / "new.pt"
    torch.save(raw, legacy_path)
    torch.save(
        {
            "model_state_dict": raw,
            "approach": 0,
            "best_epoch": 7,
            "best_val_pr_auc": 0.42,
            "resolved_config": {"training": {"loss": "bce"}},
            "seed": 42,
        },
        new_path,
    )

    sd_legacy, meta_legacy = load_checkpoint_weights(legacy_path, map_location="cpu")
    sd_new, meta_new = load_checkpoint_weights(new_path, map_location="cpu")
    assert meta_legacy is None
    assert meta_new["best_epoch"] == 7
    sd_from_raw, meta_from_raw = extract_state_dict(raw)
    assert meta_from_raw is None
    assert set(sd_from_raw.keys()) == set(raw.keys())

    m1 = build_baseline_dual_view({})
    m2 = build_baseline_dual_view({})
    m1.load_state_dict(sd_legacy)
    m2.load_state_dict(sd_new)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2)
