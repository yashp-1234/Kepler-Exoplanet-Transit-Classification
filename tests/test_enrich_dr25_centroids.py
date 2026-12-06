import json

import numpy as np
import pandas as pd
import pytest

from src.data.dataset import get_dataloaders
from src.data.enrich_dr25_centroids import build_centroid_products, main
from tests.test_preprocess_dr25 import DURATION_HOURS, EPOCH, PERIOD, centroid_arrays


def write_star(raw_dir, kepid, arrays):
    star_dir = raw_dir / str(kepid)
    star_dir.mkdir(parents=True)
    for name, values in arrays.items():
        np.save(star_dir / f"{name}.npy", values)


@pytest.fixture
def processed(tmp_path):
    raw_dir, processed_dir = tmp_path / "raw", tmp_path / "processed"
    processed_dir.mkdir()
    write_star(raw_dir, 101, centroid_arrays(0.05, quarter_jump=True, seed=1))
    write_star(raw_dir, 202, centroid_arrays(0.0, quarter_jump=True, seed=2))
    # KepID 303 has no raw data: its event must be kept with empty views.
    rows = [(0, 101, 0), (1, 202, 1), (2, 202, 1), (3, 303, 0)]
    pd.DataFrame([
        {"index": i, "tce_id": f"{k}-{i:02d}", "kepid": k, "tce_pl_num": i + 1, "label": y,
         "disp": "PC" if y else "FP", "period": PERIOD, "epoch": EPOCH, "duration": DURATION_HOURS}
        for i, k, y in rows
    ]).to_csv(processed_dir / "metadata.csv", index=False)
    np.save(processed_dir / "kepids.npy", np.array([k for _, k, _ in rows]))
    np.save(processed_dir / "labels.npy", np.array([y for _, _, y in rows]))
    return raw_dir, processed_dir


def test_centroid_products_align_with_processed_rows(processed):
    raw_dir, processed_dir = processed
    audit = build_centroid_products(processed_dir, raw_dir)
    global_views = np.load(processed_dir / "centroid_global_views.npy")
    local_views = np.load(processed_dir / "centroid_local_views.npy")
    assert global_views.shape == (4, 2001) and local_views.shape == (4, 201)
    assert audit["available_events"] == 3
    assert audit["unavailable_by_label"] == {"planet_candidate": 0, "false_positive": 1}
    assert not local_views[3].any()
    center = slice(95, 106)
    assert local_views[0, center].mean() > 10.0          # blended-binary-like shift
    assert abs(local_views[1, center].mean()) < 3.0      # on-target signal
    assert json.loads((processed_dir / "centroid_audit.json").read_text())["events"] == 4


def test_centroid_products_refuse_overwrite_and_misalignment(processed):
    raw_dir, processed_dir = processed
    build_centroid_products(processed_dir, raw_dir)
    with pytest.raises(FileExistsError):
        build_centroid_products(processed_dir, raw_dir)
    np.save(processed_dir / "labels.npy", np.array([1, 1, 1, 1]))
    with pytest.raises(ValueError, match="align"):
        build_centroid_products(processed_dir, raw_dir, force=True)


def test_cli_requires_confirmation(processed):
    _, processed_dir = processed
    with pytest.raises(SystemExit):
        main(["--processed-dir", str(processed_dir)])


def test_dataloader_adds_centroid_views_only_on_request(tmp_path):
    rng = np.random.default_rng(0)
    n = 40
    for name, width in [("global_views", 2001), ("local_views", 201), ("secondary_views", 201),
                        ("odd_views", 201), ("even_views", 201),
                        ("centroid_global_views", 2001), ("centroid_local_views", 201)]:
        np.save(tmp_path / f"{name}.npy", rng.normal(size=(n, width)).astype(np.float32))
    np.save(tmp_path / "labels.npy", np.tile([0, 1], n // 2))
    np.save(tmp_path / "kepids.npy", np.arange(n))
    plain, _, _ = get_dataloaders(tmp_path, approach=4, batch_size=8, use_weighted_sampler=False)
    with_centroid, _, _ = get_dataloaders(
        tmp_path, approach=4, batch_size=8, use_weighted_sampler=False, include_centroid=True,
    )
    assert "centroid_local_view" not in next(iter(plain))
    batch = next(iter(with_centroid))
    assert batch["centroid_global_view"].shape[1:] == (1, 2001)
    assert batch["centroid_local_view"].shape[1:] == (1, 201)


def test_aggregate_treats_post_midterm_runs_as_optional(tmp_path):
    from src.evaluation.aggregate_seeds import OPTIONAL_RUNS, RUNS, aggregate

    payload = {"pr_auc": 0.5, "roc_auc": 0.5, "accuracy": 0.5, "balanced_accuracy": 0.5,
               "precision": 0.5, "recall": 0.5, "f1": 0.5}
    for seed in (42, 43, 44):
        metrics = tmp_path / f"seed{seed}" / "metrics"
        metrics.mkdir(parents=True)
        for run in RUNS:
            (metrics / f"{run}_test_metrics.json").write_text(json.dumps(payload))
        (metrics / "controlled_global_local_centroid_test_metrics.json").write_text(json.dumps(payload))
    summary = aggregate(tmp_path, tmp_path / "summary", require_complete=True)
    assert "controlled_global_local_centroid" in set(summary.run_name)
    assert not set(OPTIONAL_RUNS) - {"controlled_global_local_centroid"} & set(summary.run_name)
    status = json.loads((tmp_path / "summary" / "completion_status.json").read_text())
    assert status["complete"] is True


def test_false_positive_flag_comparison_counts_and_skips_missing_runs(tmp_path):
    from src.evaluation.final_error_analysis import compare_centroid_offset_errors

    manifest = pd.DataFrame({
        "label": [0, 0, 0, 1, 0],
        "not_transit_like": [0, 0, 1, 0, 0],
        "stellar_eclipse": [0, 0, 0, 0, 0],
        "centroid_offset": [1, 1, 0, 0, 1],
        "ephemeris_match": [0, 0, 0, 0, np.nan],
    })
    pred_dir = tmp_path / "seed42" / "predictions"
    pred_dir.mkdir(parents=True)
    test_indices = np.array([0, 1, 2, 3])
    np.savez(pred_dir / "tuned_global_local_a0875_g20_lr0001_test.npz",
             test_indices=test_indices, labels=manifest.label.to_numpy()[test_indices],
             predictions=np.array([1, 0, 1, 1]))
    result = compare_centroid_offset_errors(manifest, tmp_path, tmp_path / "out")
    assert len(result) == 1  # every other run/seed is absent and skipped
    row = result.iloc[0]
    assert row.false_positives == 2
    assert row.centroid_offset_false_positives == 1
    assert row.not_transit_like_false_positives == 1
    assert row.centroid_offset_negatives_in_test == 2
    assert (tmp_path / "out" / "false_positives_by_flag_and_model.csv").is_file()
