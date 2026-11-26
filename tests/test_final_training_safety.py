from pathlib import Path
from types import SimpleNamespace

import pytest

from src.training.train import PROJECT_ROOT, resolve_run_config, validate_final_results_dir


def test_final_results_directory_must_match_selected_seed():
    valid = PROJECT_ROOT / "results" / "final_dr25" / "seed42"
    assert validate_final_results_dir(valid, 42) == valid.resolve()
    for invalid in (
        PROJECT_ROOT / "results" / "final_dr25" / "seed43",
        PROJECT_ROOT / "results" / "midterm_pilot" / "seed42",
        PROJECT_ROOT / "results" / "final_dr25" / "seed42" / "nested",
    ):
        with pytest.raises(ValueError):
            validate_final_results_dir(invalid, 42)


def test_cli_variant_overrides_yaml_model_variant():
    args = SimpleNamespace(
        epochs=None, batch_size=None, lr=None, weight_decay=None, patience=None,
        loss=None, focal_gamma=None, focal_alpha=None, seed=None, eval_every=None,
        num_workers=None, device="cpu", approach=4, config=None,
        processed_dir=None, results_dir=None, variant="global_local",
    )
    resolved = resolve_run_config(args, {"model": {"variant": "all_views"}})
    assert resolved["model"]["variant"] == "global_local"
