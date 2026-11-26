from pathlib import Path

import pandas as pd
import pytest

from src.data import download_dr25

FIXTURE = Path(__file__).parent / "fixtures" / "dr25_label_sample.txt"


def test_manifest_is_reproducible_independent_of_row_order(tmp_path):
    shuffled = tmp_path / "shuffled.txt"
    frame = pd.read_csv(FIXTURE, sep=r"\s+")
    frame.sample(frac=1, random_state=99).to_csv(shuffled, sep=" ", index=False)
    first = download_dr25.prepare_dr25_manifest(
        FIXTURE, tmp_path / "a.csv", tmp_path / "a.json", num_stars=4, seed=42
    )
    second = download_dr25.prepare_dr25_manifest(
        shuffled, tmp_path / "b.csv", tmp_path / "b.json", num_stars=4, seed=42
    )
    pd.testing.assert_frame_equal(first, second)
    assert set(first["label"]) <= {0, 1}


def test_manifest_refuses_overwrite(tmp_path):
    manifest, provenance = tmp_path / "manifest.csv", tmp_path / "provenance.json"
    download_dr25.prepare_dr25_manifest(FIXTURE, manifest, provenance, num_stars=2, seed=1)
    with pytest.raises(FileExistsError):
        download_dr25.prepare_dr25_manifest(FIXTURE, manifest, provenance, num_stars=2, seed=1)


def test_download_requires_explicit_confirmation(tmp_path):
    with pytest.raises(SystemExit, match="--confirm-download"):
        download_dr25.main([
            "--raw-dir", str(tmp_path), "--manifest", str(tmp_path / "m.csv"),
            "--provenance", str(tmp_path / "p.json"), "--min-free-gb", "0",
        ])


def test_free_space_threshold_is_enforced(tmp_path):
    with pytest.raises(RuntimeError, match="Insufficient free space"):
        download_dr25.check_free_space(tmp_path, min_free_gb=10**9)
