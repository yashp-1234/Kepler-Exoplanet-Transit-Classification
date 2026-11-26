from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.create_split import write_split
from src.data.download_dr25 import prepare_dr25_manifest
from src.data.preprocess_dr25 import process_manifest
from src.models.controlled_cnn import build_controlled_cnn

FIXTURE = Path(__file__).parents[1] / "fixtures" / "dr25_label_sample.txt"


def test_fixture_to_model_forward_without_network(tmp_path):
    manifest = tmp_path / "manifest.csv"
    prepare_dr25_manifest(FIXTURE, manifest, tmp_path / "provenance.json", num_stars=8, seed=42)
    raw = tmp_path / "raw"
    rows = pd.read_csv(manifest)
    for row in rows.itertuples(index=False):
        kepid = row.kepid
        star = raw / str(kepid)
        star.mkdir(parents=True)
        time = np.linspace(0, 120, 6000)
        flux = 1.0 + 0.001 * np.sin(time / 9)
        phase = ((time - row.epoch + 0.5 * row.period) % row.period) - 0.5 * row.period
        flux[np.abs(phase) < row.duration / 48.0] -= 0.01
        for name, value in {
            "time": time, "flux": flux, "flux_err": np.full_like(time, 0.001),
            "quality": np.zeros(len(time), dtype=np.int64),
            "cent1": np.zeros_like(time), "cent2": np.zeros_like(time),
        }.items():
            np.save(star / f"{name}.npy", value)
    processed = tmp_path / "processed"
    assert process_manifest(manifest, raw, processed)["processed_events"] == 8
    for name in ("global_views", "local_views", "secondary_views", "odd_views", "even_views", "labels", "kepids"):
        values = np.load(processed / f"{name}.npy")
        np.save(processed / f"{name}.npy", np.concatenate([values] * 8, axis=0))
    kepids = np.load(processed / "kepids.npy")
    np.save(processed / "kepids.npy", kepids + np.repeat(np.arange(8), 8) * 1_000_000)
    write_split(processed, seed=42)
    model = build_controlled_cnn({"variant": "all_views", "feature_dim": 8, "hidden_dim": 16})
    batch = {
        name.removesuffix("s"): torch.from_numpy(np.load(processed / f"{name}.npy")[:2]).float().unsqueeze(1)
        for name in ("global_views", "local_views", "secondary_views", "odd_views", "even_views")
    }
    assert model(batch).shape == (2,)
