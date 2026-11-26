"""Create the final DR25 data audit and deterministic visual QA package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.preprocess_dr25 import (
    apply_quality_filter,
    bin_series,
    centered_phase,
    load_star_arrays,
    robust_finalize,
    transit_safe_detrend,
)

VIEWS = ("global", "local", "secondary", "odd", "even")


def _raw_diagnostics(arrays: dict[str, np.ndarray], row) -> list[dict]:
    filtered = apply_quality_filter(arrays)
    time = filtered["time"].astype(float)
    flux = transit_safe_detrend(
        time, filtered["flux"].astype(float), row.period, row.epoch, row.duration
    )
    phase = centered_phase(time, row.period, row.epoch)
    duration_phase = (row.duration / 24.0) / row.period
    half = float(np.clip(4.0 * duration_phase, 0.02, 0.25))
    secondary = ((phase - 0.5 + 0.5) % 1.0) - 0.5
    number = np.rint((time - row.epoch) / row.period).astype(np.int64)
    definitions = {
        "global": (phase, flux, -0.5, 0.5, 2001),
        "local": (phase, flux, -half, half, 201),
        "secondary": (secondary, flux, -half, half, 201),
        "odd": (phase[number % 2 != 0], flux[number % 2 != 0], -half, half, 201),
        "even": (phase[number % 2 == 0], flux[number % 2 == 0], -half, half, 201),
    }
    rows = []
    for name, (coordinate, values, low, high, bins) in definitions.items():
        valid = (
            np.isfinite(coordinate) & np.isfinite(values)
            & (coordinate >= low) & (coordinate <= high)
        )
        edges = np.linspace(low, high, bins + 1)
        occupied = np.zeros(bins, dtype=bool)
        if valid.any():
            indices = np.clip(np.digitize(coordinate[valid], edges) - 1, 0, bins - 1)
            occupied[np.unique(indices)] = True
        raw = bin_series(coordinate, values, low, high, bins)
        median = float(np.median(raw))
        mad_scale = float(1.4826 * np.median(np.abs(raw - median)))
        scale = mad_scale if np.isfinite(mad_scale) and mad_scale >= 1e-8 else float(np.std(raw))
        normalized = robust_finalize(raw)
        rows.append({
            "view": name,
            "missing_bins_before_interpolation": int((~occupied).sum()),
            "robust_scale": scale,
            "normalized_min": float(normalized.min()),
            "normalized_max": float(normalized.max()),
            "usable_cadences": int(len(time)),
        })
    return rows


def _plot_event_grid(manifest, arrays, indices, output, title):
    fig, axes = plt.subplots(len(indices), len(VIEWS), figsize=(12, 2.0 * len(indices)), squeeze=False)
    for row_number, index in enumerate(indices):
        event = manifest.iloc[index]
        for column, view in enumerate(VIEWS):
            ax = axes[row_number, column]
            ax.plot(arrays[view][index], color="black", linewidth=0.65)
            if row_number == 0:
                ax.set_title(view)
            if column == 0:
                ax.set_ylabel(f"{event.tce_id}\n{event.disp}", fontsize=8)
            ax.tick_params(labelsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_audit(manifest_path: Path, processed_dir: Path, raw_dir: Path, output_dir: Path, seed: int = 42):
    manifest = pd.read_csv(manifest_path)
    arrays = {name: np.load(processed_dir / f"{name}_views.npy") for name in VIEWS}
    labels = np.load(processed_dir / "labels.npy")
    kepids = np.load(processed_dir / "kepids.npy")
    if len(manifest) != len(labels) or any(len(value) != len(manifest) for value in arrays.values()):
        raise ValueError("Manifest and processed arrays are not row-aligned")
    if not np.array_equal(labels, manifest["label"].to_numpy()) or not np.array_equal(kepids, manifest["kepid"].to_numpy()):
        raise ValueError("Manifest labels/KepIDs disagree with processed arrays")

    output_dir.mkdir(parents=True, exist_ok=True)
    flag_columns = ["not_transit_like", "stellar_eclipse", "centroid_offset", "ephemeris_match"]
    audit = {
        "events": int(len(manifest)),
        "unique_stars": int(manifest.kepid.nunique()),
        "class_counts": {str(k): int(v) for k, v in manifest.disp.value_counts().items()},
        "missing_values": {name: int(manifest[name].isna().sum()) for name in manifest.columns},
        "false_positive_flag_counts": {
            name: int(manifest.loc[manifest.disp == "FP", name].fillna(0).astype(bool).sum())
            for name in flag_columns
        },
    }
    (output_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    pd.DataFrame([
        {"group": "class", "category": k, "events": v}
        for k, v in audit["class_counts"].items()
    ] + [
        {"group": "false_positive_flag", "category": k, "events": v}
        for k, v in audit["false_positive_flag_counts"].items()
    ]).to_csv(output_dir / "dataset_audit_table.csv", index=False)

    rng = np.random.default_rng(seed)
    random_indices = []
    for label in (1, 0):
        candidates = np.flatnonzero(labels == label)
        random_indices.extend(rng.choice(candidates, size=min(2, len(candidates)), replace=False).tolist())
    _plot_event_grid(manifest, arrays, random_indices, output_dir / "qa_fixed_random_sample.png", "Fixed random DR25 QA sample")

    pc = manifest.index[manifest.disp == "PC"].to_numpy()
    pc = pc[np.argsort(-manifest.loc[pc, "score"].fillna(-1).to_numpy())[:2]]
    eb = manifest.index[(manifest.disp == "FP") & (manifest.stellar_eclipse == 1)].to_numpy()[:2]
    sanity_indices = np.concatenate([pc, eb]).astype(int).tolist()
    _plot_event_grid(manifest, arrays, sanity_indices, output_dir / "qa_known_pc_and_eclipsing_binary.png", "Robovetter PC and stellar-eclipse sanity cases")
    manifest.iloc[random_indices].to_csv(output_dir / "qa_fixed_random_sample_events.csv", index=False)
    manifest.iloc[sanity_indices].to_csv(output_dir / "qa_sanity_case_events.csv", index=False)

    cache = {}
    diagnostics = []
    for row in manifest.itertuples(index=False):
        if row.kepid not in cache:
            cache[row.kepid] = load_star_arrays(raw_dir / str(row.kepid))
        for record in _raw_diagnostics(cache[row.kepid], row):
            diagnostics.append({"tce_id": row.tce_id, "kepid": row.kepid, "disp": row.disp, **record})
    diagnostics = pd.DataFrame(diagnostics)
    diagnostics.to_csv(output_dir / "preprocessing_quality_metrics.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, column in zip(axes.flat, ["missing_bins_before_interpolation", "robust_scale", "normalized_min", "normalized_max"]):
        for view in VIEWS:
            values = diagnostics.loc[diagnostics.view == view, column].replace([np.inf, -np.inf], np.nan).dropna()
            ax.hist(values, bins=35, histtype="step", linewidth=1.0, label=view)
        ax.set_title(column.replace("_", " "))
        ax.set_yscale("log")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / "preprocessing_quality_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/dr25_final_manifest.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/dr25_final"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_dr25"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_dr25/data_audit"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    create_audit(args.manifest, args.processed_dir, args.raw_dir, args.output_dir, args.seed)
    print(f"Wrote DR25 audit and QA outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
