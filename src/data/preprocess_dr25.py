"""Preprocess DR25 light curves into fixed, leakage-safe model views."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

LOG = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_MANIFEST_COLUMNS = {
    "kepid", "tce_pl_num", "period", "epoch", "duration", "disp", "label"
}


def setup_logging(debug: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def load_manifest(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = sorted(REQUIRED_MANIFEST_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")
    frame = frame.copy()
    if frame.duplicated(["kepid", "tce_pl_num"]).any():
        raise ValueError("Manifest contains duplicate TCE rows")
    if not frame["disp"].isin(["PC", "FP"]).all():
        raise ValueError("Manifest dispositions must be PC or FP")
    expected_labels = (frame["disp"] == "PC").astype(int)
    if not np.array_equal(expected_labels.to_numpy(), frame["label"].astype(int).to_numpy()):
        raise ValueError("Manifest labels disagree with dispositions")
    return frame.reset_index(drop=True)


def load_star_arrays(star_dir: Path) -> dict[str, np.ndarray]:
    required = ("time", "flux", "flux_err", "quality", "cent1", "cent2")
    arrays = {}
    for name in required:
        path = star_dir / f"{name}.npy"
        if not path.is_file():
            raise FileNotFoundError(path)
        arrays[name] = np.load(path)
    lengths = {len(value) for value in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"Array lengths differ in {star_dir}")
    return arrays


def apply_quality_filter(arrays: dict[str, np.ndarray], keep_flagged: bool = False) -> dict[str, np.ndarray]:
    finite = np.isfinite(arrays["time"]) & np.isfinite(arrays["flux"]) & (arrays["flux"] > 0)
    mask = finite if keep_flagged else finite & (arrays["quality"] == 0)
    if mask.sum() < 100:
        raise ValueError("Fewer than 100 usable cadences remain after filtering")
    return {key: value[mask] for key, value in arrays.items()}


def centered_phase(time: np.ndarray, period: float, epoch: float) -> np.ndarray:
    """Phase in [-0.5, 0.5), with the primary transit at zero."""
    return ((time - epoch + 0.5 * period) % period) / period - 0.5


def transit_safe_detrend(
    time: np.ndarray, flux: np.ndarray, period: float, epoch: float, duration_hours: float,
) -> np.ndarray:
    """Estimate a smooth trend after interpolating across predicted transits."""
    if period <= 0 or duration_hours <= 0:
        raise ValueError("Period and duration must be positive")
    order = np.argsort(time, kind="stable")
    time, flux = time[order], flux[order]
    phase_days = np.abs(centered_phase(time, period, epoch) * period)
    transit_mask = phase_days <= 1.5 * duration_hours / 24.0
    good = ~transit_mask & np.isfinite(flux)
    filled = flux.copy()
    if good.sum() < 20:
        # Some Robovetter false positives have ephemerides whose predicted
        # windows cover nearly the full light curve.  Dropping those examples
        # would create label-dependent selection bias, so fall back to a
        # robust unmasked trend while retaining the event.
        LOG.debug(
            "Only %d out-of-transit cadences; using unmasked robust trend",
            int(good.sum()),
        )
    else:
        filled[~good] = np.interp(time[~good], time[good], flux[good])
    cadence = float(np.nanmedian(np.diff(time)))
    if not np.isfinite(cadence) or cadence <= 0:
        raise ValueError("Invalid time cadence")
    window_days = max(3.0 * duration_hours / 24.0, 1.0)
    kernel = max(5, int(round(window_days / cadence)))
    if kernel % 2 == 0:
        kernel += 1
    kernel = min(kernel, len(filled) - (1 - len(filled) % 2))
    trend = median_filter(filled, size=max(kernel, 3), mode="nearest")
    valid_trend = np.isfinite(trend) & (trend > 0)
    if not valid_trend.all():
        raise ValueError("Detrending produced an invalid trend")
    detrended = flux / trend
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return detrended[inverse]


def bin_series(coordinate: np.ndarray, values: np.ndarray, low: float, high: float, bins: int) -> np.ndarray:
    mask = np.isfinite(coordinate) & np.isfinite(values) & (coordinate >= low) & (coordinate <= high)
    if mask.sum() < 3:
        # Long-period events may have no odd/even or secondary coverage.  A
        # flat view explicitly represents unavailable diagnostic information
        # and avoids preferentially removing false positives.
        finite = values[np.isfinite(values)]
        baseline = float(np.median(finite)) if len(finite) else 0.0
        return np.full(bins, baseline, dtype=np.float64)
    coordinate, values = coordinate[mask], values[mask]
    edges = np.linspace(low, high, bins + 1)
    indices = np.clip(np.digitize(coordinate, edges) - 1, 0, bins - 1)
    result = np.full(bins, np.nan, dtype=np.float64)
    for index in np.unique(indices):
        result[index] = np.nanmedian(values[indices == index])
    populated = np.flatnonzero(np.isfinite(result))
    if len(populated) < 2:
        raise ValueError("Fewer than two populated bins")
    missing = np.flatnonzero(~np.isfinite(result))
    result[missing] = np.interp(missing, populated, result[populated])
    return result


def robust_finalize(view: np.ndarray, clip: float = 20.0) -> np.ndarray:
    median = float(np.median(view))
    mad = float(np.median(np.abs(view - median)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(view))
    if not np.isfinite(scale) or scale < 1e-8:
        # A genuinely flat diagnostic (commonly a secondary view) is valid and
        # carries the explicit information "no detected structure".
        return np.zeros_like(view, dtype=np.float32)
    result = np.clip((view - median) / scale, -clip, clip).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite values remain after normalization")
    return result


def construct_views(
    arrays: dict[str, np.ndarray], period: float, epoch: float, duration: float,
    keep_flagged: bool = False,
) -> dict[str, np.ndarray]:
    arrays = apply_quality_filter(arrays, keep_flagged)
    time = arrays["time"].astype(np.float64)
    flux = transit_safe_detrend(time, arrays["flux"].astype(np.float64), period, epoch, duration)
    phase = centered_phase(time, period, epoch)
    duration_phase = (duration / 24.0) / period
    local_half_width = float(np.clip(4.0 * duration_phase, 0.02, 0.25))
    secondary_phase = ((phase - 0.5 + 0.5) % 1.0) - 0.5
    transit_number = np.rint((time - epoch) / period).astype(np.int64)
    odd, even = transit_number % 2 != 0, transit_number % 2 == 0
    raw_views = {
        "global": bin_series(phase, flux, -0.5, 0.5, 2001),
        "local": bin_series(phase, flux, -local_half_width, local_half_width, 201),
        "secondary": bin_series(secondary_phase, flux, -local_half_width, local_half_width, 201),
        "odd": bin_series(phase[odd], flux[odd], -local_half_width, local_half_width, 201),
        "even": bin_series(phase[even], flux[even], -local_half_width, local_half_width, 201),
    }
    return {name: robust_finalize(view) for name, view in raw_views.items()}


def process_manifest(
    manifest_path: Path, raw_root: Path, out_root: Path, *, keep_flagged: bool = False,
    force: bool = False,
) -> dict[str, int]:
    manifest = load_manifest(manifest_path)
    out_root = Path(out_root)
    outputs = [out_root / f"{name}.npy" for name in (
        "global_views", "local_views", "secondary_views", "odd_views", "even_views",
        "labels", "kepids", "tce_ids",
    )]
    if any(path.exists() for path in outputs) and not force:
        raise FileExistsError(f"Processed outputs already exist in {out_root}; pass --force")
    out_root.mkdir(parents=True, exist_ok=True)
    storage = {name: [] for name in ("global", "local", "secondary", "odd", "even")}
    labels, kepids, tce_ids, metadata, failures = [], [], [], [], []
    cache: dict[int, dict[str, np.ndarray]] = {}
    for row in manifest.itertuples(index=False):
        kepid, tce_number = int(row.kepid), int(row.tce_pl_num)
        try:
            if kepid not in cache:
                cache[kepid] = load_star_arrays(Path(raw_root) / str(kepid))
            views = construct_views(cache[kepid], float(row.period), float(row.epoch), float(row.duration), keep_flagged)
            for name, view in views.items():
                storage[name].append(view)
            labels.append(int(row.label))
            kepids.append(kepid)
            tce_id = getattr(row, "tce_id", f"{kepid}-{tce_number:02d}")
            tce_ids.append(str(tce_id))
            metadata.append({
                "index": len(labels) - 1, "tce_id": str(tce_id), "kepid": kepid,
                "tce_pl_num": tce_number, "label": int(row.label), "disp": row.disp,
                "period": float(row.period), "epoch": float(row.epoch),
                "duration": float(row.duration),
            })
        except Exception as exc:
            failures.append({"kepid": kepid, "tce_pl_num": tce_number, "reason": str(exc)})
            LOG.warning("Skipping %s-%02d: %s", kepid, tce_number, exc)
    if not labels:
        raise RuntimeError("No manifest events were successfully preprocessed")
    for name, views in storage.items():
        np.save(out_root / f"{name}_views.npy", np.stack(views))
    np.save(out_root / "labels.npy", np.asarray(labels, dtype=np.int64))
    np.save(out_root / "kepids.npy", np.asarray(kepids, dtype=np.int64))
    np.save(out_root / "tce_ids.npy", np.asarray(tce_ids))
    pd.DataFrame(metadata).to_csv(out_root / "metadata.csv", index=False)
    pd.DataFrame(failures, columns=["kepid", "tce_pl_num", "reason"]).to_csv(
        out_root / "preprocessing_failures.csv", index=False
    )
    summary = {"processed_events": len(labels), "failed_events": len(failures), "unique_stars": len(set(kepids))}
    (out_root / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data" / "dr25_final_manifest.csv")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw_dr25")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "dr25_final")
    parser.add_argument("--keep-flagged", action="store_true")
    parser.add_argument("--confirm-preprocess", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.debug)
    if not args.confirm_preprocess:
        raise SystemExit("Full preprocessing requires --confirm-preprocess")
    summary = process_manifest(
        args.manifest, args.raw_dir, args.out_dir,
        keep_flagged=args.keep_flagged, force=args.force,
    )
    LOG.info("Preprocessing summary: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
