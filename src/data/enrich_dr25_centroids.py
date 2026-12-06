"""Add phase-folded pixel-centroid views to the frozen DR25 processed arrays.

Kepler long-cadence FITS files record a flux-weighted photocenter for every
cadence (MOM_CENTR1 = column, MOM_CENTR2 = row), computed from the target's
aperture pixels.  ``download_data.py`` already caches these as ``cent1.npy``
and ``cent2.npy`` beside each star's flux, so no new download is needed.

This step reads ``metadata.csv`` from the processed directory, which lists the
successfully preprocessed events in exactly the row order of the existing
``*_views.npy`` arrays, and writes two aligned arrays:

* ``centroid_global_views.npy``  (N, 2001)
* ``centroid_local_views.npy``   (N, 201)

The existing flux views, labels, scalars, and ``split_seed42.npz`` are never
modified, so previously reported runs remain exactly reproducible.  Events
without usable centroids receive all-zero views (never dropped) and are
counted in ``centroid_audit.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .preprocess_dr25 import construct_centroid_views, load_star_arrays

LOG = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "dr25_final"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw_dr25"
OUTPUT_NAMES = ("centroid_global_views.npy", "centroid_local_views.npy", "centroid_audit.json")


def build_centroid_products(
    processed_dir: Path, raw_dir: Path, *, keep_flagged: bool = False, force: bool = False,
) -> dict:
    processed_dir, raw_dir = Path(processed_dir), Path(raw_dir)
    outputs = [processed_dir / name for name in OUTPUT_NAMES]
    if any(path.exists() for path in outputs) and not force:
        raise FileExistsError(f"Centroid products already exist in {processed_dir}; pass --force")

    metadata = pd.read_csv(processed_dir / "metadata.csv")
    required = {"index", "kepid", "label", "period", "epoch", "duration"}
    missing = sorted(required - set(metadata.columns))
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {missing}")
    if not np.array_equal(metadata["index"].to_numpy(), np.arange(len(metadata))):
        raise ValueError("metadata.csv rows are not in processed-array order")
    for name, column in (("kepids", "kepid"), ("labels", "label")):
        path = processed_dir / f"{name}.npy"
        if path.is_file() and not np.array_equal(np.load(path), metadata[column].to_numpy()):
            raise ValueError(f"metadata.csv does not align with {path.name}")

    global_views = np.zeros((len(metadata), 2001), dtype=np.float32)
    local_views = np.zeros((len(metadata), 201), dtype=np.float32)
    available = np.zeros(len(metadata), dtype=bool)
    reasons: dict[str, int] = {}
    star_cache: tuple[int, dict[str, np.ndarray]] | None = None

    for position, row in enumerate(metadata.itertuples(index=False)):
        kepid = int(row.kepid)
        try:
            if star_cache is None or star_cache[0] != kepid:
                star_cache = (kepid, load_star_arrays(raw_dir / str(kepid)))
            views, ok = construct_centroid_views(
                star_cache[1], float(row.period), float(row.epoch), float(row.duration),
                keep_flagged,
            )
            if not ok:
                reasons["no_usable_centroid_cadences"] = reasons.get("no_usable_centroid_cadences", 0) + 1
        except Exception as exc:  # keep the event with an explicit empty view
            LOG.warning("Centroid views unavailable for row %d (KepID %d): %s", position, kepid, exc)
            reasons[type(exc).__name__] = reasons.get(type(exc).__name__, 0) + 1
            continue
        global_views[position] = views["centroid_global"]
        local_views[position] = views["centroid_local"]
        available[position] = ok

    labels = metadata["label"].to_numpy()
    audit = {
        "events": int(len(metadata)),
        "available_events": int(available.sum()),
        "unavailable_events": int((~available).sum()),
        "unavailable_by_label": {
            "planet_candidate": int((~available & (labels == 1)).sum()),
            "false_positive": int((~available & (labels == 0)).sum()),
        },
        "unavailable_reasons": reasons,
        "source_columns": {"cent1": "MOM_CENTR1 (column)", "cent2": "MOM_CENTR2 (row)"},
        "quantity": "hypot(d_col, d_row) photocenter displacement from a per-segment "
                    "transit-masked running median, phase-folded and median-binned, "
                    "then robust (median/MAD) standardized per view",
        "quality_filter": "keep_flagged" if keep_flagged else "SAP_QUALITY == 0",
        "row_order": "identical to metadata.csv and the existing *_views.npy arrays",
        "unavailable_encoding": "all-zero view",
    }
    processed_dir.mkdir(parents=True, exist_ok=True)
    np.save(processed_dir / "centroid_global_views.npy", global_views)
    np.save(processed_dir / "centroid_local_views.npy", local_views)
    (processed_dir / "centroid_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--keep-flagged", action="store_true")
    parser.add_argument("--confirm-preprocess", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    if not args.confirm_preprocess:
        raise SystemExit("Centroid preprocessing requires --confirm-preprocess")
    audit = build_centroid_products(
        args.processed_dir, args.raw_dir, keep_flagged=args.keep_flagged, force=args.force,
    )
    LOG.info("Centroid audit: %s", json.dumps(audit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
