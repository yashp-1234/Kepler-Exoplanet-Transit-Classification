"""Join the seven planned DR25 scalar features to the frozen event manifest.

This step never resamples events or changes the saved star-grouped split.  It
downloads only the small official TCE parameter table when a local copy is not
available, then writes arrays in the exact frozen manifest row order.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMETERS_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
    "select%20kepid,tce_plnt_num,tce_period,tce_time0bk,tce_duration,"
    "tce_depth,tce_model_snr,tce_prad,tce_eqt,tce_sradius%20"
    "from%20q1_q17_dr25_tce&format=csv"
)

RAW_PARAMETERS = PROJECT_ROOT / "data" / "raw_dr25" / "q1_q17_dr25_tce_parameters.csv"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "dr25_final_manifest.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed" / "dr25_final"

SOURCE_ALIASES = {
    "tce_depth": "depth",
    "tce_model_snr": "model_snr",
    "tce_prad": "planet_radius",
    "tce_eqt": "equilibrium_temperature",
    "tce_sradius": "stellar_radius",
}
SCALAR_NAMES = [
    "log_period",
    "log_duration",
    "depth",
    "model_snr",
    "planet_radius",
    "equilibrium_temperature",
    "stellar_radius",
]


def normalize_parameter_table(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "tce_plnt_num": "tce_pl_num",
        "tce_period": "period",
        "tce_duration": "duration",
    }
    normalized = {
        column: aliases.get(str(column).strip().lower(), str(column).strip().lower())
        for column in frame.columns
    }
    frame = frame.rename(columns=normalized).copy()
    frame = frame.rename(columns={k: v for k, v in SOURCE_ALIASES.items() if k in frame.columns})
    required = {
        "kepid", "tce_pl_num", "period", "duration",
        "depth", "model_snr", "planet_radius",
        "equilibrium_temperature", "stellar_radius",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"TCE parameter table is missing scalar columns: {missing}")
    for name in required:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    if frame[["kepid", "tce_pl_num"]].isna().any(axis=None):
        raise ValueError("TCE parameter table contains missing event identifiers")
    frame["kepid"] = frame["kepid"].astype(np.int64)
    frame["tce_pl_num"] = frame["tce_pl_num"].astype(np.int64)
    if frame.duplicated(["kepid", "tce_pl_num"]).any():
        raise ValueError("TCE parameter table contains duplicate event identifiers")
    return frame[list(required)]


def build_scalar_products(
    manifest_path: Path,
    parameters_path: Path,
    output_dir: Path,
    *,
    force: bool = False,
) -> np.ndarray:
    manifest = pd.read_csv(manifest_path)
    required_ids = {"kepid", "tce_pl_num"}
    if not required_ids.issubset(manifest.columns):
        raise ValueError("Manifest must contain kepid and tce_pl_num")
    if manifest.duplicated(["kepid", "tce_pl_num"]).any():
        raise ValueError("Manifest contains duplicate event identifiers")

    params = normalize_parameter_table(pd.read_csv(parameters_path))
    merged = manifest[["kepid", "tce_pl_num"]].merge(
        params,
        on=["kepid", "tce_pl_num"],
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )
    unmatched = merged["_merge"] != "both"
    if unmatched.any():
        examples = merged.loc[unmatched, ["kepid", "tce_pl_num"]].head(10).values.tolist()
        raise ValueError(f"{int(unmatched.sum())} frozen manifest events lack TCE parameters: {examples}")
    merged = merged.drop(columns="_merge")
    if (merged["period"] <= 0).any() or (merged["duration"] <= 0).any():
        raise ValueError("Period and duration must be positive before log transformation")

    scalar_frame = pd.DataFrame({
        "log_period": np.log10(merged["period"].to_numpy(dtype=float)),
        "log_duration": np.log10(merged["duration"].to_numpy(dtype=float)),
        "depth": merged["depth"].to_numpy(dtype=float),
        "model_snr": merged["model_snr"].to_numpy(dtype=float),
        "planet_radius": merged["planet_radius"].to_numpy(dtype=float),
        "equilibrium_temperature": merged["equilibrium_temperature"].to_numpy(dtype=float),
        "stellar_radius": merged["stellar_radius"].to_numpy(dtype=float),
    })
    output_dir = Path(output_dir)
    outputs = [
        output_dir / "scalar_features.npy",
        output_dir / "scalar_features.csv",
        output_dir / "scalar_feature_names.json",
        output_dir / "scalar_feature_audit.json",
    ]
    if any(path.exists() for path in outputs) and not force:
        raise FileExistsError(f"Scalar products already exist in {output_dir}; pass --force")
    output_dir.mkdir(parents=True, exist_ok=True)
    values = scalar_frame.to_numpy(dtype=np.float32)
    np.save(output_dir / "scalar_features.npy", values)
    scalar_frame.to_csv(output_dir / "scalar_features.csv", index=False)
    (output_dir / "scalar_feature_names.json").write_text(
        json.dumps(SCALAR_NAMES, indent=2) + "\n"
    )
    audit = {
        "events": int(len(scalar_frame)),
        "features": SCALAR_NAMES,
        "missing_by_feature": {
            name: int(scalar_frame[name].isna().sum()) for name in SCALAR_NAMES
        },
        "row_order": "identical to data/dr25_final_manifest.csv",
        "imputation_policy": "training-partition median only",
        "standardization_policy": "training-partition mean and standard deviation only",
    }
    (output_dir / "scalar_feature_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--parameters-file", type=Path, default=RAW_PARAMETERS)
    parser.add_argument("--parameters-url", default=DEFAULT_PARAMETERS_URL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--confirm-download", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    parameters_path = args.parameters_file
    needs_download = not parameters_path.is_file()
    if not needs_download:
        try:
            normalize_parameter_table(pd.read_csv(parameters_path, nrows=5))
        except ValueError:
            needs_download = True
    if needs_download:
        if not args.confirm_download:
            raise SystemExit(
                "The complete TCE scalar parameter table is absent; downloading it requires "
                "--confirm-download"
            )
        from .download_dr25 import download_label_file

        parameters_path = download_label_file(
            args.parameters_url, parameters_path, force=parameters_path.exists()
        )
    values = build_scalar_products(
        args.manifest, parameters_path, args.out_dir, force=args.force
    )
    print(f"Wrote {values.shape[0]} rows and {values.shape[1]} scalar features to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
