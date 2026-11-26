"""Build a deterministic DR25 manifest from the official Robovetter output.

Network access is gated by ``--confirm-download``. Parsing and manifest
creation can be tested entirely from a local label file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

LOG = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LABEL_URL = (
    "https://raw.githubusercontent.com/nasa/kepler-robovetter/master/"
    "kplr_dr25_obs_robovetter_output.txt"
)
DEFAULT_PARAMETERS_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
    "select%20kepid,tce_plnt_num,tce_period,tce_time0bk,tce_duration,"
    "tce_depth,tce_model_snr,tce_prad,tce_eqt,tce_sradius%20"
    "from%20q1_q17_dr25_tce&format=csv"
)
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw_dr25"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "dr25_final_manifest.csv"
DEFAULT_PROVENANCE = PROJECT_ROOT / "data" / "dr25_final_manifest_provenance.json"

CANONICAL_COLUMNS = [
    "kepid", "tce_pl_num", "period", "epoch", "duration", "disp",
    "not_transit_like", "stellar_eclipse", "centroid_offset",
    "ephemeris_match", "score",
]
ALIASES = {
    "tce_id": "tce_id", "tce": "tce_id", "tceid": "tce_id",
    "kepid": "kepid", "kic": "kepid", "kic_id": "kepid",
    "tce_pl_num": "tce_pl_num", "tce_plnt_num": "tce_pl_num",
    "planet_num": "tce_pl_num",
    "period": "period", "tce_period": "period",
    "epoch": "epoch", "tce_time0bk": "epoch", "time0bk": "epoch",
    "duration": "duration", "tce_duration": "duration",
    "disp": "disp", "disposition": "disp",
    "ntl": "not_transit_like", "n": "not_transit_like",
    "not_transit_like": "not_transit_like",
    "ss": "stellar_eclipse", "s": "stellar_eclipse",
    "stellar_eclipse": "stellar_eclipse",
    "co": "centroid_offset", "c": "centroid_offset",
    "centroid_offset": "centroid_offset",
    "em": "ephemeris_match", "e": "ephemeris_match",
    "ephemeris_match": "ephemeris_match", "score": "score",
}


def setup_logging(debug: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def check_free_space(path: Path, min_free_gb: float = 50.0) -> float:
    """Return free GiB and raise when the configured threshold is not met."""
    path.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(path).free / (1024 ** 3)
    if free_gib < min_free_gb:
        raise RuntimeError(
            f"Insufficient free space at {path}: {free_gib:.1f} GiB available, "
            f"{min_free_gb:.1f} GiB required"
        )
    return free_gib


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _retrying_get(url: str, attempts: int, base_delay: float, max_delay: float) -> bytes:
    @retry(
        retry=retry_if_exception_type(requests.RequestException),
        stop=stop_after_attempt(attempts),
        wait=wait_random_exponential(multiplier=base_delay, max=max_delay),
        reraise=True,
    )
    def request() -> bytes:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        return response.content

    return request()


def download_label_file(
    url: str, destination: Path, *, force: bool = False, attempts: int = 5,
    base_delay: float = 2.0, max_delay: float = 60.0,
) -> Path:
    destination = Path(destination)
    if destination.exists() and not force:
        LOG.info("Using cached label file %s", destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _retrying_get(url, attempts, base_delay, max_delay)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(payload)
    os.replace(temporary, destination)
    return destination


def _read_table(path: Path) -> pd.DataFrame:
    """Read the Robovetter IPAC table, with a simple fixture fallback."""
    first_line = path.open(errors="replace").readline()
    if path.suffix.lower() == ".csv" or "," in first_line:
        return pd.read_csv(path)
    if first_line.startswith("#1:TCE"):
        return pd.read_csv(
            path, sep=r"\s+", comment="#", engine="python",
            names=[
                "tce_id", "score", "disp", "not_transit_like",
                "stellar_eclipse", "centroid_offset", "ephemeris_match",
                "minor_flags",
            ],
        )
    try:
        from astropy.table import Table

        return Table.read(path, format="ascii.ipac").to_pandas()
    except Exception as ipac_error:
        try:
            return pd.read_csv(path, sep=r"\s+", comment="#", engine="python")
        except Exception as text_error:
            raise ValueError(
                f"Could not parse {path} as IPAC or whitespace table: "
                f"{ipac_error}; {text_error}"
            ) from text_error


def _rename_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for column in frame.columns:
        key = str(column).strip().lower().replace("-", "_").replace(".", "_")
        if key in ALIASES:
            renamed[column] = ALIASES[key]
    return frame.rename(columns=renamed).copy()


def _normalize_labels(frame: pd.DataFrame) -> pd.DataFrame:
    frame = _rename_columns(frame)
    if "tce_id" in frame.columns:
        extracted = frame["tce_id"].astype(str).str.extract(
            r"(?P<kepid>\d+)-(?P<tce_pl_num>\d+)"
        )
        for name in ("kepid", "tce_pl_num"):
            if name not in frame.columns:
                frame[name] = extracted[name]
    required = {"kepid", "tce_pl_num", "disp"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"DR25 label table is missing required columns: {missing}")
    for name in ("not_transit_like", "stellar_eclipse", "centroid_offset", "ephemeris_match"):
        if name not in frame.columns:
            frame[name] = 0
    if "score" not in frame.columns:
        frame["score"] = np.nan
    for name in ("kepid", "tce_pl_num"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    for name in ("not_transit_like", "stellar_eclipse", "centroid_offset", "ephemeris_match", "score"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame["disp"] = frame["disp"].astype(str).str.upper().str.strip()
    frame = frame.dropna(subset=["kepid", "tce_pl_num"])
    frame = frame[frame["disp"].isin(["PC", "FP"])]
    frame = frame[frame["kepid"] > 0]
    frame["kepid"] = frame["kepid"].astype(np.int64)
    frame["tce_pl_num"] = frame["tce_pl_num"].astype(np.int64)
    if frame.duplicated(["kepid", "tce_pl_num"]).any():
        raise ValueError("Duplicate (kepid, tce_pl_num) rows in DR25 label table")
    label_columns = [
        "kepid", "tce_pl_num", "disp", "not_transit_like",
        "stellar_eclipse", "centroid_offset", "ephemeris_match", "score",
    ]
    return frame[label_columns]


def _normalize_parameters(frame: pd.DataFrame) -> pd.DataFrame:
    frame = _rename_columns(frame)
    required = {"kepid", "tce_pl_num", "period", "epoch", "duration"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"DR25 parameter table is missing required columns: {missing}")
    for name in required:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame = frame.dropna(subset=list(required))
    frame = frame[(frame["kepid"] > 0) & (frame["period"] > 0) & (frame["duration"] > 0)]
    frame["kepid"] = frame["kepid"].astype(np.int64)
    frame["tce_pl_num"] = frame["tce_pl_num"].astype(np.int64)
    if frame.duplicated(["kepid", "tce_pl_num"]).any():
        raise ValueError("Duplicate (kepid, tce_pl_num) rows in DR25 parameter table")
    return frame[["kepid", "tce_pl_num", "period", "epoch", "duration"]]


def prepare_dr25_manifest(
    label_path: Path, manifest_path: Path = DEFAULT_MANIFEST,
    provenance_path: Path = DEFAULT_PROVENANCE, *, parameters_path: Path | None = None,
    num_stars: int = 2000,
    seed: int = 42, force: bool = False,
) -> pd.DataFrame:
    manifest_path, provenance_path = Path(manifest_path), Path(provenance_path)
    if (manifest_path.exists() or provenance_path.exists()) and not force:
        raise FileExistsError("Manifest outputs already exist; pass --force to replace them")
    raw_labels = _read_table(Path(label_path))
    labels = _normalize_labels(raw_labels)
    parameter_source = _read_table(Path(parameters_path)) if parameters_path else raw_labels
    parameters = _normalize_parameters(parameter_source)
    frame = labels.merge(
        parameters, on=["kepid", "tce_pl_num"], how="left", validate="one_to_one"
    )
    missing_parameters = frame[["period", "epoch", "duration"]].isna().any(axis=1)
    if missing_parameters.any():
        examples = frame.loc[missing_parameters, ["kepid", "tce_pl_num"]].head(10).values.tolist()
        raise ValueError(
            f"{int(missing_parameters.sum())} Robovetter labels lack TCE parameters; examples: {examples}"
        )
    frame = frame[CANONICAL_COLUMNS]
    unique_kepids = np.sort(frame["kepid"].unique())
    if num_stars <= 0:
        raise ValueError("num_stars must be positive")
    if len(unique_kepids) < num_stars:
        raise ValueError(f"Requested {num_stars} stars but only {len(unique_kepids)} are available")
    selected = np.random.default_rng(seed).choice(unique_kepids, size=num_stars, replace=False)
    manifest = frame[frame["kepid"].isin(set(map(int, selected)))].copy()
    manifest = manifest.sort_values(["kepid", "tce_pl_num"], kind="stable").reset_index(drop=True)
    manifest.insert(2, "tce_id", manifest["kepid"].astype(str) + "-" + manifest["tce_pl_num"].astype(str).str.zfill(2))
    manifest.insert(3, "label", (manifest["disp"] == "PC").astype(np.int8))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    provenance = {
        "source_file": str(Path(label_path).resolve()),
        "source_sha256": _sha256(Path(label_path)),
        "parameters_file": str(Path(parameters_path).resolve()) if parameters_path else str(Path(label_path).resolve()),
        "parameters_sha256": _sha256(Path(parameters_path)) if parameters_path else _sha256(Path(label_path)),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "requested_stars": num_stars,
        "selected_stars": int(manifest["kepid"].nunique()),
        "selected_events": int(len(manifest)),
        "class_counts": {str(k): int(v) for k, v in manifest["disp"].value_counts().items()},
        "label_mapping": {"PC": 1, "FP": 0},
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-file", type=Path, help="Use an existing local label file")
    parser.add_argument("--url", default=DEFAULT_LABEL_URL)
    parser.add_argument("--parameters-file", type=Path)
    parser.add_argument("--parameters-url", default=DEFAULT_PARAMETERS_URL)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--num-stars", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-free-gb", type=float, default=50.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--base-backoff", type=float, default=2.0)
    parser.add_argument("--max-backoff", type=float, default=60.0)
    parser.add_argument("--confirm-download", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.debug)
    check_free_space(args.raw_dir, args.min_free_gb)
    label_path = args.label_file
    parameters_path = args.parameters_file
    if label_path is None:
        if not args.confirm_download:
            raise SystemExit("Network download requires --confirm-download")
        label_path = args.raw_dir / Path(args.url).name
        label_path = download_label_file(
            args.url, label_path, force=args.force, attempts=args.max_retries,
            base_delay=args.base_backoff, max_delay=args.max_backoff,
        )
        parameters_path = parameters_path or args.raw_dir / "q1_q17_dr25_tce_parameters.csv"
        parameters_path = download_label_file(
            args.parameters_url, parameters_path, force=args.force,
            attempts=args.max_retries, base_delay=args.base_backoff,
            max_delay=args.max_backoff,
        )
    elif not label_path.is_file():
        raise FileNotFoundError(label_path)
    manifest = prepare_dr25_manifest(
        label_path, args.manifest, args.provenance,
        parameters_path=parameters_path, num_stars=args.num_stars,
        seed=args.seed, force=args.force,
    )
    LOG.info("Created manifest with %d events from %d stars", len(manifest), manifest.kepid.nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
