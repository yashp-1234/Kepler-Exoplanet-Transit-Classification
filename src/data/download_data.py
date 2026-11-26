"""Download exactly the Kepler stars listed in a DR25 manifest.

Each quarter FITS file is cached under ``RAW_DIR/<kepid>/fits`` and stitched
arrays (including SAP_QUALITY) are written beside it for preprocessing.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential
from tqdm import tqdm

LOG = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "dr25_final_manifest.csv"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw_dr25"
ARCHIVE_BASE = "https://archive.stsci.edu/missions/kepler/lightcurves"


def setup_logging(debug: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def load_manifest(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    frame = pd.read_csv(path)
    if "kepid" not in frame.columns:
        raise ValueError("Manifest must contain a 'kepid' column")
    numeric = pd.to_numeric(frame["kepid"], errors="coerce")
    if numeric.isna().any() or (numeric <= 0).any() or (numeric % 1 != 0).any():
        raise ValueError("Manifest contains invalid KepIDs")
    frame = frame.copy()
    frame["kepid"] = numeric.astype(np.int64)
    if "tce_pl_num" in frame.columns and frame.duplicated(["kepid", "tce_pl_num"]).any():
        raise ValueError("Manifest contains duplicate TCE rows")
    return frame


def ordered_unique_kepids(frame: pd.DataFrame) -> list[int]:
    """Return KepIDs in first-occurrence manifest order."""
    return [int(value) for value in frame["kepid"].drop_duplicates().tolist()]


class ArchiveClient:
    def __init__(self, attempts: int = 5, base_delay: float = 2.0, max_delay: float = 60.0):
        self.session = requests.Session()
        self.attempts = attempts
        self.base_delay = base_delay
        self.max_delay = max_delay

    def get(self, url: str) -> bytes:
        @retry(
            retry=retry_if_exception_type(requests.RequestException),
            stop=stop_after_attempt(self.attempts),
            wait=wait_random_exponential(multiplier=self.base_delay, max=self.max_delay),
            reraise=True,
        )
        def request() -> bytes:
            response = self.session.get(url, timeout=120)
            response.raise_for_status()
            return response.content

        return request()


def list_fits_files(kepid: int, client: ArchiveClient) -> tuple[str, list[str]]:
    kid = f"{kepid:09d}"
    folder_url = f"{ARCHIVE_BASE}/{kid[:4]}/{kid}/"
    html = client.get(folder_url).decode("utf-8", errors="replace")
    names = sorted(set(re.findall(r'href=["\'](kplr[0-9\-]+_llc\.fits)["\']', html)))
    if not names:
        raise FileNotFoundError(f"No long-cadence FITS files listed for KepID {kepid}")
    return folder_url, names


def _extract_quarter(payload: bytes) -> dict[str, np.ndarray]:
    with fits.open(io.BytesIO(payload), memmap=False) as hdul:
        data = hdul[1].data
        names = set(data.names)
        flux_name = "PDCSAP_FLUX" if "PDCSAP_FLUX" in names else "SAP_FLUX"
        error_name = "PDCSAP_FLUX_ERR" if "PDCSAP_FLUX_ERR" in names else "SAP_FLUX_ERR"
        time = np.asarray(data["TIME"], dtype=np.float64)
        flux = np.asarray(data[flux_name], dtype=np.float64)
        error = np.asarray(data[error_name], dtype=np.float64)
        quality = np.asarray(data["SAP_QUALITY"], dtype=np.int64) if "SAP_QUALITY" in names else np.zeros(len(time), dtype=np.int64)
        cent1 = np.asarray(data["MOM_CENTR1"], dtype=np.float64) if "MOM_CENTR1" in names else np.full(len(time), np.nan)
        cent2 = np.asarray(data["MOM_CENTR2"], dtype=np.float64) if "MOM_CENTR2" in names else np.full(len(time), np.nan)
    valid = np.isfinite(time) & np.isfinite(flux) & np.isfinite(error) & (flux > 0)
    if not valid.any():
        raise ValueError("FITS file contains no usable cadences")
    median = float(np.nanmedian(flux[valid]))
    if not np.isfinite(median) or median <= 0:
        raise ValueError("Invalid quarter flux median")
    return {
        "time": time[valid], "flux": flux[valid] / median,
        "flux_err": error[valid] / median, "quality": quality[valid],
        "cent1": cent1[valid], "cent2": cent2[valid],
    }


def download_one_star(kepid: int, raw_dir: Path, client: ArchiveClient, force: bool = False) -> bool:
    star_dir = Path(raw_dir) / str(kepid)
    required = [star_dir / f"{name}.npy" for name in ("time", "flux", "flux_err", "quality", "cent1", "cent2")]
    if all(path.exists() for path in required) and not force:
        return True
    fits_dir = star_dir / "fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    folder_url, names = list_fits_files(kepid, client)
    quarters: list[dict[str, np.ndarray]] = []
    for name in names:
        destination = fits_dir / name
        if destination.exists() and not force:
            payload = destination.read_bytes()
        else:
            payload = client.get(folder_url + name)
            temporary = destination.with_suffix(".fits.part")
            temporary.write_bytes(payload)
            os.replace(temporary, destination)
        try:
            quarters.append(_extract_quarter(payload))
        except (OSError, ValueError) as exc:
            LOG.warning("Skipping unusable %s for KepID %s: %s", name, kepid, exc)
    if not quarters:
        raise RuntimeError(f"No usable quarters for KepID {kepid}")
    stitched = {key: np.concatenate([quarter[key] for quarter in quarters]) for key in quarters[0]}
    order = np.argsort(stitched["time"], kind="stable")
    for key, values in stitched.items():
        np.save(star_dir / f"{key}.npy", values[order])
    return True


def download_light_curves(
    kepids: Iterable[int], raw_dir: Path, *, workers: int = 8, force: bool = False,
    attempts: int = 5, base_delay: float = 2.0, max_delay: float = 60.0,
) -> list[int]:
    ordered = [int(value) for value in kepids]
    failures: list[int] = []

    def job(kepid: int) -> bool:
        return download_one_star(
            kepid, raw_dir, ArchiveClient(attempts, base_delay, max_delay), force=force
        )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(job, kepid): kepid for kepid in ordered}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Kepler stars"):
            kepid = futures[future]
            try:
                future.result()
            except Exception as exc:
                LOG.error("KepID %s failed: %s", kepid, exc)
                failures.append(kepid)
    return failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--max-stars", type=int, help="Optional development-only prefix limit")
    parser.add_argument("--workers", type=int, default=8)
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
    if not args.confirm_download:
        raise SystemExit("FITS download requires --confirm-download")
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(args.raw_dir).free / (1024 ** 3)
    if free_gib < args.min_free_gb:
        raise RuntimeError(f"Only {free_gib:.1f} GiB free; {args.min_free_gb:.1f} GiB required")
    kepids = ordered_unique_kepids(load_manifest(args.manifest))
    if args.max_stars is not None:
        if args.max_stars <= 0:
            raise ValueError("--max-stars must be positive")
        kepids = kepids[: args.max_stars]
    failures = download_light_curves(
        kepids, args.raw_dir, workers=args.workers, force=args.force,
        attempts=args.max_retries, base_delay=args.base_backoff, max_delay=args.max_backoff,
    )
    summary = args.raw_dir / "download_failures.txt"
    summary.write_text("\n".join(map(str, failures)) + ("\n" if failures else ""))
    if failures:
        LOG.error("%d/%d stars failed; see %s", len(failures), len(kepids), summary)
        return 2
    LOG.info("Downloaded all %d manifest stars", len(kepids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
