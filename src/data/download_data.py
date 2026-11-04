# ============================================================
# download_data.py
# Downloads Kepler KOI cumulative catalog and light curves
# directly from NASA Exoplanet Archive and STScI Archive.
# ============================================================

import os
import re
import sys
import time
import io
import logging
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from astropy.io import fits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR     = PROJECT_ROOT / "data"
RAW_DIR      = DATA_DIR / "raw"
KOI_CSV      = DATA_DIR / "kepler_koi_table.csv"
FILTERED_CSV = DATA_DIR / "kepler_koi_filtered.csv"

RAW_DIR.mkdir(parents=True, exist_ok=True)

# ── NASA Exoplanet Archive TAP Query ─────────────────────────
KOI_TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
    "select+kepid,kepoi_name,kepler_name,koi_disposition,koi_pdisposition,"
    "koi_period,koi_time0bk,koi_duration,koi_depth,koi_model_snr,"
    "koi_prad,koi_sma,koi_incl,koi_teq,koi_steff,koi_slogg,koi_srad"
    "+from+cumulative&format=csv"
)

ARCHIVE_BASE = "https://archive.stsci.edu/missions/kepler/lightcurves"


def download_koi_table(force: bool = False) -> pd.DataFrame:
    """Download cumulative KOI catalog from NASA Exoplanet Archive."""
    if KOI_CSV.exists() and not force:
        log.info(f"KOI catalog already exists at {KOI_CSV}. Loading...")
        df = pd.read_csv(KOI_CSV, low_memory=False)
        log.info(f"Loaded {len(df):,} KOIs.")
        return df

    log.info("Downloading Kepler Cumulative KOI table from NASA Exoplanet Archive...")
    resp = requests.get(KOI_TAP_URL, timeout=120)
    resp.raise_for_status()
    with open(KOI_CSV, "wb") as f:
        f.write(resp.content)
    log.info(f"Saved KOI catalog to {KOI_CSV}")

    df = pd.read_csv(KOI_CSV, low_memory=False)
    log.info(f"Downloaded {len(df):,} KOIs.")
    return df


def filter_koi_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter and prepare binary labels:
    1 = Planet Candidate / Confirmed
    0 = False Positive
    """
    # Exclude rows with missing period, transit epoch, or duration
    valid = df.dropna(subset=["koi_period", "koi_time0bk", "koi_duration", "koi_pdisposition"]).copy()
    
    # Binary label: CANDIDATE / CONFIRMED -> 1, FALSE POSITIVE -> 0
    valid["label"] = (valid["koi_pdisposition"] == "CANDIDATE").astype(int)

    # Standardize column names for preprocessing pipeline
    valid["period"]   = valid["koi_period"]
    valid["t0"]       = valid["koi_time0bk"]
    valid["duration"] = valid["koi_duration"]  # in hours

    log.info(f"Filtered to {len(valid):,} valid targets.")
    log.info(f"  Planet Candidates: {(valid['label'] == 1).sum():,}")
    log.info(f"  False Positives:   {(valid['label'] == 0).sum():,}")
    return valid


def fetch_star_lightcurve(kepid: int) -> tuple:
    """
    Download and stitch all Kepler quarters for a given kepid
    directly from STScI archive.
    """
    kid_str = f"{kepid:09d}"
    prefix = kid_str[:4]
    folder_url = f"{ARCHIVE_BASE}/{prefix}/{kid_str}/"

    r = requests.get(folder_url, timeout=30)
    if r.status_code != 200:
        return None, None, None, None, None

    # Find all long cadence lightcurve FITS files
    files = re.findall(r'href=[\"\'](kplr[0-9\-]+_llc\.fits)[\"\']', r.text)
    if not files:
        return None, None, None, None, None

    all_times = []
    all_fluxes = []
    all_errs = []
    all_cent1 = []
    all_cent2 = []

    for fname in sorted(files):
        try:
            f_resp = requests.get(folder_url + fname, timeout=30)
            if f_resp.status_code != 200:
                continue
            with fits.open(io.BytesIO(f_resp.content)) as hdul:
                data = hdul[1].data
                time_arr = data["TIME"]
                # Prefer PDCSAP_FLUX (corrected), fallback to SAP_FLUX
                flux_arr = data["PDCSAP_FLUX"] if "PDCSAP_FLUX" in data.names else data["SAP_FLUX"]
                err_arr = data["PDCSAP_FLUX_ERR"] if "PDCSAP_FLUX_ERR" in data.names else data["SAP_FLUX_ERR"]
                
                # Centroid columns for diagnostic checks
                c1 = data["MOM_CENTR1"] if "MOM_CENTR1" in data.names else np.zeros_like(time_arr)
                c2 = data["MOM_CENTR2"] if "MOM_CENTR2" in data.names else np.zeros_like(time_arr)

                # Filter valid points
                mask = np.isfinite(time_arr) & np.isfinite(flux_arr) & (flux_arr > 0)
                if mask.sum() > 0:
                    # Median normalize per quarter to stitch seamlessly
                    q_med = np.median(flux_arr[mask])
                    if q_med > 0:
                        all_times.append(time_arr[mask].astype(np.float32))
                        all_fluxes.append((flux_arr[mask] / q_med).astype(np.float32))
                        all_errs.append((err_arr[mask] / q_med).astype(np.float32))
                        all_cent1.append(c1[mask].astype(np.float32))
                        all_cent2.append(c2[mask].astype(np.float32))
        except Exception:
            continue

    if not all_times:
        return None, None, None, None, None

    time_full  = np.concatenate(all_times)
    flux_full  = np.concatenate(all_fluxes)
    err_full   = np.concatenate(all_errs)
    cent1_full = np.concatenate(all_cent1)
    cent2_full = np.concatenate(all_cent2)

    # Sort by time
    order = np.argsort(time_full)
    return (
        time_full[order],
        flux_full[order],
        err_full[order],
        cent1_full[order],
        cent2_full[order]
    )


def download_one_star(kid: int) -> bool:
    """Download single star lightcurve and save to disk."""
    out_dir = RAW_DIR / str(kid)
    if out_dir.exists() and (out_dir / "time.npy").exists():
        return True

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        t, f, e, c1, c2 = fetch_star_lightcurve(kid)
        if t is not None and len(t) > 100:
            np.save(out_dir / "time.npy",     t)
            np.save(out_dir / "flux.npy",     f)
            np.save(out_dir / "flux_err.npy", e)
            np.save(out_dir / "cent1.npy",    c1)
            np.save(out_dir / "cent2.npy",    c2)
            return True
    except Exception:
        pass
    return False


def download_light_curves(df: pd.DataFrame, max_stars: int = 500, workers: int = 8) -> None:
    """Download and cache light curves concurrently using a ThreadPoolExecutor."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    unique_kepids = df["kepid"].unique()[:max_stars]
    log.info(f"Downloading stitched light curves for {len(unique_kepids):,} unique Kepler stars using {workers} worker threads...")

    success_count = 0
    failed = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_kid = {executor.submit(download_one_star, kid): kid for kid in unique_kepids}
        with tqdm(total=len(unique_kepids), desc="Downloading Kepler Light Curves") as pbar:
            for future in as_completed(future_to_kid):
                kid = future_to_kid[future]
                try:
                    ok = future.result()
                    if ok:
                        success_count += 1
                    else:
                        failed.append(kid)
                except Exception:
                    failed.append(kid)
                pbar.update(1)

    log.info(f"Light curves download complete: {success_count} succeeded, {len(failed)} failed.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download Kepler KOI table and light curves")
    parser.add_argument("--max-stars", type=int, default=500,
                        help="Max number of unique stars to download")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of concurrent download threads (default: 8)")
    parser.add_argument("--catalog-only", action="store_true",
                        help="Only download and filter catalog")
    parser.add_argument("--force", action="store_true",
                        help="Force redownload")
    args = parser.parse_args()

    df = download_koi_table(force=args.force)
    filtered = filter_koi_table(df)
    filtered.to_csv(FILTERED_CSV, index=False)
    log.info(f"Saved filtered KOI catalog to {FILTERED_CSV}")

    if not args.catalog_only:
        download_light_curves(filtered, max_stars=args.max_stars, workers=args.workers)
