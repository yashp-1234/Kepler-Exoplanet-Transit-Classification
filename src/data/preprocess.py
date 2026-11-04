# ============================================================
# preprocess.py
# Phase-folds and bins Kepler light curves into global/local
# (and secondary/odd-even/centroid) views for all 3 models.
# ============================================================

import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import interpolate, signal
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parents[2]
DATA_DIR      = PROJECT_ROOT / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ── Binning config ───────────────────────────────────────────
N_GLOBAL_BINS = 2001   # bins covering full orbit
N_LOCAL_BINS  = 201    # bins covering ±2 transit durations
LOCAL_HALF_W  = 2.0    # how many transit durations around transit center

# ── Preprocessing functions ──────────────────────────────────

def remove_nans(time: np.ndarray, flux: np.ndarray,
                flux_err: np.ndarray) -> tuple:
    """Remove NaN and inf values."""
    mask = np.isfinite(time) & np.isfinite(flux) & (flux != 0)
    return time[mask], flux[mask], flux_err[mask]


def normalize_flux(flux: np.ndarray) -> np.ndarray:
    """Normalize flux: subtract median, divide by MAD."""
    med = np.median(flux)
    mad = np.median(np.abs(flux - med))
    if mad < 1e-8:
        mad = np.std(flux) + 1e-8
    return (flux - med) / mad


def remove_stellar_variability(time: np.ndarray, flux: np.ndarray,
                                window_len: float = 2.0) -> np.ndarray:
    """
    Remove long-term stellar variability using a sliding median filter.
    window_len: window width in days (Kepler cadence ~0.0204 days).
    """
    # Convert days to number of data points
    dt = np.median(np.diff(time))
    if dt <= 0:
        dt = 0.0204  # 29.4 min Kepler long cadence
    win_pts = max(3, int(window_len / dt))
    if win_pts % 2 == 0:
        win_pts += 1  # must be odd for medfilt

    try:
        trend = signal.medfilt(flux, kernel_size=win_pts)
        # Avoid division by near-zero
        trend = np.where(np.abs(trend) < 1e-8, 1.0, trend)
        return flux / trend - 1.0
    except Exception:
        return flux - np.median(flux)


def phase_fold(time: np.ndarray, period: float,
               t0: float) -> np.ndarray:
    """
    Phase fold time array to [-0.5, 0.5).
    t0: reference transit time (BKJD).
    """
    phase = ((time - t0) % period) / period
    phase = np.where(phase >= 0.5, phase - 1.0, phase)
    return phase


def bin_phase_curve(phase: np.ndarray, flux: np.ndarray,
                    n_bins: int,
                    phase_min: float = -0.5,
                    phase_max: float = 0.5) -> np.ndarray:
    """
    Bin (phase, flux) into n_bins uniform bins.
    Empty bins are filled with linear interpolation.
    Returns the binned flux array of length n_bins.
    """
    bin_edges = np.linspace(phase_min, phase_max, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    binned = np.zeros(n_bins)
    counts = np.zeros(n_bins)

    # Digitize
    idx = np.digitize(phase, bin_edges) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    for i, f in zip(idx, flux):
        binned[i] += f
        counts[i] += 1

    # Average
    mask = counts > 0
    binned[mask] /= counts[mask]

    # Interpolate empty bins
    if mask.sum() < n_bins:
        if mask.sum() >= 2:
            interp_fn = interpolate.interp1d(
                bin_centers[mask], binned[mask],
                kind="linear", fill_value="extrapolate"
            )
            binned[~mask] = interp_fn(bin_centers[~mask])
        else:
            binned[~mask] = 0.0  # fallback

    return binned.astype(np.float32)


def make_global_view(phase: np.ndarray, flux: np.ndarray) -> np.ndarray:
    """Global view: full orbit, 2001 bins."""
    return bin_phase_curve(phase, flux, N_GLOBAL_BINS, -0.5, 0.5)


def make_local_view(phase: np.ndarray, flux: np.ndarray,
                    duration: float, period: float) -> np.ndarray:
    """Local view: centered on transit, ±2 durations wide, 201 bins."""
    half_w = LOCAL_HALF_W * (duration / period)
    half_w = np.clip(half_w, 0.02, 0.45)  # safety clamp
    return bin_phase_curve(phase, flux, N_LOCAL_BINS, -half_w, half_w)


def make_secondary_view(phase: np.ndarray, flux: np.ndarray,
                        duration: float, period: float) -> np.ndarray:
    """
    Secondary eclipse view: centered on phase = 0.5.
    Used to detect eclipsing binaries.
    """
    # Shift phase so secondary is at center
    phase_sec = phase.copy()
    phase_sec = np.where(phase_sec < 0, phase_sec + 1.0, phase_sec)
    phase_sec -= 0.5  # now secondary at 0
    return make_local_view(phase_sec, flux, duration, period)


def make_odd_even_views(time: np.ndarray, flux: np.ndarray,
                        period: float, t0: float,
                        duration: float) -> tuple:
    """
    Separate odd and even transits and create local views for each.
    Depth difference between odd/even → eclipsing binary signal.
    """
    half_dur_days = (duration / 24.0) * 2.0  # duration in days, ±2x window
    # Find transit number for each data point
    n_transits = np.round((time - t0) / period).astype(int)
    phase = phase_fold(time, period, t0)

    in_transit = np.abs(phase) < (half_dur_days / period)

    odd_mask  = in_transit & (n_transits % 2 == 1)
    even_mask = in_transit & (n_transits % 2 == 0)

    def _make_view(mask):
        if mask.sum() < 3:
            return np.zeros(N_LOCAL_BINS, dtype=np.float32)
        ph  = phase[mask]
        fl  = flux[mask]
        half_w = LOCAL_HALF_W * (duration / 24.0 / period)
        half_w = np.clip(half_w, 0.02, 0.45)
        return bin_phase_curve(ph, fl, N_LOCAL_BINS, -half_w, half_w)

    return _make_view(odd_mask), _make_view(even_mask)


def process_one_tce(row: pd.Series, raw_dir: Path) -> dict | None:
    """
    Full preprocessing for a single KOI / TCE row.
    Returns dict of views or None if failed.
    """
    kid      = int(row["kepid"])
    period   = float(row.get("period", row.get("tce_period", row.get("koi_period", 0.0))))
    t0       = float(row.get("t0", row.get("tce_time0bk", row.get("koi_time0bk", 0.0))))
    duration = float(row.get("duration", row.get("tce_duration", row.get("koi_duration", 3.0))))
    label    = int(row["label"])

    if period <= 0 or not np.isfinite(period):
        return None
    if not np.isfinite(t0):
        return None

    star_dir = raw_dir / str(kid)
    time_f   = star_dir / "time.npy"
    flux_f   = star_dir / "flux.npy"
    err_f    = star_dir / "flux_err.npy"

    if not time_f.exists() or not flux_f.exists():
        return None

    try:
        time_arr = np.load(time_f)
        flux_arr = np.load(flux_f)
        err_arr  = np.load(err_f) if err_f.exists() else np.zeros_like(flux_arr)

        time_arr, flux_arr, err_arr = remove_nans(time_arr, flux_arr, err_arr)
        if len(time_arr) < 100:
            return None

        # Remove stellar variability
        flux_clean = remove_stellar_variability(time_arr, flux_arr, window_len=2.0)

        # Normalize
        flux_norm = normalize_flux(flux_clean)

        # Phase fold
        phase = phase_fold(time_arr, period, t0)

        # Build views
        global_view = make_global_view(phase, flux_norm)
        local_view  = make_local_view(phase, flux_norm, duration / 24.0, period)
        sec_view    = make_secondary_view(phase, flux_norm, duration / 24.0, period)
        odd_view, even_view = make_odd_even_views(
            time_arr, flux_norm, period, t0, duration
        )

        # Scalar features (for Approach 3)
        depth = float(row.get("koi_depth", row.get("tce_depth", 0.0)))
        snr   = float(row.get("koi_model_snr", row.get("tce_model_snr", 0.0)))
        prad  = float(row.get("koi_prad", row.get("tce_prad", 0.0)))
        teq   = float(row.get("koi_teq", 1000.0))
        srad  = float(row.get("koi_srad", 1.0))
        impact= float(row.get("koi_impact", row.get("tce_impact", 0.0)))

        scalar_features = np.array([
            np.log1p(max(period, 0.0)),
            np.log1p(max(duration, 0.01)),
            depth / 1e6,
            snr / 100.0,
            np.log1p(max(prad, 0.0)),
            teq / 1000.0,
            srad,
        ], dtype=np.float32)
        # Replace NaNs in scalar features
        scalar_features = np.nan_to_num(scalar_features, nan=0.0, posinf=1.0, neginf=-1.0)

        return {
            "kepid":          kid,
            "tce_period":     period,
            "label":          label,
            "global_view":    global_view,
            "local_view":     local_view,
            "secondary_view": sec_view,
            "odd_view":       odd_view,
            "even_view":      even_view,
            "scalar_features": scalar_features,
        }
    except Exception as e:
        log.debug(f"KIC {kid}: preprocessing error: {e}")
        return None


def preprocess_all(tce_csv: Path, raw_dir: Path,
                   out_dir: Path, max_tces: int = None) -> None:
    """Process all TCEs and save as numpy arrays."""
    df = pd.read_csv(tce_csv, low_memory=False)
    if max_tces:
        df = df.iloc[:max_tces]
    log.info(f"Processing {len(df):,} TCEs...")

    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Preprocessing TCEs"):
        r = process_one_tce(row, raw_dir)
        if r is not None:
            results.append(r)

    if not results:
        log.error("No TCEs processed successfully!")
        return

    log.info(f"Successfully processed {len(results):,} / {len(df):,} TCEs.")

    # Save as stacked numpy arrays
    global_views    = np.stack([r["global_view"]    for r in results])
    local_views     = np.stack([r["local_view"]     for r in results])
    sec_views       = np.stack([r["secondary_view"] for r in results])
    odd_views       = np.stack([r["odd_view"]       for r in results])
    even_views      = np.stack([r["even_view"]      for r in results])
    scalar_feats    = np.stack([r["scalar_features"] for r in results])
    labels          = np.array([r["label"]          for r in results], dtype=np.int64)
    kepids          = np.array([r["kepid"]          for r in results], dtype=np.int64)

    np.save(out_dir / "global_views.npy",    global_views)
    np.save(out_dir / "local_views.npy",     local_views)
    np.save(out_dir / "secondary_views.npy", sec_views)
    np.save(out_dir / "odd_views.npy",       odd_views)
    np.save(out_dir / "even_views.npy",      even_views)
    np.save(out_dir / "scalar_features.npy", scalar_feats)
    np.save(out_dir / "labels.npy",          labels)
    np.save(out_dir / "kepids.npy",          kepids)

    log.info(f"Saved arrays to {out_dir}")
    log.info(f"  global_views:    {global_views.shape}")
    log.info(f"  local_views:     {local_views.shape}")
    log.info(f"  labels:          {labels.shape}  (PC={labels.sum()}, FP={(labels==0).sum()})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess Kepler TCEs")
    parser.add_argument("--max-tces", type=int, default=None,
                        help="Limit number of TCEs to process (for testing)")
    args = parser.parse_args()

    catalog_file = DATA_DIR / "kepler_koi_filtered.csv"
    if not catalog_file.exists():
        catalog_file = DATA_DIR / "dr25_tce_filtered.csv"

    preprocess_all(
        tce_csv = catalog_file,
        raw_dir = RAW_DIR,
        out_dir = PROCESSED_DIR,
        max_tces = args.max_tces,
    )
