"""Synthetic Kepler-like stars shared by the centroid tests.

Imported by plain module name (pytest puts ``tests/`` on sys.path), never as
``tests.<module>``: some environments, such as Colab, have an unrelated
top-level ``tests`` package installed that would shadow this directory.
"""

import numpy as np

PERIOD, EPOCH, DURATION_HOURS = 5.0, 1.0, 3.0


def centroid_arrays(shift_pixels=0.0, quarter_jump=False, seed=0):
    """Synthetic star with an optional in-transit photocenter shift.

    Two "quarters" separated by a gap; in the second the spacecraft roll puts
    the star on another CCD (large offset) and rotates the shift direction.
    """
    rng = np.random.default_rng(seed)
    time = np.concatenate([np.arange(0, 90, 0.0204), np.arange(91, 181, 0.0204)])
    second = time > 90.5
    phase_days = ((time - EPOCH + 0.5 * PERIOD) % PERIOD) - 0.5 * PERIOD
    in_transit = np.abs(phase_days) < 0.5 * DURATION_HOURS / 24.0
    flux = 1.0 - 0.01 * in_transit + rng.normal(0, 2e-4, len(time))
    col = 500.0 + 0.02 * np.sin(time / 9.0) + rng.normal(0, 1e-3, len(time))
    row = 300.0 + 0.01 * time / 180 + rng.normal(0, 1e-3, len(time))
    if quarter_jump:
        col[second] += 412.0
        row[second] -= 187.0
    # Rotated shift direction between quarters.
    col[in_transit & ~second] += shift_pixels
    row[in_transit & second] -= shift_pixels
    return {
        "time": time, "flux": flux, "flux_err": np.full_like(time, 2e-4),
        "quality": np.zeros(len(time), dtype=int), "cent1": col, "cent2": row,
    }


def local_center_peak(view):
    center = len(view) // 2
    return float(view[center - 5:center + 6].mean())
