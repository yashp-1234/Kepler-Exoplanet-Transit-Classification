import numpy as np

import pytest

from centroid_synthetic import (
    DURATION_HOURS,
    EPOCH,
    PERIOD,
    centroid_arrays,
    local_center_peak,
)
from src.data.preprocess_dr25 import (
    apply_quality_filter,
    centroid_shift_series,
    construct_centroid_views,
    construct_views,
)


def synthetic_arrays():
    time = np.linspace(0, 100, 5000)
    phase = ((time - 1.0 + 2.5) % 5.0) - 2.5
    flux = 1.0 + 0.001 * np.sin(time / 7.0)
    flux[np.abs(phase) < 0.07] -= 0.015
    return {
        "time": time, "flux": flux, "flux_err": np.full_like(time, 0.001),
        "quality": np.zeros(len(time), dtype=int),
        "cent1": np.zeros_like(time), "cent2": np.zeros_like(time),
    }


def test_construct_views_fixed_and_finite():
    views = construct_views(synthetic_arrays(), period=5.0, epoch=1.0, duration=3.0)
    assert views["global"].shape == (2001,)
    for name in ("local", "secondary", "odd", "even"):
        assert views[name].shape == (201,)
    assert all(np.isfinite(value).all() for value in views.values())


def test_quality_filter_drops_flagged_cadences():
    arrays = synthetic_arrays()
    arrays["quality"][:100] = 1
    assert len(apply_quality_filter(arrays)["time"]) == len(arrays["time"]) - 100
    assert len(apply_quality_filter(arrays, keep_flagged=True)["time"]) == len(arrays["time"])


def test_centroid_views_fixed_shape_and_finite():
    views, available = construct_centroid_views(centroid_arrays(0.05), PERIOD, EPOCH, DURATION_HOURS)
    assert available
    assert views["centroid_global"].shape == (2001,)
    assert views["centroid_local"].shape == (201,)
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in views.values())


def test_in_transit_centroid_shift_is_detected_despite_quarter_roll():
    shifted, _ = construct_centroid_views(
        centroid_arrays(0.05, quarter_jump=True), PERIOD, EPOCH, DURATION_HOURS,
    )
    on_target, _ = construct_centroid_views(
        centroid_arrays(0.0, quarter_jump=True), PERIOD, EPOCH, DURATION_HOURS,
    )
    assert local_center_peak(shifted["centroid_local"]) > 10.0
    assert abs(local_center_peak(on_target["centroid_local"])) < 3.0


def test_quarter_jumps_do_not_leak_into_shift_series():
    arrays = centroid_arrays(0.0, quarter_jump=True)
    shift = centroid_shift_series(
        arrays["time"], arrays["cent1"], arrays["cent2"], PERIOD, EPOCH, DURATION_HOURS,
    )
    assert np.isfinite(shift).mean() > 0.99
    # Residuals stay at the injected ~1e-3 px noise level, nowhere near the
    # hundreds-of-pixels jump between quarters.
    assert np.nanmax(shift) < 0.02


def test_missing_centroids_give_explicit_empty_views():
    arrays = centroid_arrays(0.05)
    arrays["cent1"] = np.full_like(arrays["cent1"], np.nan)
    views, available = construct_centroid_views(arrays, PERIOD, EPOCH, DURATION_HOURS)
    assert not available
    assert not views["centroid_global"].any() and not views["centroid_local"].any()


def test_centroid_shift_rejects_invalid_ephemeris():
    arrays = centroid_arrays()
    with pytest.raises(ValueError):
        centroid_shift_series(arrays["time"], arrays["cent1"], arrays["cent2"], 0.0, EPOCH, 3.0)


def test_large_in_transit_shift_is_not_mistaken_for_a_pointing_jump():
    # A > 1 px in-transit shift must survive rather than being split off as
    # its own segment and discarded.
    arrays = centroid_arrays(2.0, quarter_jump=True)
    shift = centroid_shift_series(
        arrays["time"], arrays["cent1"], arrays["cent2"], PERIOD, EPOCH, DURATION_HOURS,
    )
    phase_hours = np.abs(((arrays["time"] - EPOCH + 0.5 * PERIOD) % PERIOD) - 0.5 * PERIOD) * 24
    in_transit = phase_hours < 0.4 * DURATION_HOURS
    assert np.isfinite(shift[in_transit]).all()
    assert np.median(shift[in_transit]) > 1.5
    views, _ = construct_centroid_views(arrays, PERIOD, EPOCH, DURATION_HOURS)
    assert local_center_peak(views["centroid_local"]) > 10.0


def test_ephemeris_covering_whole_light_curve_still_gets_centroid_views():
    # Some Robovetter false positives have transit windows (±1.5 durations)
    # wider than the period.  Their centroid views must not be empty, or an
    # all-zero view would become a false-positive label shortcut.
    arrays = centroid_arrays(quarter_jump=True)
    period, duration_hours = 0.5, 10.0  # mask ±15 h on a 12 h period
    shift = centroid_shift_series(
        arrays["time"], arrays["cent1"], arrays["cent2"], period, EPOCH, duration_hours,
    )
    assert np.isfinite(shift).mean() > 0.99
    assert np.nanmax(shift) < 0.02  # quarter jump still handled per segment
    views, available = construct_centroid_views(arrays, period, EPOCH, duration_hours)
    assert available
    assert all(np.isfinite(view).all() and view.any() for view in views.values())


def test_unmasked_fallback_does_not_change_normal_events():
    arrays = centroid_arrays(0.05, quarter_jump=True)
    shift = centroid_shift_series(
        arrays["time"], arrays["cent1"], arrays["cent2"], PERIOD, EPOCH, DURATION_HOURS,
    )
    phase_days = ((arrays["time"] - EPOCH + 0.5 * PERIOD) % PERIOD) - 0.5 * PERIOD
    in_transit = np.abs(phase_days) < 0.5 * DURATION_HOURS / 24.0
    # Masked detrending keeps the full in-transit shift (an unmasked median
    # would absorb part of it).
    assert np.nanmedian(shift[in_transit]) > 0.04
