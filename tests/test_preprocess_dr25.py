import numpy as np

from src.data.preprocess_dr25 import apply_quality_filter, construct_views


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
