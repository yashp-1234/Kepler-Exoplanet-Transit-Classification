import numpy as np
import pandas as pd
import pytest

from src.data.dataset import standardize_scalar_features
from src.data.enrich_dr25_scalars import SCALAR_NAMES, build_scalar_products


def test_scalar_products_preserve_manifest_order_and_allow_missing_values(tmp_path):
    manifest = pd.DataFrame({"kepid": [20, 10], "tce_pl_num": [1, 2]})
    params = pd.DataFrame({
        "kepid": [10, 20], "tce_plnt_num": [2, 1],
        "tce_period": [4.0, 2.0], "tce_duration": [8.0, 4.0],
        "tce_depth": [100.0, 200.0], "tce_model_snr": [10.0, np.nan],
        "tce_prad": [2.0, 3.0], "tce_eqt": [500.0, 600.0],
        "tce_sradius": [1.0, 1.2],
    })
    manifest_path, params_path = tmp_path / "manifest.csv", tmp_path / "params.csv"
    manifest.to_csv(manifest_path, index=False)
    params.to_csv(params_path, index=False)
    values = build_scalar_products(manifest_path, params_path, tmp_path / "out")
    assert values.shape == (2, 7)
    assert np.isclose(values[0, 0], np.log10(2.0))
    assert np.isnan(values[0, 3])


def test_scalar_standardization_uses_training_statistics_only():
    values = np.array([[1.0, np.nan], [3.0, 8.0], [1000.0, 1000.0]])
    transformed, stats = standardize_scalar_features(values, np.array([0, 1]))
    assert transformed.shape == values.shape
    assert np.isfinite(transformed).all()
    assert stats["medians"] == [2.0, 8.0]
    assert np.allclose(transformed[:2].mean(axis=0), 0.0)


def test_scalar_products_reject_unmatched_manifest_event(tmp_path):
    pd.DataFrame({"kepid": [1], "tce_pl_num": [1]}).to_csv(tmp_path / "m.csv", index=False)
    pd.DataFrame({
        "kepid": [2], "tce_plnt_num": [1], "tce_period": [1], "tce_duration": [1],
        "tce_depth": [1], "tce_model_snr": [1], "tce_prad": [1],
        "tce_eqt": [1], "tce_sradius": [1],
    }).to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(ValueError, match="lack TCE parameters"):
        build_scalar_products(tmp_path / "m.csv", tmp_path / "p.csv", tmp_path / "out")
