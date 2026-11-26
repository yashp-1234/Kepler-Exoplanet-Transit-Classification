import pandas as pd
import pytest

from src.data import download_data


def test_manifest_validation_and_order(tmp_path):
    path = tmp_path / "manifest.csv"
    pd.DataFrame({"kepid": [3, 1, 3, 2], "tce_pl_num": [1, 1, 2, 1]}).to_csv(path, index=False)
    frame = download_data.load_manifest(path)
    assert download_data.ordered_unique_kepids(frame) == [3, 1, 2]


@pytest.mark.parametrize("values", [[1, 1], [1, 0], [1, -2], [1, None], [1, 2.5]])
def test_invalid_manifest_ids_raise(tmp_path, values):
    path = tmp_path / "manifest.csv"
    pd.DataFrame({"kepid": values, "tce_pl_num": [1, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        download_data.load_manifest(path)


def test_main_requires_confirmation(tmp_path):
    with pytest.raises(SystemExit, match="--confirm-download"):
        download_data.main(["--manifest", str(tmp_path / "missing.csv")])


def test_main_passes_exact_manifest_order_and_raw_dir(tmp_path, monkeypatch):
    manifest, raw_dir = tmp_path / "manifest.csv", tmp_path / "raw"
    pd.DataFrame({"kepid": [9, 4, 9, 7], "tce_pl_num": [1, 1, 2, 1]}).to_csv(manifest, index=False)
    captured = {}

    def fake_download(kepids, target, **kwargs):
        captured["kepids"], captured["target"] = list(kepids), target
        return []

    monkeypatch.setattr(download_data, "download_light_curves", fake_download)
    assert download_data.main([
        "--manifest", str(manifest), "--raw-dir", str(raw_dir),
        "--min-free-gb", "0", "--confirm-download",
    ]) == 0
    assert captured == {"kepids": [9, 4, 7], "target": raw_dir}


def test_failed_manifest_star_is_reported(monkeypatch, tmp_path):
    def fake_star(kepid, *args, **kwargs):
        if kepid == 4:
            raise FileNotFoundError("missing")
        return True

    monkeypatch.setattr(download_data, "download_one_star", fake_star)
    assert download_data.download_light_curves(
        [9, 4, 7], tmp_path, workers=1, attempts=1, base_delay=0, max_delay=0
    ) == [4]
