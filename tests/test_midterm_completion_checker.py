import json

from src.evaluation.check_midterm_completion import check, required_paths


def test_completion_check_requires_every_declared_artifact(tmp_path):
    paths = required_paths(tmp_path)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "completion_status.json":
            path.write_text(json.dumps({"complete": True, "missing": []}))
        else:
            path.write_bytes(b"test")
    assert check(tmp_path) == []
    paths[0].unlink()
    assert check(tmp_path) == [paths[0]]


def test_completion_check_rejects_incomplete_aggregate_status(tmp_path):
    for path in required_paths(tmp_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    status = tmp_path / "results/final_dr25/summary/completion_status.json"
    status.write_text(json.dumps({"complete": False, "missing": [{"seed": 42}]}))
    assert status in check(tmp_path)
