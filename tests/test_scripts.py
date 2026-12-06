import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    return subprocess.run(["bash", str(ROOT / "scripts" / script), *args], cwd=ROOT, text=True, capture_output=True)


def test_scripts_have_valid_syntax_and_help():
    scripts = (
        "prepare_final_dr25.sh", "run_final_experiments.sh", "lock_environment.sh",
        "tune_global_local.sh", "validate_top_configs.sh", "run_tuned_final.sh",
        "run_remaining_midterm_models.sh", "run_centroid_experiments.sh",
    )
    for name in scripts:
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / name)]).returncode == 0
    for name in scripts:
        if name != "lock_environment.sh":
            assert run(name, "--help").returncode == 0


def test_execution_gates_reject_unconfirmed_runs():
    assert run("prepare_final_dr25.sh").returncode != 0
    assert run("run_final_experiments.sh").returncode != 0
    assert run("tune_global_local.sh").returncode != 0
    assert run("validate_top_configs.sh").returncode != 0
    assert run("run_tuned_final.sh").returncode != 0
    assert run("run_remaining_midterm_models.sh").returncode != 0
    assert run("run_centroid_experiments.sh").returncode != 0
