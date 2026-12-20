"""Scientific rebuilds reuse acquisitions and keep publication outputs separate."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from sep_dataset import cli, science_builder


@pytest.mark.parametrize("offline", [False, True])
def test_science_cli_uses_new_release_and_passes_cache_only_policy(monkeypatch, offline):
    calls = []

    def build(source, **kwargs):
        calls.append((source, kwargs))
        return {"total_rows_per_feature": 2, "excluded_rows": 1}

    monkeypatch.setattr(science_builder, "build_scientific_dataset", build)
    monkeypatch.setattr(cli, "_collect", lambda *args: pytest.fail("A scientific rebuild must not collect"))
    cli.main(["science-build"] + (["--offline"] if offline else []))
    assert calls == [(cli.NATIVE_DIR, {
        "outdir": cli.SCIENCE_DATASET_DIR,
        "work_dir": cli.SCIENCE_WORK_DIR,
        "cache_dir": cli.FRESH_WORK_DIR + "/cache/compatible",
        "end_date": "2025-12-31", "calibration_bank": None,
        "historical_masks": None, "offline": offline,
    })]


def _project_script(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    source = Path(__file__).resolve().parents[1] / "scripts" / "run_scientific_project.sh"
    target = scripts / source.name
    shutil.copyfile(source, target)
    python = tmp_path / "capture_python"
    calls = tmp_path / "calls.jsonl"
    python.write_text("#!" + sys.executable + "\n"
        "import json,sys\n"
        "from pathlib import Path\n"
        "with Path(" + repr(str(calls)) + ").open('a') as out:\n"
        "    out.write(json.dumps(sys.argv[1:]) + '\\n')\n")
    python.chmod(0o755)
    return target, calls, dict(os.environ, SEP_PYTHON=str(python))


def test_scientific_script_fails_without_native_instead_of_collecting(tmp_path):
    script, calls, env = _project_script(tmp_path)
    result = subprocess.run(["bash", str(script), "--offline", "--with-models"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "Missing complete native acquisition" in result.stderr
    assert "No collection was started" in result.stderr
    assert not calls.exists()
    assert not (tmp_path / "logs").exists()


def test_scientific_script_routes_existing_native_cache_and_new_outputs(tmp_path):
    script, calls, env = _project_script(tmp_path)
    native = tmp_path / cli.NATIVE_DIR
    native.mkdir(parents=True)
    (native / "dataset_manifest.json").write_text("{}")
    result = subprocess.run(["bash", str(script), "--offline", "--with-models"],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    assert [command[3] for command in commands] == ["science-build", "validate", "plot"]
    assert commands[0] == ["-u", "-m", "sep_dataset.cli", "science-build",
        "--dataset-dir", cli.NATIVE_DIR, "--cache-dir", cli.FRESH_WORK_DIR + "/cache/compatible",
        "--work-dir", cli.SCIENCE_WORK_DIR, "--outdir", cli.SCIENCE_DATASET_DIR, "--offline"]
    assert commands[1] == ["-u", "-m", "sep_dataset.cli", "validate", "--dataset-dir", cli.SCIENCE_DATASET_DIR]
    assert commands[2] == ["-u", "-m", "sep_dataset.cli", "plot", "--dataset-dir", cli.SCIENCE_DATASET_DIR,
        "--outdir", cli.SCIENCE_FIGURE_DIR, "--with-models", "--n-jobs", "1"]
