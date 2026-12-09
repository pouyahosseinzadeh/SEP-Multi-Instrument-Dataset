"""Public acquisition routes use one GOES-only build and explicit output folders."""
from pathlib import Path

import pytest
from sep_dataset import cli


def test_default_build_collects_before_repair(monkeypatch):
    calls = []
    native = Path(cli.NATIVE_DIR)
    monkeypatch.setattr(cli, "_collect", lambda args: calls.append(("collect", args.work_dir)) or native)
    monkeypatch.setattr(cli, "_repair", lambda *args: calls.append(("repair", *args)))
    cli.main(["build"])
    assert calls == [("collect", cli.FRESH_WORK_DIR), ("repair", native, cli.FRESH_DATASET_DIR, None, None)]


def test_build_respects_work_output_and_provenance_arguments(monkeypatch):
    calls = []
    def collect(args):
        calls.append((args.work_dir, args.cache_dir, args.end_date, args.baseline_dir))
        return Path(args.work_dir) / "native"
    monkeypatch.setattr(cli, "_collect", collect)
    monkeypatch.setattr(cli, "_repair", lambda *args: calls.append(args))
    cli.main(["build", "--work-dir", "new-work", "--cache-dir", "old-cache", "--outdir", "new-release",
              "--end-date", "2025-12-31", "--baseline-dir", "published", "--calibration-bank", "bank.json",
              "--historical-masks", "masks.gz"])
    assert calls == [("new-work", "old-cache", "2025-12-31", "published"),
                     (Path("new-work/native"), "new-release", "bank.json", "masks.gz")]


def test_collect_does_not_publish_an_unrepaired_release(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_collect", lambda args: calls.append(args.work_dir))
    monkeypatch.setattr(cli, "_repair", lambda *args: pytest.fail("Acquisition alone must not publish a calibrated release"))
    cli.main(["collect", "--work-dir", "native-only"])
    assert calls == ["native-only"]


@pytest.mark.parametrize("command", ["plot", "paper-plot", "validate", "benchmark"])
def test_incomplete_acquisition_cannot_enter_analysis(tmp_path, command):
    (tmp_path / "build_status.json").write_text('{"state":"failed"}')
    with pytest.raises(RuntimeError, match="completed dataset manifest"):
        cli.main([command, "--dataset-dir", str(tmp_path)])


@pytest.mark.parametrize("command", ["enhance", "clean"])
def test_retired_twelve_feature_commands_are_not_exposed(command):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args([command])
    assert error.value.code == 2
