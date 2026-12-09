"""Plot only the seven GOES channels from a fully validated release, offline."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from sep_dataset import cli, compatible_figures, paper_figures, repaired_builder as rb
from test_repaired_builder import Adapter, fixture_enhanced
from test_enhanced_builder import _model

FEATURES = ("Xs", "Xl", "P3", "P4", "P5", "P6", "P7")
EXCLUDED = ("Vx", "flow_speed", "proton_density", "T", "F", "USFLUXL", "R_VALUE")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_snapshot(root):
    return {str(path.relative_to(root)): digest(path) for path in root.rglob("*") if path.is_file()}


def existing_release(root):
    """Use the full repair and validation code to construct the plotting input."""
    source = root.parent / (root.name + "_source")
    fixture_enhanced(source)
    return rb.repair_dataset(source, outdir=root, source_adapter=Adapter(source, _model()))


def refresh_digest(root, feature, *, quality=False):
    path = root / "dataset_manifest.json"
    manifest = json.loads(path.read_text())
    entry = next(item for item in manifest["feature_files"] if item["feature"] == feature)
    target = root / "quality" / f"{feature}_quality.csv" if quality else root / entry["filename"]
    entry["quality_sha256" if quality else "sha256"] = digest(target)
    path.write_text(json.dumps(manifest))


def capture_rendering(monkeypatch):
    calls = []
    monkeypatch.setattr(compatible_figures, "run_compatible_figures",
                        lambda root, outdir, **kw: calls.append(("profiles", Path(root), Path(outdir), kw)))
    monkeypatch.setattr(paper_figures, "run_paper_figures",
                        lambda root, outdir, **kw: calls.append(("paper", Path(root), Path(outdir), kw)))
    return calls


def test_plot_defaults_include_all_five_integral_bands():
    assert cli.build_parser().parse_args(["plot"]).bands == [5, 10, 30, 60, 100]


@pytest.mark.parametrize("command", ["plot", "paper-plot"])
@pytest.mark.parametrize("feature", EXCLUDED)
def test_removed_features_cannot_be_requested_for_figures(command, feature, capsys):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args([command, "--features", feature])
    assert error.value.code == 2
    assert feature in capsys.readouterr().err


@pytest.mark.parametrize("feature", EXCLUDED)
@pytest.mark.parametrize("runner", [compatible_figures.run_compatible_figures, paper_figures.run_paper_figures])
def test_python_plotting_entrypoints_reject_excluded_features(tmp_path, runner, feature):
    with pytest.raises(ValueError, match="Unknown|supported"):
        runner(tmp_path, tmp_path / "figures", features=(feature,))
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize("command", ["plot", "paper-plot"])
def test_plot_existing_seven_goes_files_without_downloads_or_source_writes(tmp_path, monkeypatch, command):
    source, output = tmp_path / "existing", tmp_path / "figures"
    manifest = existing_release(source)
    assert len(manifest["metadata_columns"]) == 45
    before = source_snapshot(source)
    calls = capture_rendering(monkeypatch)
    monkeypatch.setattr(cli, "_collect", lambda *args: pytest.fail("Plotting must not recollect"))
    monkeypatch.setattr(cli, "_repair", lambda *args: pytest.fail("Plotting must not rebuild"))
    cli.main([command, "--dataset-dir", str(source), "--outdir", str(output)])
    assert [call[0] for call in calls] == (["profiles", "paper"] if command == "plot" else ["paper"])
    assert all(root == source and tuple(kwargs["features"]) == FEATURES for _, root, _, kwargs in calls)
    assert source_snapshot(source) == before


def test_plot_rejects_missing_p7_before_rendering(tmp_path, monkeypatch):
    source = tmp_path / "existing"
    existing_release(source)
    (source / "1998_2025_MEMSEP_dataset_with_P7_filled.csv").unlink()
    calls = capture_rendering(monkeypatch)
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        cli.main(["plot", "--dataset-dir", str(source), "--outdir", str(tmp_path / "figures")])
    assert not calls


def test_plot_rejects_metadata_misalignment_after_rehashed_tampering(tmp_path, monkeypatch):
    source = tmp_path / "existing"
    existing_release(source)
    path = source / "1998_2025_MEMSEP_dataset_with_P3_filled.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "event_type"] = 1
    frame.to_csv(path, index=False)
    refresh_digest(source, "P3")
    calls = capture_rendering(monkeypatch)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        cli.main(["plot", "--dataset-dir", str(source), "--features", "Xs", "P3", "--outdir", str(tmp_path / "figures")])
    assert not calls


def test_plot_rejects_misaligned_quality_sample_identifiers(tmp_path, monkeypatch):
    source = tmp_path / "existing"
    existing_release(source)
    path = source / "quality" / "P7_quality.csv"
    quality = pd.read_csv(path)
    quality.loc[0, "sample_id"] = "different-sample"
    quality.to_csv(path, index=False)
    refresh_digest(source, "P7", quality=True)
    calls = capture_rendering(monkeypatch)
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        cli.main(["plot", "--dataset-dir", str(source), "--features", "Xs", "P7", "--outdir", str(tmp_path / "figures")])
    assert not calls
