"""GOES CLI dispatch, validation and analysis use current release policies."""
import json
from pathlib import Path

import pytest
from sep_dataset import cli, repaired_builder, enhanced_builder, compatible_figures, paper_figures
from sep_dataset.temporal_overlap import OVERLAP_POLICY


def current_manifest():
    return {"workflow": repaired_builder.WORKFLOW, "metadata_columns": ["FlrOnset", "event_type"],
            "config": {"temporal_overlap_policy": OVERLAP_POLICY},
            "feature_files": [{"feature": feature} for feature in cli.PLOT_FEATURES]}


def test_default_analysis_commands_select_goes_release():
    parser = cli.build_parser()
    for command in ("validate", "plot", "paper-plot", "benchmark"):
        assert parser.parse_args([command]).dataset_dir == cli.FRESH_DATASET_DIR
    assert parser.parse_args(["repair"]).dataset_dir == cli.NATIVE_DIR
    assert tuple(cli.PLOT_FEATURES) == ("Xs", "Xl", "P3", "P4", "P5", "P6", "P7")


def test_repair_accepts_explicit_immutable_source_and_output(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_repair", lambda *args: calls.append(args))
    cli.main(["repair", "--dataset-dir", "unfiltered/native", "--outdir", "goes-release"])
    assert calls == [("unfiltered/native", "goes-release", None, None)]


@pytest.mark.parametrize("workflow,module,validator", [
    (repaired_builder.WORKFLOW, repaired_builder, "validate_repaired_dataset"),
    (enhanced_builder.NATIVE_WORKFLOW, enhanced_builder, "validate_enhanced_dataset"),
])
def test_validate_dispatches_to_current_source_or_release_validator(tmp_path, monkeypatch, workflow, module, validator):
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"workflow": workflow}))
    calls = []
    monkeypatch.setattr(module, validator, lambda root: calls.append(Path(root)) or {"valid": True})
    cli.main(["validate", "--dataset-dir", str(tmp_path)])
    assert calls == [tmp_path]


def test_old_ten_feature_release_is_not_reported_as_current(tmp_path):
    (tmp_path / "dataset_manifest.json").write_text('{"workflow":"repaired_ten_feature_release_v2"}')
    with pytest.raises(ValueError, match="not a current seven-feature GOES"):
        cli.main(["validate", "--dataset-dir", str(tmp_path)])


def test_plot_validates_then_renders_all_seven_goes_features(tmp_path, monkeypatch):
    source, output = tmp_path / "release", tmp_path / "figures"
    source.mkdir()
    (source / "dataset_manifest.json").write_text(json.dumps(current_manifest()))
    calls = []
    monkeypatch.setattr(cli, "_validate_release", lambda root, manifest: calls.append(("validate", Path(root))))
    monkeypatch.setattr(compatible_figures, "run_compatible_figures", lambda root, out, **kw: calls.append(("profiles", Path(root), Path(out), kw)))
    monkeypatch.setattr(paper_figures, "run_paper_figures", lambda root, out, **kw: calls.append(("paper", Path(root), Path(out), kw)))
    monkeypatch.setattr(cli, "_collect", lambda *args: pytest.fail("Plotting must not recollect"))
    cli.main(["plot", "--dataset-dir", str(source), "--outdir", str(output)])
    assert [call[0] for call in calls] == ["validate", "profiles", "paper"]
    assert calls[1][1:3] == (source, output)
    assert calls[2][1:3] == (source, output / "paper")
    assert calls[1][3]["bands"] == [5, 10, 30, 60, 100]
    assert all(tuple(call[3]["features"]) == cli.PLOT_FEATURES for call in calls[1:])


def test_solar_wind_metadata_cannot_enter_goes_analysis(tmp_path, monkeypatch):
    manifest = current_manifest()
    manifest["metadata_columns"].append("SW Velocity")
    monkeypatch.setattr(cli, "_validate_release", lambda *args: pytest.fail("Retired metadata must be rejected first"))
    with pytest.raises(ValueError, match="retired solar-wind metadata"):
        cli._validate_plot_inputs(tmp_path, manifest, cli.PLOT_FEATURES)
