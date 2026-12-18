"""Manuscript output must follow the uniform release, not stale counts."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_manuscript", ROOT / "scripts" / "build_manuscript.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_previous_release_cannot_supply_uniform_counts():
    with pytest.raises(ValueError, match="full-period"):
        module._require_uniform({"workflow": "repaired_goes_feature_release_v1",
            "status": "complete_repaired_gap_free_derivative", "config": {}})


def test_proof_preserves_all_negative_r2_records(tmp_path):
    result = module.main(["--proof", "--outdir", str(tmp_path)])
    assert result["negative_r2_values_retained"] is True
    assert result["classification_results_included"] is False
    independent = ROOT / "calibration" / "independent_validation" / "independent_pooled_metrics.csv"
    assert module.sha256(independent) == module.sha256(tmp_path / "supplementary" / independent.name)
    metrics = pd.read_csv(tmp_path / "supplementary" / independent.name)
    quiet = metrics.loc[metrics.regime.eq("quiet") & metrics.source_detector.eq("SGPS-X physical west")]
    text = (tmp_path / "calibration_table.tex").read_text()
    p3_bias = quiet.loc[quiet.feature.eq("P3"), "median_relative_bias"].iloc[0]
    assert "P3" in text and "P7" in text and f"{100*p3_bias:.2f}" in text
    baseline = ROOT / "calibration" / "baseline_independent_validation" / "independent_pooled_metrics.csv"
    if baseline.is_file():
        copied = tmp_path / "supplementary" / "baseline_independent_validation" / baseline.name
        assert module.sha256(baseline) == module.sha256(copied)
        original = pd.read_csv(copied)
        original = original.loc[original.regime.eq("quiet") & original.source_detector.eq("SGPS-X physical west")]
        assert original.r2.lt(0).all()
    assert (tmp_path / "release_results.tex").read_text().count("releaseverifiedfalse") == 1


def test_actual_counts_and_examples_are_computed_from_inputs(tmp_path):
    dataset, output = tmp_path / "dataset", tmp_path / "paper"
    dataset.mkdir()
    output.mkdir()
    module.calibration_table(output)
    metadata = pd.DataFrame({"FlrOnset": ["2008-01-01", "2009-01-01", "2014-01-01", "2020-01-01"],
                             "event_type": [0, 1, 0, 1],
                             **{"sep_peak_" + str(i): [0, 6, 0, 11] for i in range(1, 6)}})
    entries = []
    (dataset / "quality").mkdir()
    for feature in module.FEATURES:
        name = feature + ".csv"
        values = pd.DataFrame(np.ones((4, 288)), columns=[f"{feature}_{i}" for i in range(288, 0, -1)])
        pd.concat([metadata, values], axis=1).to_csv(dataset / name, index=False)
        pd.DataFrame({"point_status": ["O"*288]*4}).to_csv(dataset / "quality" / (feature + "_quality.csv"), index=False)
        entries.append({"feature": feature, "filename": name})
    manifest = {"feature_files": entries, "metadata_columns": metadata.columns.tolist(),
                "total_rows_per_feature": 4, "source_total_rows": 5, "excluded_rows": 1}
    import json
    (dataset / "dataset_manifest.json").write_text(json.dumps(manifest))
    (dataset / "uniform_candidate_report.json").write_text(json.dumps({"candidate_counts_by_year": {"2008": 2, "2009": 1}}))
    pd.DataFrame({"FlrOnset": metadata.FlrOnset, "uniform_row_index": range(4)}).to_csv(dataset / "uniform_label_audit.csv", index=False)
    (dataset / "uniform_label_report.json").write_text(json.dumps({"periods": []}))
    pd.DataFrame({"feature": ["P6"], "year": [2008], "added_source_points": [288]}).to_csv(dataset / "source_recovery_by_year.csv", index=False)
    result = module.release_content(dataset, output, manifest)
    assert result["rows_per_feature"] == 4 and result["SEP"] == result["NSEP"] == 2
    assert result["examples"] == [3, 2]
    text = (output / "release_results.tex").read_text()
    assert "4 flare samples" in text and "28,938" not in text
    assert "releaseverifiedtrue" in text
    table = (output / "coverage_recovery_table.tex").read_text()
    assert r"2008 & 2 & 1 & 0 & 1" in table
    annual = pd.read_csv(output / "annual_sample_counts.csv")
    assert annual.SEP.sum() == annual.NSEP.sum() == 2
    assert all((output / "figures" / name).is_file() for name in ["figure_02_examples.pdf", "figure_03_annual_counts.pdf", "figure_04_value_categories.pdf"])


def test_output_cannot_modify_dataset_folder(tmp_path):
    with pytest.raises(ValueError, match="immutable dataset"):
        module.main(["--dataset-dir", str(tmp_path), "--outdir", str(tmp_path)])
    assert not (tmp_path / "SEPFLOW.tex").exists()
