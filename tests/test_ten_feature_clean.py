"""The seven-feature sample set is selected using GOES measurements alone."""
import json

import numpy as np
import pandas as pd
import pytest

from sep_dataset import cleaned_builder as cb
from test_cleaned_builder import FEATURES, columns, digest, fixture_enhanced, read_feature, read_quality


def snapshot(root):
    return {str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()}


def test_goes_cohort_globally_drops_unavailable_xray_and_proton_rows(tmp_path):
    source, output = tmp_path / "native", tmp_path / "cleaned_goes"
    metadata = fixture_enhanced(source, missing_rows={"Xs": [1]})
    before = snapshot(source)
    result = cb.clean_dataset(source, outdir=output)
    assert result["workflow"] == cb.WORKFLOW
    assert result["source_total_rows"] == 4
    assert result["total_rows_per_feature"] == result["excluded_rows"] == 2
    assert cb.validate_cleaned_dataset(output)["feature_files"] == 7
    assert len(list(output.glob("*_filled.csv"))) == 7
    assert [entry["feature"] for entry in result["feature_files"]] == list(FEATURES)
    for feature in FEATURES:
        frame, quality = read_feature(output, feature), read_quality(output, feature)
        assert frame.shape == (2, 333)
        pd.testing.assert_frame_equal(frame.iloc[:, :45], metadata.iloc[[0, 3]].reset_index(drop=True), check_dtype=False)
        assert np.isfinite(frame[columns(feature)].to_numpy()).all()
        assert not frame[columns(feature)].eq(-9999).any(axis=None)
        assert quality.sample_id.tolist() == ["flare-0", "flare-3"]
        assert quality.source_row_index.tolist() == [0, 3]
        assert quality.missing_points_after.eq(0).all()
    exclusions = pd.read_csv(output / "exclusions.csv").set_index("sample_id")
    assert exclusions.loc["flare-1", "empty_Xs"]
    assert exclusions.loc["flare-2", "empty_P7"]
    assert set(column for column in exclusions if column.startswith("empty_")) == {"empty_features", *(f"empty_{f}" for f in FEATURES)}
    assert snapshot(source) == before


@pytest.mark.parametrize("alter", ["checksum", "features", "mask"])
def test_goes_validator_detects_corruption(tmp_path, alter):
    source, output = tmp_path / "native", tmp_path / "cleaned"
    fixture_enhanced(source)
    cb.clean_dataset(source, outdir=output)
    if alter == "checksum":
        path = output / "1998_2025_MEMSEP_dataset_with_P3_filled.csv"
        path.write_text(path.read_text() + "\n")
    elif alter == "features":
        path = output / "dataset_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["feature_files"][-1]["feature"] = "F"
        path.write_text(json.dumps(manifest))
    else:
        path = output / "quality" / "P7_quality.csv"
        quality = pd.read_csv(path, dtype={"point_status": str})
        quality.loc[0, "point_status"] = "O" * 287
        quality.to_csv(path, index=False)
        manifest_path = output / "dataset_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["feature_files"][-1]["quality_sha256"] = digest(path)
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, AssertionError)):
        cb.validate_cleaned_dataset(output)


def test_filtered_source_cannot_recover_previously_excluded_rows(tmp_path):
    source, cleaned, output = tmp_path / "native", tmp_path / "filtered", tmp_path / "second"
    fixture_enhanced(source)
    cb.clean_dataset(source, outdir=cleaned)
    before = snapshot(cleaned)
    with pytest.raises(ValueError, match="already cleaned|cannot be recovered"):
        cb.clean_dataset(cleaned, outdir=output)
    assert snapshot(cleaned) == before
    assert not (output / "dataset_manifest.json").exists()


def test_mixed_omni_outputs_are_rejected_without_deleting_user_files(tmp_path):
    source, output = tmp_path / "native", tmp_path / "cleaned"
    fixture_enhanced(source)
    cb.clean_dataset(source, outdir=output)
    unrelated = output / "1998_2025_MEMSEP_dataset_with_F_filled.csv"
    unrelated.write_text("user-owned old OMNI data\n")
    before = snapshot(output)
    with pytest.raises(ValueError, match="other feature files"):
        cb.clean_dataset(source, outdir=output)
    assert snapshot(output) == before


@pytest.mark.parametrize("features", [("Xs", "Xl", "P4", "P5", "P6"), ("F",), tuple(reversed(FEATURES))])
def test_partial_or_retired_feature_cohorts_are_not_declared_seven_feature_releases(tmp_path, features):
    with pytest.raises(ValueError, match="seven GOES"):
        cb.clean_dataset(tmp_path / "source", outdir=tmp_path / "out", features=features)
    assert not (tmp_path / "out").exists()


def test_omni_source_manifest_entries_are_not_silently_accepted(tmp_path):
    source, output = tmp_path / "native", tmp_path / "cleaned"
    fixture_enhanced(source)
    path = source / "dataset_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["feature_files"].append({"feature": "F", "filename": "not-a-goes-feature.csv"})
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="seven GOES features exactly once"):
        cb.clean_dataset(source, outdir=output)
    assert not output.exists()
