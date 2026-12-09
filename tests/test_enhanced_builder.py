"""Native GOES acquisition preserves source files and checksums evidence on resume."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sep_dataset import enhanced_builder as eb
from sep_dataset.compatible_baseline import read_original_metadata
from sep_dataset.compatible_builder import _atomic_json, file_sha256
from sep_dataset.proton_calibration import BANK_SCHEMA, CalibrationError
from test_proton_calibration import fitted


@lru_cache(maxsize=1)
def _model():
    return fitted()[2]


class FakeNative:
    def __init__(self):
        self.days = []

    def native_range(self, start, stop):
        self.days.append(start.strftime("%Y-%m-%d"))
        index = pd.date_range(start, stop, freq="5min", inclusive="left")
        source = _model()["applicability"]["source_key"]
        frame = pd.DataFrame({key: value for key, value in source.items()}, index=index)
        for i, energy in enumerate(np.geomspace(1.4, 334, 13)):
            frame[f"native_flux_{i}"] = 0.01
            frame[f"native_energy_MeV_{i}"] = energy
        return frame


def fixture_legacy(root):
    root.mkdir()
    metadata = read_original_metadata().iloc[:3].copy().reset_index(drop=True)
    assert len(metadata.columns) == 45
    metadata["FlrOnset"] = ["1998-01-01 03:01:00", "2014-01-01 03:01:00", "2025-01-02 03:01:00"]
    metadata["event_type"] = [0, 1, 0]
    metadata["noaa_active_region"] = [8105, 11944, 13944]
    (root / "quality").mkdir()
    entries = []
    for feature in eb.LEGACY_FEATURES:
        values = np.ones((3, 288))
        masks = ["O" * 288 if feature in ("P3", "P7") else "U" * 288, "O" * 288, "O" * 288]
        if feature in ("P3", "P4", "P5", "P6", "P7"):
            values[2] = -9999
            values[2, 0] = 7.0
            masks[2] = "O" + "S" * 287
        frame = pd.concat([metadata, pd.DataFrame(values, columns=eb.feature_columns(feature))], axis=1)
        filename = f"1998_2025_MEMSEP_dataset_with_{feature}_filled.csv"
        frame.to_csv(root / filename, index=False)
        audits = [{"row_index": i, "sample_id": f"sample-{i}", "origin": "baseline_frozen" if i == 0 else "extension",
                   "point_status": mask, "causality_mask": "0" * 288, "source_era": "legacy", "unavailable_channel": "S" in mask,
                   **eb._counts(mask)} for i, mask in enumerate(masks)]
        qpath = root / "quality" / f"{feature}_quality.csv"
        pd.DataFrame(audits).to_csv(qpath, index=False)
        entries.append({"feature": feature, "filename": filename, "sha256": file_sha256(root / filename),
                        "quality_sha256": file_sha256(qpath),
                        "source_records": [{"feature": feature, "dataset": "fixture_goes_archive", "sha256": "a" * 64}],
                        **({"historical_collection": {"raw_source_sha256": "b" * 64, "coverage": "1998–2013", "feature": feature}}
                           if feature in ("P3", "P7") else {})})
    manifest = {"config": {"end_date_inclusive": "2025-12-31"}, "metadata_columns": list(metadata.columns),
                "total_rows_per_feature": len(metadata), "feature_files": entries, "created_utc": "original"}
    _atomic_json(root / "dataset_manifest.json", manifest)
    return metadata, entries


def bank_file(tmp_path):
    path = tmp_path / "bank.json"
    path.write_text(json.dumps({"schema": BANK_SCHEMA, "artifacts": [_model()]}))
    return path


def acquire(root, output, store, tmp_path):
    return eb.enhance_dataset(root, outdir=output, verify_legacy=False,
                              sgps_store=store, calibration_bank=bank_file(tmp_path))


def test_native_acquisition_preserves_seven_sources_and_45_metadata(tmp_path):
    root, output = tmp_path / "compatible", tmp_path / "native"
    metadata, entries = fixture_legacy(root)
    before = {str(p.relative_to(root)): file_sha256(p) for p in root.rglob("*") if p.is_file()}
    store = FakeNative()
    result = acquire(root, output, store, tmp_path)
    assert result["workflow"] == eb.NATIVE_WORKFLOW
    assert [entry["feature"] for entry in result["feature_files"]] == list(eb.LEGACY_FEATURES)
    assert len(result["feature_files"]) == 7
    for supplied, native in zip(entries, result["feature_files"]):
        assert native["source_records"] == supplied["source_records"]
        if "historical_collection" in supplied:
            assert native["historical_collection"] == supplied["historical_collection"]
    assert store.days == ["2025-01-01", "2025-01-02"]
    for entry in entries:
        path = output / entry["filename"]
        assert file_sha256(path) == entry["sha256"]
        frame = pd.read_csv(path, float_precision="round_trip")
        assert frame.shape == (3, 333)
        pd.testing.assert_frame_equal(frame.iloc[:, :45], metadata, check_dtype=False, check_exact=True)
    assert before == {str(p.relative_to(root)): file_sha256(p) for p in root.rglob("*") if p.is_file()}
    assert len(pd.read_csv(output / "continuation_audit" / "native_sgps_2025-01.csv.gz")) == 576
    assert eb.validate_enhanced_dataset(output)["feature_files"] == 7


def test_native_resume_ignores_only_manifest_timestamp_and_reuses_native_days(tmp_path):
    root, output = tmp_path / "compatible", tmp_path / "native"
    fixture_legacy(root)
    store = FakeNative()
    acquire(root, output, store, tmp_path)
    before = file_sha256(output / "dataset_manifest.json")
    path = root / "dataset_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["created_utc"] = "updated timestamp; identical observations"
    _atomic_json(path, manifest)
    acquire(root, output, store, tmp_path)
    assert store.days == ["2025-01-01", "2025-01-02"]
    assert file_sha256(output / "dataset_manifest.json") == before


def test_missing_native_evidence_is_rejected_and_reacquired_on_resume(tmp_path):
    root, output = tmp_path / "compatible", tmp_path / "native"
    fixture_legacy(root)
    store = FakeNative()
    acquire(root, output, store, tmp_path)
    audit = output / "continuation_audit" / "native_sgps_2025-01.csv.gz"
    audit.unlink()
    with pytest.raises(ValueError, match="source audit"):
        eb.validate_enhanced_dataset(output)
    acquire(root, output, store, tmp_path)
    assert store.days == ["2025-01-01", "2025-01-02"] * 2
    assert eb.validate_enhanced_dataset(output)["valid"]


def test_native_validator_detects_changed_output_measurements(tmp_path):
    root, output = tmp_path / "compatible", tmp_path / "native"
    _, entries = fixture_legacy(root)
    acquire(root, output, FakeNative(), tmp_path)
    path = output / entries[0]["filename"]
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(path.read_bytes() + b"\n")
    replacement.replace(path)  # Break a source-sharing link before deliberate corruption.
    with pytest.raises(ValueError, match="checksum"):
        eb.validate_enhanced_dataset(output)
    assert file_sha256(root / entries[0]["filename"]) == entries[0]["sha256"]


def test_refuse_to_overwrite_source_directory(tmp_path):
    root = tmp_path / "compatible"
    fixture_legacy(root)
    with pytest.raises(ValueError, match="own directory"):
        eb.enhance_dataset(root, outdir=root)


@pytest.mark.parametrize("options", [{"magnetic_store": object()}, {"magnetic_csv": "retired.csv"}, {"native_ten_only": False}])
def test_retired_research_routes_cannot_collect_magnetic_features(tmp_path, options):
    with pytest.raises(ValueError, match="retired"):
        eb.enhance_dataset(tmp_path / "source", outdir=tmp_path / "native", **options)
    assert not (tmp_path / "native").exists()


def test_calibration_preflight_fails_before_any_native_download(tmp_path):
    root, output = tmp_path / "compatible", tmp_path / "native"
    fixture_legacy(root)
    bank = tmp_path / "invalid-bank.json"
    bank.write_text('{"schema":"invalid","artifacts":[]}')
    store = FakeNative()
    with pytest.raises(CalibrationError):
        eb.enhance_dataset(root, outdir=output, sgps_store=store,
                           verify_legacy=False, calibration_bank=bank)
    assert store.days == []


def test_changed_source_provenance_invalidates_native_resume(tmp_path):
    root, output = tmp_path / "compatible", tmp_path / "native"
    fixture_legacy(root)
    store = FakeNative()
    acquire(root, output, store, tmp_path)
    path = root / "dataset_manifest.json"
    manifest = json.loads(path.read_text())
    entry = next(entry for entry in manifest["feature_files"] if entry["feature"] == "P3")
    entry["historical_collection"]["raw_source_sha256"] = "c" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="another configuration/input"):
        acquire(root, output, store, tmp_path)
    assert store.days == ["2025-01-01", "2025-01-02"]


def test_seven_feature_native_to_repaired_pipeline_preserves_provenance_and_sources(tmp_path):
    from sep_dataset import repaired_builder as rb
    from test_repaired_builder import Adapter

    root, native, output = tmp_path / "compatible", tmp_path / "native", tmp_path / "release"
    metadata, supplied = fixture_legacy(root)
    acquired = acquire(root, native, FakeNative(), tmp_path)
    before = {str(p.relative_to(native)): file_sha256(p) for p in native.rglob("*") if p.is_file()}
    release = rb.repair_dataset(native, outdir=output, source_adapter=Adapter(native, _model()))
    assert release["total_rows_per_feature"] == 2  # Sparse modern rows fail the support gate.
    assert release["excluded_rows"] == 1
    assert rb.validate_repaired_dataset(output)["valid"]
    assert before == {str(p.relative_to(native)): file_sha256(p) for p in native.rglob("*") if p.is_file()}
    for original, exported in zip(supplied, release["feature_files"]):
        assert original["feature"] == exported["feature"]
        assert exported["source_records"] == original["source_records"]
        if "historical_collection" in original:
            assert exported["historical_collection"] == original["historical_collection"]
        frame = pd.read_csv(output / exported["filename"], float_precision="round_trip")
        assert frame.shape == (2, 333)
        pd.testing.assert_frame_equal(frame.iloc[:, :45], metadata.iloc[:2], check_dtype=False, check_exact=True)
        values = frame[eb.feature_columns(exported["feature"])].to_numpy()
        assert np.isfinite(values).all() and not (values == -9999).any()
