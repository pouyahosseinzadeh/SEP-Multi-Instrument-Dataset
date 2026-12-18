"""Proton repair must replace old estimates only with tracked calibrated sources."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sep_dataset import repair_sources as rs
from sep_dataset.compatible_builder import window_index, file_sha256
from sep_dataset.proton_calibration import BANK_SCHEMA
from test_cleaned_builder import fixture_enhanced, read_feature
from test_proton_calibration import fitted


def setup_adapter(tmp_path, monkeypatch, *, unsupported=False, checksum=True):
    root = tmp_path/"enhanced"
    fixture_enhanced(root)
    source = read_feature(root, "P4")
    native, _, artifact = fitted()
    bank = tmp_path/"bank.json"
    bank.write_text(json.dumps({"schema": BANK_SCHEMA, "artifacts": [artifact]}))
    mask = tmp_path/"mask.gz"
    mask.write_bytes(b"availability-fixture")
    monkeypatch.setattr(rs, "load_mask_bundle", lambda path: {"bundle_sha256": file_sha256(mask)})
    monkeypatch.setattr(rs, "apply_historical_masks", lambda frame, q, f, bundle: (frame.copy(), q.copy(), {"feature": f, "status": "fixture"}))
    directory = root/"continuation_audit"
    directory.mkdir()
    original = json.loads((root/"dataset_manifest.json").read_text())
    original["config"]["calibration_bank_sha256"] = file_sha256(bank)
    for row in (2, 3):
        onset = source.FlrOnset.iloc[row]
        grid = window_index(onset)
        # One quality-valid measured spectral profile repeated as a test input.
        frame = pd.concat([native.iloc[[1]].copy() for _ in grid], ignore_index=True)
        frame.index = grid
        if unsupported and row == 2:
            frame["source_satellite"] = "GOES-18"
        path = directory/("native_sgps_"+pd.Timestamp(onset).strftime("%Y-%m")+".csv")
        frame.to_csv(path, index_label="Time")
        if checksum:
            original["feature_files"][0]["audit_files_sha256"][str(path.relative_to(root))] = file_sha256(path)
    adapter = rs.RepairAdapter(root, original, bank, mask, cache_dir=tmp_path/"cache")
    return root, original, adapter, artifact


@pytest.mark.parametrize("feature", ("P3", "P4", "P5", "P6", "P7"))
def test_old_finite_proton_estimates_are_recomputed_with_validated_response(tmp_path, monkeypatch, feature):
    root, manifest, adapter, _ = setup_adapter(tmp_path, monkeypatch)
    entry = next(e for e in manifest["feature_files"] if e["feature"] == feature)
    before = file_sha256(root/entry["filename"])
    old = read_feature(root, feature)
    frame, q = adapter.read_feature(entry, manifest["metadata_columns"], 4)
    cols = [f"{feature}_{i}" for i in range(288, 0, -1)]
    np.testing.assert_array_equal(frame.loc[0, cols], old.loc[0, cols])
    assert not np.array_equal(frame.loc[2, cols], old.loc[2, cols])
    assert (frame.loc[2, cols].astype(float) > 0).all()
    assert q.point_status.iloc[2] == "D"*288
    assert json.loads(q.calibration_ids.iloc[2])
    assert json.loads(q.source_calibration_keys.iloc[2])
    assert set(adapter.reports["proton_calibration_report"]["processed_native_keys"]).issubset(adapter.validated_keys)
    assert file_sha256(root/entry["filename"]) == before
    adapter.verify_sources()


def test_unsupported_native_source_quarantines_whole_window_without_other_satellite_model(tmp_path, monkeypatch):
    _, manifest, adapter, _ = setup_adapter(tmp_path, monkeypatch, unsupported=True)
    entry = next(e for e in manifest["feature_files"] if e["feature"] == "P4")
    frame, q = adapter.read_feature(entry, manifest["metadata_columns"], 4)
    assert frame.loc[2, [f"P4_{i}" for i in range(288, 0, -1)]].eq(-9999).all()
    assert q.point_status.iloc[2] == "G"*288
    assert q.unsupported_calibration_row.iloc[2]
    assert adapter.reports["proton_calibration_report"]["unsupported_rows_excluded"] == 1
    assert not q.unsupported_calibration_row.iloc[3]


def test_untracked_or_modified_native_audit_cannot_be_used(tmp_path, monkeypatch):
    _, _, adapter, _ = setup_adapter(tmp_path, monkeypatch, checksum=False)
    with pytest.raises(ValueError, match="no checksum"):
        adapter._month("2025-01")


def test_native_audit_modified_after_adapter_construction_is_rejected(tmp_path, monkeypatch):
    _, _, adapter, _ = setup_adapter(tmp_path, monkeypatch)
    path = adapter.native_paths["native_sgps_2025-01.csv"]
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError, match="checksum"):
        adapter._month("2025-01")


def test_calibrated_cache_is_reused_only_with_exact_source_and_bank(tmp_path, monkeypatch):
    _, _, adapter, _ = setup_adapter(tmp_path, monkeypatch)
    expected = adapter._month("2025-01").copy()
    adapter.memory.clear()
    monkeypatch.setattr(rs, "apply_calibration_bank", lambda *a, **k: pytest.fail("Valid cached mapping should not be recomputed"))
    actual = adapter._month("2025-01")
    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_names=False)


def test_explicit_scientific_recalibration_reuses_raw_audits_not_old_estimates(tmp_path, monkeypatch):
    root, original, previous, _ = setup_adapter(tmp_path, monkeypatch)
    original["workflow"] = rs.NATIVE_WORKFLOW
    original["config"]["calibration_bank_sha256"] = "old-bank-digest"
    with pytest.raises(ValueError, match="same validated calibration bank"):
        rs.RepairAdapter(root, original, previous.bank_path, previous.mask_path)
    adapter = rs.RepairAdapter(root, original, previous.bank_path, previous.mask_path,
                              allow_calibration_change=True, cache_dir=tmp_path / "new-cache")
    assert adapter.config["acquisition_calibration_bank_sha256"] == "old-bank-digest"
    assert adapter.config["calibration_bank_sha256"] == file_sha256(previous.bank_path)
    entry = next(e for e in original["feature_files"] if e["feature"] == "P3")
    frame, quality = adapter.read_feature(entry, original["metadata_columns"], 4)
    assert quality.point_status.iloc[2] == "D" * 288
    assert not np.array_equal(frame.loc[2, [f"P3_{i}" for i in range(288, 0, -1)]],
                              read_feature(root, "P3").loc[2, [f"P3_{i}" for i in range(288, 0, -1)]])
    adapter.verify_sources()


def _register_overlapping_native(adapter, *, field=None, value=None):
    first = adapter.native_paths[adapter.native_months["2025-01"]]
    raw = pd.read_csv(first, float_precision="round_trip")
    # Monthly union schemas may include optional columns absent from the
    # other audit. Missing values on both sides are equivalent padding.
    raw["native_optional_padding"] = np.nan
    if field is not None:
        raw.loc[0, field] = value(raw.loc[0, field]) if callable(value) else value
    path = first.parent / "native_sgps_2025-02.csv"
    raw.to_csv(path, index=False)
    adapter.native_months["2025-02"] = path.name
    adapter.native_paths[path.name] = path
    adapter.native_hashes[path.name] = file_sha256(path)
    adapter.expected_hashes["continuation_audit/" + path.name] = file_sha256(path)
    return first, path, pd.DatetimeIndex(pd.to_datetime(raw.Time, utc=True))


def test_identical_native_overlap_is_verified_without_source_mutation_or_repeated_reads(tmp_path, monkeypatch):
    _, _, adapter, _ = setup_adapter(tmp_path, monkeypatch)
    first, second, index = _register_overlapping_native(adapter)
    before = [file_sha256(p) for p in (first, second)]
    reads, original_read = [], pd.read_csv
    def read(path, *args, **kwargs):
        reads.append(Path(path))
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(rs.pd, "read_csv", read)
    adapter.assert_native_overlap("2025-01", "2025-02", index)
    adapter.assert_native_overlap("2025-01", "2025-02", index[-5:])
    assert reads == [first, second]
    assert len(adapter.native_memory) == 2
    assert [file_sha256(p) for p in (first, second)] == before
    adapter.verify_sources()


@pytest.mark.parametrize("field,value", [
    ("native_flux_0", lambda value: np.nextafter(value, np.inf)),
    ("native_energy_MeV_0", lambda value: np.nextafter(value, np.inf)),
    ("source_satellite", "GOES-18"), ("native_optional_padding", 0.)])
def test_native_overlap_rejects_any_changed_observation_or_identity(tmp_path, monkeypatch, field, value):
    _, _, adapter, _ = setup_adapter(tmp_path, monkeypatch)
    _, _, index = _register_overlapping_native(adapter, field=field, value=value)
    with pytest.raises(ValueError, match="Conflicting native SGPS observations.*" + field):
        adapter.assert_native_overlap("2025-01", "2025-02", index)


def test_native_overlap_keeps_input_duplicate_and_checksum_guards(tmp_path, monkeypatch):
    _, _, adapter, _ = setup_adapter(tmp_path, monkeypatch)
    _, second, index = _register_overlapping_native(adapter)
    second.write_bytes(second.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        adapter.assert_native_overlap("2025-01", "2025-02", index)


def test_repeated_timestamp_within_one_native_audit_is_still_rejected(tmp_path, monkeypatch):
    _, _, adapter, _ = setup_adapter(tmp_path, monkeypatch)
    _, second, index = _register_overlapping_native(adapter)
    raw = pd.read_csv(second, float_precision="round_trip")
    pd.concat([raw, raw.iloc[[0]]], ignore_index=True).to_csv(second, index=False)
    adapter.native_hashes[second.name] = file_sha256(second)
    adapter.expected_hashes["continuation_audit/" + second.name] = file_sha256(second)
    with pytest.raises(ValueError, match="timestamps are not unique"):
        adapter.assert_native_overlap("2025-01", "2025-02", index)


def test_onset_month_acquisition_overlap_merges_with_real_calibration_and_cache(tmp_path, monkeypatch):
    from sep_dataset.enhanced_builder import _acquire_native_months
    from sep_dataset.science_adapter import ScienceAdapter
    root, original, old_adapter, _ = setup_adapter(tmp_path, monkeypatch)
    previous = old_adapter.native_paths[old_adapter.native_months["2025-01"]]
    profile = pd.read_csv(previous, float_precision="round_trip").drop(columns="Time").iloc[[0]]
    # Replace this fixture's two monthly audits with actual acquisition output.
    for path in old_adapter.native_paths.values():
        path.unlink()
    class Store:
        def native_range(self, start, stop):
            grid = pd.date_range(start, stop, freq="5min", inclusive="left")
            frame = pd.concat([profile] * len(grid), ignore_index=True)
            frame.index = grid
            return frame
    samples = pd.DataFrame({"FlrOnset": ["2025-01-31 12:00:00", "2025-02-01 12:00:00"]})
    evidence = _acquire_native_months(samples, root, Store())
    original["feature_files"][0]["audit_files_sha256"].update(evidence)
    base = rs.RepairAdapter(root, original, old_adapter.bank_path, old_adapter.mask_path,
                            cache_dir=tmp_path / "overlap_cache")
    adapter = object.__new__(ScienceAdapter)
    adapter.base, adapter.native_overlap_records = base, {}
    onset = pd.Timestamp("2025-02-01 12:00:00", tz="UTC")
    grid = window_index(onset)
    before = {name: file_sha256(path) for name, path in base.native_paths.items()}
    result = adapter._native_window(grid, onset)
    assert result.index.equals(grid) and result.index.is_unique
    assert len(result) == 288 and result.P4.notna().all()
    assert result.P4_calibration_status.eq("validated_legacy_equivalent_estimate").all()
    record = adapter.native_overlap_records[("2025-02", "2025-01")]
    assert record["raw_verified"] and len(record["timestamps"]) == 144
    base.memory.clear(); base.native_memory.clear()
    monkeypatch.setattr(rs, "apply_calibration_bank", lambda *a, **k: pytest.fail("Reuse existing response caches"))
    resumed = adapter._native_window(grid, onset)
    pd.testing.assert_frame_equal(result, resumed, check_exact=True)
    assert {name: file_sha256(path) for name, path in base.native_paths.items()} == before
    base.verify_sources()
