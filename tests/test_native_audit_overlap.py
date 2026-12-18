"""Monthly audit overlaps must preserve observations and source identities."""
import json

import numpy as np
import pandas as pd
import pytest

from sep_dataset.compatible_builder import window_index
from sep_dataset.enhanced_builder import feature_columns
from test_science_adapter import fixture


KEY = json.dumps({"source_product": "NOAA_SGPS_fixture", "source_satellite": "GOES-16"})


def _frame(low, high):
    index = pd.date_range(low, high, freq="5min", inclusive="left", tz="UTC")
    return pd.DataFrame({"P4": (np.arange(len(index)) +
        int((index[0] - pd.Timestamp("2021-01-30", tz="UTC")).total_seconds() / 300)) / 1000.,
        "P4_calibration_status": "validated", "source_calibration_key": KEY,
        "calibration_id": "bank-fixture", "calibration_reference_kind": "calibrated_reference_bridge"}, index=index)


def _setup(tmp_path, monkeypatch, onset="2021-02-01 01:00:00"):
    metadata = pd.DataFrame({"FlrOnset": [onset], "event_type": [1], "noaa_active_region": [10001.]})
    adapter, base, _ = fixture(tmp_path, monkeypatch, new=metadata)
    # Acquisition filenames group by flare-onset month. February therefore
    # contains January 31 as well, rather than a disjoint calendar partition.
    frames = {"2021-01": _frame("2021-01-30", "2021-02-01"),
              "2021-02": _frame("2021-01-31", "2021-02-02")}
    base.native_months = {month: "native_sgps_" + month + ".csv.gz" for month in frames}
    calls = []
    def month(value):
        calls.append(value)
        return frames[value]
    base._month = month
    stamp = pd.Timestamp(onset, tz="UTC")
    return adapter, base, frames, calls, window_index(stamp), stamp


def test_identical_shared_day_is_merged_without_changing_values_or_provenance(tmp_path, monkeypatch):
    adapter, _, frames, calls, grid, _ = _setup(tmp_path, monkeypatch)
    snapshots = {month: frame.copy(deep=True) for month, frame in frames.items()}
    expected = frames["2021-02"].reindex(grid).P4.to_numpy()
    frame, quality = adapter.read_feature({"feature": "P4"}, adapter.columns, 1)
    np.testing.assert_array_equal(frame[feature_columns("P4")].to_numpy()[0], expected)
    assert quality.point_status.iloc[0] == "D" * 288
    assert json.loads(quality.source_calibration_keys.iloc[0]) == [KEY]
    assert json.loads(quality.calibration_ids.iloc[0]) == ["bank-fixture"]
    assert calls == ["2021-02", "2021-01"]
    record = adapter.native_overlap_records[("2021-02", "2021-01")]
    assert len(record["timestamps"]) == 276 and record["raw_verified"] is False
    for month in frames:
        pd.testing.assert_frame_equal(frames[month], snapshots[month], check_exact=True)


@pytest.mark.parametrize("field,value", [("P4", 999.), ("P4", np.nan),
    ("P4_calibration_status", "unsupported_source"), ("calibration_id", "different-bank"),
    ("source_calibration_key", "different-source"), ("calibration_reference_kind", "different-reference")])
def test_overlapping_response_or_identity_conflicts_are_rejected(tmp_path, monkeypatch, field, value):
    adapter, _, frames, _, grid, onset = _setup(tmp_path, monkeypatch)
    frames["2021-01"].loc[grid[20], field] = value
    with pytest.raises(ValueError, match="Conflicting SGPS audit overlap") as error:
        adapter._native_window(grid, onset)
    assert field in str(error.value) and grid[20].isoformat() in str(error.value)


def test_midnight_window_uses_onset_audit_without_requiring_previous_month(tmp_path, monkeypatch):
    adapter, base, frames, calls, grid, _ = _setup(tmp_path, monkeypatch, onset="2021-02-01 00:00:00")
    base.native_months = {"2021-02": "native_sgps_2021-02.csv.gz"}
    expected = frames["2021-02"].reindex(grid).P4.to_numpy()
    frame, quality = adapter.read_feature({"feature": "P4"}, adapter.columns, 1)
    assert calls == ["2021-02"] and quality.point_status.iloc[0] == "D" * 288
    np.testing.assert_array_equal(frame[feature_columns("P4")].to_numpy()[0], expected)


def test_conflicts_outside_the_requested_window_are_not_used(tmp_path, monkeypatch):
    adapter, _, frames, _, grid, onset = _setup(tmp_path, monkeypatch)
    frames["2021-02"] = _frame("2021-01-30", "2021-02-02")
    outside = pd.Timestamp("2021-01-30T12:00:00Z")
    frames["2021-01"].loc[outside, "P4"] = 999.
    frames["2021-01"].loc[outside, "calibration_id"] = "different-outside-bank"
    result = adapter._native_window(grid, onset)
    assert outside not in result.index and not result.index.has_duplicates
    pd.testing.assert_series_equal(result.P4, frames["2021-02"].reindex(grid).P4, check_exact=True)


def test_cached_missing_provenance_and_fresh_empty_strings_are_equivalent(tmp_path, monkeypatch):
    adapter, _, frames, _, grid, onset = _setup(tmp_path, monkeypatch)
    shared = grid[20]
    for month in frames:
        frames[month].loc[shared, "P4"] = np.nan
        frames[month].loc[shared, "P4_calibration_status"] = "missing_or_invalid_native_spectrum"
        for field in ("calibration_id", "source_calibration_key", "calibration_reference_kind"):
            frames[month].loc[shared, field] = "" if month == "2021-02" else np.nan
    result = adapter._native_window(grid, onset)
    assert np.isnan(result.loc[shared, "P4"])
    assert result.loc[shared, "calibration_id"] == ""
    assert result.loc[shared, "source_calibration_key"] == ""
    assert len(result) == 288 and result.index.is_unique


@pytest.mark.parametrize("raw_verified", [False, True])
def test_derived_roundoff_requires_native_verification_and_keeps_onset_value(tmp_path, monkeypatch, raw_verified):
    adapter, base, frames, _, grid, onset = _setup(tmp_path, monkeypatch)
    shared = grid[20]
    expected = frames["2021-02"].loc[shared, "P4"]
    frames["2021-01"].loc[shared, "P4"] = np.nextafter(expected, np.inf)
    proofs = []
    if raw_verified:
        def assert_native_overlap(first, second, index):
            proofs.append((first, second, index.copy()))
        base.assert_native_overlap = assert_native_overlap
        result = adapter._native_window(grid, onset)
        assert result.loc[shared, "P4"] == expected
        assert len(proofs) == 1 and proofs[0][:2] == ("2021-02", "2021-01")
        assert shared in proofs[0][2]
        assert adapter.native_overlap_records[("2021-02", "2021-01")]["raw_verified"] is True
    else:
        with pytest.raises(ValueError, match="Conflicting SGPS audit overlap"):
            adapter._native_window(grid, onset)


def test_material_derived_difference_is_rejected_even_with_native_proof(tmp_path, monkeypatch):
    adapter, base, frames, _, grid, onset = _setup(tmp_path, monkeypatch)
    base.assert_native_overlap = lambda first, second, index: None
    frames["2021-01"].loc[grid[20], "P4"] *= 1.01
    with pytest.raises(ValueError, match="Conflicting SGPS audit overlap"):
        adapter._native_window(grid, onset)


def test_native_conflict_cannot_hide_behind_equal_derived_values(tmp_path, monkeypatch):
    adapter, base, _, _, grid, onset = _setup(tmp_path, monkeypatch)
    def conflicting_native(first, second, index):
        raise ValueError("Conflicting native SGPS observations")
    base.assert_native_overlap = conflicting_native
    with pytest.raises(ValueError, match="Conflicting native SGPS observations"):
        adapter._native_window(grid, onset)


def test_duplicates_inside_one_audit_still_fail(tmp_path, monkeypatch):
    adapter, _, frames, _, grid, onset = _setup(tmp_path, monkeypatch)
    frames["2021-02"] = pd.concat([frames["2021-02"], frames["2021-02"].iloc[[0]]])
    with pytest.raises(ValueError, match="repeated timestamps within"):
        adapter._native_window(grid, onset)


def test_optional_all_missing_column_padding_is_not_an_observation_conflict(tmp_path, monkeypatch):
    adapter, _, frames, _, grid, onset = _setup(tmp_path, monkeypatch)
    frames["2021-01"]["optional_padded_column"] = np.nan
    result = adapter._native_window(grid, onset)
    assert result.optional_padded_column.isna().all()
    pd.testing.assert_series_equal(result.P4, frames["2021-02"].reindex(grid).P4, check_exact=True)
