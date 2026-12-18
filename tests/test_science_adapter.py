"""Source reuse must not let new labels affect original raw-mask restoration."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from sep_dataset import science_adapter as sa
from sep_dataset.compatible_builder import file_sha256, window_index
from sep_dataset.enhanced_builder import feature_columns


class Base:
    def __init__(self, metadata, *, proof=True):
        self.metadata = metadata.copy()
        self.calls = []
        self.config = {"bank": "fixture"}
        self.verified = False
        self.proof = proof
        self.reports = {
            "historical_mask_report": {"status": "passed", "features": {
                f: {"observed_anchor_hash_verified": proof} for f in ("Xs", "Xl", "P4", "P6")}},
            "proton_calibration_report": {"status": "passed", "unsupported_rows_excluded": 0,
                "processed_native_keys": [], "validated_native_keys": [], "features": {}}}

    def read_feature(self, entry, columns, rows):
        self.calls.append((entry["feature"], rows, self.metadata.event_type.tolist()))
        assert rows == len(self.metadata)
        values = np.arange(rows * 288, dtype=float).reshape(rows, 288) / 100 + 1
        values[:, 4] = -9999
        masks = ["U" * 4 + "G" + "U" * 283 for _ in range(rows)]
        q = pd.DataFrame({"row_index": range(rows), "sample_id": ["old" + str(i) for i in range(rows)],
            "point_status": masks, "historical_raw_missing_points": 1,
            "unsupported_calibration_row": False, "source_calibration_keys": "[]", "calibration_ids": "[]"})
        frame = pd.concat([self.metadata.copy(), pd.DataFrame(values, columns=feature_columns(entry["feature"]))], axis=1)
        return frame, q

    def verify_sources(self):
        self.verified = True

    def write_audits(self, output):
        (output / "base.json").write_text("{}")
        return ["base.json"]


def fixture(tmp_path, monkeypatch, *, old=None, new=None, proof=True):
    old = (pd.DataFrame({"FlrOnset": ["2005-06-01 12:00:00", "2006-06-01 12:00:00"],
                         "event_type": [0, 1], "noaa_active_region": [10001., 10002.]}) if old is None else old)
    new = (pd.DataFrame({"FlrOnset": ["2006-06-01 12:00:00", "2005-06-01 12:00:00", "2008-03-25 18:36:00"],
                         "event_type": [0, 1, 1], "noaa_active_region": [10002., 10001., 10989.]}) if new is None else new)
    original = {"metadata_columns": old.columns.tolist(), "total_rows_per_feature": len(old),
                "feature_files": [{"feature": "Xl", "filename": "Xl.csv"}]}
    old.to_csv(tmp_path / "Xl.csv", index=False)
    base = Base(old, proof=proof)
    adapter = sa.ScienceAdapter(tmp_path, original, new, pd.DataFrame(), cache_dir=tmp_path / "cache", base_adapter=base)
    calls = []

    def recover(feature, metadata, cache_dir, *, existing_values, existing_status, existing_quality):
        calls.append((feature, metadata.copy(), existing_values.copy(), existing_status.copy()))
        values, masks, q = existing_values.copy(), existing_status.copy(), existing_quality.copy()
        missing = masks == "G"
        values[missing], masks[missing] = 0., "O"
        q["point_status"] = ["".join(row) for row in masks]
        q["recovered_measured_points"] = missing.sum(axis=1)
        return values, q, {"feature": feature, "recovered_points": int(missing.sum()), "source_records": []}
    monkeypatch.setattr(sa, "collect_historical_windows", recover)
    return adapter, base, calls


def test_old_masks_are_restored_under_old_labels_before_reordering(tmp_path, monkeypatch):
    adapter, base, calls = fixture(tmp_path, monkeypatch)
    config = copy.deepcopy(adapter.config)
    frame, q = adapter.read_feature({"feature": "P6"}, adapter.columns, 3)
    assert base.calls == [("P6", 2, [0, 1])]
    assert frame.event_type.tolist() == [0, 1, 1]
    # Source row 1 is now uniform row 0, with a changed label and original anchors.
    assert frame.P6_288.iloc[0] == 3.88 and frame.P6_288.iloc[1] == 1.
    assert frame.P6_284.eq(0).all()  # Native zero recovery must remain valid.
    assert q.point_status.iloc[:2].eq("O" * 288).all()
    assert q.point_status.iloc[2] == "O" * 287 + "G"
    assert q.historical_raw_missing_points.tolist() == [0, 0, 1]
    assert q.uniform_original_raw_missing_points.iloc[:2].tolist() == [1, 1]
    assert q.uniform_original_source_rows.tolist() == ["[1]", "[0]", "[]"]
    assert q.uniform_original_event_types.tolist() == ["[1]", "[0]", "[]"]
    assert calls[0][3][0, 0] == "O"  # U promoted only after original hash proof.
    assert frame.P6_288.iloc[2] == 0 and q.sample_id.equals(adapter.sample_ids)
    assert adapter.config == config
    second, second_q = adapter.read_feature({"feature": "P6"}, adapter.columns, 3)
    pd.testing.assert_frame_equal(frame, second)
    pd.testing.assert_frame_equal(q, second_q)
    assert adapter.config == config


@pytest.mark.parametrize("feature", ("Xs", "Xl", "P3", "P4", "P5", "P6", "P7"))
def test_historical_scalar_csv_rounding_allows_reuse_without_changing_values(tmp_path, monkeypatch, feature):
    old = pd.DataFrame({"FlrOnset": ["2005-06-01 12:00:00"], "event_type": [0],
                        "noaa_active_region": [10001.], "Rise Time": [0.18333333333333332]})
    new = old.copy(); new.event_type = 1
    adapter, base, _ = fixture(tmp_path, monkeypatch, old=old, new=new)
    digest = file_sha256(tmp_path / "Xl.csv")
    base.metadata.loc[0, "Rise Time"] = 0.1833333333333333
    source = base.metadata.copy(deep=True)
    expected = np.arange(288, dtype=float) / 100 + 1
    frame, quality = adapter.read_feature({"feature": feature}, adapter.columns, 1)
    values = frame[feature_columns(feature)].to_numpy()[0]
    valid = np.arange(288) != 4
    np.testing.assert_array_equal(values[valid], expected[valid])
    assert frame["Rise Time"].iloc[0] == new["Rise Time"].iloc[0]
    assert frame.event_type.tolist() == [1] and quality.uniform_original_event_types.tolist() == ["[0]"]
    pd.testing.assert_frame_equal(base.metadata, source, check_exact=True)
    pd.testing.assert_frame_equal(adapter.old_metadata, old, check_exact=True)
    assert file_sha256(tmp_path / "Xl.csv") == digest


@pytest.mark.parametrize("column,value", [("Rise Time", 0.19), ("Rise Time", np.nan),
    ("event_type", 1), ("FlrOnset", "2005-06-01 12:00:01"), ("noaa_active_region", 10002.)])
def test_source_metadata_mismatches_still_block_reuse(tmp_path, monkeypatch, column, value):
    old = pd.DataFrame({"FlrOnset": ["2005-06-01 12:00:00"], "event_type": [0],
                        "noaa_active_region": [10001.], "Rise Time": [0.18333333333333332]})
    adapter, base, _ = fixture(tmp_path, monkeypatch, old=old, new=old)
    base.metadata.loc[0, column] = value
    with pytest.raises(AssertionError):
        adapter.read_feature({"feature": "P6"}, adapter.columns, 1)


def test_later_source_metadata_rounding_is_not_silently_accepted(tmp_path, monkeypatch):
    old = pd.DataFrame({"FlrOnset": ["2015-06-01 12:00:00"], "event_type": [0],
                        "noaa_active_region": [10001.], "Rise Time": [0.18333333333333332]})
    adapter, base, _ = fixture(tmp_path, monkeypatch, old=old, new=old)
    base.metadata.loc[0, "Rise Time"] = 0.1833333333333333
    with pytest.raises(AssertionError):
        adapter.read_feature({"feature": "Xs"}, adapter.columns, 1)


def test_unknown_original_provenance_is_not_renamed_measured(tmp_path, monkeypatch):
    adapter, _, calls = fixture(tmp_path, monkeypatch, proof=False)
    _, q = adapter.read_feature({"feature": "P6"}, adapter.columns, 3)
    assert calls[0][3][0, 0] == "U" and q.point_status.iloc[0][0] == "U"


def test_historical_off_grid_source_bin_is_rejected_before_and_after_recovery(tmp_path, monkeypatch):
    old = pd.DataFrame({"FlrOnset": ["2005-06-01 12:03:00"], "event_type": [0], "noaa_active_region": [10001.]})
    new = old.copy(); new.event_type = 1
    adapter, _, calls = fixture(tmp_path, monkeypatch, old=old, new=new)
    frame, q = adapter.read_feature({"feature": "P6"}, adapter.columns, 1)
    assert q.timing_rejected_points.iloc[0] == 1
    assert calls[0][3][0, -1] == "G" and np.isnan(calls[0][2][0, -1])
    # Even a misbehaving provider that fills all G cells cannot bypass timing.
    assert np.isnan(frame.P6_1.iloc[0]) and q.point_status.iloc[0][-1] == "G"
    assert q.historical_raw_missing_points.iloc[0] == 1
    assert q.uniform_original_raw_missing_points.iloc[0] == 1
    annual = adapter.annual_reports["P6"]
    assert annual.timing_rejected_points.iloc[0] == 1 and annual.quarantined_source_points.iloc[0] == 1


def test_on_grid_historical_source_bin_is_not_rejected(tmp_path, monkeypatch):
    adapter, _, _ = fixture(tmp_path, monkeypatch)
    _, q = adapter.read_feature({"feature": "P6"}, adapter.columns, 3)
    assert q.timing_rejected_points.eq(0).all()


def test_conflicting_known_regions_cannot_reuse_a_same_time_window(tmp_path, monkeypatch):
    old = pd.DataFrame({"FlrOnset": ["2008-03-25 18:36:00"], "event_type": [0], "noaa_active_region": [10001.]})
    new = old.copy(); new.noaa_active_region = 10002.; new.event_type = 1
    adapter, _, _ = fixture(tmp_path, monkeypatch, old=old, new=new)
    assert adapter.source_rows == [[]]
    frame, q = adapter.read_feature({"feature": "Xs"}, adapter.columns, 1)
    assert frame.Xs_288.iloc[0] == 0
    assert q.uniform_original_source_rows.iloc[0] == "[]"


def test_ambiguous_different_source_windows_fail_instead_of_picking_one(tmp_path, monkeypatch):
    old = pd.DataFrame({"FlrOnset": ["2005-06-01 12:00:00"] * 2,
                        "event_type": [0, 1], "noaa_active_region": [10001., 10001.]})
    adapter, _, _ = fixture(tmp_path, monkeypatch, old=old, new=old.iloc[[0]])
    with pytest.raises(ValueError, match="Different source windows"):
        adapter.read_feature({"feature": "P6"}, adapter.columns, 1)


def test_new_modern_xrs_keeps_source_zero_and_excludes_lookahead(tmp_path, monkeypatch):
    new = pd.DataFrame({"FlrOnset": ["2015-01-02 12:03:00"], "event_type": [0], "noaa_active_region": [10001.]})
    adapter, _, _ = fixture(tmp_path, monkeypatch, new=new)
    class Store:
        def metadata(self, feature): return {"bin_lookahead_minutes": 5}
        def range(self, feature, low, high): return pd.Series(0., index=window_index(new.FlrOnset.iloc[0]))
        def quality_range(self, feature, low, high):
            return pd.DataFrame({"channel_status": "measured", "source_product": "native",
                "source_satellite": "GOES-15"}, index=window_index(new.FlrOnset.iloc[0]))
    adapter.store = Store()
    frame, q = adapter.read_feature({"feature": "Xs"}, adapter.columns, 1)
    assert frame.iloc[0][feature_columns("Xs")[:-1]].eq(0).all()
    assert np.isnan(frame.Xs_1.iloc[0]) and q.point_status.iloc[0] == "O" * 287 + "G"


def test_new_modern_proton_window_spanning_months_uses_both_native_audits(tmp_path, monkeypatch):
    new = pd.DataFrame({"FlrOnset": ["2021-02-01 01:00:00"], "event_type": [1], "noaa_active_region": [10001.]})
    adapter, base, _ = fixture(tmp_path, monkeypatch, new=new)
    months = []
    key = json.dumps({"source_product": "NOAA_SGPS_fixture", "source_satellite": "GOES-16"})
    def month(value):
        months.append(value)
        low = pd.Timestamp(value + "-01", tz="UTC")
        grid = pd.date_range(low, low + pd.offsets.MonthBegin(), freq="5min", inclusive="left")
        return pd.DataFrame({"P4": .25, "P4_calibration_status": "validated", "source_calibration_key": key,
                             "calibration_id": "bank-fixture"}, index=grid)
    base._month = month
    frame, q = adapter.read_feature({"feature": "P4"}, adapter.columns, 1)
    assert set(months) == {"2021-01", "2021-02"}
    assert frame[feature_columns("P4")].eq(.25).all().all()
    assert q.point_status.iloc[0] == "D" * 288
    assert json.loads(q.source_calibration_keys.iloc[0]) == [key]
    assert json.loads(q.calibration_ids.iloc[0]) == ["bank-fixture"]


def test_unsupported_new_source_quarantines_entire_proton_window(tmp_path, monkeypatch):
    new = pd.DataFrame({"FlrOnset": ["2021-01-02 12:00:00"], "event_type": [0], "noaa_active_region": [10001.]})
    adapter, base, _ = fixture(tmp_path, monkeypatch, new=new)
    index = window_index(new.FlrOnset.iloc[0])
    native = pd.DataFrame({"P4": 1., "P4_calibration_status": "validated"}, index=index)
    native.iloc[12, 1] = "unsupported_source"
    base._month = lambda month: native
    frame, q = adapter.read_feature({"feature": "P4"}, adapter.columns, 1)
    assert frame[feature_columns("P4")].isna().all().all()
    assert q.point_status.iloc[0] == "G" * 288 and q.unsupported_calibration_row.iloc[0]
    assert adapter.reports["proton_calibration_report"]["unsupported_rows_excluded"] == 1


def test_modern_gap_after_reported_onset_does_not_request_more_source_data(tmp_path, monkeypatch):
    new = pd.DataFrame({"FlrOnset": ["2021-02-01 12:03:00"], "event_type": [1], "noaa_active_region": [10001.]})
    adapter, base, _ = fixture(tmp_path, monkeypatch, new=new)
    base._month = lambda month: pytest.fail("No causal source gap needs recovery")
    values = np.ones((1, 288)); values[0, -1] = np.nan
    masks = np.full((1, 288), "D", dtype="U1"); masks[0, -1] = "G"
    quality = pd.DataFrame({"unsupported_calibration_row": [False]})
    adapter._modern_protons("P4", values, masks, quality)
    assert np.isnan(values[0, -1]) and masks[0, -1] == "G"
    np.testing.assert_array_equal(values[0, :-1], np.ones(287))


def test_audits_are_hash_bound_and_preserve_original_files(tmp_path, monkeypatch):
    adapter, base, _ = fixture(tmp_path, monkeypatch)
    old_sha = file_sha256(tmp_path / "Xl.csv")
    adapter.read_feature({"feature": "P6"}, adapter.columns, 3)
    labels = tmp_path / "labels"; labels.mkdir()
    digests = {}
    for name in sa.UNIFORM_AUDITS:
        (labels / name).write_text("{}" if name.endswith("json") else "a\n1\n")
        digests[name] = file_sha256(labels / name)
    adapter.uniform_audit_dir = labels
    adapter.config["uniform_labeling"] = {"audit_sha256": digests}
    output = tmp_path / "output"; output.mkdir()
    paths = adapter.write_audits(output)
    assert set(sa.UNIFORM_AUDITS).issubset(paths)
    annual = pd.read_csv(output / "source_recovery_by_year.csv")
    assert annual.year.tolist() == [2005, 2006, 2008]
    assert annual.added_source_points.tolist() == [1, 1, 287]
    assert file_sha256(tmp_path / "Xl.csv") == old_sha
    adapter.verify_sources(); assert base.verified
    (labels / sa.UNIFORM_AUDITS[0]).write_text("modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        adapter.write_audits(output)
