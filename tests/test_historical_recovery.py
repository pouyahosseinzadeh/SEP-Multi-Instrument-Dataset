import numpy as np
import pandas as pd
import pytest

from sep_dataset.compatible_sources import SourceDataError, PROTON_FEATURES
from sep_dataset.compatible_builder import window_index
from sep_dataset.historical_recovery import (
    HistoricalArchiveAbsent, HistoricalProtonStore, HistoricalXRSStore,
    collect_historical_windows, parse_historical_xrs, xrs_archive_url,
)


def _eps():
    return ("time_tag," + ",".join(f.lower() + "_flux" for f in PROTON_FEATURES) +
            "\n2005-01-01 00:00:00,0,.2,.3,.4,.5\n").encode()


def test_all_protons_share_parsed_cache_without_redownload(tmp_path, monkeypatch):
    store = HistoricalProtonStore(tmp_path, progress=None)
    calls = []
    monkeypatch.setattr(store, "_archive_body", lambda url: calls.append(url) or _eps())
    result = store.range("P6", "2005-01-01", "2005-01-01T00:10Z")
    assert result.iloc[0] == .4 and np.isnan(result.iloc[1]) and len(calls) == 1
    assert store.metadata("P5")["old_EPS_nominal_band_MeV"] == [40., 80.]
    assert store.source_records[0]["features"] == list(PROTON_FEATURES)
    resumed = HistoricalProtonStore(tmp_path, progress=None)
    monkeypatch.setattr(resumed, "_archive_body", lambda url: pytest.fail("Unexpected download"))
    assert resumed.range("P3", "2005-01-01", "2005-01-01T00:10Z").iloc[0] == 0
    assert resumed.range("P6", "2005-01-01", "2005-01-01T00:10Z").iloc[0] == .4


def test_monthly_fallback_only_after_genuine_absence(tmp_path, monkeypatch):
    store = HistoricalProtonStore(tmp_path, progress=None)
    calls = []
    def body(url):
        calls.append(url)
        return None if len(calls) == 1 else _eps()
    monkeypatch.setattr(store, "_archive_body", body)
    result = store.range("P4", "2005-01-01", "2005-01-01T00:10Z")
    assert "goes10" in calls[0] and "goes12" in calls[1] and len(calls) == 2
    assert result.iloc[0] == .2 and np.isnan(result.iloc[1])


def test_xrs_native_format_qc_and_independent_cache(tmp_path, monkeypatch):
    body = b"time_tag,xs,xl\n2008-01-01 00:00:00,0,1e-7\n2008-01-01 00:05:00,-99999,-1\n"
    old = parse_historical_xrs(body.decode(), 11)
    assert old.Xs.iloc[0] == 0 and old[["Xs", "Xl"]].iloc[1].isna().all()
    modern = parse_historical_xrs("time_tag,A_AVG,A_QUAL_FLAG,A_NUM_PTS,B_AVG,B_QUAL_FLAG,B_NUM_PTS\n2011-01-01 00:00:00,1e-8,1,5,1e-7,0,0\n", 15)
    assert modern[["Xs", "Xl"]].isna().all().all()
    with pytest.raises(SourceDataError, match="quality and sample"):
        parse_historical_xrs("time_tag,xs,xl\n2011-01-01 00:00:00,0,1e-7\n", 15)
    store = HistoricalXRSStore(tmp_path, progress=None)
    monkeypatch.setattr(store, "_archive_body", lambda url: body)
    assert store.range("Xs", "2008-01-01", "2008-01-01T00:10Z").iloc[0] == 0
    assert store.metadata("Xs")["bin_lookahead_minutes"] == 5
    assert xrs_archive_url(11, "2008-02-01").endswith("g11_xrs_5m_20080201_20080229.csv")
    resumed = HistoricalXRSStore(tmp_path, progress=None)
    monkeypatch.setattr(resumed, "_archive_body", lambda url: pytest.fail("Unexpected download"))
    assert resumed.range("Xl", "2008-01-01", "2008-01-01T00:10Z").iloc[0] == 1e-7


def test_absent_neighbor_month_preserves_available_measurements(tmp_path, monkeypatch):
    store = HistoricalProtonStore(tmp_path, progress=None)
    def month(group, start):
        if start.month == 12:
            raise HistoricalArchiveAbsent("all declared archives absent")
        index = pd.date_range(start, start + pd.offsets.MonthBegin(1), freq="5min", inclusive="left", name="Time")
        frame = pd.DataFrame(1., index=index, columns=list(PROTON_FEATURES))
        frame["channel_status"], frame["source_product"], frame["source_satellite"] = "measured", "native", "GOES-8"
        return frame
    monkeypatch.setattr(store, "_load_month", month)
    result = store.range("P6", "1997-12-31T23:55Z", "1998-01-01T00:05Z")
    assert np.isnan(result.iloc[0]) and result.iloc[1] == 1
    assert any(r.get("source") == "historical_archive_absence" for r in store.source_records)


class _Store:
    source_records = [{"url": "https://example.test/native.csv", "sha256": "a" * 64}]
    def __init__(self, index): self.index, self.calls = index, 0
    def metadata(self, feature): return {"bin_lookahead_minutes": 5, "units": "native"}
    def range(self, feature, start, stop):
        self.calls += 1
        result = pd.Series(1., index=self.index)
        result.iloc[8], result.iloc[9] = -1, 0
        return result
    def quality_range(self, feature, start, stop):
        result = pd.DataFrame({"channel_status": "measured", "source_product": "native", "source_satellite": "GOES-10"}, index=self.index)
        result.iloc[10, 0] = "outside_original_channel_coverage"
        return result


def test_recovery_preserves_anchors_estimates_and_input_arrays(tmp_path):
    metadata = pd.DataFrame({"FlrOnset": ["2005-01-02 12:03:00"], "event_type": [1]})
    store = _Store(window_index(metadata.FlrOnset.iloc[0]))
    old = np.ones((1, 288)) * .25
    masks = np.array([list("OUDIEMHS" + "G" * 280)])
    values, quality, report = collect_historical_windows("P6", metadata, tmp_path, store=store,
                                                        existing_values=old, existing_status=masks, progress=None)
    assert (old == .25).all() and "".join(masks[0]) == "OUDIEMHS" + "G" * 280
    np.testing.assert_array_equal(values[0, :7], old[0, :7])
    assert quality.point_status.iloc[0][:11] == "OUDIEMHSGOS"
    assert values[0, 9] == 0 and np.isnan(values[0, -1])
    assert quality.recovery_causality_excluded_points.iloc[0] == 1
    assert report["recovered_points"] == 277


def test_complete_windows_reused_without_source_calls(tmp_path):
    metadata = pd.DataFrame({"FlrOnset": ["2005-01-02 12:00:00"]})
    store = _Store(window_index(metadata.FlrOnset.iloc[0]))
    values, quality, report = collect_historical_windows("P4", metadata, tmp_path, store=store,
                                                        existing_values=np.zeros((1, 288)), existing_status=["O" * 288], progress=None)
    assert store.calls == 0 and report["requested_windows"] == 0
    assert (values == 0).all() and quality.point_status.iloc[0] == "O" * 288


def test_source_failures_are_not_silent_missingness(tmp_path):
    metadata = pd.DataFrame({"FlrOnset": ["2005-01-02 12:00:00"]})
    store = _Store(window_index(metadata.FlrOnset.iloc[0]))
    def timeout(*args): raise SourceDataError("network failed")
    store.range = timeout
    with pytest.raises(SourceDataError, match="network failed"):
        collect_historical_windows("P4", metadata, tmp_path, store=store, progress=None)
    def absent(*args): raise HistoricalArchiveAbsent("all files 404")
    store.range = absent
    values, quality, report = collect_historical_windows("P4", metadata, tmp_path, store=store, progress=None)
    assert np.isnan(values).all() and quality.point_status.iloc[0] == "G" * 288
    assert report["wholly_unavailable_after"] == 1 and len(report["absent_archive_intervals"]) == 1


def test_modern_dates_and_unproven_reuse_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="1998--2013"):
        collect_historical_windows("P4", pd.DataFrame({"FlrOnset": ["2025-01-01"]}), tmp_path, progress=None)
    with pytest.raises(ValueError, match="original point statuses"):
        collect_historical_windows("P4", pd.DataFrame({"FlrOnset": ["2005-01-02"]}), tmp_path,
                                   existing_values=np.ones((1, 288)), progress=None)


def test_wholly_missing_monthly_channel_uses_recorded_declared_fallback(tmp_path, monkeypatch):
    def payload(p6):
        return ("time_tag,p3_flux,p4_flux,p5_flux,p6_flux,p7_flux\n"
                f"2005-01-01 00:00:00,.1,.2,.3,{p6},.5\n").encode()
    store = HistoricalProtonStore(tmp_path, progress=None)
    calls = []
    def body(url):
        calls.append(url)
        return payload(0 if "goes11" in url else -99999)
    monkeypatch.setattr(store, "_archive_body", body)
    result = store.range("P6", "2005-01-01", "2005-01-01T00:10Z")
    assert result.iloc[0] == 0 and np.isnan(result.iloc[1])
    assert ["goes" + s in u for s, u in zip(("10", "12", "11"), calls)] == [True] * 3
    provenance = store.quality_range("P6", "2005-01-01", "2005-01-01T00:10Z")
    assert provenance.source_satellite.iloc[0] == "GOES-11"
    fallback = [r for r in store.source_records if r.get("source") == "historical_channel_month_recovery"][-1]
    assert [r["feature_valid_bins"] for r in fallback["attempted_sources"]] == [0, 0, 1]
    assert fallback["chosen_source"]["satellite"] == "GOES-11"
    # P4 still uses its original primary spacecraft; other channels are not changed.
    assert store.range("P4", "2005-01-01", "2005-01-01T00:05Z").iloc[0] == .2
    assert store.quality_range("P4", "2005-01-01", "2005-01-01T00:05Z").source_satellite.iloc[0] == "GOES-10"
    resumed = HistoricalProtonStore(tmp_path, progress=None)
    monkeypatch.setattr(resumed, "_archive_body", lambda url: pytest.fail("Unexpected raw re-download"))
    assert resumed.range("P6", "2005-01-01", "2005-01-01T00:05Z").iloc[0] == 0


def test_partial_channel_gaps_never_trigger_spacecraft_switch(tmp_path, monkeypatch):
    store = HistoricalProtonStore(tmp_path, progress=None)
    calls = []
    monkeypatch.setattr(store, "_archive_body", lambda url: calls.append(url) or _eps())
    result = store.range("P6", "2005-01-01", "2005-01-01T00:10Z")
    assert result.iloc[0] == .4 and np.isnan(result.iloc[1]) and len(calls) == 1
    assert not any(r.get("source") == "historical_channel_month_recovery" for r in store.source_records)


def test_channel_fallback_request_failure_does_not_change_spacecraft(tmp_path, monkeypatch):
    store = HistoricalProtonStore(tmp_path, progress=None)
    primary = b"time_tag,p3_flux,p4_flux,p5_flux,p6_flux,p7_flux\n2005-01-01 00:00:00,.1,.2,.3,-99999,.5\n"
    def body(url):
        if "goes10" in url:
            return primary
        raise SourceDataError("Connection failed")
    monkeypatch.setattr(store, "_archive_body", body)
    with pytest.raises(SourceDataError, match="Connection failed"):
        store.range("P6", "2005-01-01", "2005-01-01T00:05Z")
