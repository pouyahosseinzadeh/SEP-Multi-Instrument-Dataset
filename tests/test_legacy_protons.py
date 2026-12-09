"""The new channels must originate in measured, quality-controlled archive data."""
import json

import numpy as np
import pandas as pd
import pytest
import requests

from sep_dataset.legacy_protons import (
    LegacyProtonStore, archive_url, parse_historical_protons, satellite_priority,
)
from sep_dataset.compatible_sources import PROTON_FEATURES, SourceDataError
from sep_dataset import compatible_builder as builder
from sep_dataset.compatible_baseline import window_columns


def eps_text(time="1998-01-01 00:00:00"):
    names = [f"{feature.lower()}_flux" for feature in PROTON_FEATURES]
    names += [f"{feature.lower()}_flux_c" for feature in PROTON_FEATURES]
    names += [f"{feature.lower()}_flux_ic" for feature in PROTON_FEATURES]
    return "time_tag," + ",".join(names) + "\n" + time + "," + ",".join(["0", ".2", ".3", ".4", ".5"] + ["99"]*10) + "\n"


def test_eps_parser_keeps_uncorrected_flux_zero_and_rejects_missing_and_negative_values():
    text = eps_text() + "1998-01-01 00:05:00,-99999,-1,nan,1e30,.8," + ",".join(["99"]*10) + "\n"
    frame = parse_historical_protons(text, 8)
    assert frame[list(PROTON_FEATURES)].iloc[0].tolist() == [0., .2, .3, .4, .5]
    assert frame[list(PROTON_FEATURES)].iloc[1, :4].isna().all()
    assert frame.P7.iloc[1] == .8
    assert frame.channel_status.str.contains("no_per_sample_quality_flags").all()
    assert frame.source_satellite.eq("GOES-8").all()
    with pytest.raises(SourceDataError, match="uncorrected p3_flux"):
        parse_historical_protons(text.replace("p3_flux,", "missing_channel,"), 8)


def test_epead_parser_requires_detector_qc_and_uses_five_proton_channels():
    cols = [v for f in PROTON_FEATURES for v in (f+"W_UNCOR_FLUX", f+"W_QUAL_FLAG", f+"W_NUM_PTS")]
    values = [v for _ in PROTON_FEATURES for v in (".1", "0", "5")]
    bad = values.copy()
    bad[1] = "1"
    bad[-1] = "0"
    text = "time_tag," + ",".join(cols) + "\n2011-01-01 00:00:00," + ",".join(values) + "\n2011-01-01 00:05:00," + ",".join(bad) + "\n"
    frame = parse_historical_protons(text, 15)
    assert frame[list(PROTON_FEATURES)].iloc[0].eq(.1).all()
    assert np.isnan(frame.P3.iloc[1]) and np.isnan(frame.P7.iloc[1])
    assert frame.source_product.str.contains("UNCOR_W").all()
    with pytest.raises(SourceDataError, match="missing P3W_NUM_PTS"):
        parse_historical_protons(text.replace("P3W_NUM_PTS", "unreported_count"), 15)
    for invalid in ("nan", "-99999", "0"):
        invalid_counts = values.copy()
        invalid_counts[2] = invalid
        malformed = "time_tag," + ",".join(cols) + "\n2011-01-01 00:00:00," + ",".join(invalid_counts) + "\n"
        assert np.isnan(parse_historical_protons(malformed, 15).P3.iloc[0])


def test_archive_urls_zero_pad_goes08_and_keep_leap_month_boundaries():
    assert archive_url(8, "1998-01-01").endswith("/goes08/csv/g08_eps_5m_19980101_19980131.csv")
    assert archive_url(15, "2012-02-01").endswith("/goes15/csv/g15_epead_p17ew_5m_20120201_20120229.csv")
    assert satellite_priority("1998-01-01")[0] == 8
    assert satellite_priority("2011-01-01")[0] == 15


def test_explicit_404_uses_next_declared_satellite_without_per_bin_mixing(tmp_path, monkeypatch):
    store = LegacyProtonStore(tmp_path, progress=None)
    urls = []

    def archive(url):
        urls.append(url)
        return None if len(urls) == 1 else eps_text().encode()

    monkeypatch.setattr(store, "_archive_body", archive)
    values = store.range("P3", "1998-01-01", "1998-01-01T00:10Z")
    assert values.iloc[0] == 0
    assert np.isnan(values.iloc[1])  # Missing bins stay missing despite other satellite data.
    assert len(urls) == 2 and "goes08" in urls[0] and "goes10" in urls[1]
    assert any(r.get("http_status") == 404 for r in store.source_records)
    assert any(r.get("satellite") == "GOES-10" for r in store.source_records)
    quality = store.quality_range("P3", "1998-01-01", "1998-01-01T00:10Z")
    assert quality.measurement_missing.tolist() == [False, True]
    assert len(urls) == 2


def test_timeout_and_invalid_payload_do_not_select_another_satellite(tmp_path, monkeypatch):
    store = LegacyProtonStore(tmp_path, progress=None, retries=1)
    calls = []

    def archive(url):
        calls.append(url)
        raise SourceDataError("request timed out")

    monkeypatch.setattr(store, "_archive_body", archive)
    with pytest.raises(SourceDataError, match="timed out"):
        store.range("P3", "1998-01-01", "1998-01-02")
    assert len(calls) == 1
    monkeypatch.setattr(store, "_archive_body", lambda url: b"<html>not a measurement</html>")
    with pytest.raises(SourceDataError, match="unique"):
        store.range("P7", "1998-01-01", "1998-01-02")


def test_download_caches_genuine_404_but_retries_other_http_errors(tmp_path, monkeypatch):
    store = LegacyProtonStore(tmp_path, progress=None, retries=1)
    calls = []

    def response(url, **kwargs):
        calls.append(url)
        r = requests.Response()
        r.status_code, r.url, r._content = 404, url, b"not found"
        return r

    monkeypatch.setattr(requests, "get", response)
    assert store._archive_body("https://example.test/absent.csv") is None
    assert store._archive_body("https://example.test/absent.csv") is None
    assert len(calls) == 1

    def outage(url, **kwargs):
        r = requests.Response()
        r.status_code, r.url, r._content = 503, url, b"unavailable"
        return r

    monkeypatch.setattr(requests, "get", outage)
    with pytest.raises(SourceDataError, match="503"):
        store._archive_body("https://example.test/outage.csv")
    records = [json.loads(p.read_text()) for p in (tmp_path/"historical_raw").glob("*.json")]
    assert all(r["http_status"] == 404 for r in records)


def test_new_historical_windows_preserve_cohort_order_causal_gaps_and_resume(tmp_path, monkeypatch):
    metadata = pd.DataFrame({"FlrOnset": ["2001-01-03 00:01:00", "2001-01-01 00:01:00", "2001-01-02 00:00:00"], "event_type": [1, 0, 0]})
    requests_made = []

    class Store:
        source_records = [{"url": "https://example.test/measured.csv", "sha256": "original-source-checksum"}]

        def __init__(self, *args):
            pass

        def metadata(self, feature):
            return {"bin_lookahead_minutes": 5, "feature": feature}

        def range(self, feature, start, stop):
            requests_made.append((start, stop))
            return pd.Series(3., index=pd.date_range(start, stop, freq="5min", inclusive="left"))

        def quality_range(self, feature, start, stop):
            return pd.DataFrame({"channel_status": "measured", "source_product": "EPS_UNCOR", "source_satellite": "GOES-8"}, index=pd.date_range(start, stop, freq="5min", inclusive="left"))

    monkeypatch.setattr("sep_dataset.legacy_protons.LegacyProtonStore", Store)
    frame, q, record = builder._collect_historical_feature("P3", metadata, tmp_path/"out", tmp_path/"cache")
    pd.testing.assert_frame_equal(frame[metadata.columns], metadata, check_dtype=False)
    assert requests_made[0][0] == builder.window_index(metadata.FlrOnset.iloc[1])[0]
    assert requests_made[0][1] == builder.window_index(metadata.FlrOnset.iloc[0])[-1]+pd.Timedelta(minutes=5)
    assert q.point_status.tolist() == ["O"*287+"G", "O"*287+"G", "O"*288]
    assert frame.P3_1.tolist() == [-9999., -9999., 3.]
    assert q.sample_id.tolist() == ["historical-0", "historical-1", "historical-2"]
    assert q.origin.eq("historical_native").all()
    assert record["sources"] == Store.source_records
    monkeypatch.setattr("sep_dataset.legacy_protons.LegacyProtonStore", lambda *args: pytest.fail("Verified checkpoint must avoid collection"))
    resumed, resumed_q, _ = builder._collect_historical_feature("P3", metadata, tmp_path/"out", tmp_path/"cache")
    pd.testing.assert_frame_equal(resumed, frame, check_dtype=False)
    assert resumed_q.point_status.tolist() == q.point_status.tolist()
