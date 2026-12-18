import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from sep_dataset.compatible_sources import INTEGRAL_COLUMNS, SourceDataError
from sep_dataset.legacy_protons import archive_url
from sep_dataset import science_sources as ss


def _eps_text(stamp="2005-01-01 00:00:00.000", values=(5, 10, 30, 50, 60, 100)):
    return ("NOAA header\n"
            "time_tag,p2_flux_ic,p3_flux_ic,p4_flux_ic,p5_flux_ic,p6_flux_ic,p7_flux_ic\n"
            + stamp + "," + ",".join(map(str, values)) + "\n")


def test_integral_mapping_uses_documented_thresholds_not_differential_channel_numbers():
    result = ss.parse_eps_integral(_eps_text(), 10)
    assert result[list(INTEGRAL_COLUMNS)].iloc[0].tolist() == [5, 10, 30, 60, 100]
    # The additional corrected >50 MeV channel is not relabelled >60 MeV.
    assert 50 not in result[list(INTEGRAL_COLUMNS)].iloc[0].tolist()
    assert result.source_product.iloc[0] == "NOAA_EPS_CORRECTED_INTEGRAL"
    assert result.source_satellite.iloc[0] == "GOES-10"


def test_integral_missing_codes_and_physical_zero_have_different_meaning():
    result = ss.parse_eps_integral(_eps_text(values=(0, -99999, -9999, 123, -1, 1e30)), 10)
    assert result.GT5.iloc[0] == 0
    assert result[["GT10", "GT30", "GT60", "GT100"]].isna().all().all()


def test_integral_parser_never_estimates_a_missing_energy_channel():
    with pytest.raises(SourceDataError, match="corrected integral columns missing"):
        ss.parse_eps_integral(_eps_text().replace("p6_flux_ic", "unavailable"), 10)


def test_historical_range_reuses_existing_raw_download_and_a_separate_parsed_namespace(tmp_path, monkeypatch):
    month = pd.Timestamp("2005-01-01", tz="UTC")
    url = archive_url(10, month)
    body = _eps_text().encode()
    raw = tmp_path / "historical_raw" / hashlib.sha256(url.encode()).hexdigest()
    raw.parent.mkdir()
    raw.write_bytes(body)
    raw.with_suffix(".json").write_text(json.dumps({"url": url, "sha256": hashlib.sha256(body).hexdigest()}))

    def no_request(*args, **kwargs):
        raise AssertionError("Checksummed historical P3/P7 downloads must be reused")

    monkeypatch.setattr("sep_dataset.legacy_protons.requests.get", no_request)
    # An old parsed record must not substitute the fixed GOES-15 integral source.
    old = tmp_path / "parsed" / "integral_2005-01_strict_v3.csv"
    old.parent.mkdir()
    old.write_text("wrong pre-mission GOES-15 cache")
    store = ss.HistoricalIntegralStore(tmp_path, progress=None)
    result = store.integral_range(month, month + pd.Timedelta(minutes=10))
    assert result.index.tolist() == [month, month + pd.Timedelta(minutes=5)]
    assert result.GT60.iloc[0] == 60
    assert result.iloc[1].isna().all()
    assert store.cache_dir == tmp_path
    assert old.read_text() == "wrong pre-mission GOES-15 cache"
    parsed = tmp_path / "uniform_integral_v1" / "parsed" / "integral_2005-01_strict_v3.csv"
    assert parsed.is_file()
    assert store.source_records[0]["sha256"] == hashlib.sha256(body).hexdigest()
    # A new store can resume from the complete, checked monthly grid.
    again = ss.HistoricalIntegralStore(tmp_path, progress=None).integral_range(month, month + pd.Timedelta(minutes=10))
    pd.testing.assert_frame_equal(result, again, check_freq=False)


def test_only_actual_absent_files_allow_satellite_fallback(tmp_path):
    store = ss.HistoricalIntegralStore(tmp_path, progress=None)
    calls = []

    def body(url):
        calls.append(url)
        return None if "/goes10/" in url else _eps_text().encode()

    store._archive_body = body
    month = pd.Timestamp("2005-01-01", tz="UTC")
    result = store.integral_range(month, month + pd.Timedelta(minutes=5))
    assert len(calls) == 2 and "/goes12/" in calls[1]
    assert result.GT100.iloc[0] == 100
    assert store.source_records[-1]["satellite"] == "GOES-12"
    assert store.source_records[-1]["absent_higher_priority_files"] == [calls[0]]


def test_no_archive_is_observational_gap_but_source_error_stops(tmp_path):
    month = pd.Timestamp("2005-01-01", tz="UTC")
    store = ss.HistoricalIntegralStore(tmp_path / "absent", progress=None)
    store._archive_body = lambda url: None
    result = store.integral_range(month, month + pd.Timedelta(minutes=10))
    assert result.isna().all().all()
    assert len(store.source_records) == 3

    store = ss.HistoricalIntegralStore(tmp_path / "failed", progress=None)

    def source_failure(url):
        raise SourceDataError("Connection failed")

    store._archive_body = source_failure
    with pytest.raises(SourceDataError, match="Connection failed"):
        store.integral_range(month, month + pd.Timedelta(minutes=10))


def test_available_month_with_missing_high_energy_flux_does_not_mix_spacecraft(tmp_path):
    store = ss.HistoricalIntegralStore(tmp_path, progress=None)
    calls = []

    def body(url):
        calls.append(url)
        return _eps_text(values=(5, 10, 30, 50, -99999, -99999)).encode()

    store._archive_body = body
    month = pd.Timestamp("2005-01-01", tz="UTC")
    result = store.integral_range(month, month + pd.Timedelta(minutes=5))
    assert len(calls) == 1
    assert result.GT10.iloc[0] == 10
    assert result[["GT60", "GT100"]].isna().all().all()


def test_uniform_provider_splits_observed_sources_at_2014_and_keeps_provenance(tmp_path):
    provider = ss.UniformFluxProvider(tmp_path / "historical", tmp_path / "existing")
    calls = []

    class Store:
        def __init__(self, name):
            self.name = name
            self.source_records = [{"source": name}]

        def integral_range(self, start, stop):
            calls.append((self.name, start, stop))
            return pd.DataFrame(1., index=pd.date_range(start, stop, freq="5min", inclusive="left"), columns=INTEGRAL_COLUMNS)

    provider.historical, provider.extension = Store("historical"), Store("extension")
    result = provider("2013-12-31T23:55Z", "2014-01-01T00:05Z")
    assert result.shape == (2, 5) and result.index.is_unique
    assert calls[0][2] == calls[1][1] == pd.Timestamp("2014-01-01", tz="UTC")
    assert result.attrs["source_records"] == [{"source": "historical"}, {"source": "extension"}]
    with pytest.raises(ValueError, match="positive duration"):
        provider("2014-01-01", "2014-01-01")
