"""A reuse-only rebuild must never turn a cache miss into a download."""
import hashlib
import json

import pytest

from sep_dataset import compatible_catalogs as cc, uniform_labels as ul
from sep_dataset.compatible_sources import CompatibleSourceStore
from sep_dataset.legacy_protons import LegacyProtonStore
from sep_dataset.offline import OfflineCacheMiss, cached_sources_only, require_network_access


def test_cache_only_context_restores_state_and_nested_calls_cannot_enable_downloads():
    with pytest.raises(RuntimeError, match="fixture"):
        with cached_sources_only():
            with cached_sources_only(False):
                with pytest.raises(OfflineCacheMiss, match="No download was attempted"):
                    require_network_access("https://example.test/source", "cache/source")
            raise RuntimeError("fixture")
    require_network_access("https://example.test/source", "cache/source")


def test_hek_cache_hit_is_reused_and_miss_fails_without_request(tmp_path, monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("Network access attempted"))
    path = tmp_path / "hek.json"
    expected = {"result": [], "overmax": False}
    path.write_text(json.dumps(expected))
    before = path.read_bytes()
    with cached_sources_only():
        assert cc._hek_json({}, path) == expected
        with pytest.raises(OfflineCacheMiss, match="missing.json"):
            cc._hek_json({}, tmp_path / "missing.json")
    assert path.read_bytes() == before


def test_hapi_or_noaa_raw_cache_hit_and_miss(tmp_path, monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("Network access attempted"))
    store = CompatibleSourceStore(tmp_path)
    url, params = "https://example.test/data", {"id": "observations"}
    identity = json.dumps([url, params], sort_keys=True)
    path = tmp_path / "raw" / hashlib.sha256(identity.encode()).hexdigest()
    path.parent.mkdir()
    path.write_bytes(b"existing observations")
    with cached_sources_only():
        assert store._download(url, params, kind="hapi_csv") == b"existing observations"
        with pytest.raises(OfflineCacheMiss, match="example.test/missing"):
            store._download("https://example.test/missing", kind="legacy_csv")


def test_historical_checksums_and_cached_absence_are_respected_offline(tmp_path, monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("Network access attempted"))
    store = LegacyProtonStore(tmp_path)
    url = "https://example.test/month.csv"
    path = tmp_path / "historical_raw" / hashlib.sha256(url.encode()).hexdigest()
    path.parent.mkdir()
    path.write_bytes(b"measured data")
    record = path.with_suffix(".json")
    record.write_text(json.dumps({"url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    with cached_sources_only():
        assert store._archive_body(url) == b"measured data"
        path.write_bytes(b"changed invalid data")
        with pytest.raises(OfflineCacheMiss):
            store._archive_body(url)
        record.write_text(json.dumps({"url": url, "http_status": 404}))
        assert store._archive_body(url) is None


def test_missing_noaa_candidate_catalog_fails_before_custom_downloader(tmp_path):
    with cached_sources_only():
        with pytest.raises(OfflineCacheMiss, match="goes-xrs-report_2008.txt"):
            ul.fetch_noaa_xrs_flares("2008-03-25", "2008-03-25", tmp_path,
                downloader=lambda url: pytest.fail("Network access attempted"))
