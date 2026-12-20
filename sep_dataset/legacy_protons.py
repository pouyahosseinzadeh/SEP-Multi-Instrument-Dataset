"""Acquire historical EPS/EPEAD proton channels from the NOAA monthly archive.

One explicitly ordered satellite is selected per month. Only a genuine HTTP
404 allows a different satellite; bad payloads and connection failures fail.
Older EPS CSVs publish missing-value codes but no sample-level quality flags.
No corrected or integral flux is substituted for an uncorrected channel.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

from .compatible_sources import (
    CompatibleSourceStore, NOAA_ARCHIVE, PROTON_FEATURES, SourceDataError,
    _numeric, parse_legacy_goes, parse_noaa_csv,
)

NEW_HISTORICAL_FEATURES = ("P3", "P7")
SELECTION_POLICY = "one_satellite_per_month_explicit_404_fallback_v1"


def satellite_priority(month):
    """Declared archive selection, not a claim about operational primacy."""
    month = pd.Timestamp(month)
    if month.year < 1998:
        return (8, 9)
    if month < pd.Timestamp("2003-07-01", tz=month.tz):
        return (8, 10, 9, 12, 11)
    if month < pd.Timestamp("2006-07-01", tz=month.tz):
        return (10, 12, 11)
    if month < pd.Timestamp("2010-09-01", tz=month.tz):
        return (11, 12, 10, 13)
    return (15, 13, 11, 12)


def archive_url(satellite, month):
    month = pd.Timestamp(month)
    last = (month + pd.offsets.MonthBegin(1) - pd.Timedelta(days=1)).day
    product = "eps" if satellite <= 12 else "epead_p17ew"
    return (f"{NOAA_ARCHIVE}/{month:%Y/%m}/goes{satellite:02d}/csv/"
            f"g{satellite:02d}_{product}_5m_{month:%Y%m}01_{month:%Y%m}{last:02d}.csv")


def parse_historical_protons(text, satellite):
    if satellite >= 13:
        return parse_legacy_goes(text, "protons", satellite)
    raw = parse_noaa_csv(text)
    result = pd.DataFrame(index=raw.index)
    for feature in PROTON_FEATURES:
        name = feature.lower() + "_flux"
        if name not in raw:
            raise SourceDataError(f"NOAA EPS GOES-{satellite} missing uncorrected {name}")
        result[feature] = _numeric(raw[name], -99999).mask(lambda values: values < 0)
    result["source_satellite"] = f"GOES-{satellite}"
    result["source_product"] = "NOAA_EPS_UNCORRECTED_DIFFERENTIAL"
    result["channel_status"] = "measured_eps_no_per_sample_quality_flags_published"
    return result


class LegacyProtonStore(CompatibleSourceStore):
    """Historical source for newly collected P3/P7, with bounded cache memory."""

    def metadata(self, feature):
        if feature not in NEW_HISTORICAL_FEATURES:
            raise KeyError(feature)
        result = super().metadata(feature)
        result.update({
            "source": "NOAA NCEI EPS/EPEAD monthly uncorrected differential flux",
            "satellite_selection": SELECTION_POLICY,
            "selection_note": "Declared monthly priority with fallback only for an absent archive file; not an operational-primary satellite claim; no within-month spacecraft mixing",
            "old_EPS_quality_limit": "Finite nonnegative values and documented missing sentinel; these EPS files do not publish per-sample quality flags or sample counts",
            "EPEAD_quality": "W-labelled detector; QUAL_FLAG=0 and NUM_PTS>0",
            "old_EPS_nominal_band_MeV": [9.0, 15.0] if feature == "P3" else [165.0, 500.0],
            "cross_satellite_response": "Native measurements retained; identical channel labels do not assert identical detector response across satellites",
        })
        return result

    def _archive_body(self, url):
        identity = hashlib.sha256(url.encode()).hexdigest()
        path = self.cache_dir / "historical_raw" / identity
        record = path.with_suffix(".json")
        if path.is_file() and record.is_file():
            saved = json.loads(record.read_text())
            if saved.get("url") == url and saved.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest():
                return path.read_bytes()
        if record.is_file():
            saved = json.loads(record.read_text())
            if saved.get("url") == url and saved.get("http_status") == 404:
                return None
        from .offline import require_network_access
        require_network_access(url, path)
        error = None
        for attempt in range(self.retries):
            try:
                response = requests.get(url, timeout=(20, self.timeout))
                if response.status_code == 404:
                    record.parent.mkdir(parents=True, exist_ok=True)
                    record.write_text(json.dumps({"url": url, "http_status": 404}) + "\n")
                    return None
                response.raise_for_status()
                body = response.content
                # Fail malformed successful responses instead of silently changing satellite.
                parse_noaa_csv(body.decode("utf-8-sig"))
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".part")
                part.write_bytes(body)
                part.replace(path)
                record.write_text(json.dumps({"url": url, "sha256": hashlib.sha256(body).hexdigest(), "http_status": response.status_code}) + "\n")
                return body
            except (requests.RequestException, UnicodeError, ValueError, SourceDataError) as exc:
                error = exc
                if self.progress:
                    self.progress(f"[HISTORICAL SOURCE RETRY {attempt + 1}/{self.retries}] {url}: {exc}")
                if attempt + 1 < self.retries:
                    time.sleep(min(2 ** attempt, 5))
        raise SourceDataError(f"Historical NOAA source failed after {self.retries} attempts: {url}: {error}")

    def _legacy(self, group, start, stop):
        if group != "protons":
            raise KeyError(group)
        missing = []
        for satellite in satellite_priority(start):
            url = archive_url(satellite, start)
            body = self._archive_body(url)
            if body is None:
                missing.append(url)
                self._record({"url": url, "http_status": 404, "source_status": "archive_file_absent", "selection_policy": SELECTION_POLICY})
                continue
            frame = parse_historical_protons(body.decode("utf-8-sig"), satellite)
            if frame.index.min() < start or frame.index.max() >= stop:
                raise SourceDataError("Historical monthly archive contains timestamps outside the requested month")
            if np.any(frame.index.asi8 % pd.Timedelta(minutes=5).value):
                raise SourceDataError("Historical proton timestamps are not on the five-minute grid")
            self._record({"url": url, "sha256": hashlib.sha256(body).hexdigest(),
                          "product": "eps" if satellite <= 12 else "p17ew", "satellite": f"GOES-{satellite}",
                          "features": list(NEW_HISTORICAL_FEATURES), "selection_policy": SELECTION_POLICY,
                          "absent_higher_priority_files": missing, "uncorrected_differential": True,
                          "units": "protons/(cm^2 s sr MeV)",
                          "quality_control": "finite_nonnegative_and_documented_fill_only_no_flags_published" if satellite <= 12 else "QUAL_FLAG_zero_NUM_PTS_positive"})
            return frame
        raise SourceDataError("No historical NOAA proton file in declared satellite priority: " + "; ".join(missing))
