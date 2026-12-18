"""Observed integral proton flux for uniform full-period flare labels.

Historical EPS corrected integral fluxes and modern operational integral fluxes
are label observations, not the differential P3--P7 predictor channels. No
interpolation, spectral estimate or inherited event label is used here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .compatible_sources import (CompatibleSourceStore, INTEGRAL_COLUMNS,
    NOAA_ARCHIVE, SourceDataError, _numeric, _utc, parse_noaa_csv, parse_legacy_goes)
from .legacy_protons import LegacyProtonStore, archive_url, satellite_priority, SELECTION_POLICY


# NOAA EPS corrected integral columns: p5_flux_ic is >50, not >60 MeV.
EPS_INTEGRAL_MAP = {"GT5": "p2_flux_ic", "GT10": "p3_flux_ic", "GT30": "p4_flux_ic",
                    "GT60": "p6_flux_ic", "GT100": "p7_flux_ic"}
# Also specified by each NOAA EPS monthly file's pN_flux_ic:description/units.
EPS_INTEGRAL_DOCUMENTATION = "https://lasp.colorado.edu/space-weather-portal/latis/dap/noaa_goes_eps_proton_flux_template"
LABEL_SOURCE_VERSION = "native-corrected-integral-full-period-v1"


def parse_eps_integral(text, satellite):
    raw = parse_noaa_csv(text)
    missing = set(EPS_INTEGRAL_MAP.values()) - set(raw)
    if missing:
        raise SourceDataError("EPS corrected integral columns missing: " + str(sorted(missing)))
    result = pd.DataFrame(index=raw.index)
    for target, source in EPS_INTEGRAL_MAP.items():
        result[target] = _numeric(raw[source], -99999).mask(lambda x: x < 0)
    result["source_satellite"] = "GOES-" + str(satellite)
    result["source_product"] = "NOAA_EPS_CORRECTED_INTEGRAL"
    result["channel_status"] = "native_corrected_integral_no_sample_flags_published"
    return result


class HistoricalIntegralStore(LegacyProtonStore):
    """Separate parsed namespace, sharing checksummed historical raw downloads."""

    def _load_month(self, group, start):
        if group != "integral":
            raise KeyError(group)
        # Avoid the old fixed-GOES-15 parsed cache for years before its mission.
        original = self.cache_dir
        self.cache_dir = original / "uniform_integral_v1"
        try:
            return super()._load_month(group, start)
        finally:
            self.cache_dir = original

    def _legacy(self, group, start, stop):
        if group != "integral":
            raise KeyError(group)
        absent = []
        for satellite in satellite_priority(start):
            if satellite <= 12:
                url = archive_url(satellite, start)
            else:
                last = (stop - pd.Timedelta(days=1)).strftime("%Y%m%d")
                url = (f"{NOAA_ARCHIVE}/{start:%Y/%m}/goes{satellite:02d}/csv/"
                       f"g{satellite:02d}_epead_cpflux_5m_{start:%Y%m%d}_{last}.csv")
            # The parsed namespace changes above; the raw namespace remains
            # identical to LegacyProtonStore so P3/P7 downloads are reused.
            namespace = self.cache_dir
            self.cache_dir = namespace.parent
            try:
                body = self._archive_body(url)
            finally:
                self.cache_dir = namespace
            if body is None:
                absent.append(url)
                self._record({"url": url, "http_status": 404, "source_status": "archive_file_absent"})
                continue
            frame = (parse_eps_integral(body.decode("utf-8-sig"), satellite) if satellite <= 12
                     else parse_legacy_goes(body.decode("utf-8-sig"), "integral", satellite))
            if frame.index.min() < start or frame.index.max() >= stop:
                raise SourceDataError("Integral archive timestamps lie outside requested month")
            if np.any(frame.index.asi8 % pd.Timedelta(minutes=5).value):
                raise SourceDataError("Integral archive is not on the five-minute grid")
            self._record({"url": url, "sha256": hashlib.sha256(body).hexdigest(),
                          "satellite": "GOES-" + str(satellite), "units": "pfu",
                          "quantity": "native_corrected_integral_flux", "selection_policy": SELECTION_POLICY,
                          "mapping_documentation": EPS_INTEGRAL_DOCUMENTATION,
                          "absent_higher_priority_files": absent,
                          "channel_mapping": EPS_INTEGRAL_MAP if satellite <= 12 else "ZPGT5W/ZPGT10W/ZPGT30W/ZPGT60W/ZPGT100W",
                          "interpolated": False})
            return frame
        # An archive absence is a gap; request errors/malformed files still fail.
        grid = pd.date_range(start, stop, freq="5min", inclusive="left", name="Time")
        frame = pd.DataFrame(np.nan, index=grid, columns=INTEGRAL_COLUMNS)
        frame["source_product"] = "archive_absent"
        frame["source_satellite"] = "unavailable"
        frame["channel_status"] = "missing_observation"
        return frame


class UniformFluxProvider:
    def __init__(self, historical_cache, extension_cache, **kwargs):
        self.historical = HistoricalIntegralStore(Path(historical_cache), **kwargs)
        self.extension = CompatibleSourceStore(Path(extension_cache), **kwargs)

    @property
    def source_records(self):
        return self.historical.source_records + self.extension.source_records

    def __call__(self, start, stop):
        start, stop = _utc(start), _utc(stop)
        boundary = pd.Timestamp("2014-01-01", tz="UTC")
        parts = []
        for store, low, high in ((self.historical, start, min(stop, boundary)),
                                  (self.extension, max(start, boundary), stop)):
            if high > low:
                parts.append(store.integral_range(low, high))
        if not parts:
            raise ValueError("Integral range must have positive duration")
        result = pd.concat(parts).sort_index()
        if result.index.has_duplicates:
            raise SourceDataError("Duplicate full-period integral timestamps")
        result.attrs["units"] = "pfu"
        result.attrs["bin_lookahead_minutes"] = 5
        result.attrs["label_bin_policy"] = "complete nominal five-minute bins inside background and forecast boundaries"
        result.attrs["source_records"] = self.source_records
        return result
