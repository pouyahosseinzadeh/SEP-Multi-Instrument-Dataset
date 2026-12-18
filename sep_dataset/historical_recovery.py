"""Recover historical GOES measurements from cached NOAA monthly archives.

Operate on all candidates before exclusions. Add native observations only;
retain gaps, existing anchors and calibrated estimates with their statuses.
Network and parse failures stop recovery instead of becoming scientific gaps.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .compatible_sources import (
    CompatibleSourceStore, NOAA_ARCHIVE, PROTON_FEATURES, SourceDataError,
    _grid, _months, _numeric, parse_noaa_csv,
)
from .compatible_builder import window_index
from .legacy_protons import (
    LegacyProtonStore, SELECTION_POLICY, archive_url, parse_historical_protons,
    satellite_priority,
)

RECOVERY_VERSION = "historical-native-recovery-v2"
CHANNEL_RECOVERY_POLICY = "whole_month_channel_absence_fallback_v1"
HISTORICAL_FEATURES = ("Xs", "Xl", *PROTON_FEATURES)
EPS_REFERENCE_BANDS = {"P3": [9.0, 15.0], "P4": [15.0, 40.0],
                       "P5": [40.0, 80.0], "P6": [80.0, 165.0], "P7": [165.0, 500.0]}


class HistoricalArchiveAbsent(SourceDataError):
    """Every spacecraft in the declared monthly priority returned HTTP 404."""


def _validate_month(frame, start, stop):
    if frame.empty or frame.index.min() < start or frame.index.max() >= stop:
        raise SourceDataError("Historical archive has invalid or out-of-month timestamps")
    if np.any(frame.index.asi8 % pd.Timedelta(minutes=5).value):
        raise SourceDataError("Historical archive timestamps are not on the five-minute grid")


class HistoricalProtonStore(LegacyProtonStore):
    """All five proton channels share the existing historical P3/P7 cache."""

    def metadata(self, feature):
        if feature not in PROTON_FEATURES:
            raise KeyError(feature)
        result = CompatibleSourceStore.metadata(self, feature)
        result.update({"source": "NOAA NCEI EPS/EPEAD monthly uncorrected differential flux",
                       "satellite_selection": SELECTION_POLICY,
                       "old_EPS_nominal_band_MeV": EPS_REFERENCE_BANDS[feature],
                       "old_EPS_quality_limit": "Finite nonnegative values and documented fill; no per-sample flags published",
                       "EPEAD_quality": "W-labelled detector; QUAL_FLAG=0 and NUM_PTS>0",
                       "selection_note": "Baseline declared monthly spacecraft; an entirely absent channel may use the first subsequent declared spacecraft with native measurements for that whole month; partial gaps never trigger switching",
                       "channel_absence_recovery": CHANNEL_RECOVERY_POLICY,
                       "cross_satellite_response": "Native spacecraft responses retained; channel names do not establish cross-spacecraft equivalence"})
        return result

    info = metadata

    def range(self, feature, start, stop):
        previous = getattr(self, "_requested_feature", None)
        self._requested_feature = feature
        try:
            return super().range(feature, start, stop)
        finally:
            self._requested_feature = previous

    def quality_range(self, feature, start, stop):
        previous = getattr(self, "_requested_feature", None)
        self._requested_feature = feature
        try:
            return super().quality_range(feature, start, stop)
        finally:
            self._requested_feature = previous

    def _load_month(self, group, start):
        baseline = super()._load_month(group, start)
        feature = getattr(self, "_requested_feature", None)
        if group != "protons" or feature not in PROTON_FEATURES or baseline[feature].notna().any():
            # Never switch spacecraft to improve partial gaps or flux values.
            return baseline
        satellites = sorted(set(baseline.source_satellite.dropna().astype(str)) - {"unknown", "unavailable"})
        if len(satellites) != 1 or not satellites[0].startswith("GOES-"):
            return baseline
        primary = int(satellites[0].split("-")[-1])
        priority = satellite_priority(start)
        if primary not in priority:
            raise SourceDataError("Historical source is outside its declared spacecraft priority")
        primary_url = archive_url(primary, start)
        primary_records = [r for r in self.source_records if r.get("url") == primary_url and r.get("sha256")]
        if not primary_records:
            raise SourceDataError("Channel fallback lacks primary monthly source identity")
        primary_sha = primary_records[-1]["sha256"]
        key = ("recovered_protons_" + feature, start.strftime("%Y-%m"))
        if key in self._memory:
            self._memory.move_to_end(key)
            return self._memory[key]
        parsed = self.cache_dir / "parsed" / (key[0] + "_" + key[1] + "_whole_month_v1.csv")
        manifest = parsed.with_suffix(".json")
        if parsed.is_file() and manifest.is_file():
            saved = json.loads(manifest.read_text())
            if (saved.get("policy") == CHANNEL_RECOVERY_POLICY and saved.get("feature") == feature
                    and saved.get("primary_sha256") == primary_sha
                    and saved.get("sha256") == hashlib.sha256(parsed.read_bytes()).hexdigest()):
                frame = pd.read_csv(parsed, index_col="Time", float_precision="round_trip")
                frame.index = pd.to_datetime(frame.index, utc=True)
                if (not frame.index.equals(baseline.index)
                        or not {feature, "source_product", "source_satellite", "channel_status"}.issubset(frame)):
                    raise SourceDataError("Channel fallback cache lacks its complete grid or source identity")
                self._record(saved["source_record"])
                self._memory[key] = frame
                while len(self._memory) > self.memory_months:
                    self._memory.popitem(last=False)
                return frame
        attempted = [{"satellite": f"GOES-{primary}", "url": primary_url, "sha256": primary_sha,
                      "feature_valid_bins": 0, "reason": "channel_wholly_unavailable_in_higher_priority_archive"}]
        frame, chosen = baseline, None
        stop = start + pd.offsets.MonthBegin(1)
        for satellite in priority[priority.index(primary) + 1:]:
            url = archive_url(satellite, start)
            body = self._archive_body(url)
            if body is None:
                attempted.append({"satellite": f"GOES-{satellite}", "url": url, "http_status": 404,
                                  "reason": "archive_file_absent"})
                continue
            candidate = parse_historical_protons(body.decode("utf-8-sig"), satellite)
            _validate_month(candidate, start, stop)
            counts = candidate[list(PROTON_FEATURES)].notna().sum().astype(int).to_dict()
            record = {"satellite": f"GOES-{satellite}", "url": url,
                      "sha256": hashlib.sha256(body).hexdigest(), "feature_valid_bins": counts[feature],
                      "all_channel_valid_bins": counts}
            if not counts[feature]:
                attempted.append({**record, "reason": "channel_wholly_unavailable_in_higher_priority_archive"})
                continue
            frame = candidate.reindex(baseline.index)
            for name in ("channel_status", "source_product", "source_satellite"):
                frame[name] = frame[name].fillna("missing_observation" if name == "channel_status" else "unknown")
            chosen = record
            attempted.append({**record, "reason": "first_declared_spacecraft_with_any_observed_channel_bin"})
            break
        record = {"source": "historical_channel_month_recovery", "month": key[1], "feature": feature,
                  "selection_policy": CHANNEL_RECOVERY_POLICY,
                  "reason": "channel_wholly_unavailable_in_higher_priority_archive",
                  "attempted_sources": attempted, "chosen_source": chosen,
                  "partial_gap_spacecraft_switching": False,
                  "timestamp_semantics": "native_left_labelled_five_minute_average",
                  "cross_spacecraft_response": "Native measurements retain their detector response; no equal-response assertion"}
        self._record(record)
        parsed.parent.mkdir(parents=True, exist_ok=True)
        part = parsed.with_suffix(".csv.part")
        frame.to_csv(part, index_label="Time"); part.replace(parsed)
        part = manifest.with_suffix(".json.part")
        part.write_text(json.dumps({"policy": CHANNEL_RECOVERY_POLICY, "feature": feature,
            "primary_sha256": primary_sha, "sha256": hashlib.sha256(parsed.read_bytes()).hexdigest(),
            "source_record": record}, indent=2) + "\n")
        part.replace(manifest)
        self._memory[key] = frame
        while len(self._memory) > self.memory_months:
            self._memory.popitem(last=False)
        return frame

    def _record(self, record):
        record = dict(record)
        if record.get("product") in ("eps", "p17ew"):
            record["features"] = list(PROTON_FEATURES)
        super()._record(record)

    def _range(self, group, start, stop):
        if stop <= start:
            raise ValueError("stop must be later than start")
        frames = []
        for month in _months(start, stop):
            try:
                frame = self._load_month(group, month)
            except HistoricalArchiveAbsent as error:
                features = ("Xs", "Xl") if group == "xrs" else PROTON_FEATURES
                frame = pd.DataFrame(np.nan, index=_grid(month, month + pd.offsets.MonthBegin(1)), columns=features)
                frame["channel_status"] = "archive_month_absent"
                frame["source_product"] = "NOAA_archive_month_absent"
                frame["source_satellite"] = "unavailable"
                self._record({"source": "historical_archive_absence", "month": month.strftime("%Y-%m"),
                              "features": list(features), "reason": str(error)})
            frames.append(frame)
        frame = pd.concat(frames).sort_index()
        if frame.index.has_duplicates:
            raise SourceDataError("Historical source contains duplicate combined timestamps")
        return frame[(frame.index >= start) & (frame.index < stop)]

    def _legacy(self, group, start, stop):
        if group != "protons":
            raise KeyError(group)
        absent = []
        for satellite in satellite_priority(start):
            url = archive_url(satellite, start)
            body = self._archive_body(url)
            if body is None:
                absent.append(url)
                self._record({"url": url, "http_status": 404, "source_status": "archive_file_absent",
                              "selection_policy": SELECTION_POLICY})
                continue
            frame = parse_historical_protons(body.decode("utf-8-sig"), satellite)
            _validate_month(frame, start, stop)
            self._record({"url": url, "sha256": hashlib.sha256(body).hexdigest(),
                          "product": "eps" if satellite <= 12 else "p17ew", "satellite": f"GOES-{satellite}",
                          "features": list(PROTON_FEATURES), "selection_policy": SELECTION_POLICY,
                          "absent_higher_priority_files": absent, "uncorrected_differential": True,
                          "units": "protons/(cm^2 s sr MeV)",
                          "quality_control": "finite_nonnegative_documented_fill_no_flags" if satellite <= 12 else "QUAL_FLAG_zero_NUM_PTS_positive"})
            return frame
        raise HistoricalArchiveAbsent("No historical NOAA proton archive in declared priority: " + "; ".join(absent))


def xrs_archive_url(satellite, month):
    month = pd.Timestamp(month)
    last = (month + pd.offsets.MonthBegin(1) - pd.Timedelta(days=1)).day
    return (f"{NOAA_ARCHIVE}/{month:%Y/%m}/goes{satellite:02d}/csv/"
            f"g{satellite:02d}_xrs_5m_{month:%Y%m}01_{month:%Y%m}{last:02d}.csv")


def parse_historical_xrs(text, satellite):
    """Read native five-minute XRS averages with the product's available QC."""
    raw = parse_noaa_csv(text)
    result = pd.DataFrame(index=raw.index)
    for feature, old_name, new_name in (("Xs", "xs", "A"), ("Xl", "xl", "B")):
        if old_name in raw:
            if satellite >= 13:
                raise SourceDataError("GOES-13--15 XRS recovery requires quality and sample-count fields")
            values = _numeric(raw[old_name], -99999)
        else:
            cols = (new_name + "_AVG", new_name + "_QUAL_FLAG", new_name + "_NUM_PTS")
            if not set(cols).issubset(raw):
                raise SourceDataError("Historical XRS lacks native flux, quality or sample counts")
            values = _numeric(raw[cols[0]], -99999)
            count = pd.to_numeric(raw[cols[2]], errors="coerce")
            values = values.mask(pd.to_numeric(raw[cols[1]], errors="coerce") != 0)
            values = values.mask(count.isna() | (count <= 0))
        result[feature] = values.mask(values < 0)
    result["source_satellite"] = f"GOES-{satellite}"
    result["source_product"] = "NOAA_XRS_NATIVE_OPERATIONAL_5MIN"
    result["channel_status"] = ("measured_xrs_no_per_sample_quality_flags_published" if satellite <= 12
                                else "measured_xrs_quality_flag_zero_positive_samples")
    return result


class HistoricalXRSStore(HistoricalProtonStore):
    """Direct native XRS archive, separate from ISWA trailing-average caches."""

    def metadata(self, feature):
        if feature not in ("Xs", "Xl"):
            raise KeyError(feature)
        result = CompatibleSourceStore.metadata(self, feature)
        result.update({"source": "NOAA NCEI monthly native XRS five-minute archive",
                       "native_cadence": "5min", "output_cadence": "native left-labelled mean [t,t+5min)",
                       "bin_lookahead_minutes": 5, "satellite_selection": SELECTION_POLICY,
                       "old_XRS_quality_limit": "GOES-8--12: missing sentinels, no per-sample flags",
                       "GOES13_15_quality": "QUAL_FLAG=0 and NUM_PTS>0",
                       "calibration": "Native operational calibration; no independent cross-spacecraft rescaling"})
        return result

    info = metadata

    def _load_month(self, group, start):
        if group != "xrs":
            raise KeyError(group)
        key = (group, start.strftime("%Y-%m"))
        if key in self._memory:
            self._memory.move_to_end(key)
            return self._memory[key]
        stop = start + pd.offsets.MonthBegin(1)
        parsed = self.cache_dir / "parsed" / ("xrs_archive_" + key[1] + "_native_5m_v1.csv")
        manifest = parsed.with_suffix(".json")
        cached = False
        if parsed.is_file() and manifest.is_file():
            try:
                saved = json.loads(manifest.read_text())
                if saved.get("version") != RECOVERY_VERSION or saved.get("parsed_sha256") != hashlib.sha256(parsed.read_bytes()).hexdigest():
                    raise SourceDataError("Historical XRS cache checksum/version mismatch")
                frame = pd.read_csv(parsed, index_col="Time", parse_dates=["Time"], float_precision="round_trip")
                frame.index = pd.to_datetime(frame.index, utc=True)
                if not frame.index.equals(_grid(start, stop)) or not {"Xs", "Xl", "source_product", "source_satellite", "channel_status"}.issubset(frame):
                    raise SourceDataError("Historical XRS cache lacks complete grid or provenance")
                for record in saved["sources"]:
                    self._record(record)
                cached = True
            except (OSError, ValueError, KeyError, TypeError, SourceDataError):
                cached = False
        if not cached:
            if self.progress:
                self.progress("[HISTORICAL XRS] " + key[1])
            records, absent, frame = [], [], None
            for satellite in satellite_priority(start):
                url = xrs_archive_url(satellite, start)
                body = self._archive_body(url)
                if body is None:
                    record = {"url": url, "http_status": 404, "source_status": "archive_file_absent", "selection_policy": SELECTION_POLICY}
                    records.append(record); self._record(record); absent.append(url)
                    continue
                frame = parse_historical_xrs(body.decode("utf-8-sig"), satellite)
                _validate_month(frame, start, stop)
                record = {"url": url, "sha256": hashlib.sha256(body).hexdigest(), "product": "xrs_5m",
                          "satellite": f"GOES-{satellite}", "features": ["Xs", "Xl"],
                          "selection_policy": SELECTION_POLICY, "absent_higher_priority_files": absent,
                          "units": "W/m^2", "timestamp_semantics": "left-labelled_native_five-minute_mean",
                          "quality_control": "finite_nonnegative_documented_fill_no_flags" if satellite <= 12 else "QUAL_FLAG_zero_NUM_PTS_positive"}
                records.append(record); self._record(record)
                break
            if frame is None:
                raise HistoricalArchiveAbsent("No historical NOAA XRS archive in declared priority: " + "; ".join(absent))
            frame = frame.reindex(_grid(start, stop))
            for name in ("channel_status", "source_product", "source_satellite"):
                frame[name] = frame[name].fillna("missing_observation" if name == "channel_status" else "unknown")
            parsed.parent.mkdir(parents=True, exist_ok=True)
            part = parsed.with_suffix(".csv.part"); frame.to_csv(part, index_label="Time"); part.replace(parsed)
            part = manifest.with_suffix(".json.part")
            part.write_text(json.dumps({"version": RECOVERY_VERSION, "sources": records,
                                        "parsed_sha256": hashlib.sha256(parsed.read_bytes()).hexdigest()}, indent=2) + "\n")
            part.replace(manifest)
        self._memory[key] = frame
        while len(self._memory) > self.memory_months:
            self._memory.popitem(last=False)
        return frame


def _valid(values):
    return np.isfinite(values) & (values >= 0) & (values < 1e29)


def collect_historical_windows(feature, metadata, cache_dir, *, store=None,
                               existing_values=None, existing_status=None,
                               existing_quality=None, progress=print):
    """Collect raw windows or recover G-coded gaps in aligned source rows.

    Restore original missing masks before calling, and include previously
    excluded candidates. Inputs are copied. Existing D/I/E/M/H/S points never
    become observations merely because recovery is requested.
    """
    if feature not in HISTORICAL_FEATURES or "FlrOnset" not in metadata:
        raise ValueError("Historical recovery requires a GOES feature and FlrOnset")
    onsets = pd.to_datetime(metadata.FlrOnset, utc=True, format="mixed", errors="raise")
    if onsets.isna().any() or not onsets.between(pd.Timestamp("1998-01-01", tz="UTC"),
                                               pd.Timestamp("2014-01-01", tz="UTC"), inclusive="left").all():
        raise ValueError("Historical recovery requires onsets in 1998--2013")
    n = len(metadata)
    if existing_values is None:
        if existing_status is not None:
            raise ValueError("Existing status requires existing values")
        values = np.full((n, 288), np.nan)
        masks = np.full((n, 288), "G", dtype="U1")
    else:
        if existing_status is None:
            raise ValueError("Reusing values requires their original point statuses")
        values = np.array(existing_values, dtype=float, copy=True)
        supplied = np.asarray(existing_status)
        masks = (np.array([list(str(v)) for v in supplied], dtype="U1") if supplied.ndim == 1
                 else np.array(supplied, dtype="U1", copy=True))
        if values.shape != (n, 288) or masks.shape != values.shape or not np.isin(masks, list("OIEMDHSGU")).all():
            raise ValueError("Historical source values and masks require aligned 288-point rows")
        values[np.isin(masks, ["S", "G"])] = np.nan
        masks[~_valid(values) & np.isin(masks, ["O", "U"])] = "G"
        values[~_valid(values)] = np.nan
    if existing_quality is not None and len(existing_quality) != n:
        raise ValueError("Historical quality rows must align with metadata")
    quality = (existing_quality.reset_index(drop=True).copy() if existing_quality is not None
               else pd.DataFrame(index=range(n)))
    target = masks == "G"
    before_valid = _valid(values).sum(axis=1)
    recovered, causal_counts = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    products, satellites = [set() for _ in range(n)], [set() for _ in range(n)]
    source_segments = [[] for _ in range(n)]
    absent = []
    if store is None:
        cls = HistoricalXRSStore if feature in ("Xs", "Xl") else HistoricalProtonStore
        store = cls(cache_dir, progress=progress, memory_months=2)
    info = store.metadata(feature)
    lookahead = pd.Timedelta(minutes=int(info["bin_lookahead_minutes"]))
    months = onsets.dt.strftime("%Y-%m")
    for month in months[target.any(axis=1)].unique():
        positions = np.flatnonzero(months.eq(month).to_numpy() & target.any(axis=1))
        if progress:
            progress("[RECOVER] {} {}: {} candidate windows".format(feature, month, len(positions)))
        grids = {row: window_index(onsets.iloc[row]) for row in positions}
        low = min(grid[0] for grid in grids.values())
        high = max(grid[-1] for grid in grids.values()) + pd.Timedelta(minutes=5)
        try:
            source = store.range(feature, low, high)
            source_quality = store.quality_range(feature, low, high)
        except HistoricalArchiveAbsent as error:
            absent.append({"feature": feature, "onset_month": month, "windows": len(positions), "reason": str(error)})
            continue
        for row, grid in grids.items():
            raw = source.reindex(grid).to_numpy(dtype=float)
            q = source_quality.reindex(grid)
            if "channel_status" not in q or q.channel_status.isna().any():
                raise SourceDataError("Historical provenance does not cover the requested window")
            structural = q.channel_status.eq("outside_original_channel_coverage").to_numpy()
            causal = grid + lookahead > onsets.iloc[row]
            causal_counts[row] = int((causal & target[row]).sum())
            supported = target[row] & _valid(raw) & ~structural & ~causal
            values[row, supported], masks[row, supported] = raw[supported], "O"
            recovered[row] = int(supported.sum())
            masks[row, target[row] & structural] = "S"
            if supported.any():
                for field, output in (("source_product", products), ("source_satellite", satellites)):
                    if field not in q:
                        raise SourceDataError("Historical provenance lacks " + field)
                    output[row].update(q.loc[supported, field].astype(str))
                # Record the origin of every recovered point. Contiguous
                # segments keep this audit compact while retaining exact bins.
                previous = None
                for j in np.flatnonzero(supported):
                    identity = (str(q.iloc[j].source_product), str(q.iloc[j].source_satellite),
                                grid[j].strftime("%Y-%m"))
                    if previous == identity and source_segments[row][-1]["stop_bin_exclusive"] == int(j):
                        source_segments[row][-1]["stop_bin_exclusive"] = int(j + 1)
                    else:
                        source_segments[row].append({"start_bin": int(j), "stop_bin_exclusive": int(j + 1),
                            "source_product": identity[0], "source_satellite": identity[1], "source_month": identity[2]})
                    previous = identity
    quality["row_index"] = np.arange(n)
    if "sample_id" not in quality:
        quality["sample_id"] = ["historical-recovery-{}".format(i) for i in range(n)]
    if "origin" not in quality:
        quality["origin"] = "historical_native"
    quality["point_status"] = ["".join(row) for row in masks]
    quality["observed_points"] = (masks == "O").sum(axis=1)
    quality["recovered_measured_points"] = recovered
    quality["recovered_source_segments"] = [json.dumps(segments, sort_keys=True) for segments in source_segments]
    quality["recovery_causality_excluded_points"] = causal_counts
    quality["missing_points_after"] = (~_valid(values) | np.isin(masks, ["G", "S"])).sum(axis=1)
    quality["structural_missing_points"] = (masks == "S").sum(axis=1)
    quality["unavailable_channel"] = (masks == "S").any(axis=1)
    for field, additions in (("source_era", products), ("source_satellites", satellites)):
        previous = quality.get(field, pd.Series("", index=range(n))).fillna("").astype(str)
        quality[field] = [" | ".join(filter(None, [previous.iloc[i], *sorted(additions[i])])) for i in range(n)]
    previous = quality.get("source_method", pd.Series("", index=range(n))).fillna("").astype(str)
    quality["source_method"] = [v + ("; " if v else "") + "native_archive_recovery_no_imputation" for v in previous]
    report = {"version": RECOVERY_VERSION, "feature": feature, "candidate_windows": n,
              "requested_windows": int(target.any(axis=1).sum()), "recovered_points": int(recovered.sum()),
              "wholly_unavailable_before": int((before_valid == 0).sum()),
              "wholly_unavailable_after": int((~_valid(values).any(axis=1)).sum()),
              "absent_archive_intervals": absent + [r for r in getattr(store, "source_records", [])
                                                    if r.get("source") == "historical_archive_absence"], "source_metadata": info,
              "source_records": list(getattr(store, "source_records", [])),
              "gap_policy": "Native measurements only; no interpolation or response estimation"}
    return values, quality, report
