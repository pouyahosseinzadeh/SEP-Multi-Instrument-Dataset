"""One observation-based SEP labeling procedure for all requested years.

Published labels are reference information, never a replacement for missing
integral-flux observations. Original references and label disagreements remain
in the audit. Acquisition caches are reused by the existing source providers.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .compatible_baseline import read_original_metadata
from .compatible_catalogs import ASSOCIATION_RULE, RISE_CRITERION, _date_bounds, fetch_goes_flares, goes_class_flux, label_flare_events
from .flare_integrity import normalize_noaa_region
from .offline import require_network_access

UNIFORM_LABEL_VERSION = "full-period-observed-distinct-rises-v2"
SOURCE_ID = "uniform_source_id"
NOAA_XRS_URL = "https://www.ngdc.noaa.gov/stp/space-weather/solar-data/solar-features/solar-flares/x-rays/goes/xrs/"
NOAA_XRS_FORMAT_URL = NOAA_XRS_URL + "documentation/miscellaneous/software/xraydatareports.pro"


class CandidateCoverageError(RuntimeError):
    """An unavailable candidate catalog cannot establish an empty flare year."""


def _noaa_clock(day, value, *, optional=False):
    value = value.strip()
    if optional and not value:
        return pd.NaT
    if not re.fullmatch(r"\d{4}", value):
        raise ValueError("Invalid NOAA HHMM value: " + repr(value))
    hour, minute = int(value[:2]), int(value[2:])
    if (hour == 24 and minute != 0) or hour > 24 or minute > 59:
        raise ValueError("Invalid NOAA HHMM value: " + repr(value))
    return day + pd.Timedelta(hours=hour, minutes=minute)


def parse_noaa_xrs_report(text, *, year, source_url=None):
    """Parse the documented NOAA annual GOES XRS fixed-width report.

    The official format uses columns 6--11 for YYMMDD, 14--17 for
    onset, 19--22 for end, 24--27 for peak, 60/62--63 for GOES class
    and tenths, 73--80 for XRS fluence in J/m², and 81--85 for region.
    Columns 1--2 are report type 31; columns 3--5 are a reporting station,
    not necessarily 777 (the 1998 archive also contains 403). The GOES
    source field and all required fields are validated before selecting C/M/X.
    A blank, HTML, malformed, or wrong-year response is never a zero-flare
    observation. Positions and regions remain missing when not reported.
    """
    rows, total_records, station_counts = [], 0, {}
    source_url = source_url or NOAA_XRS_URL + "goes-xrs-report_{}.txt".format(year)
    if isinstance(text, bytes):
        text = text.decode("ascii")
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip(" \t\r\n\x1a"):
            continue
        try:
            if (len(line) < 71 or not re.fullmatch(r"31[0-9]{3}", line[:5])
                    or not re.fullmatch(r"[0-9]{6}", line[5:11])):
                raise ValueError("Not a NOAA GOES XRS fixed-width record")
            if line[67:71] != "GOES":
                raise ValueError("NOAA XRS record lacks the GOES source indicator")
            if int(line[5:7]) != int(year) % 100:
                raise ValueError("Record year differs from annual report year")
            day = pd.Timestamp(year=int(year), month=int(line[7:9]), day=int(line[9:11]), tz="UTC")
            onset = _noaa_clock(day, line[13:17])
            end = _noaa_clock(day, line[18:22], optional=True)
            peak = _noaa_clock(day, line[23:27], optional=True)
            if pd.notna(end) and end < onset:
                end += pd.Timedelta(days=1)
            if pd.notna(peak) and peak < onset:
                peak += pd.Timedelta(days=1)
            major, tenths = line[59], line[61:63].strip()
            if major not in "ABCMX" or not tenths.isdigit() or int(tenths) <= 0:
                raise ValueError("Missing or invalid GOES class")
            class_name = "{}{:.1f}".format(major, int(tenths) / 10.)
            total_records += 1
            station = line[2:5]
            station_counts[station] = station_counts.get(station, 0) + 1
            if major not in "CMX":
                continue
            lat = lon = np.nan
            location = line[28:34]
            if re.fullmatch(r"[NS]\d{2}[EW]\d{2}", location):
                lat = int(location[1:3]) * (1 if location[0] == "N" else -1)
                lon = int(location[4:6]) * (1 if location[3] == "W" else -1)
            region = line[80:85].strip()
            if region and not region.isdigit():
                raise ValueError("Malformed NOAA active-region number")
            fluence_text = line[72:80].strip()
            fluence = float(fluence_text) if fluence_text else np.nan
            rows.append({
                "FlrOnset": onset, "Flrmaxtime": peak, "Flrendtime": end,
                "event_date": onset.strftime("%m/%d/%y"), "start_time": onset,
                "peak_time": peak, "end_time": end,
                "xrsclass": class_name, "goes_major_class": major,
                "Peak Flux": goes_class_flux(class_name),
                "Rise Time": (peak - onset).total_seconds() / 3600 if pd.notna(peak) else np.nan,
                "Duration": (end - onset).total_seconds() / 3600 if pd.notna(end) else np.nan,
                "Fluence": fluence, "FlrLon": lon, "FlrLat": lat,
                "goes_location": location if pd.notna(lat) else np.nan,
                "noaa_active_region": int(region) if region else np.nan,
                "_flare_id": "NOAA-XRS-{}-{}".format(year, line_number),
                "_source_url": source_url, "_source_record_line": line_number,
                "_source_report_type": line[:2], "_source_station_code": station,
                "_peak_flux_basis": "reported_GOES_class",
            })
        except (ValueError, TypeError, OverflowError) as exc:
            raise CandidateCoverageError("Invalid NOAA XRS report {} line {}: {}".format(year, line_number, exc)) from exc
    if total_records == 0:
        raise CandidateCoverageError("NOAA XRS report {} contains no verified flare records; candidate coverage is unresolved".format(year))
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["FlrOnset", "xrsclass", "Peak Flux", "_flare_id"])
    frame.attrs["annual_report"] = {"year": int(year), "source_url": source_url,
                                    "format_url": NOAA_XRS_FORMAT_URL,
                                    "total_verified_records": total_records,
                                    "report_type": "31", "station_record_counts": station_counts,
                                    "selected_C_M_X_records": len(frame)}
    return frame


def fetch_noaa_xrs_flares(start, end, cache_dir, *, downloader=None, retries=3):
    """Read/cache official annual XRS lists, including competing-flare halos.

    Successful raw responses and their checksums are retained. Existing valid
    cached reports are reused. No labels are obtained from this flare catalog;
    the same independent observed integral-flux rule labels every candidate.
    """
    first, stop = _date_bounds(start, end)
    low, high = first - pd.Timedelta(hours=6), stop + pd.Timedelta(hours=6)
    root, frames, records = Path(cache_dir) / "noaa_xrs", [], []
    root.mkdir(parents=True, exist_ok=True)
    if downloader is None:
        import requests

        def downloader(url):
            response = requests.get(url, timeout=(20, 120))
            response.raise_for_status()
            return response.content
    for year in range(low.year, (high - pd.Timedelta(nanoseconds=1)).year + 1):
        filename = "goes-xrs-report_{}.txt".format(year)
        url, path = NOAA_XRS_URL + filename, root / filename
        frame, errors = None, []
        if path.is_file():
            try:
                frame = parse_noaa_xrs_report(path.read_bytes(), year=year, source_url=url)
            except (CandidateCoverageError, UnicodeError, OSError) as exc:
                errors.append("cached: " + str(exc))
        if frame is None:
            require_network_access(url, path)
            for attempt in range(retries):
                try:
                    body = downloader(url)
                    frame = parse_noaa_xrs_report(body, year=year, source_url=url)
                    part = path.with_suffix(path.suffix + ".part")
                    part.write_bytes(body if isinstance(body, bytes) else body.encode("ascii"))
                    part.replace(path)
                    break
                except Exception as exc:
                    errors.append(str(exc))
                    if attempt + 1 < retries:
                        time.sleep(1 + attempt)
        if frame is None:
            raise CandidateCoverageError("NOAA historical flare candidates unavailable for {}: {}".format(year, "; ".join(errors)))
        record = dict(frame.attrs["annual_report"], path=str(path), sha256=_sha(path))
        sidecar = path.with_suffix(".source.json")
        part = sidecar.with_suffix(sidecar.suffix + ".part")
        part.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        part.replace(sidecar)
        records.append(record)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["FlrOnset"] = pd.to_datetime(combined.FlrOnset, utc=True)
    combined = combined[combined.FlrOnset.ge(low) & combined.FlrOnset.lt(high)].reset_index(drop=True)
    combined["_in_requested_range"] = combined.FlrOnset.ge(first) & combined.FlrOnset.lt(stop)
    combined.attrs["source_records"] = records
    combined.attrs["candidate_source"] = "NOAA_NCEI_GOES_XRS_annual_reports"
    return combined


def fetch_uniform_flare_candidates(start, end, cache_dir):
    """Use NOAA annual reports before 2010, and the cached SWPC/HEK query later.

    HEK's empty pre-SDO response is not evidence of historical flare absence.
    NOAA's annual files provide the actual 2008/2009 C/M/X records. Queries
    crossing 2010 use both sources and retain their independent provenance.
    """
    first, stop = _date_bounds(start, end)
    transition = pd.Timestamp("2010-01-01", tz="UTC")
    frames, records = [], []
    if first < transition:
        frame = fetch_noaa_xrs_flares(first, min(stop, transition) - pd.Timedelta(nanoseconds=1), cache_dir)
        records.extend(frame.attrs.get("source_records", []))
        frames.append(frame)
    if stop > transition:
        frame = fetch_goes_flares(max(first, transition), stop - pd.Timedelta(nanoseconds=1), cache_dir)
        if frame.empty:
            raise CandidateCoverageError("The SWPC/HEK query returned no verified candidates; this cannot establish complete candidate coverage")
        frames.append(frame)
        records.append({"source": "SWPC_GOES_via_HEK", "start": max(first, transition).isoformat(),
                        "stop_exclusive": stop.isoformat(), "selected_C_M_X_records": len(frame)})
    result = pd.concat(frames, ignore_index=True, sort=False)
    result.attrs["source_records"] = records
    result.attrs["candidate_source"] = "NOAA_NCEI_GOES_XRS_and_SWPC_HEK"
    return result


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reference(value):
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return int(number) if pd.notna(number) and number in (0, 1) else None


def _metadata_from_dir(root):
    """Read metadata only; the predictor matrices are neither read nor copied."""
    root = Path(root)
    manifest_path = root / "dataset_manifest.json"
    if not manifest_path.is_file():
        return None, None
    manifest = json.loads(manifest_path.read_text())
    entries = manifest.get("feature_files", [])
    if not entries:
        return None, None
    entry = next((item for item in entries if item.get("feature") == "Xl"), entries[0])
    filename = entry.get("filename", "")
    if Path(filename).name != filename:
        raise ValueError("Candidate metadata feature path must be a direct child")
    path = root / filename
    if not path.is_file():
        return None, None
    columns = manifest.get("metadata_columns")
    if columns is None:
        header = pd.read_csv(path, nrows=0).columns.tolist()
        columns = header[:-288]
    return pd.read_csv(path, usecols=columns, float_precision="round_trip", low_memory=False), path


def _prepare(frame, source, *, references):
    result = frame.copy().reset_index(drop=True)
    if "FlrOnset" not in result:
        raise ValueError("Candidate flare metadata requires FlrOnset")
    result["FlrOnset"] = pd.to_datetime(result.FlrOnset, utc=True, format="mixed", errors="raise")
    if result.FlrOnset.isna().any():
        raise ValueError("Candidate flare metadata contains missing onsets")
    result["_candidate_source"] = source
    result["_source_row_index"] = np.arange(len(result))
    if source == "published_historical_catalog":
        # The inherited metadata are from the published input catalog, not a
        # fresh HEK response; retain that distinction in the association audit.
        result["_source_url"] = "https://doi.org/10.5281/zenodo.17595580"
        result["_peak_flux_basis"] = "reported_historical_peak_xray_flux"
    result["_original_event_type"] = (result.event_type.map(_reference) if references and "event_type" in result
                                       else pd.Series([None] * len(result), dtype=object))
    return result


def _deduplicate(frames):
    """Merge exact-onset aliases while preserving conflicting known regions.

    An onset with a single known region can enrich an unknown region. Distinct
    known regions at that onset remain separate for the physical-identity audit.
    This selection never uses a supplied SEP/NSEP label.
    """
    combined = pd.concat(frames, ignore_index=True, sort=False)
    rows = []
    for onset, group in combined.groupby("FlrOnset", sort=True):
        regions = group.get("noaa_active_region", pd.Series(None, index=group.index, dtype=object)).map(normalize_noaa_region)
        known = sorted(set(regions.dropna()))
        buckets = [("", group)] if len(known) <= 1 else [(str(region or ""), group.loc[regions.fillna("").eq(region or "")])
                                                       for region in [*known, None] if regions.fillna("").eq(region or "").any()]
        for region, subset in buckets:
            record = subset.iloc[0].to_dict()
            # Preferred archival metadata are retained; actual known values can
            # fill absent metadata without inferring a physical quantity.
            for _, other in subset.iloc[1:].iterrows():
                for column, value in other.items():
                    if column.startswith("_") or column == "event_type":
                        continue
                    if (column not in record or pd.isna(record[column])) and pd.notna(value):
                        record[column] = value
            actual_region = known[0] if len(known) == 1 else region
            if actual_region and normalize_noaa_region(record.get("noaa_active_region")) is None:
                record["noaa_active_region"] = actual_region
            refs = [{"source": str(item._candidate_source), "source_row_index": int(item._source_row_index),
                     "event_type": _reference(item._original_event_type)}
                    for _, item in subset.iterrows() if _reference(item._original_event_type) is not None]
            identity = onset.isoformat() + "|" + str(actual_region)
            record[SOURCE_ID] = hashlib.sha256(identity.encode()).hexdigest()[:24]
            record["_flare_id"] = record[SOURCE_ID]
            record["_reference_labels"] = json.dumps(refs, sort_keys=True)
            # An inherited label must not affect physical-identity grouping or
            # act as a fallback if observations cannot establish a new label.
            record.pop("event_type", None)
            rows.append(record)
    return pd.DataFrame(rows).sort_values(["FlrOnset", SOURCE_ID]).reset_index(drop=True)


def assemble_uniform_candidates(existing_dirs=(), *, cache_dir,
                                start_date="1998-01-01", end_date="2025-12-31",
                                historical_metadata=None, supplement_years=None,
                                fetcher=None, fetch_boundary_halos=True, metadata_columns=None):
    """Assemble archival and cached flare records, querying uncovered years.

    Checksummed full cached ``flare_cohort.csv`` files establish year coverage;
    feature files and resolved-label files supply comparison labels only.
    Empty historical years are explicitly queried rather than assumed inactive.
    ``fetcher`` has the existing fetch_goes_flares(start, end, cache_dir) API.
    """
    first, stop = _date_bounds(start_date, end_date)
    historical = read_original_metadata() if historical_metadata is None else historical_metadata.copy()
    prepared = _prepare(historical, "published_historical_catalog", references=True)
    frames = [prepared]
    sources, full_candidate_years = [], set()
    for value in existing_dirs:
        root = Path(value)
        raw = root / "flare_cohort.csv"
        if raw.is_file():
            frame = pd.read_csv(raw, float_precision="round_trip", low_memory=False)
            part = _prepare(frame, str(raw), references=False)
            frames.append(part)
            raw_sha = _sha(raw)
            checkpoint_path = root / "label_checkpoint.json"
            if checkpoint_path.is_file():
                checkpoint = json.loads(checkpoint_path.read_text())
                config = checkpoint.get("config", {})
                if checkpoint.get("sha256", {}).get(raw.name) == raw_sha:
                    cached_start = pd.to_datetime(config.get("extension_start"), utc=True, errors="coerce")
                    cached_end = pd.to_datetime(config.get("end_date_inclusive"), utc=True, errors="coerce")
                    if pd.notna(cached_start) and pd.notna(cached_end):
                        for year in range(cached_start.year, cached_end.year + 1):
                            year_start = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
                            year_end = pd.Timestamp(year=year, month=12, day=31, tz="UTC")
                            if cached_start <= year_start and cached_end >= year_end:
                                full_candidate_years.add(year)
            sources.append({"path": str(raw), "sha256": raw_sha, "role": "candidate_records"})
        labels_path = root / "extension_samples.csv"
        if labels_path.is_file():
            labels = pd.read_csv(labels_path, float_precision="round_trip", low_memory=False)
            frames.append(_prepare(labels, str(labels_path), references=True))
            sources.append({"path": str(labels_path), "sha256": _sha(labels_path), "role": "reference_labels"})
        metadata, metadata_path = _metadata_from_dir(root)
        if metadata is not None:
            frames.append(_prepare(metadata, str(metadata_path), references=True))
            sources.append({"path": str(metadata_path), "sha256": _sha(metadata_path), "role": "reference_labels"})

    fetcher = fetch_uniform_flare_candidates if fetcher is None else fetcher
    cache_dir = Path(cache_dir)
    requested_years = list(range(first.year, (stop - pd.Timedelta(nanoseconds=1)).year + 1))
    historical_years = set(prepared.FlrOnset.dt.year.unique())
    if supplement_years is None:
        supplement_years = [year for year in requested_years if year <= 2013 and year not in historical_years]
    supplement_years = set(int(year) for year in supplement_years)
    queries = []
    for year in requested_years:
        need_query = (year in supplement_years) or (year >= 2014 and year not in full_candidate_years)
        if not need_query:
            continue
        low, high = max(first, pd.Timestamp(year=year, month=1, day=1, tz="UTC")), min(stop, pd.Timestamp(year=year+1, month=1, day=1, tz="UTC"))
        fetched = fetcher(low, high - pd.Timedelta(nanoseconds=1), cache_dir / "flares")
        source_records = fetched.attrs.get("source_records", [])
        # An empty, unverified response cannot certify an absent historical
        # population. A valid NOAA annual report may contain only B/A flares.
        if fetched.empty and not any(item.get("total_verified_records", 0) > 0 for item in source_records):
            raise CandidateCoverageError("No verified candidate catalog records for {}; candidate coverage remains unresolved".format(year))
        frames.append(_prepare(fetched, fetched.attrs.get("candidate_source", "GOES_catalog_{}".format(year)), references=False))
        queries.append({"start": low.isoformat(), "stop_exclusive": high.isoformat(),
                        "reason": "missing_candidate_year", "source_records": source_records,
                        "returned_candidate_records": len(fetched)})
    if fetch_boundary_halos:
        for stamp in (first, stop - pd.Timedelta(nanoseconds=1)):
            day = stamp.normalize()
            fetched = fetcher(day, day.strftime("%Y-%m-%d"), cache_dir / "flares")
            frames.append(_prepare(fetched, fetched.attrs.get("candidate_source", "GOES_boundary_{}".format(day.date())), references=False))
            queries.append({"date": str(day.date()), "reason": "association_boundary_halo",
                            "source_records": fetched.attrs.get("source_records", []),
                            "returned_candidate_records": len(fetched)})
    candidates = _deduplicate(frames)
    candidates = candidates[candidates.FlrOnset.ge(first - pd.Timedelta(hours=6))
                            & candidates.FlrOnset.lt(stop + pd.Timedelta(hours=6))].reset_index(drop=True)
    candidates["_in_requested_range"] = candidates.FlrOnset.ge(first) & candidates.FlrOnset.lt(stop)
    if not candidates._in_requested_range.any():
        raise RuntimeError("No candidate flares in the requested full-period label range")
    report = {"version": UNIFORM_LABEL_VERSION, "start": first.isoformat(), "stop_exclusive": stop.isoformat(),
              "queries": queries, "existing_sources": sources,
              "target_candidates": int(candidates._in_requested_range.sum()),
              "boundary_candidates": int((~candidates._in_requested_range).sum()),
              "candidate_counts_by_year": candidates.loc[candidates._in_requested_range].FlrOnset.dt.year.value_counts().sort_index().to_dict()}
    if metadata_columns is not None:
        report["metadata_columns"] = list(metadata_columns)
    return candidates, report


def relabel_uniform_candidates(candidates, *, flux_provider, metadata_columns=None):
    """Apply strict observed-flux labels and quantify original-label agreement.

    A missing label observation is excluded, never assigned a negative label.
    Original labels are retained only in audit columns. Downstream processing
    must repeat its global temporal-overlap selection using these new labels.
    """
    if SOURCE_ID not in candidates or candidates[SOURCE_ID].duplicated().any():
        raise ValueError("Uniform candidate source identifiers must be present and unique")
    work = candidates.copy()
    work["_flare_id"] = work[SOURCE_ID]
    labels, audit = label_flare_events(work, flux_provider=flux_provider, strictcoverage=True)
    lookup = work.set_index(SOURCE_ID)
    audit["original_label_references"] = audit.flare_id.map(lookup._reference_labels if "_reference_labels" in lookup
                                                           else pd.Series("[]", index=lookup.index))
    original_values, original_unique = [], []
    for value in audit.original_label_references:
        refs = json.loads(value)
        values = sorted({int(item["event_type"]) for item in refs})
        original_values.append(json.dumps(values))
        original_unique.append(values[0] if len(values) == 1 else np.nan)
    audit["original_label_values"] = original_values
    audit["original_event_type"] = original_unique
    audit["candidate_source"] = audit.flare_id.map(lookup["_candidate_source"] if "_candidate_source" in lookup else pd.Series("supplied", index=lookup.index))
    audit["candidate_source_row_index"] = audit.flare_id.map(lookup["_source_row_index"] if "_source_row_index" in lookup else pd.Series(np.arange(len(lookup)), index=lookup.index))
    audit["label_comparison"] = np.where(audit.original_event_type.isna(), "no_unique_original_label",
                                          np.where(audit.event_type.isna(), "unresolved_observed_label",
                                                   np.where(audit.event_type.eq(audit.original_event_type), "agreement", "changed")))
    # A deliberately unselected competing flare is not a missing-observation
    # failure, and must not be presented as a changed SEP-to-NSEP label.
    competing = audit.status.eq("competing_flare_not_selected")
    audit.loc[competing, "label_comparison"] = "excluded_competing_flare"
    audit["label_period"] = np.where(pd.to_datetime(audit.FlrOnset, utc=True).dt.year.le(2013), "1998_2013", "2014_onward")
    audit["uniform_row_index"] = np.nan
    if not labels.empty:
        row_map = pd.Series(np.arange(len(labels)), index=labels[SOURCE_ID])
        audit["uniform_row_index"] = audit.flare_id.map(row_map)
    groups = []
    for period, group in audit.groupby("label_period", sort=True):
        comparable = group.label_comparison.isin(["agreement", "changed"])
        agreements = int(group.label_comparison.eq("agreement").sum())
        groups.append({"period": period, "candidates": len(group), "resolved": int(group.event_type.notna().sum()),
                       "original_labels_comparable": int(comparable.sum()), "agreement": agreements,
                       "changed": int(group.label_comparison.eq("changed").sum()),
                       "excluded_competing_flares": int(group.label_comparison.eq("excluded_competing_flare").sum()),
                       "unresolved_observed_labels": int(group.label_comparison.eq("unresolved_observed_label").sum()),
                       "agreement_fraction": agreements / int(comparable.sum()) if comparable.any() else None})
    report = {"version": UNIFORM_LABEL_VERSION, "association_rule": ASSOCIATION_RULE,
              "association_unit": "distinct_observed_rearmed_rise", "rise_criterion": RISE_CRITERION,
              "peak_interval": "candidate_crossing_to_continuous_episode_end",
              "strict_label_coverage": True, "label_origin": "same_observed_corrected_integral_flux_rule_for_all_years",
              "periods": groups, "status_counts": audit.status.value_counts().to_dict(),
              "original_label_fallback": False,
              "note": "Agreement is evaluated only where observations establish a new label and a unique original label is available."}
    if metadata_columns is not None:
        labels = labels.reindex(columns=list(metadata_columns)).copy()
        if "Unnamed: 0" in labels:
            labels["Unnamed: 0"] = np.arange(len(labels))
    return labels, audit, report
