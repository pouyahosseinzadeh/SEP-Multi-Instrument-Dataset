"""Reuse immutable observations before assigning the new full-period labels."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .compatible_builder import _atomic_csv, _atomic_json, file_sha256, window_index
from .compatible_baseline import assert_metadata_equal
from .compatible_sources import CompatibleSourceStore, LEGACY_END, PROTON_FEATURES
from .enhanced_builder import feature_columns
from .flare_integrity import normalize_noaa_region
from .historical_recovery import collect_historical_windows, RECOVERY_VERSION
from .repair_sources import RepairAdapter, BAD_CALIBRATION

VERSION = "uniform-label-native-source-mapping-v1"
UNIFORM_AUDITS = ("uniform_metadata.csv", "uniform_label_audit.csv", "uniform_label_report.json",
                  "uniform_candidate_report.json", "uniform_label_sources.json")
INDEPENDENT_FILES = ("independent_validation_manifest.json", "independent_validation_plan.json",
                     "independent_pooled_metrics.csv", "independent_daily_metrics.csv",
                     "independent_overall_metrics.csv", "independent_bias_error.csv")


def _utc_dates(values):
    result = pd.to_datetime(values, utc=True, format="mixed", errors="raise")
    if result.isna().any():
        raise ValueError("Source mapping requires nonmissing flare onsets")
    return result


def _regions(frame):
    result = pd.Series(None, index=range(len(frame)), dtype=object)
    for column in ("noaa_active_region", "noaa_region", "active_region"):
        if column in frame:
            result = result.fillna(frame[column].reset_index(drop=True).map(normalize_noaa_region))
    return result


def _strings(masks):
    return ["".join(row) for row in masks]


def _list(value):
    if value is None or (not isinstance(value, (list, str)) and pd.isna(value)):
        return []
    result = json.loads(value) if isinstance(value, str) else value
    if not isinstance(result, list):
        raise ValueError("Source calibration identifiers must be JSON lists")
    return result


class ScienceAdapter:
    """Read old raw masks under old labels, then map observations by flare time.

    Label changes never alter the original availability-bundle lookup. Only
    missing source slots are backfilled; observed anchors remain unchanged.
    """

    def __init__(self, root, original_manifest, metadata, label_audit, *, cache_dir,
                 calibration_bank=None, historical_masks=None, base_adapter=None):
        self.root, self.manifest = Path(root), original_manifest
        self.metadata = metadata.reset_index(drop=True).copy()
        self.columns = original_manifest["metadata_columns"]
        if list(self.metadata.columns) != self.columns or not len(self.metadata):
            raise ValueError("Uniform metadata must preserve original metadata columns")
        if not self.metadata.event_type.isin([0, 1]).all():
            raise ValueError("Uniform metadata requires resolved binary labels")
        self.dates = _utc_dates(self.metadata.FlrOnset)
        if self.dates.duplicated().any():
            raise ValueError("Uniform source mapping requires unique flare onsets")
        self.original_rows = original_manifest["total_rows_per_feature"]
        reference = next(e for e in original_manifest["feature_files"] if e["feature"] == "Xl")
        self.old_metadata = pd.read_csv(self.root / reference["filename"], usecols=self.columns,
                                       low_memory=False, float_precision="round_trip")
        if len(self.old_metadata) != self.original_rows:
            raise ValueError("Original source metadata row count changed")
        old_dates = _utc_dates(self.old_metadata.FlrOnset)
        old_regions, new_regions = _regions(self.old_metadata), _regions(self.metadata)
        groups = {}
        for row, stamp in enumerate(old_dates):
            groups.setdefault(stamp, []).append(row)
        self.source_rows = []
        for row, stamp in enumerate(self.dates):
            matches = groups.get(stamp, [])
            region = new_regions.iloc[row]
            compatible = [i for i in matches if region is None or old_regions.iloc[i] is None
                          or old_regions.iloc[i] == region]
            if region is None and len({old_regions.iloc[i] for i in compatible if old_regions.iloc[i] is not None}) > 1:
                raise ValueError("Ambiguous known active regions share a flare onset: " + str(stamp))
            self.source_rows.append(compatible)
        self.sample_ids = pd.Series([hashlib.sha256(
            ("uniform-flare-v1|" + stamp.isoformat() + "|" + str(int(label))).encode()).hexdigest()[:32]
            for stamp, label in zip(self.dates, self.metadata.event_type)], dtype=str)
        self.base = base_adapter or RepairAdapter(self.root, original_manifest,
            calibration_bank=calibration_bank, historical_masks=historical_masks,
            allow_calibration_change=True)
        self.cache_dir = Path(cache_dir)
        self.store = CompatibleSourceStore(self.cache_dir, memory_months=2)
        self.label_audit = label_audit.copy()
        self.recovery_reports, self.annual_reports = {}, {}
        self.unsupported_rows = set()
        self.native_overlap_records = {}
        self.uniform_audit_dir = None
        metadata_sha = hashlib.sha256(self.metadata.to_csv(index=False).encode()).hexdigest()
        audit_sha = hashlib.sha256(self.label_audit.to_csv(index=False).encode()).hexdigest()
        self.config = {"adapter_version": VERSION, "base_adapter": copy.deepcopy(self.base.config),
            "metadata_sha256": metadata_sha, "label_audit_sha256": audit_sha,
            "mapping_policy": "exact_UTC_onset_and_compatible_known_region; ambiguous_values_fail",
            "recovery_version": RECOVERY_VERSION,
            "historical_timing_policy": "conservative_five_minute_left_label_guard; reject source bins ending after flare onset before native recovery; explicit exception to anchor preservation",
            "reuse_policy": "restore_original_raw_masks_with_original_labels_before_mapping",
            "uniform_labeling": {"metadata_sha256": metadata_sha, "audit_sha256": audit_sha}}
        self.independent_dir = Path(__file__).resolve().parents[1] / "calibration" / "independent_validation"
        self.independent_hashes = {name: file_sha256(self.independent_dir / name)
                                  for name in INDEPENDENT_FILES if (self.independent_dir / name).is_file()}
        self.config["independent_calibration_evidence_sha256"] = self.independent_hashes.copy()
        self.independent_report = (json.loads((self.independent_dir / INDEPENDENT_FILES[0]).read_text())
                                   if INDEPENDENT_FILES[0] in self.independent_hashes else {})
        expected_bank = getattr(self.base, "bank_sha", self.base.config.get("calibration_bank_sha256"))
        self.independent_bank_match = (expected_bank is not None
                                      and self.independent_report.get("bank_sha256") == expected_bank)
        self.independent_files_complete = set(INDEPENDENT_FILES).issubset(self.independent_hashes)

    def _mapped(self, entry):
        old, old_q = self.base.read_feature(entry, self.columns, self.original_rows)
        feature = entry["feature"]
        if list(old.columns) != self.columns + feature_columns(feature) or len(old_q) != self.original_rows:
            raise ValueError("Original repair adapter changed source schema")
        # Historical feature CSVs serialize scalar metadata at slightly
        # different precision. Use the established metadata-only policy;
        # labels, identities, dates, missingness and later years stay exact.
        assert_metadata_equal(old[self.columns], self.old_metadata)
        source = old[feature_columns(feature)].to_numpy(dtype=float)
        source_masks = np.array([list(str(v)) for v in old_q.point_status], dtype="U1")
        if source.shape != source_masks.shape or source.shape != (self.original_rows, 288):
            raise ValueError("Original repaired source masks are not aligned")
        source[~np.isfinite(source) | (source < 0) | (source >= 1e29) | np.isin(source_masks, ["G", "S"])] = np.nan
        # U is promoted only after the immutable original raw measurement hash
        # has been verified. A finite inherited value alone is not evidence.
        report = self.base.reports.get("historical_mask_report", {})
        proof = report.get("features", {}).get(feature, {})
        if report.get("status") == "passed" and proof.get("observed_anchor_hash_verified") is True:
            historical = _utc_dates(old.FlrOnset).lt(pd.Timestamp("2014-01-01", tz="UTC")).to_numpy()
            source_masks[historical[:, None] & (source_masks == "U")] = "O"
        n = len(self.metadata)
        values, masks = np.full((n, 288), np.nan), np.full((n, 288), "G", dtype="U1")
        q = old_q.iloc[np.zeros(n, dtype=int)].copy().reset_index(drop=True)
        # Do not let the first old sample's metadata/provenance leak into new rows.
        for column in q:
            q[column] = pd.Series([None] * n, dtype=object)
        for new_row, matches in enumerate(self.source_rows):
            if not matches:
                continue
            first = matches[0]
            for other in matches[1:]:
                if (not np.array_equal(source[first], source[other], equal_nan=True)
                        or not np.array_equal(source_masks[first], source_masks[other])):
                    raise ValueError("Different source windows share an ambiguous flare onset: " + str(self.dates.iloc[new_row]))
            values[new_row], masks[new_row] = source[first], source_masks[first]
            q.iloc[new_row] = old_q.iloc[first]
        q["uniform_original_source_rows"] = [json.dumps(v) for v in self.source_rows]
        q["uniform_original_event_types"] = [json.dumps(sorted(set(int(self.old_metadata.event_type.iloc[i]) for i in v)))
                                                for v in self.source_rows]
        q["uniform_original_raw_missing_points"] = q.get("historical_raw_missing_points", pd.Series(np.nan, index=range(n)))
        q["row_index"], q["sample_id"] = np.arange(n), self.sample_ids
        q["point_status"] = _strings(masks)
        for column, default in (("source_calibration_keys", "[]"), ("calibration_ids", "[]"),
                ("origin", "uniform_new_candidate"), ("source_method", "new_candidate_native_collection"),
                ("source_era", ""), ("source_satellites", ""),
                ("unsupported_calibration_row", False), ("mixed_proton_transition_window", False),
                ("calibration_out_of_domain_points", 0)):
            q[column] = q[column].fillna(default) if column in q else default
        return values, masks, q

    def _new_native_rows(self, feature, values, masks, quality):
        new_rows = np.array([not rows for rows in self.source_rows])
        modern = self.dates.ge(pd.Timestamp("2014-01-01", tz="UTC")).to_numpy()
        if feature in PROTON_FEATURES:
            modern &= self.dates.le(LEGACY_END).to_numpy()
        lookahead = pd.Timedelta(minutes=int(self.store.metadata(feature)["bin_lookahead_minutes"]))
        for row in np.flatnonzero(new_rows & modern):
            grid = window_index(self.dates.iloc[row])
            high = grid[-1] + pd.Timedelta(minutes=5)
            raw = self.store.range(feature, grid[0], high).reindex(grid)
            provenance = self.store.quality_range(feature, grid[0], high).reindex(grid)
            candidate = raw.to_numpy(dtype=float)
            valid = np.isfinite(candidate) & (candidate >= 0) & (candidate < 1e29)
            valid &= grid + lookahead <= self.dates.iloc[row]
            valid &= ~provenance.channel_status.eq("outside_original_channel_coverage").to_numpy()
            values[row, valid], masks[row, valid] = candidate[valid], "O"
            for name, field in (("source_era", "source_product"), ("source_satellites", "source_satellite")):
                quality.loc[row, name] = " | ".join(sorted(set(provenance.loc[valid, field].dropna().astype(str))))

    def _native_window(self, grid, onset):
        """Merge onset-month audits, checking shared observations before reuse."""
        onset_month = onset.strftime("%Y-%m")
        months = [onset_month] + [month for month in sorted(set(grid.strftime("%Y-%m")))
                                  if month != onset_month]
        available = getattr(self.base, "native_months", None)
        if available is not None:
            months = [month for month in months if month in available]
            if not months:
                raise ValueError("No native SGPS audit covers the requested window for " + onset.isoformat())
        chunks = []
        for month in months:
            chunk = self.base._month(month)
            if chunk.index.has_duplicates or chunk.index.isna().any():
                raise ValueError("Native SGPS audit has invalid or repeated timestamps within " + month)
            chunk = chunk.loc[chunk.index.isin(grid)].copy()
            chunk.attrs.clear()
            # CSV caches encode unavailable string provenance as NaN, whereas
            # freshly calculated missing rows use empty strings.
            for field in ("calibration_id", "source_calibration_key", "calibration_reference_kind"):
                if field in chunk:
                    chunk[field] = chunk[field].fillna("")
            chunks.append((month, chunk))
        source = chunks[0][1]
        owners = pd.Series(chunks[0][0], index=source.index, dtype=object)
        verify_raw = getattr(self.base, "assert_native_overlap", None)
        terms = max((len(model.get("required_channels", [])) + 1
            for artifact in getattr(self.base, "bank", {}).get("artifacts", [])
            for model in artifact["models"].values()), default=1)
        # Only derived responses may have batch-size floating-point roundoff,
        # and only after exact verification of their underlying native rows.
        derived_rtol = 64 * np.finfo(np.float64).eps * terms if verify_raw else 0.
        for month, chunk in chunks[1:]:
            shared = source.index.intersection(chunk.index)
            for previous in owners.reindex(shared).unique():
                index = shared[owners.reindex(shared).eq(previous).to_numpy()]
                if verify_raw:
                    verify_raw(previous, month, index)
                columns = source.columns.union(chunk.columns, sort=False)
                left, right = source.reindex(index=index, columns=columns), chunk.reindex(index=index, columns=columns)
                for field in columns:
                    a, b = left[field], right[field]
                    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                        same = np.isclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float),
                                          rtol=derived_rtol, atol=0., equal_nan=True)
                    else:
                        same = (a.eq(b) | (a.isna() & b.isna())).to_numpy(dtype=bool)
                    if not same.all():
                        stamp = index[np.flatnonzero(~same)[0]]
                        raise ValueError("Conflicting SGPS audit overlap at {} in {} and {} (field {})".format(
                            stamp.isoformat(), previous, month, field))
                record = self.native_overlap_records.setdefault((previous, month), {"timestamps": set(), "raw_verified": bool(verify_raw)})
                record["timestamps"].update(stamp.isoformat() for stamp in index)
            unique = chunk.loc[~chunk.index.isin(source.index)]
            source = pd.concat([source, unique])
            owners = pd.concat([owners, pd.Series(month, index=unique.index, dtype=object)])
        return source.sort_index().reindex(grid)

    def _modern_protons(self, feature, values, masks, quality):
        for row in np.flatnonzero(self.dates.gt(LEGACY_END).to_numpy()):
            grid = window_index(self.dates.iloc[row])
            if (grid < LEGACY_END).any():
                values[row], masks[row] = np.nan, "G"
                quality.loc[row, "mixed_proton_transition_window"] = True
                continue
            if bool(quality.loc[row, "unsupported_calibration_row"]):
                self.unsupported_rows.add(int(row))
                continue
            causal = grid + pd.Timedelta(minutes=5) <= self.dates.iloc[row]
            target = (masks[row] == "G") & causal
            if not target.any():
                continue
            source = self._native_window(grid, self.dates.iloc[row])
            statuses = source[feature + "_calibration_status"].fillna("missing_or_invalid_native_spectrum")
            bad = statuses.isin(BAD_CALIBRATION).to_numpy() & causal
            if bad.any():
                values[row], masks[row] = np.nan, "G"
                quality.loc[row, "unsupported_calibration_row"] = True
                quality.loc[row, "calibration_out_of_domain_points"] = int(bad.sum())
                self.unsupported_rows.add(int(row))
                continue
            candidate = source[feature].to_numpy(dtype=float)
            valid = target & np.isfinite(candidate) & (candidate >= 0) & (candidate < 1e29) & causal
            values[row, valid], masks[row, valid] = candidate[valid], "D"
            keys = set(_list(quality.loc[row, "source_calibration_keys"]))
            ids = set(_list(quality.loc[row, "calibration_ids"]))
            keys.update(source.loc[valid, "source_calibration_key"].dropna().astype(str))
            ids.update(source.loc[valid, "calibration_id"].dropna().astype(str))
            quality.loc[row, "source_calibration_keys"] = json.dumps(sorted(keys - {"", "nan", "None"}))
            quality.loc[row, "calibration_ids"] = json.dumps(sorted(ids - {"", "nan", "None"}))
            if valid.any():
                quality.loc[row, "source_method"] = "validated_nonnegative_spectral_response_legacy_equivalent"
                parsed = [json.loads(key) for key in keys if key not in ("", "nan", "None")]
                quality.loc[row, "source_era"] = " | ".join(sorted({key["source_product"] for key in parsed}))
                quality.loc[row, "source_satellites"] = " | ".join(sorted({key["source_satellite"] for key in parsed}))

    def read_feature(self, entry, metadata_columns, rows):
        if metadata_columns != self.columns or rows != len(self.metadata):
            raise ValueError("Uniform adapter metadata/schema row mismatch")
        feature = entry["feature"]
        values, masks, q = self._mapped(entry)
        reused_valid = np.isfinite(values)
        before = reused_valid.sum(axis=1)
        historical = self.dates.lt(pd.Timestamp("2014-01-01", tz="UTC")).to_numpy()
        positions = np.flatnonzero(historical)
        timing_rejected = np.zeros(rows, dtype=int)
        for row in positions:
            unsafe = window_index(self.dates.iloc[row]) + pd.Timedelta(minutes=5) > self.dates.iloc[row]
            timing_rejected[row] = int((unsafe & reused_valid[row]).sum())
            values[row, unsafe], masks[row, unsafe] = np.nan, "G"
        q["timing_rejected_points"] = timing_rejected
        if len(positions):
            recovered, recovered_q, report = collect_historical_windows(feature,
                self.metadata.iloc[positions].reset_index(drop=True), self.cache_dir / "historical_sources",
                existing_values=values[positions], existing_status=masks[positions],
                existing_quality=q.iloc[positions].reset_index(drop=True))
            values[positions] = recovered
            masks[positions] = np.array([list(v) for v in recovered_q.point_status])
            for col in recovered_q:
                if col not in q:
                    q[col] = pd.Series([None] * len(q), dtype=object)
                q.loc[positions, col] = recovered_q[col].to_numpy()
            self.recovery_reports[feature] = report
            # Keep the guard independent of provider implementation. A source
            # or cache must never reintroduce an observation after the onset.
            for row in positions:
                unsafe = window_index(self.dates.iloc[row]) + pd.Timedelta(minutes=5) > self.dates.iloc[row]
                values[row, unsafe], masks[row, unsafe] = np.nan, "G"
        self._new_native_rows(feature, values, masks, q)
        if feature in PROTON_FEATURES:
            self._modern_protons(feature, values, masks, q)
        # Restore global identifiers after recovery processed a historical subset.
        q["row_index"], q["sample_id"] = np.arange(rows), self.sample_ids
        q["point_status"] = _strings(masks)
        q["historical_raw_missing_points"] = 0
        q.loc[positions, "historical_raw_missing_points"] = (~np.isfinite(values[positions])).sum(axis=1)
        q["observed_points"] = (masks == "O").sum(axis=1)
        q["missing_points_after"] = (~np.isfinite(values)).sum(axis=1)
        q["structural_missing_points"] = (masks == "S").sum(axis=1)
        q["unavailable_channel"] = (masks == "S").any(axis=1)
        self.unsupported_rows.update(int(i) for i in np.flatnonzero(q.unsupported_calibration_row.astype(bool)))
        summary = pd.DataFrame({"year": self.dates.dt.year, "before": before,
                               "after": np.isfinite(values).sum(axis=1),
                               "timing_rejected_points": timing_rejected,
                               "added": ((~reused_valid) & np.isfinite(values)).sum(axis=1),
                               "quarantined": (reused_valid & ~np.isfinite(values)).sum(axis=1),
                               "new_candidate": [not old for old in self.source_rows]})
        annual = summary.groupby("year").agg(candidate_windows=("before", "size"),
            new_candidate_windows=("new_candidate", "sum"), source_points_before=("before", "sum"),
            source_points_after=("after", "sum"), timing_rejected_points=("timing_rejected_points", "sum"),
            added_source_points=("added", "sum"), quarantined_source_points=("quarantined", "sum")).reset_index()
        annual.insert(0, "feature", feature)
        self.annual_reports[feature] = annual
        frame = pd.concat([self.metadata.copy(), pd.DataFrame(values, columns=feature_columns(feature))], axis=1)
        return frame, q

    @property
    def reports(self):
        reports = copy.deepcopy(self.base.reports)
        reports["proton_calibration_report"]["unsupported_rows_excluded"] = len(self.unsupported_rows)
        independent_status = (self.independent_report.get("status", "unavailable")
                              if self.independent_bank_match and self.independent_files_complete
                              else "unavailable_or_incomplete_or_bank_mismatch")
        reports["proton_calibration_report"].update({
            "independent_validation_status": independent_status,
            "independent_validation_bank_match": self.independent_bank_match,
            "independent_validation_files_complete": self.independent_files_complete,
            "source_bank_pass_scope": "source-specific original acceptance checks only; not broad independent calibration certification",
            "research_status": ("independent_checks_passed" if independent_status == "passed_independent_measured_reference_validation"
                else "quiet_reference_checks_passed_event_scope_limited" if self.independent_bank_match
                and self.independent_files_complete and self.independent_report.get("quiet_reference_checks_passed")
                else "research_only_calibration_evidence_incomplete_or_failed"),
            "independent_validation_note": "See bank-specific measured-reference quiet checks, original bridge tests and their distinct scopes. Quiet fluctuation fidelity and broad independent event equivalence are not established by finite output values."})
        reports["historical_mask_report"]["recovery_policy"] = RECOVERY_VERSION
        reports["historical_mask_report"]["historical_missing_points_column"] = "raw missing after native recovery; original counts retained in uniform_original_raw_missing_points"
        return reports

    def write_audits(self, outdir):
        output = Path(outdir)
        names = list(self.base.write_audits(output))
        for name, report in self.reports.items():
            _atomic_json(output / (name + ".json"), report)
        _atomic_json(output / "native_recovery_report.json", self.recovery_reports)
        _atomic_csv(output / "source_recovery_by_year.csv", pd.concat(self.annual_reports.values(), ignore_index=True))
        _atomic_json(output / "uniform_source_mapping.json", {"version": VERSION,
            "original_rows": self.original_rows, "uniform_rows": len(self.metadata),
            "mapped_source_rows": sum(bool(v) for v in self.source_rows),
            "new_candidate_rows": sum(not v for v in self.source_rows),
            "raw_mask_restore_precedes_label_changes": True,
            "metadata_sha256": self.config["metadata_sha256"]})
        _atomic_json(output / "uniform_new_source_records.json", {"sources": self.store.source_records,
            "quantity": "native observations used for newly admitted modern flare candidates"})
        overlap = [{"first_onset_month": first, "second_onset_month": second,
                    "native_observations_verified_exact": record["raw_verified"],
                    "shared_timestamps_utc": sorted(record["timestamps"])}
                   for (first, second), record in sorted(self.native_overlap_records.items())]
        _atomic_json(output / "native_audit_overlap.json", {
            "policy": "Compare shared native observations exactly; require source/model/status agreement; retain onset-month response for verified floating-point-equivalent copies; never average observations",
            "shared_observations": overlap})
        names += ["native_recovery_report.json", "source_recovery_by_year.csv", "uniform_source_mapping.json",
                  "uniform_new_source_records.json", "native_audit_overlap.json"]
        for name, digest in self.independent_hashes.items():
            source = self.independent_dir / name
            if file_sha256(source) != digest:
                raise ValueError("Independent calibration evidence changed during build: " + name)
            target = output / "calibration_evidence" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            names.append(str(target.relative_to(output)))
        if self.uniform_audit_dir is None:
            raise ValueError("Uniform label checkpoint directory was not bound to source adapter")
        for name in UNIFORM_AUDITS:
            source = Path(self.uniform_audit_dir) / name
            expected = self.config.get("uniform_labeling", {}).get("audit_sha256", {}).get(name)
            if expected is None or file_sha256(source) != expected:
                raise ValueError("Uniform label audit hash mismatch: " + name)
            (output / name).write_bytes(source.read_bytes())
            names.append(name)
        return names

    def verify_sources(self):
        self.base.verify_sources()
        for name, digest in self.independent_hashes.items():
            if file_sha256(self.independent_dir / name) != digest:
                raise ValueError("Independent calibration evidence changed during build: " + name)
