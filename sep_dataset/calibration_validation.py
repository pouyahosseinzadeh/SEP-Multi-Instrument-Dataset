"""Independent, measured-reference tests of the fixed proton calibration bank.

This module never fits coefficients. Whole UTC days excluded from every bank
development plan are compared with simultaneous GOES-15 EPEAD measurements.
Missing sources, unsupported detector orientations, and out-of-domain spectra
remain explicit coverage failures. Neither missing bins nor observed zeros are
interpolated for calibration evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
import urllib.request

import numpy as np
import pandas as pd

from .compatible_sources import LEGACY_END, NOAA_ARCHIVE, parse_legacy_goes
from .proton_calibration import FEATURES, KEY_FIELDS, apply_calibration_bank, load_calibration_bank
from .sgps_sources import ARCHIVE, read_l1b, read_l2


SCHEMA = "sep-independent-measured-calibration-validation-v1"
# Registered before inspecting the paired measurements. These dates span three
# calendar blocks and lie outside all packaged fit/selection/validation dates.
# The public L1b daily archive starts in 2020; GOES-15 ends on 5 March 2020.
# Therefore these tests broaden quiet-period evidence, not the event evidence.
DEFAULT_PLAN = tuple({"day": day, "satellite": 16, "level": "L1b"} for day in (
    "2020-01-01", "2020-01-02", "2020-02-01", "2020-02-02", "2020-03-01", "2020-03-02",
))
ERROR_UNITS = "protons/(cm^2 s sr MeV)"


class IndependentValidationError(RuntimeError):
    """Invalid evidence plan or incomplete independent source coverage."""


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n")
    part.replace(path)


def _atomic_csv(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    frame.to_csv(part, index=False)
    part.replace(path)


def _utc(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def development_days(bank):
    """All fit/selection/previously reported test dates, not only fit dates."""
    days = set()
    for artifact in bank["artifacts"]:
        provenance = artifact.get("provenance", {})
        exact = provenance.get("calibration_dates", [])
        days.update(str(day)[:10] for day in exact)
        for record in provenance.get("planned_days", []):
            days.add(str(record["day"] if isinstance(record, dict) else record[0])[:10])
        # Old artifacts without an exact date list use explicitly declared
        # training/held-out periods. Never turn a multi-year sparse plan into
        # one continuous interval when exact dates are available.
        if not exact and not provenance.get("planned_days"):
            for key in ("training_period", "heldout_period"):
                bounds = artifact.get(key)
                if bounds and len(bounds) == 2:
                    days.update(pd.date_range(_utc(bounds[0]).normalize(), _utc(bounds[1]).normalize(), freq="D").strftime("%Y-%m-%d"))
        previous = artifact.get("independent_post_event_validation", {}).get("dates", [])
        if isinstance(previous, str):
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", previous)
            if len(dates) == 2:
                days.update(pd.date_range(dates[0], dates[1], freq="D").strftime("%Y-%m-%d"))
            else:
                days.update(dates)
        else:
            days.update(str(day)[:10] for day in previous)
    return days


def registered_holdout_days(bank):
    """Published untouched tests bound into a sealed background-fit artifact.

    These can be reproduced with identical coefficients; they cannot become
    new fitting observations while retaining the same independent-test claim.
    """
    days = set()
    for artifact in bank["artifacts"]:
        record = artifact.get("provenance", {}).get("new_measured_validation_plan", {})
        train = set(record.get("training_days", []))
        tests = set(record.get("untouched_test_days", []))
        if train & tests:
            raise IndependentValidationError("Registered background training and test dates overlap")
        days.update(tests)
    return days


def normalize_plan(plan, bank):
    """Reject fitting dates; permit reproduction of sealed, registered holdouts."""
    registered = registered_holdout_days(bank)
    if plan is None:
        plan = ([{"day": day, "satellite": 16, "level": "L1b"} for day in sorted(registered)]
                if registered else list(DEFAULT_PLAN))
    elif isinstance(plan, (str, Path)):
        plan = json.loads(Path(plan).read_text())
    if isinstance(plan, dict):
        plan = plan["periods"]
    if not isinstance(plan, (list, tuple)) or not plan:
        raise IndependentValidationError("The independent plan must contain at least one whole day")
    excluded, seen, normalized = development_days(bank), set(), []
    for item in plan:
        item = dict(item)
        stamp = _utc(item["day"])
        if stamp != stamp.normalize():
            raise IndependentValidationError("Independent validation uses whole UTC days")
        day = stamp.strftime("%Y-%m-%d")
        if day in excluded and day not in registered:
            raise IndependentValidationError(f"{day} was already used for calibration development or evaluation")
        if stamp + pd.Timedelta(days=1) > LEGACY_END:
            raise IndependentValidationError(f"{day} has no complete simultaneous GOES-15 reference day")
        item.update(day=day, satellite=int(item.get("satellite", 16)), level=item.get("level", "L1b"))
        if item["level"] not in ("L1b", "L2"):
            raise IndependentValidationError("Native level must be L1b or L2")
        identity = (day, item["satellite"], item["level"])
        if identity in seen:
            raise IndependentValidationError(f"Repeated independent source/day: {identity}")
        seen.add(identity)
        normalized.append(item)
    return normalized


def comparison_metrics(observed, predicted):
    """Absolute errors and R² include valid zeros; relative errors cannot."""
    observed, predicted = np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)
    if observed.shape != predicted.shape:
        raise ValueError("Observed and predicted arrays must have the same shape")
    pair = np.isfinite(observed) & np.isfinite(predicted) & (observed >= 0) & (predicted >= 0)
    y, estimate = observed[pair], predicted[pair]
    result = {"requested_rows": int(observed.size), "observed_rows": int((np.isfinite(observed) & (observed >= 0)).sum()),
              "valid_pairs": int(pair.sum()), "coverage": float(pair.mean()) if pair.size else 0.0,
              "observed_zero_pairs": int((y == 0).sum()), "relative_error_pairs": int((y > 0).sum())}
    fields = ("observed_mean", "observed_median", "observed_std", "predicted_mean", "predicted_std", "mean_bias", "median_bias", "mae", "rmse",
              "absolute_error_p95", "median_relative_bias", "median_absolute_relative_error", "r2",
              "constant_reference_rmse", "reference_coefficient_of_variation", "positive_log10_rmse")
    result.update(dict.fromkeys(fields))
    if not y.size:
        result["r2_status"] = "no_valid_pairs"
        return result
    error, centered = estimate - y, y - y.mean()
    result.update(observed_mean=float(y.mean()), observed_median=float(np.median(y)), observed_std=float(np.std(y)),
                  predicted_mean=float(estimate.mean()), predicted_std=float(np.std(estimate)),
                  mean_bias=float(error.mean()), median_bias=float(np.median(error)), mae=float(np.mean(np.abs(error))),
                  rmse=float(np.sqrt(np.mean(error ** 2))), absolute_error_p95=float(np.quantile(np.abs(error), .95)),
                  constant_reference_rmse=float(np.sqrt(np.mean(centered ** 2))))
    if y.mean() > 0:
        result["reference_coefficient_of_variation"] = float(np.std(y) / y.mean())
    if np.any(y > 0):
        relative = error[y > 0] / y[y > 0]
        result.update(median_relative_bias=float(np.median(relative)), median_absolute_relative_error=float(np.median(np.abs(relative))))
    positive = (y > 0) & (estimate > 0)
    if positive.any():
        result["positive_log10_rmse"] = float(np.sqrt(np.mean((np.log10(estimate[positive]) - np.log10(y[positive])) ** 2)))
    variance = float(np.sum(centered ** 2))
    if y.size >= 2 and variance > 0:
        result.update(r2=float(1 - np.sum(error ** 2) / variance), r2_status="defined")
    else:
        result["r2_status"] = "constant_reference" if y.size >= 2 else "fewer_than_two_pairs"
    return result


def _performance_checks(metrics, regime):
    """Apply the same predeclared tolerances to every available whole day."""
    bias_limit = .20 if regime == "quiet" else .30 if regime == "event" else None
    bias, mare, r2 = (metrics.get(name) for name in ("median_relative_bias", "median_absolute_relative_error", "r2"))
    valid_number = lambda value: value is not None and np.isfinite(value)
    accurate = (valid_number(bias) and abs(bias) <= bias_limit and valid_number(mare) and mare <= .35) if bias_limit is not None else None
    event_r2 = (valid_number(r2) and r2 >= .80) if regime == "event" else None
    return {"relative_bias_limit": bias_limit, "median_absolute_relative_error_limit": .35 if bias_limit is not None else None,
            "within_bias_error_limits": bool(accurate) if accurate is not None else None,
            "within_event_r2_limit": bool(event_r2) if event_r2 is not None else None,
            "coverage_requirement_met": metrics["coverage"] >= .95 and metrics["valid_pairs"] >= 100,
            "passes_declared_day_checks": bool(accurate and (event_r2 if regime == "event" else True) and metrics["coverage"] >= .95 and metrics["valid_pairs"] >= 100) if accurate is not None else None}


def classify_day(integral, grid):
    """Label independent regimes from complete measured >10 MeV flux only."""
    flux = pd.to_numeric(integral.get("GT10", pd.Series(dtype=float)), errors="coerce").reindex(grid)
    finite = np.isfinite(flux) & (flux >= 0)
    maximum = float(flux[finite].max()) if finite.any() else None
    if not finite.all():
        regime = "unclassified"
    elif maximum >= 10.0:
        regime = "event"
    elif maximum < 5.0:
        regime = "quiet"
    else:
        regime = "intermediate"
    return {"regime": regime, "integral_valid_rows": int(finite.sum()), "maximum_gt10_pfu": maximum}


class _Sources:
    def __init__(self, root, offline=False):
        self.root, self.offline = Path(root), offline
        self.records = []

    def local(self, path, role, url=None):
        path = Path(path).resolve()
        if not path.is_file():
            raise IndependentValidationError(f"Missing {role} source: {path}")
        record = {"role": role, "path": str(path), "url": url, "sha256": _sha(path), "bytes": path.stat().st_size}
        self.records.append(record)
        return path

    def fetch(self, url, role):
        filename = Path(urlparse(url).path).name or "index.html"
        if not Path(urlparse(url).path).suffix:
            filename = "index.html"
        own = self.root / "raw" / (hashlib.sha256(url.encode()).hexdigest()[:16] + "-" + filename)
        # Reuse both native bank-building caches and normal source caches.
        legacy_hash = hashlib.sha256(json.dumps([url, None], sort_keys=True).encode()).hexdigest()
        candidates = [own, self.root / filename, self.root / "raw" / filename,
                      self.root / "raw" / (hashlib.sha256(url.encode()).hexdigest() + ".nc"),
                      self.root / "pending_raw" / (hashlib.sha256(url.encode()).hexdigest() + ".nc"),
                      self.root / "raw" / legacy_hash]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            if self.offline:
                raise IndependentValidationError(f"Offline: no cached {role}: {url}")
            request = urllib.request.Request(url, headers={"User-Agent": "SEP-dataset-independent-calibration/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    body = response.read()
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                raise IndependentValidationError(f"Unavailable {role}: {url}: {exc}") from exc
            own.parent.mkdir(parents=True, exist_ok=True)
            part = own.with_suffix(own.suffix + ".part")
            part.write_bytes(body)
            part.replace(own)
            path = own
        return self.local(path, role, url)

    def day(self, entry):
        stamp = _utc(entry["day"])
        satellite, level = entry["satellite"], entry["level"]
        if entry.get("native_path"):
            native_path = self.local(entry["native_path"], "native_sgps", entry.get("native_url"))
        elif entry.get("native_url"):
            native_path = self.fetch(entry["native_url"], "native_sgps")
        else:
            folder = "l1b/seis-l1b-sgps" if level == "L1b" else "l2/data/sgps-l2-avg5m"
            directory = f"{ARCHIVE}/goes{satellite}/{folder}/{stamp:%Y/%m}/"
            listing = self.fetch(directory, "native_directory_index")
            links = re.findall(r'href=[\"\x27]([^\"\x27]+)[\"\x27]', listing.read_text())
            names = [urljoin(directory, link) for link in links if f"_g{satellite}_d{stamp:%Y%m%d}_" in link and link.endswith(".nc")]
            if not names:
                raise IndependentValidationError(f"No native product for {entry['day']} at {directory}")
            def version(url):
                match = re.search(r"_v([\d_-]+)\.nc$", url)
                return tuple(map(int, re.split("[-_]", match[1]))) if match else ()
            native_path = self.fetch(sorted(names, key=lambda url: (version(url), "/sci_" in url), reverse=True)[0], "native_sgps")
        native, details = (read_l1b if level == "L1b" else read_l2)(native_path, satellite, derive=False)
        first, last = stamp.replace(day=1), stamp + pd.offsets.MonthEnd(0)
        frames = {}
        for key, product, kind in (("legacy", "p17ew", "protons"), ("integral", "cpflux", "integral")):
            url = entry.get(key + "_url", f"{NOAA_ARCHIVE}/{stamp:%Y/%m}/goes15/csv/g15_epead_{product}_5m_{first:%Y%m%d}_{last:%Y%m%d}.csv")
            path = self.local(entry[key + "_path"], key, url) if entry.get(key + "_path") else self.fetch(url, key)
            frames[key] = parse_legacy_goes(path.read_text(encoding="utf-8-sig"), kind, satellite=15)
        return {"native": native, **frames, "source_records": self.records, "native_details": details}


def _evaluate_day(entry, loaded, bank):
    day = _utc(entry["day"])
    grid = pd.date_range(day, periods=288, freq="5min")
    native, legacy = loaded["native"].reindex(grid), loaded["legacy"].reindex(grid)
    if loaded["native"].index.has_duplicates or loaded["legacy"].index.has_duplicates:
        raise IndependentValidationError("Duplicate native/reference timestamps must be resolved at source")
    if any(key not in native for key in KEY_FIELDS):
        raise IndependentValidationError("Native source identity is incomplete")
    prediction = apply_calibration_bank(native, bank, strict_source=False)
    regime = classify_day(loaded["integral"], grid)
    rows, pairs = [], []
    for source, block in native.groupby(list(KEY_FIELDS), dropna=False, sort=False):
        identity = {key: str(value) if pd.notna(value) else "unavailable" for key, value in zip(KEY_FIELDS, source)}
        for feature in FEATURES:
            observed = pd.to_numeric(legacy.loc[block.index, feature], errors="coerce")
            estimate = prediction.get(feature, pd.Series(index=grid, dtype=float)).reindex(block.index)
            status = prediction.get(feature + "_calibration_status", pd.Series("unavailable", index=grid)).reindex(block.index).fillna("unavailable")
            prefix = {"day": entry["day"], "calendar_block": entry["day"][:7], "feature": feature, **identity, **regime}
            metrics = comparison_metrics(observed, estimate)
            rows.append({**prefix, **metrics, **_performance_checks(metrics, regime["regime"]), "calibration_status_counts": json.dumps(status.value_counts().to_dict(), sort_keys=True)})
            pairs.extend({**prefix, "timestamp": str(stamp), "observed": None if pd.isna(y) else float(y),
                          "predicted": None if pd.isna(p) else float(p), "calibration_status": str(s)}
                         for stamp, y, p, s in zip(block.index, observed, estimate, status))
    return rows, pairs, regime


def _pooled_metrics(pairs):
    if not pairs:
        return pd.DataFrame()
    frame, rows = pd.DataFrame(pairs), []
    keys = [*KEY_FIELDS, "feature", "regime"]
    for group, block in frame.groupby(keys, dropna=False, sort=False):
        identity = dict(zip(keys, group))
        rows.append({**identity, "whole_days": int(block.day.nunique()), "calendar_blocks": int(block.calendar_block.nunique()),
                     **comparison_metrics(block.observed, block.predicted)})
    return pd.DataFrame(rows)


def run_independent_validation(bank_path, cache_dir, outdir, *, plan=None, offline=False, require_complete=False, source_loader=None):
    """Evaluate fixed coefficients; checkpoint successful days and publish all errors.

    ``source_loader`` is an optional injectable reader of actual native and
    reference frames; it supports tests or institutionally supplied archives.
    A successful transport/read is distinct from adequate scientific evidence.
    ``require_complete`` additionally requires independent quiet and event
    measurements in at least two calendar blocks each, for every source tested.
    """
    bank_path, outdir = Path(bank_path), Path(outdir)
    bank, bank_sha = load_calibration_bank(bank_path), _sha(bank_path)
    if isinstance(plan, (str, Path)):
        plan = json.loads(Path(plan).read_text())
    if isinstance(plan, dict) and plan.get("bank_sha256") not in (None, bank_sha):
        raise IndependentValidationError("Validation plan belongs to a different calibration bank")
    implementation = {name: _sha(Path(__file__).with_name(name)) for name in
                      ("calibration_validation.py", "sgps_sources.py", "compatible_sources.py", "proton_calibration.py")}
    entries = normalize_plan(plan, bank)
    outdir.mkdir(parents=True, exist_ok=True)
    _atomic_json(outdir / "independent_validation_plan.json", {"schema": SCHEMA, "bank_sha256": bank_sha, "periods": entries,
                 "regime_definition": "complete measured daily GOES-15 >10 MeV: event maximum >=10 pfu; quiet maximum <5 pfu; otherwise intermediate/unclassified",
                 "coefficient_fitting": False, "development_dates_excluded": sorted(development_days(bank) - registered_holdout_days(bank)),
                 "registered_holdout_reproduction": sorted(registered_holdout_days(bank))})
    all_rows, all_pairs, periods = [], [], []
    for entry in entries:
        key = f"g{entry['satellite']}_{entry['level']}_{entry['day']}"
        checkpoint = outdir / "days" / (key + ".json")
        signature = _json_hash({"schema": SCHEMA, "bank_sha256": bank_sha, "implementation_sha256": implementation, "entry": entry})
        existing = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        records = existing.get("source_records", [])
        reusable = existing.get("signature") == signature and existing.get("status") == "evaluated" and bool(records)
        reusable = reusable and all(Path(record["path"]).is_file() and _sha(record["path"]) == record["sha256"] for record in records)
        if reusable:
            day_result = existing
        else:
            store = _Sources(cache_dir, offline)
            try:
                loaded = source_loader(entry) if source_loader else store.day(entry)
                rows, pairs, regime = _evaluate_day(entry, loaded, bank)
                day_result = {"signature": signature, "status": "evaluated", "entry": entry, "metrics": rows, "pairs": pairs,
                              "source_records": loaded.get("source_records", store.records), "native_details": loaded.get("native_details", {}), **regime}
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                day_result = {"signature": signature, "status": "unavailable", "entry": entry,
                              "error_type": type(exc).__name__, "error": str(exc), "source_records": store.records}
            _atomic_json(checkpoint, day_result)
        print(f"[INDEPENDENT CALIBRATION] {key}: {day_result['status']}" + (f" ({day_result['regime']})" if "regime" in day_result else f": {day_result['error']}"), flush=True)
        periods.append({k: v for k, v in day_result.items() if k not in ("metrics", "pairs", "signature", "native_details")})
        all_rows.extend(day_result.get("metrics", []))
        all_pairs.extend(day_result.get("pairs", []))
    metric_columns = list(comparison_metrics([], []))
    daily_columns = ["day", "calendar_block", "feature", *KEY_FIELDS, "regime", "integral_valid_rows", "maximum_gt10_pfu", *metric_columns,
                     *_performance_checks(comparison_metrics([], []), "quiet"), "calibration_status_counts"]
    daily = pd.DataFrame(all_rows).reindex(columns=daily_columns)
    pooled = _pooled_metrics(all_pairs)
    if not len(pooled):
        pooled = pd.DataFrame(columns=[*KEY_FIELDS, "feature", "regime", "whole_days", "calendar_blocks", *metric_columns])
    _atomic_csv(outdir / "independent_daily_metrics.csv", daily)
    _atomic_csv(outdir / "independent_pooled_metrics.csv", pooled)
    # Cross-source denominator includes unsupported/unknown-yaw bins, so a
    # conditional source-group coverage cannot be mistaken for full coverage.
    overall_rows = []
    pair_frame = pd.DataFrame(all_pairs)
    if len(pair_frame):
        for (feature, regime), block in pair_frame.groupby(["feature", "regime"], sort=False):
            overall_rows.append({"feature": feature, "regime": regime, "whole_days": int(block.day.nunique()),
                                 "calendar_blocks": int(block.calendar_block.nunique()), **comparison_metrics(block.observed, block.predicted)})
    overall = pd.DataFrame(overall_rows).reindex(columns=["feature", "regime", "whole_days", "calendar_blocks", *metric_columns])
    _atomic_csv(outdir / "independent_overall_metrics.csv", overall)
    # The paper's bias/error table has one consistent column set for every
    # regime. R² of every sign remains in both full diagnostic tables above.
    paper_columns = [*KEY_FIELDS, "feature", "regime", "whole_days", "calendar_blocks", "valid_pairs", "coverage", "mean_bias", "mae", "rmse", "median_relative_bias", "median_absolute_relative_error"]
    _atomic_csv(outdir / "independent_bias_error.csv", pooled.reindex(columns=paper_columns))
    evidence, passed = [], bool(len(pooled))
    if len(pooled):
        for source, block in pooled.groupby(list(KEY_FIELDS), dropna=False, sort=False):
            for feature in FEATURES:
                for regime in ("quiet", "event"):
                    match = block[(block.feature == feature) & (block.regime == regime)]
                    row = match.iloc[0].to_dict() if len(match) else {}
                    enough = row.get("calendar_blocks", 0) >= 2 and row.get("coverage", 0) >= .95 and row.get("valid_pairs", 0) >= 100
                    # These are the declared bank's original relative-error
                    # tolerances. Event R² is an additional requirement.
                    bias_limit = .20 if regime == "quiet" else .30
                    accurate = row.get("median_relative_bias") is not None and abs(row.get("median_relative_bias", float("inf"))) <= bias_limit
                    accurate = accurate and row.get("median_absolute_relative_error") is not None and row.get("median_absolute_relative_error", float("inf")) <= .35
                    if regime == "event":
                        accurate = accurate and row.get("r2") is not None and row.get("r2", -float("inf")) >= .80
                    passed = passed and enough and accurate
                    evidence.append({**dict(zip(KEY_FIELDS, source)), "feature": feature, "regime": regime,
                                     "adequate_independent_coverage": bool(enough), "within_declared_error_limits": bool(accurate),
                                     "calendar_blocks": int(row.get("calendar_blocks", 0))})
    unavailable = sum(period["status"] != "evaluated" for period in periods)
    passed = passed and unavailable == 0
    known_keys = {json.dumps(a["applicability"]["source_key"], sort_keys=True) for a in bank["artifacts"]}
    quiet_checks = [item for item in evidence if item["regime"] == "quiet" and
                    json.dumps({key: item[key] for key in KEY_FIELDS}, sort_keys=True) in known_keys]
    quiet_passed = bool(quiet_checks) and unavailable == 0 and all(
        item["adequate_independent_coverage"] and item["within_declared_error_limits"] for item in quiet_checks)
    report = {"schema": SCHEMA, "bank_sha256": bank_sha, "implementation_sha256": implementation, "coefficient_fitting": False,
              "status": "passed_independent_measured_reference_validation" if passed else "independent_evidence_incomplete_or_failed_limits",
              "planned_days": len(entries), "evaluated_days": len(entries) - unavailable, "unavailable_days": unavailable,
              "quiet_reference_checks_passed": bool(quiet_passed),
              "quiet_reference_scope": "Only the supported source identities represented by the reported complete quiet days; no independent event or other-spacecraft certification",
              "registered_holdout_reproduction": sorted(registered_holdout_days(bank)),
              "all_available_measurements_reported": True, "negative_r2_retained": True, "absolute_error_units": ERROR_UNITS,
              "periods": periods, "evidence_checks": evidence,
              "limitations": ["Public daily L1b/GOES-15 overlap is limited to early 2020, a quiet interval; it cannot independently establish event response across solar cycles.",
                              "Native GOES-15 uncorrected channels include counting fluctuations and background; low relative bias does not imply accurate quiet-time fluctuations.",
                              "R² below zero means error exceeds the same test interval's constant measured-mean baseline; all such values remain in full metrics.",
                              "A bridge is tested end to end against actual GOES-15 values here; this does not certify identical EPS, EPEAD, and SGPS detector responses."],
              "files": {"daily": "independent_daily_metrics.csv", "pooled": "independent_pooled_metrics.csv",
                        "overall_with_unsupported_bins": "independent_overall_metrics.csv", "paper_bias_error": "independent_bias_error.csv"}}
    _atomic_json(outdir / "independent_validation_manifest.json", report)
    if require_complete and not passed:
        raise IndependentValidationError(f"Independent calibration evidence is incomplete or exceeds declared error limits; see {outdir / 'independent_validation_manifest.json'}")
    return report
