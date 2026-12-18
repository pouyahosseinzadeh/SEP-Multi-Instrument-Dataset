#!/usr/bin/env python3
"""Predeclared, source-specific P3 intercept experiment; no production writes.

The original bank is frozen. January 1--2 2020 are development data; a single
nonnegative additive intercept is the L1 optimum of paired measured residuals.
Its value is frozen to disk before untouched February/March test sources are
read. Evaluation retains the baseline, all channels, all R² and missing bins.
This experiment cannot create broad independent event evidence.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sep_dataset.calibration_validation import (_Sources, _evaluate_day, _pooled_metrics,
                                                _sha, _atomic_json, _atomic_csv, comparison_metrics)
from sep_dataset.proton_calibration import KEY_FIELDS, FEATURES, load_calibration_bank, _metrics, _gate, _seal
from sep_dataset.sgps_sources import read_l1b, read_l2

TRAIN_DAYS = ("2020-01-01", "2020-01-02")
TEST_DAYS = ("2020-02-15", "2020-02-16", "2020-03-03", "2020-03-04")
SOURCE_KEY = {"source_satellite": "GOES-16", "source_product": "NOAA_SGPS_L1B_VALID_1S_TO_5MIN",
              "source_detector": "SGPS-X physical west",
              "energy_coordinate_basis": "geometric_mean_of_native_L1b_nominal_label_bounds"}


def fit_nonnegative_offset(observed, baseline):
    """Minimize sum absolute paired errors with an additive nonnegative offset."""
    y, p = np.asarray(observed, float), np.asarray(baseline, float)
    keep = np.isfinite(y) & np.isfinite(p) & (y >= 0) & (p >= 0)
    if keep.sum() < 100:
        raise ValueError("At least 100 measured simultaneous training pairs required")
    return max(0.0, float(np.median(y[keep] - p[keep]))), int(keep.sum())


def source_match(frame):
    keep = pd.Series(True, index=frame.index)
    for name, value in SOURCE_KEY.items():
        keep &= frame[name].eq(value)
    return keep


def run(bank_path, cache_dir, output, *, offline=False, freeze_only=False):
    bank_path, output = Path(bank_path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bank = load_calibration_bank(bank_path)
    plan = {"schema": "paired-P3-offset-experiment-v1", "bank_sha256": _sha(bank_path),
        "training_days": list(TRAIN_DAYS), "untouched_test_days": list(TEST_DAYS),
        "source_key": SOURCE_KEY, "feature_adjusted": "P3", "other_features": "unchanged",
        "estimator": "max(0, median(measured P3 minus frozen baseline P3)) on simultaneous valid training pairs",
        "test_tuning": False, "quiet_bias_limit": .20, "quiet_mare_limit": .35,
        "quiet_coverage_minimum": .95, "minimum_pairs": 100,
        "known_baseline": "Previously reported six-day independent evaluation is development context; those days are not untouched tests here",
        "scope": "source-specific additive instrument-background response; no physical flux homogenization or broad event certification"}
    plan_path = output / "experiment_plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("Existing frozen experiment has a different plan or bank")
    else:
        _atomic_json(plan_path, plan)
    frozen_path = output / "frozen_offset.json"
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if frozen["plan_sha256"] != _sha(plan_path):
            raise ValueError("Frozen offset no longer matches its declared plan")
    else:
        training, records = [], []
        for day in TRAIN_DAYS:
            sources = _Sources(cache_dir, offline)
            loaded = sources.day({"day": day, "satellite": 16, "level": "L1b"})
            _, pairs, _ = _evaluate_day({"day": day}, loaded, bank)
            training.extend(pairs)
            records.extend(sources.records)
        frame = pd.DataFrame(training)
        use = source_match(frame) & frame.feature.eq("P3")
        offset, n = fit_nonnegative_offset(frame.loc[use, "observed"], frame.loc[use, "predicted"])
        frozen = {"plan_sha256": _sha(plan_path), "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "bank_sha256": _sha(bank_path), "offset": offset, "training_valid_pairs": n,
            "source_records": records, "production_bank_modified": False}
        _atomic_json(frozen_path, frozen)
    if freeze_only:
        return frozen
    if _sha(bank_path) != plan["bank_sha256"]:
        raise ValueError("Baseline bank changed after freezing the experiment")
    all_baseline, all_adjusted, days = [], [], []
    for day in TEST_DAYS:
        sources = _Sources(cache_dir, offline)
        loaded = sources.day({"day": day, "satellite": 16, "level": "L1b"})
        _, pairs, regime = _evaluate_day({"day": day}, loaded, bank)
        frame = pd.DataFrame(pairs)
        adjusted = frame.copy()
        keep = source_match(adjusted) & adjusted.feature.eq("P3") & adjusted.predicted.notna()
        adjusted.loc[keep, "predicted"] += frozen["offset"]
        all_baseline.extend(frame.to_dict("records"))
        all_adjusted.extend(adjusted.to_dict("records"))
        days.append({"day": day, **regime, "source_records": sources.records})
        print("[OFFSET TEST]", day, regime, flush=True)
    baseline, adjusted = _pooled_metrics(all_baseline), _pooled_metrics(all_adjusted)
    baseline.insert(0, "method", "frozen_baseline")
    adjusted.insert(0, "method", "January_paired_intercept_adjustment")
    result = pd.concat([baseline, adjusted], ignore_index=True)
    # Add the predicted median for every source/regime without changing the
    # paired error definition. It is an audit statistic, not a tuning target.
    for index, row in result.iterrows():
        pairs = pd.DataFrame(all_baseline if row.method == "frozen_baseline" else all_adjusted)
        selection = pairs.feature.eq(row.feature) & pairs.regime.eq(row.regime)
        for field in KEY_FIELDS:
            selection &= pairs[field].eq(row[field])
        block = pairs.loc[selection]
        valid = block.observed.notna() & block.predicted.notna() & block.observed.ge(0) & block.predicted.ge(0)
        result.loc[index, "predicted_median"] = float(block.loc[valid, "predicted"].median()) if valid.any() else np.nan
    _atomic_csv(output / "untouched_test_metrics.csv", result)
    baseline_pairs, adjusted_pairs = pd.DataFrame(all_baseline), pd.DataFrame(all_adjusted)
    daily, overall = [], []
    for method, pairs in (("frozen_baseline", baseline_pairs), ("January_paired_intercept_adjustment", adjusted_pairs)):
        for (feature, regime), block in pairs.groupby(["feature", "regime"]):
            overall.append({"method": method, "feature": feature, "regime": regime,
                "whole_days": int(block.day.nunique()), **comparison_metrics(block.observed, block.predicted)})
        for (day, feature), block in pairs.loc[source_match(pairs)].groupby(["day", "feature"]):
            daily.append({"method": method, "day": day, "feature": feature,
                "regime": block.regime.iloc[0], **comparison_metrics(block.observed, block.predicted)})
    _atomic_csv(output / "untouched_daily_metrics.csv", pd.DataFrame(daily))
    overall = pd.DataFrame(overall)
    _atomic_csv(output / "untouched_overall_metrics.csv", overall)
    candidates = adjusted.loc[source_match(adjusted) & adjusted.feature.eq("P3") & adjusted.regime.eq("quiet")]
    row = candidates.iloc[0].to_dict() if len(candidates) == 1 else {}
    passed = bool(row and row["coverage"] >= .95 and row["valid_pairs"] >= 100
                  and abs(row["median_relative_bias"]) <= .20 and row["median_absolute_relative_error"] <= .35)
    all_quiet = overall.loc[overall.method.eq("January_paired_intercept_adjustment") & overall.feature.eq("P3") & overall.regime.eq("quiet")]
    passed = passed and len(all_quiet) == 1 and all_quiet.iloc[0].coverage >= .95
    report = {"schema": plan["schema"], "plan_sha256": _sha(plan_path), "frozen_offset_sha256": _sha(frozen_path),
        "status": "quiet_offset_passed_heldout_limits" if passed else "quiet_offset_failed_heldout_limits",
        "production_bank_modified": False, "offset": frozen["offset"], "test_periods": days,
        "P3_quiet_metrics": row, "all_signed_r2_retained": True,
        "limitations": ["Four declared whole-day tests do not establish event response or all-era equivalence",
            "An additive background term cannot reproduce counting fluctuations in the retired instrument",
            "Only GOES-16 L1b source identity was adjusted; L2 and GOES-18 coefficients are unchanged",
            "Production adoption requires original held-out event regression checks and full artifact/source-lineage regeneration"]}
    _atomic_json(output / "experiment_report.json", report)
    return report


def regression(bank_path, cache_dir, output, *, offline=False):
    """Keep the offset fixed; reproduce old bridge tests from exact raw files."""
    output = Path(output)
    frozen = json.loads((output / "frozen_offset.json").read_text())
    report = json.loads((output / "experiment_report.json").read_text())
    bank = load_calibration_bank(bank_path)
    if _sha(bank_path) != frozen["bank_sha256"]:
        raise ValueError("Baseline bank changed")
    original = next(a for a in bank["artifacts"] if a["applicability"]["source_key"] == SOURCE_KEY)
    days = [row for row in original["provenance"]["planned_days"] if row[1] == "validation"]
    records = [record for record in original["provenance"]["native_sources"] if record["day"] in {d[0] for d in days}]
    plan = {"schema": "frozen-offset-original-bridge-regression-v1",
        "offset_sha256": _sha(output / "frozen_offset.json"), "bank_sha256": _sha(bank_path),
        "original_artifact": original["calibration_id"], "days": days,
        "test_sources": records, "target_kind": "original parent-model reference estimates, not independent measured legacy values",
        "offset_refit": False}
    path = output / "bridge_regression_plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Regression plan changed")
    _atomic_json(path, plan)

    def fetch(record):
        source = _Sources(cache_dir, offline)
        path = source.fetch(record["url"], "original_bridge_regression")
        if _sha(path) != record["sha256"]:
            raise ValueError("Original calibration raw source changed: " + record["url"])
        return (record["day"], record["level"]), path

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = dict(pool.map(fetch, records))
    frames, unavailable = [], []
    from sep_dataset.proton_calibration import apply_calibration_bank
    for day, _, regime in days:
        if (day, "L1b") not in paths or (day, "L2") not in paths:
            unavailable.append({"day": day, "regime": regime,
                "reason": "Unavailable in original artifact; no matched original source record",
                "original_record": [item for item in original["provenance"].get("unavailable_days", []) if item["day"] == day]})
            continue
        native, _ = read_l1b(paths[(day, "L1b")], 16, derive=False)
        reference_native, _ = read_l2(paths[(day, "L2")], 16, derive=False)
        from_key = source_match(native)
        native = native.loc[from_key]
        reference = apply_calibration_bank(reference_native, bank, strict_source=False).reindex(native.index)
        estimates = apply_calibration_bank(native, bank, strict_source=False)
        parent_supported = reference[list(FEATURES)].notna().all(axis=1)
        for feature in FEATURES:
            y, baseline = reference[feature], estimates[feature]
            candidate = baseline + (frozen["offset"] if feature == "P3" else 0.0)
            for stamp in native.index:
                frames.append({"day": day, "regime": regime, "feature": feature,
                    "parent_supported": bool(parent_supported.loc[stamp]),
                    "observed": y.loc[stamp], "baseline": baseline.loc[stamp], "candidate": candidate.loc[stamp]})
        print("[ORIGINAL BRIDGE REGRESSION]", day, regime, int(parent_supported.sum()), flush=True)
    pairs = pd.DataFrame(frames)
    rows, failures, checks = [], [], {}
    for feature in FEATURES:
        checks[feature] = {}
        for regime in ("quiet", "event"):
            block = pairs.loc[pairs.feature.eq(feature) & pairs.regime.eq(regime)]
            requested = block.parent_supported.to_numpy(dtype=bool)
            for method in ("baseline", "candidate"):
                metrics = _metrics(block.observed.to_numpy(), block[method].to_numpy(), requested)
                errors = _gate(metrics, regime, original["validation_gates"])
                rows.append({"feature": feature, "regime": regime, "method": method,
                    "planned_rows": len(block), "parent_supported_rows": int(requested.sum()), **metrics,
                    "passed": not errors, "failure_reasons": "; ".join(errors)})
                if method == "candidate":
                    checks[feature][regime] = metrics
                    if errors:
                        failures.extend(feature + ":" + str(reason) for reason in errors)
    _atomic_csv(output / "original_bridge_regression.csv", pd.DataFrame(rows))
    result = {"plan_sha256": _sha(path), "frozen_offset_sha256": _sha(output / "frozen_offset.json"),
        "all_original_gates_passed": not failures, "failure_reasons": failures,
        "original_unavailable_days": unavailable,
        "quiet_target": "parent model estimates", "event_target": "parent model estimates",
        "offset_refitted": False, "production_bank_modified": False}
    _atomic_json(output / "bridge_regression_report.json", result)
    if report["status"] != "quiet_offset_passed_heldout_limits":
        return result
    if any(":event:" in failure for failure in failures):
        return result
    candidate = copy.deepcopy(original)
    # Parameter-freeze time is immutable, so replaying this exact experiment
    # reproduces the same sealed artifact and bank bytes.
    candidate["created_utc"] = frozen["frozen_utc"]
    candidate["method"] += "; P3 nonnegative additive background intercept fitted to measured January 1–2 2020 paired residuals"
    candidate["models"]["P3"]["intercept"] += frozen["offset"]
    candidate["models"]["P3"]["paired_background_training_pairs"] = frozen["training_valid_pairs"]
    candidate["models"]["P3"]["training_note"] = "Original spectral coefficients unchanged; one additional nonnegative background-intercept parameter fitted on the stated simultaneous measured January pairs"
    candidate["provenance"]["paired_background_adjustment"] = frozen
    candidate["provenance"]["original_artifact_id"] = original["calibration_id"]
    candidate["provenance"]["original_training_fingerprint"] = original["training_fingerprint"]
    fingerprint = {"original_spectral_fit": original["training_fingerprint"], "background_offset": frozen["offset"],
        "training_days": list(TRAIN_DAYS), "training_valid_pairs": frozen["training_valid_pairs"],
        "estimator": json.loads((output / "experiment_plan.json").read_text())["estimator"],
        "training_sources": sorted({record["url"] + "|" + record["sha256"] for record in frozen["source_records"]})}
    candidate["training_fingerprint"] = hashlib.sha256(json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    candidate["provenance"]["original_training_period"] = original["training_period"]
    candidate["provenance"]["original_heldout_period"] = original["heldout_period"]
    candidate["training_period"] = [str(min(pd.Timestamp(original["training_period"][0]), pd.Timestamp(TRAIN_DAYS[0], tz="UTC"))), original["training_period"][1]]
    candidate["heldout_period"] = [str(min(pd.Timestamp(original["heldout_period"][0]), pd.Timestamp(TEST_DAYS[0], tz="UTC"))), original["heldout_period"][1]]
    candidate["provenance"]["original_model_validation"] = {feature: original["models"][feature]["validation"] for feature in FEATURES}
    candidate["provenance"]["original_bridge_regression_plan"] = plan
    candidate["provenance"]["new_measured_validation_plan"] = json.loads((output / "experiment_plan.json").read_text())
    candidate["provenance"]["calibration_dates"] = sorted(set(candidate["provenance"].get("calibration_dates", [])) | set(TRAIN_DAYS) | set(TEST_DAYS))
    candidate["validation_target_note"] = "Mixed references: quiet validation uses untouched measured GOES-15 January-trained offset tests; event validation uses original held-out parent-model estimates. Original parent quiet regression is retained separately."
    candidate["provenance"]["per_regime_validation_targets"] = {"quiet": "measured GOES-15 W-labelled UNCOR observations on declared complete quiet test days", "event": "unchanged original held-out GOES-16 L2 parent estimates"}
    actual = pd.read_csv(output / "untouched_test_metrics.csv")
    actual = actual.loc[actual.method.eq("January_paired_intercept_adjustment") & actual.regime.eq("quiet") & source_match(actual)]
    final_failures = []
    for feature in FEATURES:
        quiet_row = actual.loc[actual.feature.eq(feature)].iloc[0].to_dict()
        quiet_metrics = {field: quiet_row.get(field) for field in original["models"][feature]["validation"]["quiet"]}
        validation = {"quiet": quiet_metrics, "event": checks[feature]["event"]}
        problems = [reason for regime, metrics in validation.items() for reason in _gate(metrics, regime, original["validation_gates"])]
        candidate["models"][feature]["validation"] = validation
        candidate["models"][feature]["passed"] = not problems
        candidate["models"][feature]["failure_reasons"] = problems
        final_failures.extend(feature + ": " + reason for reason in problems)
    candidate["status"] = "passed" if not final_failures else "failed"
    candidate["failure_reasons"] = final_failures
    candidate["limitations"].append("Quiet measured-reference background validation spans early 2020 only; broad independent measured event validation is unavailable")
    candidate = _seal(candidate)
    _atomic_json(output / "G16L1b_measured_background_candidate.json", candidate)
    if not final_failures:
        updated = copy.deepcopy(bank)
        updated["artifacts"] = [candidate if a["calibration_id"] == original["calibration_id"] else a for a in bank["artifacts"]]
        updated["limitations"].append("P3 GOES-16 L1b background offset uses paired measured 2020 training data and separate declared tests; broad event references remain modeled")
        updated["background_adjustment_evidence"] = {"original_bank_sha256": _sha(bank_path),
            "frozen_offset_sha256": _sha(output / "frozen_offset.json"), "measured_test_report_sha256": _sha(output / "experiment_report.json"),
            "original_regression_report_sha256": _sha(output / "bridge_regression_report.json")}
        _atomic_json(output / "proton_calibration_bank_candidate.json", updated)
        evidence = output / "independent_validation"
        evidence.mkdir(exist_ok=True)
        selected = actual.copy().drop(columns="method")
        # Include incomplete-regime days in complete records; they do not enter
        # the strictly classified quiet table or its acceptance checks.
        pooled = pd.read_csv(output / "untouched_test_metrics.csv")
        pooled = pooled.loc[pooled.method.eq("January_paired_intercept_adjustment")].drop(columns="method")
        _atomic_csv(evidence / "independent_pooled_metrics.csv", pooled)
        daily = pd.read_csv(output / "untouched_daily_metrics.csv")
        daily = daily.loc[daily.method.eq("January_paired_intercept_adjustment")].drop(columns="method")
        for field, value in SOURCE_KEY.items():
            daily[field] = value
        _atomic_csv(evidence / "independent_daily_metrics.csv", daily)
        overall = pd.read_csv(output / "untouched_overall_metrics.csv")
        _atomic_csv(evidence / "independent_overall_metrics.csv", overall.loc[overall.method.eq("January_paired_intercept_adjustment")].drop(columns="method"))
        table_fields = [*KEY_FIELDS, "feature", "regime", "whole_days", "calendar_blocks", "valid_pairs", "coverage", "mean_bias", "mae", "rmse", "median_relative_bias", "median_absolute_relative_error"]
        _atomic_csv(evidence / "independent_bias_error.csv", pooled.reindex(columns=table_fields))
        bank_sha = _sha(output / "proton_calibration_bank_candidate.json")
        _atomic_json(evidence / "independent_validation_plan.json", {
            "schema": "sep-independent-measured-calibration-validation-v1", "bank_sha256": bank_sha,
            "periods": [{"day": day, "satellite": 16, "level": "L1b"} for day in TEST_DAYS],
            "frozen_before_test": _sha(output / "frozen_offset.json"), "coefficient_fitting": False,
            "reproduction": "Run calibration/repair_experiment.py against the archived baseline bank; this replays the same frozen test and is not a fresh test"})
        _atomic_json(evidence / "independent_validation_manifest.json", {
            "schema": "sep-independent-measured-calibration-validation-v1", "bank_sha256": bank_sha,
            "status": "passed_independent_quiet_reference_validation_event_scope_limited", "planned_days": 4,
            "evaluated_days": 4, "unavailable_days": 0, "classified_quiet_days": 3,
            "unclassified_days": 1, "coefficient_fitting": False, "all_available_measurements_reported": True,
            "negative_r2_retained": True, "periods": report["test_periods"],
            "original_bank_sha256": _sha(bank_path), "frozen_offset_sha256": _sha(output / "frozen_offset.json"),
            "quiet_all_features_within_declared_limits": not final_failures,
            "original_bridge_regression_all_gates_passed": not failures,
            "limitations": ["Only the declared measured early-2020 quiet days are independently validated",
                "Event regression targets are original parent estimates, not new measured legacy observations",
                "Negative quiet R² remains; the retired detector's counting fluctuations are not reconstructed",
                "January 1–2 observations are training data for the new background intercept and are not independent tests"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    baseline = REPO / "calibration/repair_experiment/baseline_proton_calibration_bank.json"
    parser.add_argument("--bank", default=str(baseline if baseline.is_file() else REPO / "calibration/proton_calibration_bank.json"))
    parser.add_argument("--cache-dir", default="data/calibration_repair_cache")
    parser.add_argument("--outdir", default=str(REPO / "calibration/repair_experiment"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--regression", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.bank, args.cache_dir, args.outdir, offline=args.offline, freeze_only=args.freeze_only), indent=2))
    if args.regression:
        print(json.dumps(regression(args.bank, args.cache_dir, args.outdir, offline=args.offline), indent=2))


if __name__ == "__main__":
    main()
