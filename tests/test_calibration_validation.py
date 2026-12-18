import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sep_dataset import calibration_validation as cv


def test_zero_measurements_and_negative_r2_are_retained():
    result = cv.comparison_metrics([0, 1, 2, np.nan], [1, 2, 3, 8])
    assert result["valid_pairs"] == 3
    assert result["coverage"] == .75
    assert result["observed_zero_pairs"] == 1
    assert result["relative_error_pairs"] == 2
    assert result["mae"] == 1
    assert result["r2"] == -.5
    assert result["rmse"] > result["constant_reference_rmse"]
    assert result["median_absolute_relative_error"] == .75


def test_constant_reference_does_not_manufacture_r2():
    result = cv.comparison_metrics([1, 1, 1], [1, 2, 3])
    assert result["r2"] is None
    assert result["r2_status"] == "constant_reference"
    assert result["constant_reference_rmse"] == 0
    assert result["rmse"] > 0


def test_missing_and_negative_values_do_not_become_valid_pairs():
    result = cv.comparison_metrics([1, 0, -9999, 2], [np.nan, 0, 1, -1])
    assert result["valid_pairs"] == 1
    assert result["relative_error_pairs"] == 0
    assert result["median_relative_bias"] is None
    assert result["r2"] is None


def test_all_development_and_previous_test_dates_are_excluded():
    bank = {"artifacts": [{"provenance": {"calibration_dates": ["2017-09-01"],
                                        "planned_days": [["2021-10-28", "train", "event"]]},
                            "independent_post_event_validation": {"dates": "2017-09-17 through 2017-09-19 inclusive"}}]}
    for day in ("2017-09-01", "2017-09-17", "2017-09-18", "2017-09-19", "2021-10-28"):
        with pytest.raises(cv.IndependentValidationError, match="already used"):
            cv.normalize_plan([{"day": day}], bank)
    # A sparse bridge's broad minimum/maximum period is not a continuous fit.
    assert cv.normalize_plan([{"day": "2020-01-01"}], bank)[0]["day"] == "2020-01-01"


def test_complete_utc_day_and_legacy_overlap_are_required():
    bank = {"artifacts": []}
    with pytest.raises(cv.IndependentValidationError, match="whole UTC"):
        cv.normalize_plan([{"day": "2020-01-01T12:00:00Z"}], bank)
    with pytest.raises(cv.IndependentValidationError, match="no complete simultaneous"):
        cv.normalize_plan([{"day": "2020-03-05"}], bank)


def test_regimes_use_observed_integral_flux_and_require_full_coverage():
    grid = pd.date_range("2020-01-01", periods=288, freq="5min", tz="UTC")
    integral = pd.DataFrame({"GT10": np.ones(288)}, index=grid)
    assert cv.classify_day(integral, grid)["regime"] == "quiet"
    integral.iloc[100] = 20
    assert cv.classify_day(integral, grid)["regime"] == "event"
    integral.iloc[0] = np.nan
    assert cv.classify_day(integral, grid)["regime"] == "unclassified"


@pytest.fixture
def validation_case(tmp_path, monkeypatch):
    bank_path = tmp_path / "bank.json"
    bank_path.write_text('{"fixture": true}')
    measured_path = tmp_path / "measured_source.txt"
    measured_path.write_text("immutable fixture source")
    monkeypatch.setattr(cv, "load_calibration_bank", lambda _: {"artifacts": []})
    def apply(native, bank, strict_source):
        estimate = native[list(cv.FEATURES)].copy()
        for feature in cv.FEATURES:
            estimate[feature + "_calibration_status"] = "validated_legacy_equivalent_estimate"
        return estimate
    monkeypatch.setattr(cv, "apply_calibration_bank", apply)
    calls = []
    def loader(entry):
        calls.append(entry["day"])
        grid = pd.date_range(entry["day"], periods=288, freq="5min", tz="UTC")
        observed = np.linspace(1, 2, 288)
        native = pd.DataFrame({feature: observed + .1 for feature in cv.FEATURES}, index=grid)
        native.loc[grid[-1], "P3"] = np.nan  # out-of-domain bin stays missing
        for field in cv.KEY_FIELDS:
            native[field] = "fixture_" + field
        return {"native": native, "legacy": pd.DataFrame({feature: observed for feature in cv.FEATURES}, index=grid),
                "integral": pd.DataFrame({"GT10": np.ones(288)}, index=grid),
                "source_records": [{"path": str(measured_path), "sha256": cv._sha(measured_path), "role": "test_fixture"}]}
    return bank_path, tmp_path / "output", loader, calls, measured_path


def test_independent_run_preserves_denominators_and_resumes_unchanged_sources(validation_case):
    bank, output, loader, calls, source = validation_case
    plan = [{"day": "2020-01-01"}, {"day": "2020-02-01"}]
    before = bank.read_bytes()
    report = cv.run_independent_validation(bank, output / "cache", output, plan=plan, source_loader=loader)
    assert report["evaluated_days"] == 2
    assert report["status"] == "independent_evidence_incomplete_or_failed_limits"  # no event evidence
    daily = pd.read_csv(output / "independent_daily_metrics.csv")
    p3 = daily[daily.feature == "P3"]
    assert set(p3.requested_rows) == {288}
    assert set(p3.valid_pairs) == {287}
    assert bank.read_bytes() == before
    cv.run_independent_validation(bank, output / "cache", output, plan=plan, source_loader=loader)
    assert len(calls) == 2
    source.write_text("changed source must invalidate the checkpoint")
    cv.run_independent_validation(bank, output / "cache", output, plan=plan, source_loader=loader)
    assert len(calls) == 4


def test_require_complete_fails_after_writing_honest_report(validation_case):
    bank, output, loader, _, _ = validation_case
    with pytest.raises(cv.IndependentValidationError, match="incomplete"):
        cv.run_independent_validation(bank, output / "cache", output, plan=[{"day": "2020-01-01"}], source_loader=loader, require_complete=True)
    manifest = json.loads((output / "independent_validation_manifest.json").read_text())
    assert manifest["negative_r2_retained"]
    assert not any(check["adequate_independent_coverage"] for check in manifest["evidence_checks"] if check["regime"] == "event")


def test_unavailable_day_does_not_claim_validation_or_create_headerless_metrics(validation_case):
    bank, output, _, _, _ = validation_case
    def unavailable(_):
        raise cv.IndependentValidationError("Native source unavailable")
    report = cv.run_independent_validation(bank, output / "cache", output, plan=[{"day": "2020-01-01"}], source_loader=unavailable)
    assert report["unavailable_days"] == 1
    assert report["evaluated_days"] == 0
    assert pd.read_csv(output / "independent_daily_metrics.csv").empty
    assert pd.read_csv(output / "independent_pooled_metrics.csv").empty
    assert "Native source unavailable" in report["periods"][0]["error"]
