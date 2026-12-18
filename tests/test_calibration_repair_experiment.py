"""Checks for staged calibration fitting, scope and preserved failures."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sep_dataset.proton_calibration import FEATURES, apply_calibration_bank, load_calibration_bank

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("repair_experiment", ROOT / "calibration/repair_experiment.py")
EXPERIMENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPERIMENT)
EVIDENCE = ROOT / "calibration/repair_experiment"


def test_offset_is_a_robust_paired_residual_fit_with_no_negative_adjustment():
    observed = np.r_[np.ones(127), 1000.0]
    baseline = np.zeros(128)
    offset, count = EXPERIMENT.fit_nonnegative_offset(observed, baseline)
    assert (offset, count) == (1.0, 128)
    # An extreme outlier does not turn this into a population mean adjustment.
    assert offset != observed.mean()
    assert EXPERIMENT.fit_nonnegative_offset(np.zeros(128), np.ones(128)) == (0.0, 128)
    with pytest.raises(ValueError, match="100 measured simultaneous"):
        EXPERIMENT.fit_nonnegative_offset(np.ones(99), np.zeros(99))


def test_parameter_freeze_excludes_test_days_and_keeps_original_failed_baseline():
    plan = json.loads((EVIDENCE / "experiment_plan.json").read_text())
    frozen = json.loads((EVIDENCE / "frozen_offset.json").read_text())
    assert not set(plan["training_days"]) & set(plan["untouched_test_days"])
    assert plan["test_tuning"] is False
    assert frozen["training_valid_pairs"] == 575
    assert frozen["plan_sha256"] == EXPERIMENT._sha(EVIDENCE / "experiment_plan.json")
    assert {record["url"].split("_d")[-1][:8] for record in frozen["source_records"]
            if record["role"] == "native_sgps"} == {"20200101", "20200102"}
    assert frozen["bank_sha256"] == EXPERIMENT._sha(EVIDENCE / "baseline_proton_calibration_bank.json")


def test_candidate_changes_only_valid_source_P3_background_and_preserves_missingness():
    baseline = load_calibration_bank(EVIDENCE / "baseline_proton_calibration_bank.json")
    candidate = load_calibration_bank(EVIDENCE / "proton_calibration_bank_candidate.json")
    original_model, new_model = baseline["artifacts"][1], candidate["artifacts"][1]
    assert original_model["applicability"] == new_model["applicability"]
    assert baseline["artifacts"][0] == candidate["artifacts"][0]
    assert baseline["artifacts"][2] == candidate["artifacts"][2]
    grid = original_model["reference_grid_MeV"]
    index = pd.date_range("2020-02-15", periods=3, freq="5min", tz="UTC")
    native = pd.DataFrame(index=index)
    for field, value in EXPERIMENT.SOURCE_KEY.items():
        native[field] = value
    for i, energy in enumerate(grid):
        native["native_flux_" + str(i)] = 0.0
        native["native_energy_MeV_" + str(i)] = energy
    native.loc[index[1], ["native_flux_" + str(i) for i in range(len(grid))]] = np.nan
    native.loc[index[2], "source_satellite"] = "GOES-17"
    before = apply_calibration_bank(native, baseline, strict_source=False)
    after = apply_calibration_bank(native, candidate, strict_source=False)
    offset = json.loads((EVIDENCE / "frozen_offset.json").read_text())["offset"]
    assert after.loc[index[0], "P3"] - before.loc[index[0], "P3"] == pytest.approx(offset)
    for feature in FEATURES[1:]:
        np.testing.assert_allclose(before[feature], after[feature], equal_nan=True, rtol=0, atol=0)
    assert before.loc[index[1]:, "P3"].isna().all() and after.loc[index[1]:, "P3"].isna().all()
    assert new_model["training_fingerprint"] != original_model["training_fingerprint"]
    assert new_model["models"]["P3"]["paired_background_training_pairs"] == 575


def test_candidate_evidence_retains_negative_r2_and_passes_unchanged_error_gates():
    manifest = json.loads((EVIDENCE / "independent_validation/independent_validation_manifest.json").read_text())
    assert manifest["bank_sha256"] == EXPERIMENT._sha(EVIDENCE / "proton_calibration_bank_candidate.json")
    assert manifest["status"] == "passed_independent_quiet_reference_validation_event_scope_limited"
    metrics = pd.read_csv(EVIDENCE / "independent_validation/independent_pooled_metrics.csv")
    quiet = metrics.loc[metrics.regime.eq("quiet") & metrics.source_detector.eq("SGPS-X physical west")]
    assert set(quiet.feature) == set(FEATURES)
    assert quiet.r2.lt(0).all()
    assert quiet.median_relative_bias.abs().le(.20).all()
    assert quiet.median_absolute_relative_error.le(.35).all()
    assert quiet.coverage.ge(.95).all()
    regression = pd.read_csv(EVIDENCE / "original_bridge_regression.csv")
    assert regression.passed.all()
    assert regression.loc[regression.regime.eq("event"), "r2"].ge(.80).all()
