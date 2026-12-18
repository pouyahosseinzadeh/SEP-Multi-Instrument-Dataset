# Measured-reference background adjustment

This directory retains the complete evidence for a source-specific P3 background-intercept adjustment. The baseline bank and its failed independent checks are preserved. No channel is made homogeneous by matching annual or class means.

## Method and held-out evidence

The spectral coefficients and their source/domain restrictions are unchanged. For **GOES-16 Level 1b, physical-west SGPS-X only**, a nonnegative additive P3 intercept is fitted to simultaneous measured GOES-15 residuals on **1–2 January 2020**. The estimator is `max(0, median(measured - baseline))`, the constrained paired absolute-error optimum. It produces **0.013520811666852803 protons cm⁻² s⁻¹ sr⁻¹ MeV⁻¹** from 575 valid pairs. January observations are training data for this adjustment.

`experiment_plan.json` declares **15–16 February and 3–4 March 2020** as new tests. `frozen_offset.json` records the parameter value, time and training-source hashes before those test sources were inspected. The adjustment is not tuned afterward.

Three test days have complete measured >10 MeV coverage and qualify as quiet. On their **864/864** P3 pairs, baseline median relative bias is **−26.24%**, MARE **35.33%**, and R² **−0.4695**. The adjusted values are **−4.91%**, **28.75%**, and **−0.0593**, respectively. P4–P7 predictions are unchanged. March 4 lacks one integral bin and remains unclassified; its feature comparisons are retained. Measured zeros remain valid for coverage and absolute-error calculations, while relative errors require a positive reference.

The frozen adjustment is also replayed against the original held-out bridge observations, using exact source URLs and SHA-256 values from the original artifact. All original quiet and event acceptance gates still pass. For P3's **643 parent-supported event pairs**, adjusted bias is **3.58%**, MARE **5.83%**, and R² **0.9034**. The parent supports 643 of 864 planned event bins; conditional coverage must not be confused with full-pool coverage. Original quiet bridge comparison has 286/286 pairs, bias **9.27%** and MARE **12.11%**. The original unavailable 2021-11-01 interval remains explicitly unavailable.

The new sealed L1b artifact uses measured quiet-condition validation and the original modeled-parent event validation, identified separately by regime. Direct GOES-16 Level 2 and GOES-18 models and their lineage are unchanged. Negative quiet R² remains reported. This establishes improvement of the tested instrument-background response; it does not establish reproduction of counting fluctuations, broad independently measured event response, or identical physical flux calibration across detector generations.

## Files

- `baseline_proton_calibration_bank.json`: unchanged original bank.
- `experiment_plan.json`, `frozen_offset.json`: predeclared split and frozen paired fit.
- `untouched_test_metrics.csv`, `untouched_daily_metrics.csv`, `untouched_overall_metrics.csv`: all baseline and adjusted test results, including negative R² and unavailable-bin denominators.
- `experiment_report.json`: measured-test findings and source receipts.
- `bridge_regression_plan.json`, `original_bridge_regression.csv`, `bridge_regression_report.json`: original quiet/event regression checks, with unavailable periods and modeled-target scope.
- `G16L1b_measured_background_candidate.json`, `proton_calibration_bank_candidate.json`: sealed artifact and complete candidate bank reviewed for production adoption.
- `independent_validation/`: candidate-bank-specific compact evidence; its bank hash binds the results to the generated candidate.

The current production bank is `../proton_calibration_bank.json`. Its bytes can be compared with the accepted candidate. The top-level `../independent_validation/` records preserve the initial failed baseline evaluation; current evidence is selected using the bank hash rather than applying those baseline results to the changed model.

## Reproduction

Normal collection uses the packaged accepted bank and does **not** require rerunning calibration. From the repository folder, to replay the declared experiment using cached sources where available:

```bash
.venv/bin/python calibration/repair_experiment.py \
  --bank calibration/repair_experiment/baseline_proton_calibration_bank.json \
  --cache-dir data/goes_1998_2025/cache/calibration_repair \
  --regression
```

This reuses the packaged frozen parameter receipt, then checks the untouched and original bridge tests. Add `--offline` only when every required raw response is cached. It writes experiment outputs, not the production bank.

To refit the paired January intercept and evaluate the fixed plan in a separate output folder:

```bash
.venv/bin/python calibration/repair_experiment.py \
  --bank calibration/repair_experiment/baseline_proton_calibration_bank.json \
  --cache-dir data/goes_1998_2025/cache/calibration_repair \
  --outdir calibration_reproduced/background \
  --regression
```

The second command reproduces the coefficients and checks from actual sources. A fresh parameter-freeze timestamp produces a different sealed artifact identifier; compare the offset, training fingerprint, source hashes and validation metrics. Neither command promotes a bank automatically. `build_calibration_bank.py` alone reproduces the earlier spectral-fit stage, not this additional paired measured-background adjustment.
