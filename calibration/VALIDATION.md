# Proton response validation

The released response bank predicts the GOES-15 W-labelled uncorrected P3–P7 channel response from measured GOES-R SGPS spectra. Its outputs are instrument-equivalent estimates, with point status `D`; they are not native EPEAD measurements, native SGPS channel numbers, or proof of a homogeneous physical flux calibration across all satellites and years.

## Independent measured-reference evidence

The initial six-day check and its failed P3 background bias remain under `baseline_independent_validation/`, with the original bank in `baseline_proton_calibration_bank.json`. The active GOES-16 Level 1b P3 intercept includes a nonnegative offset of 0.0135208117, fitted to 575 simultaneous measured-reference residual pairs on 1–2 January 2020. Spectral weights, other channels, and the GOES-16 Level 2 / GOES-18 models are unchanged. This is a paired detector-background fit, not population mean matching.

The offset and test plan were frozen before acquiring 15–16 February and 3–4 March 2020. Three days have complete quiet-regime coverage (864/864 pairs per channel). March 4 lacks one integral bin and remains unclassified, with all absolute comparisons preserved. On these untouched quiet days, P3 median relative bias improves from −26.24% to −4.91%, and MARE from 35.33% to 28.75%. All five channels satisfy the unchanged quiet error limits. Original bridge quiet/event regression checks also pass: P3 event R² is 0.90336 and MARE is 5.83%, conditional on 643 parent-supported bins from 864 planned bins. Full records are under `repair_experiment/` and the active measured tests under `independent_validation/`.

All five quiet R² values remain negative, and all baseline and adjusted values are retained. The paper uses an all-channel bias/error/coverage table. The tests support the stated source and quiet conditions, not accurate quiet fluctuations, physical detector equivalence or broad independent measured-reference event validation. The active report has `quiet_reference_checks_passed: true`; its broader status remains incomplete because independent measured event evidence is absent.

```bash
.venv/bin/python -u -m sep_dataset.cli calibration-check
```

Existing verified raw responses are reused. `--offline` requires the complete raw cache. Sealed, registered held-out tests can be reproduced with the same coefficients; fitting days cannot be called independent tests. `--require-complete` also requires broad independent event evidence and therefore reports the remaining scope limit. Scientific builds reuse native spectral audits and recompute modern predictors with the active bank; they do not adjust already estimated CSV values.

## Observed reference

The reference uses public simultaneous GOES-15 and GOES-16 data from September 2017. September 1–9 supplies training; September 10–16 supplies held-out event observations; September 20–30 supplies held-out quiet observations. September 17–19 is an additional previously unused post-event check. These additional days are not classified as quiet.

All five direct-reference channels pass the unchanged quiet/event gates: at least 95% coverage of all requested held-out bins; median absolute relative error no larger than 35%; absolute median relative bias no larger than 20% for quiet data or 30% for event data; event R² at least 0.80. The gates do not require quiet-time R² to be positive. Small quiet-time variability and count noise can therefore coexist with negative quiet-time R².

P3 event R² is 0.9569 and its quiet/event median absolute relative errors are 0.3265/0.1627. P7 event R² is 0.9744 and its corresponding errors are 0.0547/0.0653. The additional post-event errors are 0.2922 for P3 and 0.0524 for P7. These are validation errors, not guarantees for other epochs or spectral conditions.

### P3 band overlap correction

The measured SGPS 6.5–12 MeV bin overlaps legacy P3. In the official reference file its calibrated center is near 8.015 MeV. An initial center-only minimum of 8.7 MeV incorrectly omitted this overlapping input; that attempt failed the 0.35 quiet error gate with error 0.350161. It remains available in `failed_fit_reports/P3_excluded_overlapping_band_initial_v2.json`. The corrected response includes the physically overlapping bin and retains every validation threshold. It does not match annual population means.

## Product and satellite bridges

Separate GOES-16 L1b and GOES-18 L2 fits pass held-out quiet/event gates for all five outputs. Their targets are predictions from the validated reference response, so these are bridges to modeled legacy-equivalent values. Their agreement is not a fresh independent comparison with a live legacy detector.

For bridges, the 95% gate is conditional on bins with an available simultaneous parent-reference estimate; failed bridge predictions inside that subset count against coverage. Parent support of the full planned pool is separate. Both packaged bridge tests have parent support for 643 of 864 planned event-validation bins (74.4%). Quiet parent coverage is 286/288 (99.3%) for GOES-16 L1b and 574/576 (99.7%) for GOES-18 L2. Passing the conditional bridge gate does not establish 95% coverage of the full event pool. The summary CSV reports these denominators and end-to-end validation coverage explicitly. Source keys, numerical energy grids, tested spectral envelopes and parent-model hashes restrict where each fit may be applied.

GOES-17 L2 has no usable observations in the calibration sample. Tested GOES-19 detector groups fail validation and are excluded from the bank; their failures remain in `failed_fit_reports/` and `bridge_collection_report.json`. Collection may select a supported simultaneous satellite, such as GOES-18; it must not apply a different satellite's coefficients to an unsupported source.

## Files and reproduction

- `proton_calibration_bank.json`: only passed models and intact parent lineage.
- `seven_feature_validation_summary.csv`: quiet/event statistics for every output and supported source, coverage basis, full parent requested/supported counts, parent coverage, and end-to-end coverage.
- `reference_post_event_validation_v2.csv`: additional September 17–19 statistics.
- `bridge_collection_report.json`: source coverage and failed fits.
- `failed_fit_reports/`: preserved rejected attempts; never used for release estimates.

To reproduce the response fits from public NOAA observations, run from the repository folder:

```bash
.venv/bin/python -u calibration/build_calibration_bank.py --cache-dir data/cache/calibration --outdir calibration
```

To fit a completely new reference rather than reuse the packaged artifact, choose a separate `--outdir` directory. Every raw source used in an artifact has a URL and SHA-256 in its provenance. The independent calibration uses no SEP/NSEP classification results. Unsupported sources, invalid spectra, and observations outside the tested envelope remain unavailable for the release quality filter.
