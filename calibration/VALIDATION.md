# Proton response validation

The released response bank predicts the GOES-15 W-labelled uncorrected P3–P7 channel response from measured GOES-R SGPS spectra. Its outputs are instrument-equivalent estimates, with point status `D`; they are not native EPEAD measurements, native SGPS channel numbers, or proof of a homogeneous physical flux calibration across all satellites and years.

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
