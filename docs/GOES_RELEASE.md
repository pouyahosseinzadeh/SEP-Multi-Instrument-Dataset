# Seven-feature GOES release

The supported feature order is `Xs, Xl, P3, P4, P5, P6, P7`. Flare metadata and labels are shared across files. Each final feature CSV has 45 metadata columns and 288 five-minute predictor values. Solar-wind and IMF fields are excluded from the repository catalog, downloaded-baseline projections, generated releases and analyses.

## Historical observations

The compressed historical flare catalog is `calibration/historical_flare_catalog.csv.gz`. It preserves the 17,794 historical rows and retained cell text from the source catalog after removing the seven solar-wind/IMF fields. Xs, Xl and P4–P6 retain the published feature-file checksums. Their original unfilled availability masks and anchor hashes are packaged in `calibration/historical_raw_masks.json.gz` with its manifest.

P3/P7 historical windows are acquired from NOAA monthly EPS/EPEAD products. Old EPS fluxes are finite/nonnegative and sentinel-screened; per-sample flags are not published in those files. EPEAD values require zero quality flags and positive sample counts. One declared spacecraft is selected per month; another is tried only after an explicit missing-file response. Individual gaps are not patched from another spacecraft. The source records identify the spacecraft, product, URL and raw-file SHA-256. New historical samples carry native O/G masks; they do not inherit invented frozen-availability masks.

Historical channel responses differ between spacecraft. Product reference energies and older nominal bands describe their products, not a claim of uniform rectangular energy response across the entire record.

Historical source CSVs and the metadata-only catalog can differ in the final
decimal digits of scalar measurement metadata. Cross-file alignment permits
the same relative tolerance as the historical loader (1e-12, with zero
absolute tolerance) only for those historical floating fields. Labels,
identifiers, dates, missingness, row order and extension metadata are checked
exactly. This comparison does not rewrite source files or relax checks on the
288 predictor values. Older acquisition manifests that omitted the metadata
column list are read using their validated CSV header, allowing existing
collected work to resume.

## Proton continuation

Legacy and modern proton channel numbers are not interchangeable. The modern stage retains the full native SGPS spectrum and instrument/source identifiers. `proton_calibration.py` fits a nonnegative response with background offset for each legacy output P3–P7. For P3, the input selection includes the native 6.5–12 MeV band that overlaps the legacy response, even when its reported energy coordinate is below the legacy nominal lower boundary.

Each source-specific artifact records the training fingerprint, source-file hashes, held-out periods, quiet/event metrics, applicability and spectral-domain checks. The direct reference uses simultaneous September 2017 GOES-16 SGPS and GOES-15 W-labelled uncorrected observations. Later spacecraft/product bridges are evaluated against a passed reference estimate, and the weaker target and lineage remain explicit. A passed bridge is not independent validation against an operating legacy detector in 2025.

Unchanged acceptance criteria include a 95% held-out coverage gate, bounded quiet/event median relative bias, median absolute relative errors at most 0.35, and event R² at least 0.80. For the direct reference, coverage uses all requested held-out bins. For a source bridge, the denominator is the subset with available simultaneous parent-reference estimates; missing bridge predictions within that subset count against its gate. The full planned pool and its parent-reference coverage are reported separately. In the packaged GOES-16 L1b and GOES-18 L2 bridge tests, the parent supports 643 of 864 planned event-validation bins (74.4%). The conditional 95% gate must not be interpreted as 95% coverage of that full event pool. Failed artifacts are retained as reports and excluded from the usable bank. Estimates outside a recorded source/grid/spectral domain are unavailable.

The direct reference and bridge validation tables are in `calibration/`. `seven_feature_validation_summary.csv` identifies each coverage denominator, parent requested/supported counts and coverage, and end-to-end coverage of all planned validation bins. The initial P3 model that omitted the physically overlapping band is preserved in `calibration/failed_fit_reports/`; its failure was not resolved by loosening acceptance criteria. Additional September 17–19 post-event checks are reported separately from the original held-out quiet/event regimes.

To reproduce calibration data retrieval and fitting:

```bash
.venv/bin/python -u calibration/build_calibration_bank.py \
  --cache-dir data/calibration_sources \
  --outdir calibration_reproduced
```

This is optional for ordinary dataset builds, which use the bundled passed bank. Reproduction downloads only the listed calibration days. Failed and unavailable source bridges are reported; the usable bank does not include them.

## Sample selection and gaps

The final dataset retains the same flare samples across all seven features, after physical-flare identity checks and global SEP/NSEP predictor-window separation. A NSEP window is excluded if it shares any of its 288 five-minute slots with any source SEP predictor window, including a source SEP later excluded for poor data quality. SEP windows may overlap each other.

The extension competing-flare rule is not retroactively applied to inherited 1998–2013 labels. Historical associations remain catalog associations; the pipeline does not establish that every historical enhancement has exactly one associated flare.

Windows require at least 216 valid anchors and a maximum missing run of 24 bins. Supported partial gaps are filled by row-wise interpolation and nearest-edge extension. Entirely unavailable, excessively incomplete, unsupported-calibration and mixed-transition windows are excluded globally. Native observations remain unchanged. The source quality codes `O`, `U`, `D`, `I` and `E` are preserved.

For figures and numerical summaries, measured values include both direct `O` observations and inherited `U` anchors verified against the original unfilled measurement files. The analysis checks the completed release, feature and quality-file checksums, historical anchor-verification report, raw-availability bundle and retained row identities. Only verified nonmissing original anchors are counted as measured. Original gaps remain interpolation/edge-fill categories, and modern response estimates remain estimated. External or unaudited `U` points remain unverified. This analysis classification does not rewrite feature CSVs or quality masks.

No guarantee of perfect cross-instrument equivalence is implied by gap-free output. The validation command checks implementation invariants, source and output checksums, sample alignment, provenance masks, supported calibration and cross-class time-window separation.

## Commands

See the [README](../README.md) for collection, validation and figure commands. Dataset outputs are written to `data/processed/goes_1998_2025/` and figures to `reports/figures_goes_1998_2025/`. To regenerate figures from a completed release, run `plot` directly. With matching model settings, saved prediction checkpoints are reused.
