# Seven-feature GOES release

The supported feature order is `Xs, Xl, P3, P4, P5, P6, P7`. Flare metadata and labels are shared across files. Each final feature CSV has 45 metadata columns and 288 five-minute predictor values. Solar-wind and IMF fields are excluded from the repository catalog, downloaded-baseline projections, generated releases and analyses.

## Historical observations

The compressed historical flare catalog is `calibration/historical_flare_catalog.csv.gz`. It preserves the 17,794 historical rows and retained cell text from the source catalog after removing the seven solar-wind/IMF fields. Xs, Xl and P4–P6 retain the published feature-file checksums. Their original unfilled availability masks and anchor hashes are packaged in `calibration/historical_raw_masks.json.gz` with its manifest.

P3/P7 and missing historical windows are acquired from NOAA monthly EPS/EPEAD products. Old EPS fluxes are finite/nonnegative and sentinel-screened; per-sample flags are not published. EPEAD requires zero quality flags and positive sample counts. The recovery stage may select a lower-priority spacecraft after an explicit missing-file response or when the entire requested channel is unavailable in the higher-priority monthly product. It records the reason, every attempted source and valid-bin count, and the chosen channel/month spacecraft. Individual partial gaps do not trigger spacecraft switching. Connection and parsing failures stop acquisition. Existing valid anchors remain unchanged. New historical samples carry native O/G masks without invented availability masks.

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

Native SGPS audit filenames identify the flare-onset month. A monthly file can therefore include preceding-month observations required by a 24-hour input, and adjacent files can share timestamps. The reader verifies shared native spectra, energy coordinates and source fields exactly, requires consistent calibration identifiers and statuses, and retains one deterministic response copy. It never averages conflicting observations. Only batch-calculation roundoff in derived responses is permitted after native identity is verified. `native_audit_overlap.json` records shared times; checksums and within-file timestamp uniqueness remain enforced. An onset-month audit can supply the preceding day even when no separate prior-month file exists.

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

The bank's original acceptance checks are distinct from broad independent validation. A six-day baseline check found a P3 quiet-background bias; its complete results and bank are preserved. The active GOES-16 Level 1b P3 model adds 0.0135208117 flux units to its background intercept, fitted to 575 simultaneous January 1–2, 2020 residual pairs. Spectral weights and all other source/channel models are unchanged. The offset was frozen before February 15–16 and March 3–4 testing. Three days have complete quiet observations (864 pairs); March 4 lacks one integral bin and remains unclassified. P3 quiet bias improves from −26.24% to −4.91%, and MARE from 35.33% to 28.75%. All five quiet-channel checks and all original bridge quiet/event gates pass their unchanged limits. `calibration/calibration_adoption.json` binds the active bank, baseline and evidence.

All five quiet R² values remain negative and are retained with the failed baseline and original bridge metrics. All-channel bias/error/coverage form the main manuscript table. Independent measured-reference event evidence remains limited; passing the quiet check does not certify quiet fluctuation fidelity or physical response equivalence. `science-build` copies bank-specific evidence and records `quiet_reference_checks_passed_event_scope_limited` separately from structural integrity.

```bash
.venv/bin/python -u -m sep_dataset.cli calibration-check
```

## Sample selection and gaps

The final dataset retains the same flare samples across all seven features, after physical-flare identity checks and global SEP/NSEP predictor-window separation. A NSEP window is excluded if it shares any of its 288 five-minute slots with any source SEP predictor window, including a source SEP later excluded for poor data quality. SEP windows may overlap each other.

`science-build` recomputes labels for the entire requested period, including 1998–2013, from observed corrected integral >10 MeV flux. Its three-hour background and six-hour search use complete five-minute intervals. A candidate exceeds both 5 pfu and the background maximum for three consecutive bins. Distinct rises are identified by the first strict increase after three complete non-increasing five-minute steps. All three qualifying candidate bins must belong to the same rise. Among qualifying flares in the six hours preceding that rise, the largest reported X-ray peak is selected, with earlier onset breaking ties. Other flares competing for the same rise are excluded, never assigned NSEP. A later qualifying rise may be assigned another flare while the particle flux remains elevated; a return below 5 pfu is not required between rises.

Each selected flare retains its own threshold-crossing time in `sep_start`. The continuous tail ends at the first of three consecutive bins below 5 pfu, subject to complete intervening observations and a 30-day search limit. This boundary is recorded in `sep_end`; integral peak-flux measurements summarize the half-open interval `[sep_start, sep_end)`. Different rises can share an end and later peak measurements; these records do not establish independent particle events. The model evaluation groups positives sharing known starts or ends and retains its chronological, episode and calibration exclusions. Censored or missing labeling observations remain unresolved; original labels are comparison records only. An NSEP label does not imply a physically quiet particle background.

The inherited inventory contains no 2008–2009 candidates. Official NOAA annual flare reports supply 9 and 28 C/M/X candidates, respectively, before label and feature screening. All 822 inherited 2005–2007 P6 windows were unavailable. Native GOES-11 measurements have been verified for three example 24-hour windows (one per year) and the recovery policy seeks such observations for the full candidate set. `calibration/historical_recovery_proof.json` records the examples. Full-year recovery and retained counts are established only by running the workflow; `source_recovery_by_year.csv`, uniform-label audits and exclusions account for remaining gaps.

Historical corrected integral >60 and >100 MeV fields may remain unavailable even where differential predictor channels are observed. `p5_flux_ic` is >50 MeV and cannot replace >60 MeV. Missing integral peaks remain missing and do not qualify for energy-selected subsets.

Windows require at least 216 valid anchors and a maximum missing run of 24 bins. Supported partial gaps are filled by row-wise interpolation and nearest-edge extension. Entirely unavailable, excessively incomplete, unsupported-calibration and mixed-transition windows are excluded globally. Native observations remain unchanged. The source quality codes `O`, `U`, `D`, `I` and `E` are preserved.

For figures and numerical summaries, measured values include both direct `O` observations and inherited `U` anchors verified against the original unfilled measurement files. The analysis checks the completed release, feature and quality-file checksums, historical anchor-verification report, raw-availability bundle and retained row identities. Only verified nonmissing original anchors are counted as measured. Original gaps remain interpolation/edge-fill categories, and modern response estimates remain estimated. External or unaudited `U` points remain unverified. This analysis classification does not rewrite feature CSVs or quality masks.

No guarantee of perfect cross-instrument equivalence is implied by gap-free output. The validation command checks implementation invariants, source and output checksums, sample alignment, provenance masks, supported calibration and cross-class time-window separation.

## Commands

See the [README](../README.md). `bash scripts/run_scientific_project.sh --offline --with-models` reuses `data/goes_1998_2025/native` and its caches, then writes `data/processed/goes_enhancement_1998_2025/` and `reports/figures_goes_enhancement_1998_2025/`. It does not start a new acquisition. `--offline` prohibits downloads and identifies a missing required cached source before stopping. Earlier selected releases are immutable inputs for comparison, not substitutes for the complete native source. For figures only, run `plot` with those explicit `--dataset-dir` and `--outdir` paths. New labels or sample membership require new model checkpoints; the previous predictions are not reusable for a different dataset.
