# SEPFLOW

**GOES time series for solar energetic particle forecasting, 1998–2025**

SEPFLOW provides flare-aligned solar energetic particle (SEP) and non-SEP samples using seven GOES predictors: **Xs, Xl, P3, P4, P5, P6 and P7**. Each predictor is distributed in a separate CSV with the same sample order, labels and metadata. Each sample contains 288 five-minute values covering the nominal 24 hours before the reported flare onset.

This version supports GOES observations exclusively. Solar-wind and interplanetary magnetic-field features, their metadata fields and their analysis outputs have been removed.

## Predictors and labels

| File feature | Measurement | Reference definition |
|---|---|---|
| Xs | Short-wave soft X-ray flux | 0.05–0.4 nm; W m⁻² |
| Xl | Long-wave soft X-ray flux | 0.1–0.8 nm; W m⁻² |
| P3 | Differential proton flux | GOES-15 reported reference energy: 11.6 MeV |
| P4 | Differential proton flux | GOES-15 reported reference energy: 30.6 MeV |
| P5 | Differential proton flux | GOES-15 reported reference energy: 63.1 MeV |
| P6 | Differential proton flux | GOES-15 reported reference energy: 165 MeV |
| P7 | Differential proton flux | GOES-15 reported reference energy: 433 MeV |

Proton units are protons cm⁻² s⁻¹ sr⁻¹ MeV⁻¹. The reported reference energies identify the legacy data product; they are not integral energy thresholds or ideal rectangular detector passbands. Detector responses and calibrations differ between spacecraft generations. Older EPS measurements and their spacecraft provenance are retained explicitly. Modern SGPS spectra are converted into tested estimates of the GOES-15 channel response, rather than joined by matching channel names.

The binary target is **`event_type`: 1 = SEP; 0 = NSEP**. Predictor columns run from `<feature>_288` to `<feature>_1` in chronological order. A finished feature file contains 45 shared metadata columns followed by its 288 predictor values.

The `sep_peak_1`–`sep_peak_5` metadata describe integral peak flux above **5, 10, 30, 60 and 100 MeV**, respectively, in pfu. These integral measurements are separate from the differential P3–P7 predictors. The existing figure subsets use the following criteria:

| Displayed integral-energy subset | SEP selection |
|---|---|
| >5 MeV | `event_type == 1` and `sep_peak_1 >= 5` pfu |
| >10 MeV | `event_type == 1` and `sep_peak_2 >= 10` pfu |
| >30 MeV | `event_type == 1` and `sep_peak_3 >= 5` pfu |
| >60 MeV | `event_type == 1` and `sep_peak_4 >= 5` pfu |
| >100 MeV | `event_type == 1` and `sep_peak_5 >= 5` pfu |

These subsets can overlap. Each comparison uses the retained NSEP controls. A populated peak-flux field alone does not establish membership in a threshold-qualified subset.

## Reuse existing observations

Run these commands from the repository folder already downloaded on the server. Keep `data/goes_1998_2025/native/`, including its manifest, `quality/` and `continuation_audit/`, and `data/goes_1998_2025/cache/`. The final seven CSVs alone are insufficient to recover previously excluded samples.

If the existing `.venv` is already working, no environment setup is needed. Otherwise run `bash scripts/setup_env.sh` once; it uses `.venv` without administrator privileges.

Recompute enhancement associations, build the seven feature files, validate them and generate figures with model results:

```bash
bash scripts/run_scientific_project.sh --offline --with-models
```

The workflow reads the complete native acquisition and existing source caches. It does not call `collect` or overwrite previous releases. `--offline` prohibits source downloads: a missing required cached observation stops the build with its cache path or URL identified. Keep the cache and resolve that specific missing source before continuing; missing observations are not replaced with assumed negative labels. Without `--offline`, source readers may retrieve missing cache entries, but the script still never starts a new native acquisition.

Labels and sample membership are recalculated for **all years**. The enhancement association procedure, quality screening and time-overlap exclusions determine the retained samples; this is not an append operation. Raw observations are reused, while labels, feature selection and model predictions are regenerated for this release.

Resume an interruption by running the same command with the same paths. Labeling and feature outputs have separate checksum checkpoints. The script logs to `logs/`. Keep the complete native acquisition, its `quality/` and `continuation_audit/` directories, and source caches; selected final CSVs alone cannot restore excluded samples.

Equivalent separate commands, useful for inspecting each stage:

```bash
.venv/bin/python -u -m sep_dataset.cli science-build \
  --dataset-dir data/goes_1998_2025/native \
  --cache-dir data/goes_1998_2025/cache/compatible \
  --work-dir data/goes_enhancement_1998_2025 \
  --outdir data/processed/goes_enhancement_1998_2025 \
  --offline
.venv/bin/python -m sep_dataset.cli validate --dataset-dir data/processed/goes_enhancement_1998_2025
.venv/bin/python -u -m sep_dataset.cli plot --dataset-dir data/processed/goes_enhancement_1998_2025 --outdir reports/figures_goes_enhancement_1998_2025 --with-models --n-jobs 1
```

Output locations:

| Location | Contents |
|---|---|
| `data/goes_1998_2025/compatible/` | Historical and extension predictor acquisition, with raw availability |
| `data/goes_1998_2025/native/` | Immutable acquisition files and checksummed native SGPS evidence |
| `data/goes_enhancement_1998_2025/` | Full-period observed-label checkpoints and candidate/source audits |
| `data/processed/goes_enhancement_1998_2025/` | Seven aligned feature CSVs, enhancement associations, recovery and quality audits |
| `reports/figures_goes_enhancement_1998_2025/` | Figures and numerical tables from the new files |
| `logs/` | Build and validation logs |

Work and output locations can be placed on another disk:

```bash
bash scripts/run_scientific_project.sh \
  --work-dir /path/to/existing/goes_1998_2025 \
  --science-work /path/to/storage/goes_enhancement_work \
  --outdir /path/to/storage/goes_enhancement_release \
  --figures /path/to/storage/goes_enhancement_figures \
  --offline --with-models
```

Pass the same paths on resume. `--work-dir` identifies the existing acquisition and cache; it does not move or copy them. Subsequent validation and plotting commands accept `--dataset-dir /path/to/storage/goes_enhancement_release`.

## Generate figures

After the build completes:

```bash
.venv/bin/python -u -m sep_dataset.cli plot --dataset-dir data/processed/goes_enhancement_1998_2025 --outdir reports/figures_goes_enhancement_1998_2025
```

Figures and numerical tables are saved under **`reports/figures_goes_enhancement_1998_2025/`**. They include sample coverage, energy-subset counts, 24-hour examples, SEP/NSEP profiles, PCA, feature distributions, correlations and yearly source-quality diagnostics. Figures are exported as PDF and PNG. Only the seven GOES features are included. Running `plot` does not collect data.

Optional univariate model evaluation:

```bash
.venv/bin/python -u -m sep_dataset.cli plot --dataset-dir data/processed/goes_enhancement_1998_2025 --outdir reports/figures_goes_enhancement_1998_2025 --with-models --n-jobs 1
```

This adds Random Forest and Time Series Forest evaluations for each predictor: 14 model cases with compact metric, ROC and precision–recall figures. Metrics include TSS, HSS, F1, precision, recall, ROC AUC and average precision. Training, validation and test intervals are separated chronologically, with overlap controls and validation-selected decision thresholds. Model results are empirical evaluations, not evidence that every instrument measurement is interchangeable.

Figure text uses concise scientific titles, consistent units, class labels and
embedded sans-serif fonts. Processing definitions remain in the methods and
figure manifests. After updating plotting code, rerun this command in the same
project and output folder to replace the figures. With the same model settings,
verified prediction checkpoints are reused (`[RESUME] Predictions verified`);
data collection is not repeated. Keep the existing `models/cases/` folder.

To rerun only the models:

```bash
.venv/bin/python -u -m sep_dataset.cli benchmark --dataset-dir data/processed/goes_enhancement_1998_2025 --outdir reports/figures_goes_enhancement_1998_2025/models --n-jobs 1
```

Use the enhancement-release output paths above. Earlier uniform-label checkpoints and model predictions describe different sample membership and are not reused. Code and policy fingerprints invalidate label checkpoints; final-feature and model checkpoints include the resulting input checksums. Repeating the same completed command reuses only checkpoints whose fingerprints still match. No raw-cache deletion is required.

## Construction and quality control

Historical flare metadata and verified predictor observations are reused from MEMSEP. Original labels are retained as comparison records; **they are recomputed from measured integral >10 MeV flux using the same procedure in 1998–2013 and 2014–2025**. A candidate must have three consecutive five-minute observations above both 5 pfu and its preceding three-hour background maximum within six hours after the flare. Distinct enhancements are identified by an observed flux increase following at least 15 minutes without an increase. One competing flare is assigned to each observed upturn by reported X-ray peak, then earlier onset. Other competing flares are excluded rather than assigned NSEP. Separate upturns can share the end of a continuous above-threshold interval; related enhancements remain grouped conservatively for model evaluation. Missing labeling observations produce an unresolved exclusion, never an assumed NSEP. NSEP input windows sharing any five-minute bin with any source SEP input window are removed globally.

The inherited input had 822 samples in 2005–2007 whose P6 windows were entirely unavailable, and no candidate flares in 2008–2009. These are two different input problems, not evidence of five years without solar activity. Native NOAA observations backfill missing historical slots while preserving existing measured anchors. Official annual NOAA lists supply 9 C/M/X candidates in 2008 and 28 in 2009 before observed-label and predictor-quality checks. `uniform_label_audit.csv`, `source_recovery_by_year.csv`, `cohort_counts.csv` and `exclusions.csv` establish the resulting annual coverage. No final retention counts are claimed before this workflow is run. Some historical corrected integral high-energy channels are unavailable even when differential predictors are measured; those peak fields remain missing.

Monthly spacecraft choices, source checksums and quality criteria are recorded. Older EPS files lack per-sample quality flags; finite nonnegative values and documented sentinels are checked without claiming unavailable flags. Native measurements from different satellites retain their response and calibration differences.

Modern proton measurements are processed using source-specific, nonnegative spectral-response models trained against simultaneous observations and tested on held-out whole days. The calibration bank records its source identity, coefficients, validation metrics, tested spectral domain and any bridge lineage. Matching a previously calibrated reference is identified separately from comparison against observed legacy measurements. The 95% validation-coverage gate uses all requested bins for the direct reference; for a bridge, it uses the subset with available simultaneous parent-reference estimates. Parent-reference coverage is reported separately: it covers about 74.4% of the planned event-validation bins in the packaged GOES-16 L1b and GOES-18 L2 bridge tests. Passing the conditional bridge gate does not mean 95% of that full event pool was supported. Failed fits are excluded from the usable bank and retained for inspection.

An initial six-day measured-reference check identified a P3 quiet-background bias; that failed baseline remains in `calibration/baseline_independent_validation/`. The current GOES-16 Level 1b P3 model adds a nonnegative background offset fitted to **575 simultaneous January 1–2, 2020 measurement pairs**. Spectral weights, the other channels and the other source models are unchanged. The offset was frozen before testing February 15–16 and March 3–4. Three days have complete quiet observations (864 pairs); March 4 remains unclassified because one integral bin is missing. P3 quiet bias improves from −26.24% to −4.91% and MARE from 35.33% to 28.75%. All five channels satisfy the unchanged quiet bias/error limits on these tests. The original bridge quiet/event gates also remain satisfied. This is paired instrument-background calibration, not annual population-mean matching.

Quiet R² remains negative for every channel and is preserved in full, alongside the failed baseline and original bridge results. The main-manuscript table consistently reports bias, error and coverage for all channels. Passing these checks **does not establish accurate quiet fluctuations, physical equivalence across detector generations, or broad independent measured-reference event validation**. The release reports the narrower scope explicitly. `validate` checks data integrity rather than granting scientific certification.

The evidence is in [`calibration/independent_validation/`](calibration/independent_validation/). To reproduce it using cached responses where available:

```bash
.venv/bin/python -u -m sep_dataset.cli calibration-check
```

Add `--offline` only if all required raw validation sources are cached. Reproduction of the bank's sealed, registered held-out tests is allowed; January fitting days cannot be used as new independent tests. `--require-complete` additionally demands broad independent quiet and event evidence, so it still reports the missing event scope. Do not tune coefficients on held-out days and continue calling them untouched tests.

Final partial gaps are filled within each sample, using linear interpolation between valid anchors and the nearest valid value at an edge. Wholly unavailable windows are excluded from every predictor file. Fresh releases also require at least 216 of 288 valid anchors and no consecutive missing run longer than 24 bins. Unsupported calibration windows and windows crossing the legacy/modern proton boundary are excluded. No other sample supplies a replacement time series.

Quality files preserve source observations (`O`), inherited values (`U`), calibrated response estimates (`D`), interior interpolation (`I`) and edge filling (`E`). In completed releases, inherited anchors verified against the original unfilled measurements count as **Measured** in figures, measured-only summaries and correlations. This requires checksummed source-availability evidence and excludes all originally missing points. The source quality files retain their original codes for reproducibility. Unverified inherited values remain separate; filled and estimated values are excluded from measured-only analyses. Valid measured zeros are preserved.

Sample counts and figures use the same flare samples in all seven feature files. The final folder includes `dataset_manifest.json`, `quality/`, `row_mapping.csv`, `exclusions.csv`, `cohort_counts.csv`, quality summaries and calibration, identity and temporal-overlap audits. Run `validate` before using a release.

## Sources and reproducibility

- [Published MEMSEP historical data](https://zenodo.org/records/17595580)
- [NOAA/NCEI legacy GOES space-weather observations](https://www.ncei.noaa.gov/products/goes-1-15/space-weather-instruments)
- [NOAA/NCEI GOES-R SEISS observations](https://www.ncei.noaa.gov/products/goes-r-space-environment-in-situ)
- [NOAA-hosted SGPS instrument description](https://repository.library.noaa.gov/view/noaa/44544/noaa_44544_DS1.pdf)

See [the GOES release methods](docs/GOES_RELEASE.md) for processing details. The calibration reproduction command and its source/validation reports are under `calibration/`.

## Scope relative to existing datasets

[MEMPSEP](https://doi.org/10.1029/2023SW003765) already combines imaging and time-series observations with flare-based SEP association. [SEP-PRISM](https://arxiv.org/abs/2607.16160) provides a broader 1986–2025 multi-source archive and daily or hourly forecasting tables. SEPFLOW focuses on an aligned seven-file GOES layout: two X-ray bands, five differential proton predictors, 288 values per flare, full-period observed labels and explicit source, filling, response-estimation and cross-class window-overlap audits. The contribution is this reproducible flare-level representation and its quality controls; it is not a claim to the first time-series SEP dataset or the longest observation record.

## Manuscript

The source is under [`manuscript/`](manuscript/). After the scientific build completes, generate counts and tables from that exact release rather than copying counts from an earlier output:

```bash
.venv/bin/python scripts/build_manuscript.py --dataset-dir data/processed/goes_enhancement_1998_2025 --outdir reports/manuscript_goes_enhancement_1998_2025
```

The manuscript builder describes any remaining calibration and annual-coverage limitations. A permanent identifier for the actual deposited release must be supplied before submission.

For manuscript use, cite the associated SEPFLOW Data Descriptor and the original data providers. No publication DOI or repository-archive DOI is asserted here until one has been assigned.
