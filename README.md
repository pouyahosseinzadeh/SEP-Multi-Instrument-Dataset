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

## Run the complete workflow

Download the latest repository ZIP from GitHub and extract it on the server, or update an existing Git checkout. Use the updated code with the new GOES work and output folders below. The scripts do not delete previous datasets.

From the repository folder:

```bash
bash scripts/setup_env.sh
bash scripts/run_fresh_project.sh
```

The setup script installs dependencies into `.venv`; administrator privileges are not required. The build script collects observations, applies the bundled response calibrations, selects the same flare samples across all features, fills supported partial gaps and validates the finished release. Historical availability masks and the compressed flare catalog are included in this repository; no separate availability ZIP is required.

To reuse a previous source cache while keeping the new work and outputs separate:

```bash
bash scripts/run_fresh_project.sh \
  --cache-dir data/fresh_1998_2025/cache
```

Use this option only if that cache folder exists. New P3/P7 historical observations still have to be acquired. Existing incomplete or incompatible parsed caches are checked before reuse.

The equivalent Python commands are:

```bash
.venv/bin/python -u -m sep_dataset.cli build --end-date 2025-12-31
.venv/bin/python -m sep_dataset.cli validate
```

To resume an interrupted build, run the same command again with the same paths and configuration. Checksummed completed stages are reused. Build logs are written to `logs/` when using the shell script.

Output locations:

| Location | Contents |
|---|---|
| `data/goes_1998_2025/compatible/` | Historical and extension predictor acquisition, with raw availability |
| `data/goes_1998_2025/native/` | Immutable acquisition files and checksummed native SGPS evidence |
| `data/processed/goes_1998_2025/` | Seven validated, aligned feature CSVs and quality audits |
| `logs/` | Build and validation logs |

Work and output locations can be placed on another disk:

```bash
bash scripts/run_fresh_project.sh \
  --work-dir /path/to/storage/goes_work \
  --outdir /path/to/storage/goes_release
```

Pass the same paths on resume. Subsequent validation and plotting commands accept `--dataset-dir /path/to/storage/goes_release`.

## Generate figures

After the build completes:

```bash
.venv/bin/python -u -m sep_dataset.cli plot
```

Figures and numerical tables are saved under **`reports/figures_goes_1998_2025/`**. The output includes sample coverage, energy-subset counts, 24-hour examples, SEP/NSEP profiles, PCA, feature distributions, correlations and yearly proton/source-quality diagnostics. Figures are exported as PDF and PNG. Only the seven supported GOES features are included.

Optional univariate model evaluation:

```bash
.venv/bin/python -u -m sep_dataset.cli plot --with-models --n-jobs 1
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
.venv/bin/python -u -m sep_dataset.cli benchmark --n-jobs 1
```

To regenerate figures from an existing completed seven-feature release, run `plot` directly. Figures and numerical tables are written to `reports/figures_goes_1998_2025/`; acquisition is not repeated.

## Construction and quality control

The 1998–2013 flare samples and binary labels are inherited from the published MEMSEP data. Xs, Xl and P4–P6 use checksummed historical feature files; their original raw availability is restored before final selection. P3 and P7 are collected directly from NOAA's historical EPS/EPEAD archive on the same flare samples. Monthly spacecraft choices, quality criteria and source-file checksums are recorded. Older EPS products lack per-sample quality flags; their available checks are documented without claiming unavailable quality information.

For 2014–2025, the pipeline obtains the flare samples and labels extension samples from GOES observations. Competing-flare assignment is applied to this extension; historical flare–SEP associations are retained. Across all source samples, retained physical flare identities are unique and NSEP input windows sharing any five-minute bin with a source SEP input window are excluded. This cross-class rule does not require SEP windows to be mutually disjoint or establish one flare per enhancement for the historical catalog.

Modern proton measurements are processed using source-specific, nonnegative spectral-response models trained against simultaneous observations and tested on held-out whole days. The calibration bank records its source identity, coefficients, validation metrics, tested spectral domain and any bridge lineage. Matching a previously calibrated reference is identified separately from comparison against observed legacy measurements. The 95% validation-coverage gate uses all requested bins for the direct reference; for a bridge, it uses the subset with available simultaneous parent-reference estimates. Parent-reference coverage is reported separately: it covers about 74.4% of the planned event-validation bins in the packaged GOES-16 L1b and GOES-18 L2 bridge tests. Passing the conditional bridge gate does not mean 95% of that full event pool was supported. Failed fits are excluded from the usable bank and retained for inspection.

Final partial gaps are filled within each sample, using linear interpolation between valid anchors and the nearest valid value at an edge. Wholly unavailable windows are excluded from every predictor file. Fresh releases also require at least 216 of 288 valid anchors and no consecutive missing run longer than 24 bins. Unsupported calibration windows and windows crossing the legacy/modern proton boundary are excluded. No other sample supplies a replacement time series.

Quality files preserve source observations (`O`), inherited values (`U`), calibrated response estimates (`D`), interior interpolation (`I`) and edge filling (`E`). In completed releases, inherited anchors verified against the original unfilled measurements count as **Measured** in figures, measured-only summaries and correlations. This requires checksummed source-availability evidence and excludes all originally missing points. The source quality files retain their original codes for reproducibility. Unverified inherited values remain separate; filled and estimated values are excluded from measured-only analyses. Valid measured zeros are preserved.

Sample counts and figures use the same flare samples in all seven feature files. The final folder includes `dataset_manifest.json`, `quality/`, `row_mapping.csv`, `exclusions.csv`, `cohort_counts.csv`, quality summaries and calibration, identity and temporal-overlap audits. Run `validate` before using a release.

## Sources and reproducibility

- [Published MEMSEP historical data](https://zenodo.org/records/17595580)
- [NOAA/NCEI legacy GOES space-weather observations](https://www.ncei.noaa.gov/products/goes-1-15/space-weather-instruments)
- [NOAA/NCEI GOES-R SEISS observations](https://www.ncei.noaa.gov/products/goes-r-space-environment-in-situ)
- [NOAA-hosted SGPS instrument description](https://repository.library.noaa.gov/view/noaa/44544/noaa_44544_DS1.pdf)

See [the GOES release methods](docs/GOES_RELEASE.md) for processing details. The calibration reproduction command and its source/validation reports are under `calibration/`.

For manuscript use, cite the associated SEPFLOW Data Descriptor and the original data providers. No publication DOI or repository-archive DOI is asserted here until one has been assigned.
