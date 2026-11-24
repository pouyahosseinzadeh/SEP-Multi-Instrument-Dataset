# SEPFLOW

**A high-resolution multivariate time-series dataset for solar energetic particle forecasting**

SEPFLOW combines solar-wind plasma and interplanetary magnetic-field measurements from OMNI with GOES soft X-ray and energetic-proton observations. Each sample is aligned to a reported solar-flare onset and contains ten variables over a nominal 24-hour interval at five-minute cadence.

This repository accompanies the Data Descriptor manuscript by **Pouya Hosseinzadeh, Soukaina Filali Boubrahimi, and Shah Muhammad Hamdi**, Department of Computer Science, Utah State University. It provides code for collection, proton-response estimation, temporal alignment, quality screening, overlap filtering, validation, and visualization.

## Data access and citation

The SEPFLOW data record is archived on Zenodo under DOI **10.5281/zenodo.24474087**. Access is managed through that record, which currently specifies restricted access. The record specifies **Creative Commons Attribution 4.0** for the data. [SEPFLOW record](https://doi.org/10.5281/zenodo.24474087)

The earlier 1998–2013 dataset used as the historical input has its own record. [Historical input dataset](https://doi.org/10.5281/zenodo.17595580)

When using SEPFLOW, cite the data record and the accompanying Data Descriptor when its bibliographic details become available.

> Hosseinzadeh, P., Filali Boubrahimi, S. & Hamdi, S. M. SEPFLOW: A high-resolution multivariate time-series dataset for solar energetic particle forecasting. Zenodo (2026). https://doi.org/10.5281/zenodo.24474087

## Dataset overview

| Property | Release described in the manuscript |
|---|---|
| Source period | 1998–2025 |
| Retained samples | 23,234 flare windows |
| SEP-associated samples | 393 |
| NSEP samples | 22,841 |
| Variables | 10 |
| Time grid | 288 five-minute bins per variable and flare |
| Feature-file layout | 52 shared metadata fields followed by 288 time-series columns |
| Historical component | 12,245 retained samples from 1998–2013 |
| Extension component | 10,989 retained samples from 2014–2025 |

These counts describe the version used in the manuscript. Annual coverage reflects catalog availability and joint quality screening, including zero retained samples in 2005–2009. Of the 66,913,920 released time-series values, 2.69% were supplied by interior interpolation or nearest-edge filling during this processing.

### Variables

| Feature prefix | Physical quantity | Unit | Source |
|---|---|---|---|
| `Vx` | Solar-wind velocity, GSE x component | km s⁻¹ | OMNI |
| `flow_speed` | Solar-wind bulk speed | km s⁻¹ | OMNI |
| `proton_density` | Solar-wind proton number density | cm⁻³ | OMNI |
| `T` | Solar-wind proton temperature | K | OMNI |
| `F` | Interplanetary magnetic-field magnitude | nT | OMNI |
| `Xs` | Soft X-ray irradiance, 0.05–0.4 nm | W m⁻² | GOES XRS |
| `Xl` | Soft X-ray irradiance, 0.1–0.8 nm | W m⁻² | GOES XRS |
| `P4` | Legacy P4 differential proton channel or response estimate | protons cm⁻² s⁻¹ sr⁻¹ MeV⁻¹ | GOES |
| `P5` | Legacy P5 differential proton channel or response estimate | protons cm⁻² s⁻¹ sr⁻¹ MeV⁻¹ | GOES |
| `P6` | Legacy P6 differential proton channel or response estimate | protons cm⁻² s⁻¹ sr⁻¹ MeV⁻¹ | GOES |

OMNI measurements are time-shifted to Earth's bow shock nose. The X-ray record retains the calibration of the archived operational product. Differential proton responses and calibration depend on instrument era.

## File organization

The manuscript describes distributed feature files named `SEPFLOW_<feature>.csv`. Each has 340 columns. Time-series columns run from `<feature>_288` to `<feature>_1`, in chronological order from oldest to most recent. The metadata include `FlrOnset` in UTC and `event_type`, where **1 denotes SEP** and **0 denotes NSEP**.

The reproducibility pipeline generates files named `1998_2025_MEMSEP_dataset_with_<feature>_filled.csv`. Its validation and plotting commands use filenames and checksums recorded in the generated manifest. Preserve those names when working with a pipeline-generated release.

| Accompanying record | Purpose |
|---|---|
| `quality/<feature>_quality.csv` | Sample identifiers, 288 per-bin status codes, and processing counts |
| `row_mapping.csv` | Common row order, source-row mapping, and canonical flare identifiers |
| `dataset_manifest.json` | File inventory, checksums, and processing configuration |
| `cohort_counts.csv` | Source, retained, and excluded counts by year and class |
| `exclusions.csv` | Quality, identity, and overlap exclusion reasons |
| `flare_identity_audit.csv` | Evidence used to reconcile physical flare identities |
| `temporal_overlap_audit.csv` | Flagged NSEP windows, matching SEP witnesses, and shared-bin counts |
| `feature_cleaning_summary.csv` | Per-feature gap and filling counts |
| `metadata_availability.csv` | Availability of the shared metadata fields |
| `calibration_bank.json` | Proton-response coefficients, source applicability, lineage, and validation |
| `proton_calibration_report.json` | Calibration applicability and exclusions in the processed cohort |

All ten files share the retained flare identities and row order. Match sample identifiers before stacking variables into an array with shape `(samples, 288, 10)`.

### Quality codes

| Code | Interpretation |
|---|---|
| `O` | Source observation with audited quality status |
| `U` | Retained historical value with incomplete original per-bin processing provenance |
| `D` | Legacy proton-channel response estimated from supported newer instrument measurements |
| `I` | Missing interior bin filled by linear interpolation within the window |
| `E` | Missing edge bin filled from the nearest supported value in the window |

The released time-series bins are finite after processing. Optional metadata can remain unavailable. Use the quality flags and metadata availability report when defining an analysis cohort.

## Methods

### Flare association

Historical metadata and labels are inherited from the 1998–2013 input dataset, with missing-bin restoration and renewed quality screening. Extension labels for 2014–2025 use C-, M-, and X-class flare records from HEK and observed GOES integral proton flux above 10 MeV.

A candidate enhancement requires three consecutive five-minute bins within six hours after flare onset to exceed both 5 pfu and the maximum flux in the preceding three hours. Complete flux coverage is required in the background and search intervals. Competing associations are assigned to the flare with the largest soft X-ray peak, with earlier onset resolving ties. NSEP identifies a flare without the selected association under the applicable procedure.

The label audit records the association decisions. Historical and extension labels retain their respective definitions. [MEMPSEP-III](https://doi.org/10.1029/2023SW003765)

### Time alignment, quality, and overlap screening

Predictor timestamps extend from 24 hours before the flare's five-minute ceiling boundary to five minutes before that boundary. Source-specific averaging guards are applied during extension collection.

A flare is removed from all ten files if any feature has more than 72 unavailable bins or a gap longer than 24 consecutive bins. Retained gaps are filled within that feature window, with valid anchors preserved and new values flagged `I` or `E`.

An NSEP window is also removed if it shares any nominal predictor bin with any labeled source SEP window, including an SEP candidate later excluded by quality screening. The temporal audit records the matching SEP and shared-bin count. SEP windows can overlap other SEP windows or belong to the same particle episode.

### Proton-channel continuation

After the March 2020 instrument transition, the pipeline uses measured SGPS spectra to estimate the legacy GOES-15 uncorrected P4–P6 detector responses, including their background. Each response estimate is a nonnegative constant plus a nonnegative weighted sum of supported SGPS channel fluxes.

The direct model was fitted to simultaneous GOES-15 EPEAD and GOES-16 Level 2 observations from 1–9 September 2017. Separate event and quiet intervals later that month were withheld for validation. GOES-16 Level 1b and GOES-18 Level 2 use additional models with a supported GOES-16-derived reference. The calibration bank documents source-specific coefficients, tested ranges, and inherited uncertainty. Estimates carry the `D` flag. Unsupported source or spectral conditions lead to recorded exclusions. [Calibration bank](calibration/proton_calibration_bank.json) · [Direct validation results](calibration/goes15_reference_validation_v1.csv) · [NOAA instrument study](https://doi.org/10.1029/2021SW002750)

## Integral energy metadata and figure selections

The `sep_peak_1` through `sep_peak_5` fields store peak integral flux in pfu for the energy thresholds below. A populated field identifies a measurement in that energy channel. An energy-specific event subset additionally requires a stated flux or enhancement criterion.

The supplied figure workflow applies the following selections to rows labeled SEP.

| Proton energy threshold | Peak field | Minimum peak flux used in figures | SEP samples |
|---|---|---|---|
| >5 MeV | `sep_peak_1` | 5 pfu | 358 |
| >10 MeV | `sep_peak_2` | 10 pfu | 267 |
| >30 MeV | `sep_peak_3` | 5 pfu | 142 |
| >60 MeV | `sep_peak_4` | 5 pfu | 55 |
| >100 MeV | `sep_peak_5` | 5 pfu | 32 |

Each figure subset uses all 22,841 NSEP controls. SEP subsets can overlap, and their counts should be interpreted separately. The cutoffs are choices for the descriptive figures. Alternative criteria should be specified with their resulting sample counts. Rows with unavailable peak flux retain their binary label but cannot qualify for a peak-based selection.

## Using the released CSVs

Read metadata and time-series values separately when constructing model inputs. This example reads a distributed P4 file.

```python
from pathlib import Path
import pandas as pd

release_dir = Path('SEPFLOW')
frame = pd.read_csv(release_dir / 'SEPFLOW_P4.csv')

time_columns = [f'P4_{step}' for step in range(288, 0, -1)]
X = frame[time_columns].to_numpy()
y = frame['event_type'].to_numpy()
flare_onset = pd.to_datetime(frame['FlrOnset'], utc=True)
```

Use flare and episode identities to account for dependent windows. Fit scaling and model-selection steps on the training partition. Metadata containing post-flare particle peaks, fluence, or later flare observations should be used with their timing relative to the prediction task explicitly accounted for. Instrument era, quality status, class imbalance, and temporal coverage are relevant when interpreting results.

## Reproducing the processed release

Run commands from the repository root. The environment setup script installs the requirements in `.venv`. The pinned dependencies support Python 3.8–3.12. Download the repository as a ZIP and extract it before setup. [Source ZIP](https://github.com/pouyahosseinzadeh/SEP-Multi-Instrument-Dataset/archive/refs/heads/main.zip)

```bash
bash scripts/setup_env.sh
```

### Required auxiliary inputs

Historical reconstruction requires both `calibration/historical_raw_masks.json.gz` and `calibration/historical_raw_masks.json.manifest.json`. These separately distributed files contain original missingness masks and anchor fingerprints. If working from the original unfilled historical feature CSVs, generate the bundle with the provided script.

```bash
.venv/bin/python scripts/build_historical_masks.py \
  --raw-dir /path/to/original_unfilled_csvs
```

The versioned proton-response bank is in `calibration/proton_calibration_bank.json`. Collection requires network access to the source archives and disk space for downloads, native audits, and processed outputs. Source availability can affect a later rebuild.

### Collect and validate

```bash
bash scripts/run_fresh_project.sh
```

The runner collects the historical input and extension observations, archives native SGPS spectra, applies the common quality and overlap policies, and validates the final ten files. Verified checkpoints support resuming an interrupted run with the same command.

| Output location | Contents |
|---|---|
| `data/fresh_1998_2025/` | Source caches and acquisition checkpoints |
| `data/fresh_1998_2025/native/` | Unfiltered acquisition with native proton audits |
| `data/processed/overlap_filtered_ten_1998_2025/` | Final feature files and release audits |
| `logs/fresh_*.log` | Collection, processing, and validation logs |

For an existing completed native acquisition, run the processing and validation stages directly.

```bash
.venv/bin/python -u -m sep_dataset.cli repair \
  --dataset-dir data/fresh_1998_2025/native \
  --outdir data/processed/overlap_filtered_ten_1998_2025

.venv/bin/python -m sep_dataset.cli validate \
  --dataset-dir data/processed/overlap_filtered_ten_1998_2025
```

Use a new output directory when changing source data or processing policy. The runner accepts `--work-dir` and `--outdir` to place downloads and outputs on another mounted disk.

### Generate figures

```bash
.venv/bin/python -u -m sep_dataset.cli plot \
  --dataset-dir data/processed/overlap_filtered_ten_1998_2025 \
  --outdir reports/figures_overlap_filtered_ten_1998_2025
```

The figure workflow writes sample counts, individual windows, profiles, PCA outputs, coverage summaries, and processing diagnostics. Additional publication diagnostics are written under `paper/`. The optional `benchmark` command provides separate model evaluations, with chronological split and exclusion reports. Command options are available through `.venv/bin/python -m sep_dataset.cli --help`.

## Documentation and contact

The method and file-format details are documented in [release processing](docs/REPAIRED_RELEASE.md), [historical compatibility and labeling](docs/COMPATIBILITY.md), and [source acquisition and proton products](docs/ENHANCED_DATASET.md). Read these alongside the manuscript and the configuration saved with a processed release.

For dataset access, provenance, or reproducibility questions, contact **Pouya Hosseinzadeh** at **pouya.hosseinzadeh@usu.edu**.
