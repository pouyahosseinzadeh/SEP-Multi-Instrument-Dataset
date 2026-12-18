# SEPFLOW manuscript

`SEPFLOW.tex` is the manuscript source for the seven-feature GOES dataset. It describes one observed-flux labeling implementation across 1998–2025, historical source recovery, quality and temporal-overlap checks, and the limitations of the proton response estimates.

The checked-in `release_results.tex` deliberately creates an author proof without final sample counts. Final counts from an earlier processed dataset must not be inserted into the full-period release description.

From the downloaded project folder, after `science-build` and validation finish:

```bash
.venv/bin/python scripts/build_manuscript.py \
  --dataset-dir data/processed/goes_uniform_1998_2025 \
  --outdir reports/manuscript_goes_uniform_1998_2025
```

The script verifies the current release and its calibration-bank identity, then creates LaTeX files, three data-linked figures, annual/energy counts and complete numerical validation records. It reads existing files and performs no downloads. It refuses earlier releases that lack the full-period observed-label audits.

To compile where `tectonic` or `pdflatex` is installed, append `--compile`. Alternatively, upload the complete generated manuscript folder to Overleaf. Use `--archive-doi 10.xxxx/xxxxx` only after a permanent identifier has been assigned to this exact seven-feature deposit. The old historical input DOI is not the identifier of the new release.

Before the dataset run completes, an author proof can be generated with:

```bash
.venv/bin/python scripts/build_manuscript.py --proof \
  --outdir reports/manuscript_author_proof --compile
```

The main calibration table uses bias, error and coverage consistently for all five channels. Full daily, pooled and source-level records retain every R² value, including negative values. These records preserve the initial P3 quiet-bias failure, the paired January 2020 background fit, and the separate February--March quiet checks. Broad independent measured-reference event validation remains unavailable, and quiet fluctuations remain a limitation despite improved background agreement. Generating a manuscript does not change that scientific limitation or establish submission readiness.
