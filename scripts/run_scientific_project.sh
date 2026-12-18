#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
python_bin="${SEP_PYTHON:-$project_dir/.venv/bin/python}"
work_dir="data/goes_1998_2025"
science_work="data/goes_uniform_1998_2025"
outdir="data/processed/goes_uniform_1998_2025"
figures="reports/figures_goes_uniform_1998_2025"
models=()
while (($#)); do
  case "$1" in
    --work-dir|--science-work|--outdir|--figures)
      if (($# < 2)) || [[ -z "$2" ]]; then printf 'Missing value for %s\n' "$1" >&2; exit 2; fi
      case "$1" in
        --work-dir) work_dir="$2";;
        --science-work) science_work="$2";;
        --outdir) outdir="$2";;
        --figures) figures="$2";;
      esac
      shift 2;;
    --with-models) models=(--with-models --n-jobs 1); shift;;
    --help|-h)
      printf 'Usage: bash scripts/run_scientific_project.sh [--work-dir EXISTING_WORK] [--outdir NEW_OUTPUT] [--figures NEW_FIGURES] [--science-work LABEL_CHECKPOINTS] [--with-models]\n'
      exit 0;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2;;
  esac
done
if [[ ! -x "$python_bin" ]]; then printf 'Run bash scripts/setup_env.sh first.\n' >&2; exit 1; fi
mkdir -p logs
log="logs/goes_scientific_$(date -u +%Y%m%dT%H%M%SZ).log"
{
  native_dir="$work_dir/native"
  # Keep any earlier/incomplete acquisition intact when collection policies or
  # bank versions differ. Native spectra already present are reused directly.
  if [[ ! -f "$native_dir/dataset_manifest.json" ]]; then
    native_dir="$science_work/acquisition/native"
    if [[ ! -f "$native_dir/dataset_manifest.json" ]]; then
      "$python_bin" -u -m sep_dataset.cli collect --work-dir "$science_work/acquisition" \
        --cache-dir "$work_dir/cache" --end-date 2025-12-31
    fi
  fi
  "$python_bin" -u -m sep_dataset.cli science-build --dataset-dir "$native_dir" \
    --cache-dir "$work_dir/cache/compatible" --work-dir "$science_work" --outdir "$outdir"
  "$python_bin" -u -m sep_dataset.cli validate --dataset-dir "$outdir"
  "$python_bin" -u -m sep_dataset.cli plot --dataset-dir "$outdir" --outdir "$figures" "${models[@]}"
  printf '\n[COMPLETE] Data: %s\nFigures: %s\n' "$outdir" "$figures"
  printf 'Read independent calibration limitations before scientific use.\n'
} 2>&1 | tee "$log"
