#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
python_bin="${SEP_PYTHON:-$project_dir/.venv/bin/python}"
work_dir="data/goes_1998_2025"
science_work="data/goes_enhancement_1998_2025"
outdir="data/processed/goes_enhancement_1998_2025"
figures="reports/figures_goes_enhancement_1998_2025"
models=()
offline=()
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
    --offline) offline=(--offline); shift;;
    --help|-h)
      printf 'Usage: bash scripts/run_scientific_project.sh [--work-dir EXISTING_WORK] [--outdir NEW_OUTPUT] [--figures NEW_FIGURES] [--science-work LABEL_CHECKPOINTS] [--offline] [--with-models]\n'
      printf 'Reuses EXISTING_WORK/native; this script never starts an acquisition. --offline also prohibits source-cache downloads.\n'
      exit 0;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2;;
  esac
done
if [[ ! -x "$python_bin" ]]; then printf 'Run bash scripts/setup_env.sh first.\n' >&2; exit 1; fi
native_dir="$work_dir/native"
if [[ ! -f "$native_dir/dataset_manifest.json" ]]; then
  printf 'Missing complete native acquisition: %s/dataset_manifest.json\n' "$native_dir" >&2
  printf 'Use --work-dir pointing to the existing acquisition folder containing native/. Keep its quality/ and continuation_audit/ directories. No collection was started.\n' >&2
  exit 1
fi
mkdir -p logs
log="logs/goes_scientific_$(date -u +%Y%m%dT%H%M%SZ).log"
{
  "$python_bin" -u -m sep_dataset.cli science-build --dataset-dir "$native_dir" \
    --cache-dir "$work_dir/cache/compatible" --work-dir "$science_work" --outdir "$outdir" "${offline[@]}"
  "$python_bin" -u -m sep_dataset.cli validate --dataset-dir "$outdir"
  "$python_bin" -u -m sep_dataset.cli plot --dataset-dir "$outdir" --outdir "$figures" "${models[@]}"
  printf '\n[COMPLETE] Data: %s\nFigures: %s\n' "$outdir" "$figures"
  printf 'Read independent calibration limitations before scientific use.\n'
} 2>&1 | tee "$log"
