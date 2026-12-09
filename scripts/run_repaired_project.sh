#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
python_bin="${SEP_PYTHON:-${SEP_VENV_DIR:-$project_dir/.venv}/bin/python}"
source_dir="data/goes_1998_2025/native"
final_dir="data/processed/goes_1998_2025"
figures="reports/figures_goes_1998_2025"
jobs=1
trees=200
while (($#)); do
  case "$1" in
    --dataset-dir|--outdir|--figure-outdir|--n-jobs|--n-estimators)
      if (($# < 2)); then printf 'Missing value for %s\n' "$1" >&2; exit 2; fi
      case "$1" in
        --dataset-dir) source_dir="$2";;
        --outdir) final_dir="$2";;
        --figure-outdir) figures="$2";;
        --n-jobs) jobs="$2";;
        --n-estimators) trees="$2";;
      esac
      shift 2;;
    --help|-h)
      printf 'Usage: bash scripts/run_repaired_project.sh [--dataset-dir NATIVE] [--outdir FINAL] [--figure-outdir FIGURES] [--n-jobs N] [--n-estimators N]\n'
      exit 0;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2;;
  esac
done
if [[ ! -x "$python_bin" ]]; then printf 'Run bash scripts/setup_env.sh first.\n' >&2; exit 1; fi
mkdir -p logs
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
"$python_bin" -u -m sep_dataset.cli repair --dataset-dir "$source_dir" --outdir "$final_dir" 2>&1 | tee "logs/${stamp}_goes_repair.log"
"$python_bin" -u -m sep_dataset.cli validate --dataset-dir "$final_dir" 2>&1 | tee "logs/${stamp}_goes_validate.log"
"$python_bin" -u -m sep_dataset.cli plot --dataset-dir "$final_dir" --outdir "$figures" --with-models --n-jobs "$jobs" --n-estimators "$trees" 2>&1 | tee "logs/${stamp}_goes_figures.log"
