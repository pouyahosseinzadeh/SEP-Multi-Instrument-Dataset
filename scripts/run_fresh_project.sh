#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
python_bin="${SEP_PYTHON:-${SEP_VENV_DIR:-$project_dir/.venv}/bin/python}"
work_dir="data/goes_1998_2025"
outdir="data/processed/goes_1998_2025"
end_date="2025-12-31"
extra=()
while (($#)); do
  case "$1" in
    --work-dir|--outdir|--end-date|--baseline-dir|--historical-masks|--calibration-bank|--cache-dir)
      if (($# < 2)) || [[ -z "$2" ]]; then printf 'Missing value for %s\n' "$1" >&2; exit 2; fi
      case "$1" in
        --work-dir) work_dir="$2";;
        --outdir) outdir="$2";;
        --end-date) end_date="$2";;
        *) extra+=("$1" "$2");;
      esac
      shift 2;;
    --help|-h)
      printf 'Usage: bash scripts/run_fresh_project.sh [--work-dir PATH] [--outdir PATH] [--end-date DATE] [--baseline-dir PATH] [--historical-masks PATH] [--calibration-bank PATH] [--cache-dir PATH]\n'
      exit 0;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2;;
  esac
done
if [[ ! -x "$python_bin" ]]; then printf 'Run bash scripts/setup_env.sh first.\n' >&2; exit 1; fi
mkdir -p logs
log="logs/goes_build_$(date -u +%Y%m%dT%H%M%SZ).log"
{
  "$python_bin" -u -m sep_dataset.cli build --work-dir "$work_dir" --outdir "$outdir" --end-date "$end_date" "${extra[@]}"
  "$python_bin" -u -m sep_dataset.cli validate --dataset-dir "$outdir"
  printf '\n[COMPLETE] Seven validated GOES feature files: %s\n' "$outdir"
} 2>&1 | tee "$log"
