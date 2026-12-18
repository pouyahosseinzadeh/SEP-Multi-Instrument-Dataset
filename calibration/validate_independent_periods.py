#!/usr/bin/env python3
"""Check fixed proton responses against independent simultaneous GOES-15 data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sep_dataset.calibration_validation import IndependentValidationError, run_independent_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", default="calibration/proton_calibration_bank.json")
    parser.add_argument("--cache-dir", default="data/cache/independent_calibration")
    parser.add_argument("--outdir", default="reports/independent_calibration")
    parser.add_argument("--plan", help="JSON list (or periods list) of independent whole-day source records")
    parser.add_argument("--offline", action="store_true", help="Reuse downloaded/local sources only")
    parser.add_argument("--require-complete", action="store_true", help="Fail unless independent quiet and event coverage and error limits pass")
    args = parser.parse_args()
    try:
        report = run_independent_validation(args.bank, args.cache_dir, args.outdir, plan=args.plan,
                                             offline=args.offline, require_complete=args.require_complete)
    except IndependentValidationError as exc:
        parser.exit(2, str(exc) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "planned_days", "evaluated_days", "unavailable_days")}, indent=2))
    print(f"[DONE] Independent calibration evidence: {args.outdir}")


if __name__ == "__main__":
    main()
