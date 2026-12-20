"""Collect, calibrate, validate and analyse the seven GOES predictors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compatible_baseline import FEATURES

PLOT_FEATURES = FEATURES
FRESH_WORK_DIR = "data/goes_1998_2025"
FRESH_DATASET_DIR = "data/processed/goes_1998_2025"
FIGURE_DIR = "reports/figures_goes_1998_2025"
NATIVE_DIR = FRESH_WORK_DIR + "/native"
SCIENCE_DATASET_DIR = "data/processed/goes_enhancement_1998_2025"
SCIENCE_WORK_DIR = "data/goes_enhancement_1998_2025"
SCIENCE_FIGURE_DIR = "reports/figures_goes_enhancement_1998_2025"
# Compatibility for callers importing directory constants.
REPAIRED_DIR = CLEANED_DIR = CLEANED_TEN_DIR = FRESH_DATASET_DIR
LEGACY_DIR = FRESH_WORK_DIR + "/compatible"
ENHANCED_DIR = NATIVE_DIR


def _collection_arguments(parser):
    parser.add_argument("--work-dir", default=FRESH_WORK_DIR)
    parser.add_argument("--cache-dir", help="Reuse an existing source cache; default WORK_DIR/cache.")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--baseline-dir", help="Optional directory of the five published historical GOES files.")
    parser.add_argument("--historical-masks", help="Original availability bundle; defaults to calibration/historical_raw_masks.json.gz.")
    parser.add_argument("--calibration-bank", help="Passed five-channel response bank; defaults to the bundled bank.")


def _model_arguments(parser):
    parser.add_argument("--train-end", default="2014-12-31")
    parser.add_argument("--validation-end", default="2019-12-31")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--random-state", type=int, default=42)


def build_parser():
    parser = argparse.ArgumentParser(description="SEPFLOW: seven GOES predictors (Xs, Xl, P3–P7), 1998–2025.")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Collect all seven predictors and produce the calibrated, aligned release.")
    _collection_arguments(build)
    build.add_argument("--outdir", default=FRESH_DATASET_DIR)
    collect = sub.add_parser("collect", help="Collect the seven raw predictor files and native SGPS evidence, with resume checkpoints.")
    _collection_arguments(collect)
    science = sub.add_parser("science-build", help="Reuse the native acquisition, label every year from observations and recover missing historical windows.")
    science.add_argument("--dataset-dir", default=NATIVE_DIR)
    science.add_argument("--outdir", default=SCIENCE_DATASET_DIR)
    science.add_argument("--work-dir", default=SCIENCE_WORK_DIR)
    science.add_argument("--cache-dir", default=FRESH_WORK_DIR + "/cache/compatible")
    science.add_argument("--end-date", default="2025-12-31")
    science.add_argument("--calibration-bank")
    science.add_argument("--historical-masks")
    science.add_argument("--offline", action="store_true", help="Use existing source caches only; stop with the missing source identified instead of downloading.")
    calibration = sub.add_parser("calibration-check", help="Test fixed calibration coefficients against independent measured GOES-15 observations.")
    calibration.add_argument("--calibration-bank", default="calibration/proton_calibration_bank.json")
    calibration.add_argument("--cache-dir", default=FRESH_WORK_DIR + "/cache/independent_calibration")
    calibration.add_argument("--outdir", default="reports/calibration_independent")
    calibration.add_argument("--plan", default="calibration/independent_validation/independent_validation_plan.json")
    calibration.add_argument("--offline", action="store_true")
    calibration.add_argument("--require-complete", action="store_true")
    repair = sub.add_parser("repair", help="Offline calibration, quality selection, interpolation and SEP/NSEP window separation.")
    repair.add_argument("--dataset-dir", default=NATIVE_DIR)
    repair.add_argument("--outdir", default=FRESH_DATASET_DIR)
    repair.add_argument("--calibration-bank")
    repair.add_argument("--historical-masks")
    valid = sub.add_parser("validate", help="Verify seven files, checksums, quality masks, alignment and time-overlap audits.")
    valid.add_argument("--dataset-dir", default=FRESH_DATASET_DIR)
    plot = sub.add_parser("plot", help="Generate the existing time-series, PCA, energy-subset and publication figures for GOES only.")
    plot.add_argument("--dataset-dir", default=FRESH_DATASET_DIR)
    plot.add_argument("--outdir", default=FIGURE_DIR)
    plot.add_argument("--bands", nargs="+", type=int, choices=[5, 10, 30, 60, 100], default=[5, 10, 30, 60, 100])
    plot.add_argument("--features", nargs="+", choices=FEATURES)
    plot.add_argument("--tsne", action="store_true")
    plot.add_argument("--tsne-max-samples", type=int, default=3000)
    plot.add_argument("--original-figures-only", action="store_true")
    plot.add_argument("--with-models", action="store_true", help="Also evaluate RF and Time Series Forest for each of the seven predictors.")
    _model_arguments(plot)
    paper = sub.add_parser("paper-plot", help="Generate correlations, distributions and source-quality diagnostics for GOES only.")
    paper.add_argument("--dataset-dir", default=FRESH_DATASET_DIR)
    paper.add_argument("--outdir", default=FIGURE_DIR + "/paper")
    paper.add_argument("--features", nargs="+", choices=FEATURES, default=FEATURES)
    benchmark = sub.add_parser("benchmark", help="Evaluate univariate RF and Time Series Forest on all seven GOES predictors.")
    benchmark.add_argument("--dataset-dir", default=FRESH_DATASET_DIR)
    benchmark.add_argument("--outdir", default=FIGURE_DIR + "/models")
    _model_arguments(benchmark)
    return parser


def _collect(args):
    from shutil import disk_usage
    from .compatible_builder import build_compatible_dataset
    from .enhanced_builder import enhance_dataset
    from .historical_masks import load_mask_bundle
    from .proton_calibration import load_calibration_bank
    from .repair_sources import DEFAULT_BANK

    # Fail before acquisition if required provenance/calibration is absent.
    load_mask_bundle(args.historical_masks)
    load_calibration_bank(args.calibration_bank or DEFAULT_BANK)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir) if args.cache_dir else work / "cache"
    print(f"[COLLECT STORAGE] {work}: {disk_usage(work).free / 1024**3:.2f} GiB available", flush=True)
    build_compatible_dataset(end_date=args.end_date, outdir=work / "compatible", cache_dir=cache / "compatible",
                             baseline_dir=args.baseline_dir, raw_extension=True)
    enhance_dataset(work / "compatible", outdir=work / "native", cache_dir=cache / "native",
                    native_ten_only=True, calibration_bank=args.calibration_bank)
    print(f"[DONE] Seven-feature GOES native acquisition: {work / 'native'}", flush=True)
    return work / "native"


def _repair(dataset_dir, outdir, calibration_bank=None, historical_masks=None):
    from .repaired_builder import repair_dataset
    result = repair_dataset(dataset_dir, outdir=outdir, calibration_bank=calibration_bank, historical_masks=historical_masks)
    print(json.dumps({"outdir": str(outdir), "workflow": result["workflow"],
                      "rows_per_feature": result["total_rows_per_feature"], "excluded_rows": result["excluded_rows"],
                      "temporal_overlap": result["temporal_overlap"]}, indent=2), flush=True)
    return result


def _completed_manifest(root, action="analysis"):
    path = root / "dataset_manifest.json"
    if not path.is_file():
        raise RuntimeError(f"No completed dataset manifest in {root}. Run or resume 'build' before {action}.")
    return json.loads(path.read_text())


def _require_model_release(manifest):
    from .repaired_builder import WORKFLOW
    from .temporal_overlap import OVERLAP_POLICY
    if manifest.get("workflow") != WORKFLOW or manifest.get("config", {}).get("temporal_overlap_policy") != OVERLAP_POLICY:
        raise ValueError("Build the seven-feature GOES release before analysis; old ten-feature releases are not interchangeable.")


def _validate_release(root, manifest):
    from .repaired_builder import WORKFLOW, validate_repaired_dataset
    from .enhanced_builder import NATIVE_WORKFLOW, validate_enhanced_dataset
    if manifest.get("workflow") == WORKFLOW:
        return validate_repaired_dataset(root)
    if manifest.get("workflow") == NATIVE_WORKFLOW:
        return validate_enhanced_dataset(root)
    raise ValueError("This is not a current seven-feature GOES release. Run build using the updated code and a new output directory.")


def _validate_plot_inputs(root, manifest, features):
    from .compatible_baseline import OMITTED_METADATA
    if not features or len(set(features)) != len(features) or any(feature not in FEATURES for feature in features):
        raise ValueError("Choose distinct GOES plotting features")
    if any(column in manifest.get("metadata_columns", []) for column in OMITTED_METADATA):
        raise ValueError("GOES output contains retired solar-wind metadata")
    _require_model_release(manifest)
    return _validate_release(root, manifest)


def _benchmark(args, outdir, validated=False):
    from .benchmark import run_benchmarks
    if not validated:
        root = Path(args.dataset_dir)
        manifest = _completed_manifest(root, "benchmarking")
        _require_model_release(manifest)
        _validate_release(root, manifest)
    return run_benchmarks(args.dataset_dir, outdir, train_end=args.train_end, validation_end=args.validation_end,
                          n_estimators=args.n_estimators, n_jobs=args.n_jobs, random_state=args.random_state)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command in ("build", "collect"):
        native = _collect(args)
        if args.command == "build":
            _repair(native, args.outdir, args.calibration_bank, args.historical_masks)
    elif args.command == "repair":
        _repair(args.dataset_dir, args.outdir, args.calibration_bank, args.historical_masks)
    elif args.command == "science-build":
        from .science_builder import build_scientific_dataset
        manifest = build_scientific_dataset(args.dataset_dir, outdir=args.outdir, work_dir=args.work_dir,
            cache_dir=args.cache_dir, end_date=args.end_date, calibration_bank=args.calibration_bank,
            historical_masks=args.historical_masks, offline=args.offline)
        print(json.dumps({"outdir": args.outdir, "rows_per_feature": manifest["total_rows_per_feature"],
            "labels": "same observed-flux rule in every year", "excluded_rows": manifest["excluded_rows"],
            "scientific_readiness": manifest.get("scientific_readiness", "not_assessed"),
            "calibration_note": "See independent calibration evidence; finite values alone do not establish scientific equivalence."}, indent=2))
    elif args.command == "calibration-check":
        from .calibration_validation import run_independent_validation
        report = run_independent_validation(args.calibration_bank, args.cache_dir, args.outdir,
            plan=args.plan, offline=args.offline, require_complete=args.require_complete)
        print(json.dumps({"status": report["status"], "outdir": args.outdir}, indent=2))
    elif args.command == "validate":
        root = Path(args.dataset_dir)
        print(json.dumps(_validate_release(root, _completed_manifest(root, "validation")), indent=2))
    elif args.command in ("plot", "paper-plot"):
        from .paper_figures import run_paper_figures
        root = Path(args.dataset_dir)
        manifest = _completed_manifest(root)
        features = tuple(args.features) if args.features else FEATURES
        _validate_plot_inputs(root, manifest, features)
        if args.command == "plot":
            from .compatible_figures import run_compatible_figures
            run_compatible_figures(root, args.outdir, bands=args.bands, features=features,
                                   tsne=args.tsne, tsne_max_samples=args.tsne_max_samples)
            if not args.original_figures_only:
                run_paper_figures(root, Path(args.outdir) / "paper", features=features)
            if args.with_models:
                _benchmark(args, Path(args.outdir) / "models", validated=True)
        else:
            run_paper_figures(root, args.outdir, features=features)
        print(f"[DONE] GOES figures and numerical tables: {args.outdir}", flush=True)
    elif args.command == "benchmark":
        _benchmark(args, args.outdir)


if __name__ == "__main__":
    main()
