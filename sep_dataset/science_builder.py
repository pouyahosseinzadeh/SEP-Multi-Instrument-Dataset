"""Cache-aware full-period labeling and recovery of seven GOES files."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .compatible_builder import _atomic_csv, _atomic_json, file_sha256
from .compatible_catalogs import ASSOCIATION_RULE, RISE_CRITERION
from .compatible_baseline import FEATURES
from .uniform_labels import UNIFORM_LABEL_VERSION, assemble_uniform_candidates, relabel_uniform_candidates
from .science_sources import UniformFluxProvider, LABEL_SOURCE_VERSION
from .offline import cached_sources_only

SCIENCE_DIR = "data/processed/goes_enhancement_1998_2025"
SCIENCE_WORK = "data/goes_enhancement_1998_2025"
SCIENCE_FIGURES = "reports/figures_goes_enhancement_1998_2025"


def _normalise_metadata(frame):
    result = frame.copy().reset_index(drop=True)
    for col in ("FlrOnset", "Flrmaxtime", "Flrendtime", "sep_start", "sep_end", "start_time", "peak_time", "end_time"):
        if col in result:
            parsed = pd.to_datetime(result[col], utc=True, errors="coerce", format="mixed")
            fmt = "%Y-%m-%dT%H:%M:%S.000" if col in ("start_time", "peak_time", "end_time") else "%Y-%m-%d %H:%M:%S"
            result[col] = parsed.dt.strftime(fmt)
    result["event_type"] = pd.to_numeric(result.event_type, errors="raise").astype(int)
    if "Unnamed: 0" in result:
        result["Unnamed: 0"] = np.arange(len(result))
    return result


def _source_inventory(root, manifest):
    result = {"native_manifest": file_sha256(root / "dataset_manifest.json")}
    for entry in manifest["feature_files"]:
        if entry["feature"] in FEATURES:
            for path, expected in ((root / entry["filename"], entry["sha256"]),
                    (root / "quality" / (entry["feature"] + "_quality.csv"), entry["quality_sha256"])):
                digest = file_sha256(path)
                if digest != expected:
                    raise ValueError("Input checksum mismatch: " + str(path))
                result[str(path.resolve())] = digest
    for name in ("flare_cohort.csv", "extension_samples.csv", "label_checkpoint.json"):
        path = root.parent / "compatible" / name
        if path.is_file():
            result[str(path.resolve())] = file_sha256(path)
    return result


def build_scientific_dataset(dataset_dir="data/goes_1998_2025/native", *, outdir=SCIENCE_DIR,
                             work_dir=SCIENCE_WORK, cache_dir="data/goes_1998_2025/cache/compatible",
                             end_date="2025-12-31", calibration_bank=None, historical_masks=None,
                             flux_provider=None, candidate_fetcher=None, adapter_factory=None, offline=False):
    """Rebuild from existing observations, optionally forbidding all downloads."""
    with cached_sources_only(offline):
        return _build_scientific_dataset(dataset_dir, outdir=outdir, work_dir=work_dir,
            cache_dir=cache_dir, end_date=end_date, calibration_bank=calibration_bank,
            historical_masks=historical_masks, flux_provider=flux_provider,
            candidate_fetcher=candidate_fetcher, adapter_factory=adapter_factory)


def _build_scientific_dataset(dataset_dir, *, outdir, work_dir, cache_dir,
                              end_date, calibration_bank, historical_masks,
                              flux_provider, candidate_fetcher, adapter_factory):
    """Reuse predictors, label every year and recover missing native anchors.

    No duplicate seven-file staging archive is made. Label and final feature
    checkpoints are independent. Previous sources and releases stay immutable.
    """
    root, work, cache, output = map(Path, (dataset_dir, work_dir, cache_dir, outdir))
    source_manifest = root / "dataset_manifest.json"
    if not source_manifest.is_file():
        raise FileNotFoundError("Missing complete native acquisition: {}. Run 'collect --work-dir {}' or use --dataset-dir pointing to its native folder; keep its quality and continuation_audit files.".format(source_manifest, root.parent))
    for destination in (work, cache, output):
        if destination.resolve() == root.resolve() or root.resolve() in destination.resolve().parents:
            raise ValueError("Label checkpoints, caches and final outputs must be outside the immutable native folder")
    if work.resolve() == output.resolve():
        raise ValueError("Label checkpoints and final release require separate folders")
    original = json.loads((root / "dataset_manifest.json").read_text())
    from .enhanced_builder import NATIVE_WORKFLOW
    if original.get("workflow") not in (NATIVE_WORKFLOW, "enhanced_ten_feature_native_acquisition", "enhanced_twelve_feature_research_release"):
        raise ValueError("Use the unfiltered native acquisition rather than an already selected final dataset")
    source_hashes = _source_inventory(root, original)
    columns = original["metadata_columns"]
    source = next(entry for entry in original["feature_files"] if entry["feature"] == "Xl")
    old = pd.read_csv(root / source["filename"], usecols=columns, float_precision="round_trip", low_memory=False)
    historical = old.loc[pd.to_datetime(old.FlrOnset, utc=True, format="mixed").lt(pd.Timestamp("2014-01-01", tz="UTC"))].copy()
    if historical.empty:
        raise ValueError("Use the complete unfiltered native acquisition, not a selected final release")
    code = {name: file_sha256(Path(__file__).with_name(name)) for name in
            ("uniform_labels.py", "science_sources.py", "compatible_catalogs.py")}
    config = {"label_version": UNIFORM_LABEL_VERSION, "source_version": LABEL_SOURCE_VERSION,
              "association_rule": ASSOCIATION_RULE, "rise_criterion": RISE_CRITERION,
              "start_date": "1998-01-01", "end_date": end_date,
              "source_files": source_hashes, "label_code_sha256": code,
              "metadata_columns": columns, "strict_coverage": True, "original_label_fallback": False}
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = work / "uniform_label_checkpoint.json"
    names = ("uniform_metadata.csv", "uniform_label_audit.csv", "uniform_label_report.json",
             "uniform_candidate_report.json", "uniform_label_sources.json")
    saved = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
    reusable = saved.get("config") == config and all((work / name).is_file() and
        file_sha256(work / name) == saved.get("sha256", {}).get(name) for name in names)
    if reusable:
        print("[RESUME] Full-period observed labels and candidate inventory verified", flush=True)
    else:
        candidates, candidate_report = assemble_uniform_candidates(
            existing_dirs=(root.parent / "compatible", root), cache_dir=cache,
            historical_metadata=historical, end_date=end_date, metadata_columns=columns, fetcher=candidate_fetcher)
        provider = flux_provider or UniformFluxProvider(cache / "historical_sources", cache)
        metadata, audit, report = relabel_uniform_candidates(candidates, flux_provider=provider, metadata_columns=columns)
        first = pd.Timestamp("1998-01-01", tz="UTC")
        stop = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)
        dates = pd.to_datetime(metadata.FlrOnset, utc=True, format="mixed")
        metadata = _normalise_metadata(metadata.loc[dates.ge(first) & dates.lt(stop)])
        if metadata.empty:
            raise ValueError("No full-period labels resolved; inspect source coverage before proceeding")
        onset_index = pd.DatetimeIndex(pd.to_datetime(metadata.FlrOnset, utc=True))
        if onset_index.has_duplicates:
            raise ValueError("Ambiguous flare onsets remain after uniform labeling")
        row_lookup = pd.Series(np.arange(len(metadata)), index=onset_index)
        audit["uniform_row_index"] = pd.to_datetime(audit.FlrOnset, utc=True, format="mixed").map(row_lookup)
        audit.loc[audit.event_type.isna(), "uniform_row_index"] = np.nan
        report["requested_range_resolved_rows"] = len(metadata)
        _atomic_csv(work / names[0], metadata)
        _atomic_csv(work / names[1], audit)
        _atomic_json(work / names[2], report)
        _atomic_json(work / names[3], candidate_report)
        _atomic_json(work / names[4], {"quantity": "observed integral proton flux", "units": "pfu",
                                     "records": getattr(provider, "source_records", [])})
        _atomic_json(checkpoint, {"config": config, "sha256": {name: file_sha256(work / name) for name in names}})
    metadata = pd.read_csv(work / names[0], float_precision="round_trip", low_memory=False)
    audit = pd.read_csv(work / names[1], float_precision="round_trip", low_memory=False)
    if adapter_factory is None:
        from .science_adapter import ScienceAdapter
        adapter_factory = ScienceAdapter
    adapter = adapter_factory(root, original, metadata, audit, cache_dir=cache,
                               calibration_bank=calibration_bank, historical_masks=historical_masks)
    adapter.config["uniform_labeling"] = {"version": UNIFORM_LABEL_VERSION,
        "association_rule": ASSOCIATION_RULE, "rise_criterion": RISE_CRITERION,
        "strict_coverage": True, "checkpoint_sha256": file_sha256(checkpoint),
        "audit_sha256": {name: file_sha256(work / name) for name in names}}
    adapter.uniform_audit_dir = work
    from .repaired_builder import repair_dataset
    return repair_dataset(root, outdir=output, calibration_bank=calibration_bank,
        historical_masks=historical_masks, source_adapter=adapter, metadata_override=metadata,
        sample_ids_override=adapter.sample_ids)


def validate_uniform_audits(root, manifest, mapping, exclusions, metadata):
    """Reconcile observed labels with retained and excluded samples."""
    root = Path(root)
    config = manifest["config"]["uniform_labeling"]
    if (config.get("version") != UNIFORM_LABEL_VERSION or not config.get("strict_coverage")
            or config.get("association_rule") != ASSOCIATION_RULE
            or config.get("rise_criterion") != RISE_CRITERION):
        raise ValueError("Full-period labeling policy is invalid")
    required = {"uniform_metadata.csv", "uniform_label_audit.csv", "uniform_label_report.json",
                "uniform_candidate_report.json", "uniform_label_sources.json"}
    if not required.issubset(manifest["audit_files_sha256"]):
        raise ValueError("Uniform source and label audits are missing")
    for name, digest in config["audit_sha256"].items():
        if file_sha256(root / name) != digest:
            raise ValueError("Uniform label checkpoint disagrees with release audit: " + name)
    source = pd.read_csv(root / "uniform_metadata.csv", float_precision="round_trip", low_memory=False)
    if len(source) != manifest["source_total_rows"]:
        raise ValueError("Uniform labels and release population disagree")
    full = pd.concat([mapping, exclusions]).sort_values("source_row_index")
    if not np.array_equal(full.event_type, source.event_type):
        raise ValueError("Uniform labels changed during quality selection")
    if not np.array_equal(pd.to_datetime(full.FlrOnset, utc=True), pd.to_datetime(source.FlrOnset, utc=True)):
        raise ValueError("Uniform flare identities changed during selection")
    audit = pd.read_csv(root / "uniform_label_audit.csv", float_precision="round_trip", low_memory=False)
    positive = audit.loc[audit.event_type.eq(1)]
    if len(positive) and ("enhancement_id" not in audit or positive.enhancement_id.isna().any()
                         or positive.enhancement_id.eq("").any() or positive.enhancement_id.duplicated().any()):
        raise ValueError("A positive label lacks a unique observed qualifying rise")
    if len(positive):
        fields = {"observed_rise_start", "rise_rearm_start", "rise_criterion",
                  "candidate_sep_start", "observed_sep_end"}
        if not fields.issubset(audit):
            raise ValueError("A positive label lacks observed-rise timing evidence")
        timing = {column: pd.to_datetime(positive[column], utc=True, errors="coerce", format="mixed")
                  for column in ("FlrOnset", "observed_rise_start", "rise_rearm_start",
                                 "candidate_sep_start", "observed_sep_end")}
        onset, rise, rearm, candidate, end = (timing[column] for column in
            ("FlrOnset", "observed_rise_start", "rise_rearm_start", "candidate_sep_start", "observed_sep_end"))
        if (any(values.isna().any() for values in timing.values())
                or rise.duplicated().any() or not positive.rise_criterion.eq(RISE_CRITERION).all()
                or not ((rise - rearm == pd.Timedelta(minutes=20)) & (onset <= rise) & (rise <= candidate)
                        & (onset >= rise - pd.Timedelta(hours=6))
                        & (candidate + pd.Timedelta(minutes=15) <= onset + pd.Timedelta(hours=6))
                        & (end > candidate)).all()):
            raise ValueError("Positive labels violate the observed-rise association timing policy")
    competitors = audit.status.eq("competing_flare_not_selected")
    if audit.loc[competitors, "event_type"].notna().any():
        raise ValueError("A competing flare was incorrectly assigned SEP or NSEP")
    resolved = audit.loc[audit.uniform_row_index.notna()].sort_values("uniform_row_index")
    if (resolved.uniform_row_index.astype(int).tolist() != list(range(len(source)))
            or not np.array_equal(resolved.event_type, source.event_type)):
        raise ValueError("Observed labeling audit does not establish exactly one label per sample")
    if len(positive):
        rows = positive.uniform_row_index.to_numpy(dtype=int)
        for field, expected in (("sep_start", candidate), ("sep_end", end)):
            if field not in source or not np.array_equal(
                    pd.to_datetime(source[field].iloc[rows], utc=True, errors="coerce", format="mixed"), expected):
                raise ValueError("Positive source metadata disagrees with its audited " + field)
        # Separate rises may share a continuous episode end. Their peaks cover
        # the recorded candidate-to-end interval; shared ends remain available
        # to the benchmark's conservative episode grouping.
        for field, expected in (("sep_rise", (candidate - onset).dt.total_seconds() / 3600),
                                ("sep_duration", (end - candidate).dt.total_seconds() / 3600)):
            if field not in source or not np.allclose(
                    pd.to_numeric(source[field].iloc[rows], errors="coerce"), expected, rtol=1e-12, atol=1e-12):
                raise ValueError("Positive source metadata disagrees with its audited " + field)
    report = json.loads((root / "uniform_label_report.json").read_text())
    if (report.get("version") != UNIFORM_LABEL_VERSION or report.get("association_rule") != ASSOCIATION_RULE
            or report.get("rise_criterion") != RISE_CRITERION
            or report.get("original_label_fallback") is not False or not report.get("strict_label_coverage")):
        raise ValueError("Inherited labels or incomplete observations entered the full-period labels")
