"""Integration checks for new labels/membership without rewriting old data."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from sep_dataset import science_builder as sb, repaired_builder as rb
from sep_dataset import uniform_labels as ul
from sep_dataset.compatible_catalogs import INTEGRAL_COLUMNS
from sep_dataset.offline import OfflineCacheMiss, require_network_access
from test_repaired_builder import Adapter, fixture_enhanced, _snapshot
from test_proton_calibration import fitted
from test_cleaned_builder import columns


def test_uniform_build_changes_labels_adds_year_resumes_and_preserves_source(tmp_path, monkeypatch):
    source, output, work = tmp_path / "native", tmp_path / "output", tmp_path / "work"
    old = fixture_enhanced(source)
    before = _snapshot(source)
    _, _, model = fitted()
    new = pd.concat([old, old.iloc[[0]]], ignore_index=True)
    new.loc[4, "FlrOnset"] = "2008-03-25 18:36:00"
    new["event_type"] = 0  # Explicitly changes existing SEP labels as well.
    calls = []

    def assemble(**kwargs):
        calls.append("assemble")
        return new.copy(), {"candidate_counts_by_year": {2008: 1}}

    def relabel(candidates, **kwargs):
        audit = candidates[["FlrOnset", "event_type"]].copy()
        audit["status"] = "observed_negative"
        return candidates.copy(), audit, {"version": sb.UNIFORM_LABEL_VERSION,
            "association_rule": sb.ASSOCIATION_RULE, "rise_criterion": sb.RISE_CRITERION,
            "strict_label_coverage": True, "original_label_fallback": False}

    monkeypatch.setattr(sb, "assemble_uniform_candidates", assemble)
    monkeypatch.setattr(sb, "relabel_uniform_candidates", relabel)

    class MappedAdapter(Adapter):
        def __init__(self, root, original, metadata, audit, **kwargs):
            super().__init__(root, model)
            self.reports["proton_calibration_report"]["research_status"] = "research_only_fixture"
            self.metadata = metadata
            self.sample_ids = pd.Series(["new-" + str(i) for i in range(len(metadata))])

        def read_feature(self, entry, metadata_columns, rows):
            frame, q = super().read_feature(entry, metadata_columns, len(old))
            values = frame[columns(entry["feature"])].iloc[[0, 1, 2, 3, 0]].reset_index(drop=True)
            q = q.iloc[[0, 1, 2, 3, 0]].reset_index(drop=True)
            q["row_index"], q["sample_id"] = range(rows), self.sample_ids
            return pd.concat([self.metadata, values], axis=1), q

        def write_audits(self, outdir):
            names = super().write_audits(outdir)
            for name in ("uniform_metadata.csv", "uniform_label_audit.csv", "uniform_label_report.json",
                         "uniform_candidate_report.json", "uniform_label_sources.json"):
                shutil.copyfile(self.uniform_audit_dir / name, outdir / name)
                names.append(name)
            return names

    kwargs = dict(outdir=output, work_dir=work, cache_dir=tmp_path / "cache",
                  flux_provider=lambda a, b: None, adapter_factory=MappedAdapter)
    result = sb.build_scientific_dataset(source, **kwargs)
    assert result["source_total_rows"] == 5
    assert result["class_counts_after"] == {"NSEP": 5, "SEP": 0}
    assert rb.validate_repaired_dataset(output)["valid"]
    assert _snapshot(source) == before
    assert calls == ["assemble"]
    original_output = _snapshot(output)
    sb.build_scientific_dataset(source, **kwargs)
    assert calls == ["assemble"]
    assert _snapshot(output) == original_output
    saved = pd.read_csv(output / "uniform_metadata.csv")
    assert 2008 in pd.to_datetime(saved.FlrOnset).dt.year.tolist()
    # Values still have the original anchors, despite new membership/labels.
    data = pd.read_csv(output / result["feature_files"][0]["filename"])
    source_xs = pd.read_csv(source / "1998_2025_MEMSEP_dataset_with_Xs_filled.csv")
    original = source_xs.loc[0, columns("Xs")].to_numpy(dtype=float)
    valid = np.isfinite(original) & (original >= 0)
    np.testing.assert_array_equal(data.loc[0, columns("Xs")].to_numpy(dtype=float)[valid], original[valid])
    assert np.isfinite(data[columns("Xs")]).all(axis=None)


def test_metadata_normalisation_preserves_unavailable_energy_peaks():
    frame = pd.DataFrame({"FlrOnset": ["2005-01-01T10:00:00Z"], "event_type": [1.0],
                          "sep_peak_4": [np.nan], "sep_peak_5": [np.nan]})
    result = sb._normalise_metadata(frame)
    assert result.FlrOnset.iloc[0] == "2005-01-01 10:00:00"
    assert result.event_type.iloc[0] == 1
    assert result.sep_peak_4.isna().all() and result.sep_peak_5.isna().all()


def _uniform_validation_artifacts(root, *, mutate_audit=None, mutate_source=None):
    """Two distinct qualifying rises can belong to one continuous tail."""
    source = pd.DataFrame({
        "FlrOnset": ["2025-01-02 00:00:00", "2025-01-03 00:00:00"],
        "event_type": [1, 1],
        "sep_start": ["2025-01-02 01:00:00", "2025-01-03 01:00:00"],
        "sep_end": ["2025-01-04 00:00:00", "2025-01-04 00:00:00"],
        "sep_rise": [1., 1.], "sep_duration": [47., 23.]})
    audit = pd.DataFrame({
        "FlrOnset": source.FlrOnset, "event_type": [1, 1], "status": ["positive", "positive"],
        "uniform_row_index": [0, 1], "enhancement_id": ["rise-1", "rise-2"],
        "observed_rise_start": source.sep_start,
        "rise_rearm_start": ["2025-01-02 00:40:00", "2025-01-03 00:40:00"],
        "rise_criterion": [sb.RISE_CRITERION] * 2,
        "candidate_sep_start": source.sep_start, "observed_sep_end": source.sep_end,
        # A below-5-pfu episode start is diagnostic, not a rise requirement.
        "observed_episode_start": [None, None]})
    if mutate_audit is not None:
        mutate_audit(audit)
    if mutate_source is not None:
        mutate_source(source)
    root.mkdir(parents=True, exist_ok=True)
    source.to_csv(root / "uniform_metadata.csv", index=False)
    audit.to_csv(root / "uniform_label_audit.csv", index=False)
    report = {"version": sb.UNIFORM_LABEL_VERSION, "association_rule": sb.ASSOCIATION_RULE,
              "rise_criterion": sb.RISE_CRITERION, "original_label_fallback": False,
              "strict_label_coverage": True}
    (root / "uniform_label_report.json").write_text(json.dumps(report))
    for name in ("uniform_candidate_report.json", "uniform_label_sources.json"):
        (root / name).write_text("{}")
    names = ("uniform_metadata.csv", "uniform_label_audit.csv", "uniform_label_report.json",
             "uniform_candidate_report.json", "uniform_label_sources.json")
    hashes = {name: sb.file_sha256(root / name) for name in names}
    manifest = {"config": {"uniform_labeling": {
        "version": sb.UNIFORM_LABEL_VERSION, "association_rule": sb.ASSOCIATION_RULE,
        "rise_criterion": sb.RISE_CRITERION, "strict_coverage": True, "audit_sha256": hashes}},
        "source_total_rows": len(source), "audit_files_sha256": hashes}
    mapping = source.assign(source_row_index=np.arange(len(source)))
    exclusions = mapping.iloc[:0].copy()
    return manifest, mapping, exclusions, source


def test_uniform_validator_allows_distinct_rises_with_a_shared_end(tmp_path):
    args = _uniform_validation_artifacts(tmp_path)
    sb.validate_uniform_audits(tmp_path, *args)


@pytest.mark.parametrize("column,value,match", [
    ("enhancement_id", "rise-1", "unique observed qualifying rise"),
    ("observed_rise_start", "2025-01-02 01:00:00", "observed-rise association timing"),
    ("observed_rise_start", "2025-01-02 23:55:00", "observed-rise association timing"),
    ("observed_rise_start", "2025-01-03 01:05:00", "observed-rise association timing"),
    ("rise_rearm_start", "2025-01-03 01:00:00", "observed-rise association timing"),
    ("rise_rearm_start", "2025-01-03 00:45:00", "observed-rise association timing"),
    ("candidate_sep_start", "2025-01-03 05:50:00", "observed-rise association timing"),
    ("observed_sep_end", "2025-01-03 01:00:00", "observed-rise association timing"),
    ("rise_criterion", "unverified_rule", "observed-rise association timing"),
])
def test_uniform_validator_rejects_invalid_rise_evidence(tmp_path, column, value, match):
    args = _uniform_validation_artifacts(tmp_path, mutate_audit=lambda a: a.loc.__setitem__((1, column), value))
    with pytest.raises(ValueError, match=match):
        sb.validate_uniform_audits(tmp_path, *args)


@pytest.mark.parametrize("column,value", [("sep_start", "2025-01-03 01:05:00"),
    ("sep_end", "2025-01-04 00:05:00"), ("sep_rise", 2.), ("sep_duration", 24.)])
def test_uniform_validator_binds_metadata_to_audited_intervals(tmp_path, column, value):
    args = _uniform_validation_artifacts(tmp_path, mutate_source=lambda a: a.loc.__setitem__((1, column), value))
    with pytest.raises(ValueError, match="metadata disagrees with its audited " + column):
        sb.validate_uniform_audits(tmp_path, *args)


def test_distinct_rise_build_protects_nsep_against_quality_excluded_second_sep(tmp_path, monkeypatch):
    source, output, work = tmp_path / "native", tmp_path / "output", tmp_path / "work"
    old = fixture_enhanced(source)
    # This fixture normally uses placeholder metadata columns. Supply the
    # interval fields exported by the real labeling implementation while
    # preserving the required 45-column acquisition layout.
    names = dict(zip(["metadata_" + str(i) for i in range(4)],
                     ["sep_start", "sep_end", "sep_rise", "sep_duration"]))
    old = old.rename(columns=names)
    manifest_path = source / "dataset_manifest.json"
    source_manifest = json.loads(manifest_path.read_text())
    source_manifest["metadata_columns"] = [names.get(c, c) for c in source_manifest["metadata_columns"]]
    for entry in source_manifest["feature_files"]:
        path = source / entry["filename"]
        pd.read_csv(path, float_precision="round_trip").rename(columns=names).to_csv(path, index=False)
        entry["sha256"] = sb.file_sha256(path)
    manifest_path.write_text(json.dumps(source_manifest))
    original_source = _snapshot(source)
    _, _, model = fitted()
    candidates = old.iloc[:3].copy().reset_index(drop=True)
    candidates["FlrOnset"] = ["2025-01-02 00:00:00", "2025-01-04 00:00:00", "2025-01-04 12:00:00"]
    candidates["xrsclass"], candidates["Peak Flux"] = "C1.0", 1e-6
    candidates["Flrmaxtime"], candidates["Flrendtime"] = None, None
    candidates["noaa_active_region"] = [13944, 13945, 13946]
    prepared = ul._deduplicate([ul._prepare(candidates, "fixture_original", references=True)])
    prepared["_in_requested_range"] = True
    assembly_calls, provider_calls = [], []

    def assemble(**kwargs):
        assembly_calls.append(True)
        return prepared.copy(), {"candidate_counts_by_year": {2025: 3}}

    def observed_flux(low, high):
        # The real builder's cache-only context also covers injected providers.
        with pytest.raises(OfflineCacheMiss):
            require_network_access("https://fixture.invalid/flux", tmp_path / "unused")
        provider_calls.append((low, high))
        grid = pd.date_range(low, high, freq="5min", inclusive="left", tz="UTC")
        flux = pd.DataFrame(.5, index=grid, columns=INTEGRAL_COLUMNS)
        flux.loc["2025-01-02T01:00:00Z":"2025-01-04T05:55:00Z", "GT10"] = 8.
        flux.loc["2025-01-04T01:00:00Z":"2025-01-04T05:55:00Z", "GT10"] = 20.
        return flux

    monkeypatch.setattr(sb, "assemble_uniform_candidates", assemble)

    class MeasurementAdapter(Adapter):
        def __init__(self, root, original, metadata, audit, **kwargs):
            super().__init__(root, model)
            self.reports["proton_calibration_report"]["research_status"] = "research_only_fixture"
            self.metadata = metadata
            self.sample_ids = pd.Series(["observed-" + str(i) for i in range(len(metadata))])

        def read_feature(self, entry, metadata_columns, rows):
            frame, quality = super().read_feature(entry, metadata_columns, len(old))
            values = frame[columns(entry["feature"])].iloc[:rows].reset_index(drop=True).copy()
            values.loc[:, :] = 1.
            quality = quality.iloc[:rows].reset_index(drop=True).copy()
            quality["row_index"], quality["sample_id"] = np.arange(rows), self.sample_ids
            quality["point_status"] = "O" * 288
            quality["source_calibration_keys"], quality["calibration_ids"] = "[]", "[]"
            # Only the second positive is unavailable in one feature. Its
            # source SEP window must nevertheless protect the negative row.
            if entry["feature"] == "P6":
                values.loc[1, :] = np.nan
                quality.loc[1, "point_status"] = "G" * 288
            return pd.concat([self.metadata, values], axis=1), quality

        def write_audits(self, outdir):
            names = super().write_audits(outdir)
            for name in ("uniform_metadata.csv", "uniform_label_audit.csv", "uniform_label_report.json",
                         "uniform_candidate_report.json", "uniform_label_sources.json"):
                shutil.copyfile(self.uniform_audit_dir / name, outdir / name)
                names.append(name)
            return names

    kwargs = dict(outdir=output, work_dir=work, cache_dir=tmp_path / "cache",
                  flux_provider=observed_flux, adapter_factory=MeasurementAdapter, offline=True)
    result = sb.build_scientific_dataset(source, **kwargs)
    audit = pd.read_csv(output / "uniform_label_audit.csv")
    positives = audit.loc[audit.event_type.eq(1)]
    assert audit.event_type.tolist() == [1, 1, 0]
    assert positives.observed_rise_start.nunique() == 2
    assert positives.enhancement_id.nunique() == 2
    assert positives.observed_sep_end.nunique() == 1
    assert result["source_total_rows"] == 3
    assert result["class_counts_after"] == {"NSEP": 0, "SEP": 1}
    assert result["temporal_overlap"]["additional_nsep_excluded_by_temporal_overlap"] == 1
    removed = pd.read_csv(output / "exclusions.csv").set_index("source_row_index")
    assert removed.loc[1, "empty_P6"]
    assert removed.loc[2, "sep_window_overlap_excluded"]
    overlap = pd.read_csv(output / "temporal_overlap_audit.csv")
    assert overlap.source_row_index.tolist() == [2]
    assert overlap.witness_sep_source_row_index.tolist() == [1]
    assert rb.validate_repaired_dataset(output)["valid"]
    assert _snapshot(source) == original_source
    completed_output = _snapshot(output)
    sb.build_scientific_dataset(source, **kwargs)
    assert len(assembly_calls) == len(provider_calls) == 1
    assert _snapshot(output) == completed_output
    assert _snapshot(source) == original_source
