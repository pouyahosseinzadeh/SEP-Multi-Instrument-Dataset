"""Integration checks for new labels/membership without rewriting old data."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from sep_dataset import science_builder as sb, repaired_builder as rb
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
        return candidates.copy(), audit, {"strict_label_coverage": True, "original_label_fallback": False}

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
