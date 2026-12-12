"""Scientific compatibility checks for the original per-feature workflow."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from sep_dataset.compatible_figures import (
    BAND_SELECTION, FEATURES, _read_feature, adjust_pvalues_bh, band_masks, full_window_pca,
    mean_ci, profile_statistics, run_compatible_figures, timeseries_columns,
)


class CompatibleFigureTests(unittest.TestCase):
    def test_supported_scope_contains_only_goes_channels(self):
        self.assertEqual(tuple(FEATURES), ("Xs", "Xl", "P3", "P4", "P5", "P6", "P7"))
        with self.assertRaisesRegex(ValueError, "feature selection"):
            run_compatible_figures(Path("unused"), Path("unused"), features=("Vx",))

    def test_reader_accepts_45_metadata_columns_and_288_goes_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "goes.csv"
            metadata = pd.DataFrame({"FlrOnset": ["2025-01-01"], "event_type": [1],
                                     **{"metadata_%s" % i: [i] for i in range(43)}})
            values = pd.DataFrame(1., index=[0], columns=timeseries_columns("Xs"))
            pd.concat([metadata, values], axis=1).to_csv(path, index=False)
            frame, x = _read_feature(path, "Xs")
            self.assertEqual(frame.shape, (1, 333))
            self.assertEqual(x.shape, (1, 288))
            self.assertEqual(frame.columns[:45].tolist(), metadata.columns.tolist())

    def test_audited_inherited_availability_enters_quality_reports_without_changing_sources(self):
        from sep_dataset import compatible_figures as figures
        from test_measurement_provenance import _audited_fixture, _sha

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, values, quality, _, path, quality_path = _audited_fixture(root)
            pd.DataFrame({"feature": ["P4"], "unknown_quality_fraction": [0.5],
                          "derived_fraction": [0.0], "held_fraction": [0.0]}).to_csv(root / "quality_summary.csv", index=False)
            before = {p: _sha(p) for p in root.rglob("*") if p.is_file()}
            view, evidence = figures._measurement_quality_view(root, "P4", metadata, values, quality,
                                                               path, quality_path)
            np.testing.assert_array_equal(view.observed_points, [287, 287, 0])
            np.testing.assert_array_equal(view.analysis_missing_points_before, [1, 1, 3])
            self.assertEqual(evidence["verified_inherited_measured_points"], 574)
            output = root / "figures"
            output.mkdir()
            result = figures._quality_report(root, [{"feature": "P4", "samples": 3, "time_points": 288,
                                                       "missing_fraction_after": 0., "entirely_missing_windows_after": 0}],
                                               output, figures._pyplot(), [], metadata=metadata,
                                               effective_quality={"P4": view})
            report = pd.read_csv(output / "feature_quality_summary.csv").iloc[0]
            self.assertEqual(report.prefill_rows_with_audit, 3)
            self.assertEqual(report.prefill_rows_without_audit, 0)
            self.assertEqual(report.verified_inherited_measured_points, 574)
            self.assertEqual(report.unknown_quality_fraction, 0.0)
            self.assertAlmostEqual(report.measured_fraction, 574 / (3 * 288))
            self.assertAlmostEqual(report.derived_fraction, 284 / (3 * 288))
            self.assertAlmostEqual(report.held_fraction, 1 / (3 * 288))
            self.assertAlmostEqual(report.audited_missing_fraction_before, 5 / (3 * 288))
            self.assertTrue(result["prefill_quality_available"])
            self.assertEqual(before, {p: _sha(p) for p in before})
            self.assertNotIn("observed_points", quality)  # The supplied source sidecar was not rewritten.

    def test_energy_cuts_use_correct_peak_columns_including_five_mev(self):
        # A >10-MeV NOAA event is not automatically a >100-MeV event.
        frame = pd.DataFrame({"event_type": [0, 1, 1, 1],
                              "sep_peak_1": [999, 5, 4.99, 100],
                              "sep_peak_2": [999, 10, 9.99, 100],
                              "sep_peak_3": [999, 4.99, 5, np.nan],
                              "sep_peak_4": [999, 5, 0.1, 4],
                              "sep_peak_5": [999, np.nan, 5, 4.99]})
        expected = {5: [False, True, False, True],
                    10: [False, True, False, True], 30: [False, False, True, False],
                    60: [False, True, False, False], 100: [False, False, True, False]}
        self.assertEqual(set(BAND_SELECTION), set(expected))
        for band in BAND_SELECTION:
            sep, nsep = band_masks(frame, band)
            np.testing.assert_array_equal(sep, expected[band])
            np.testing.assert_array_equal(nsep, [True, False, False, False])

    def test_five_mev_group_excludes_missing_peaks_and_non_sep_rows(self):
        frame = pd.DataFrame({"event_type": [1, 1, 1, 1, 1, 0],
                              "sep_peak_1": [5.0, 4.999, np.nan, -9999.0, 0.0, 500.0]})
        sep, nsep = band_masks(frame, 5)
        np.testing.assert_array_equal(sep, [True, False, False, False, False, False])
        np.testing.assert_array_equal(nsep, [False, False, False, False, False, True])

    def test_original_normal_ci_and_welch_test_are_preserved(self):
        rng = np.random.RandomState(5)
        sep, nsep = rng.normal(size=(8, 288)), rng.normal(0.5, 2, size=(15, 288))
        stats = profile_statistics(sep, nsep, "Xl", 10)
        np.testing.assert_allclose(stats.sep_mean, sep.mean(axis=0))
        np.testing.assert_allclose(stats.sep_ci95_halfwidth, 1.959963984540054 * sep.std(axis=0, ddof=1)/np.sqrt(8))
        np.testing.assert_allclose(stats.p_value, ttest_ind(sep, nsep, axis=0, equal_var=False).pvalue)
        self.assertEqual(stats.hours_before_aligned_flare.iloc[-1], 5/60)
        self.assertEqual(stats.legacy_display_hours.iloc[-1], 0)
        self.assertEqual(stats.column.iloc[0], "Xl_288")
        self.assertEqual(stats.column.iloc[-1], "Xl_1")

    def test_bh_correction_has_known_values_and_handles_unavailable_tests(self):
        result = adjust_pvalues_bh(np.array([0.01, 0.04, 0.03, np.nan, 0.9]))
        np.testing.assert_allclose(result, [0.04, 0.05333333333333334, 0.05333333333333334, np.nan, 0.9], equal_nan=True)

    def test_pca_matches_full_window_standardized_svd(self):
        rng = np.random.RandomState(9)
        # Strongly unequal units per column expose any missing standardization.
        x = rng.normal(size=(35, 288))*np.linspace(1, 500, 288)
        model = full_window_pca(x, n_components=8)
        z = (x-x.mean(axis=0))/x.std(axis=0)
        _, s, components = np.linalg.svd(z, full_matrices=False)
        np.testing.assert_allclose(model["explained_variance_ratio"], s[:8]**2/np.sum(s**2), rtol=1e-11)
        np.testing.assert_allclose(np.abs(model["components"]), np.abs(components[:8]), atol=1e-11)
        self.assertEqual(model["components"].shape, (8, 288))
        self.assertEqual(model["scores"].shape, (35, 8))

    def test_no_extra_imputation_occurs_during_pca(self):
        x = np.arange(6*288, dtype=float).reshape(6, 288)
        x[0, 0] = np.nan
        model = full_window_pca(x)
        self.assertFalse(model["retained_rows"][0])
        self.assertEqual(model["scores"].shape[0], 5)

    def test_structurally_missing_channel_is_not_fabricated_in_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame = pd.DataFrame({"FlrOnset": pd.date_range("2024-01-01", periods=4, freq="D").astype(str),
                                  "event_type": [0, 0, 1, 1], "sep_peak_2": [0, 0, 12, 12]})
            frame = pd.concat([frame, pd.DataFrame(-9999., index=range(4), columns=timeseries_columns("P4"))], axis=1)
            frame.to_csv(root / "1998_2025_MEMSEP_dataset_with_P4_filled.csv", index=False)
            result = run_compatible_figures(root, root / "figures", bands=(10,), features=("P4",))
            manifest = json.loads(Path(result["manifest"]).read_text())
            info = manifest["features"]["P4"]["bands"]["10"]
            self.assertEqual(info["sep_without_feature_values"], 2)
            self.assertIn("comparison_skipped", info)
            self.assertFalse((root / "figures" / "figs_gt10" / "P4_pca_scores.csv").exists())

    def test_mean_ci_single_observation_has_no_spurious_precision(self):
        mean, ci, n = mean_ci(np.array([[1, np.nan], [np.nan, np.nan]]))
        self.assertEqual(mean[0], 1)
        self.assertTrue(np.isnan(ci).all())
        np.testing.assert_array_equal(n, [1, 0])

    def test_complete_single_feature_workflow_and_missingness_audit(self):
        rng = np.random.RandomState(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "data"
            dataset.mkdir()
            # Preserved historical naive timestamps coexist with new UTC ISO
            # timestamps. Every plotting date parser must accept both formats.
            mixed_onsets = list(pd.date_range("2013-01-01", periods=8, freq="D").astype(str))
            mixed_onsets += list(pd.date_range("2025-01-01", periods=4, freq="D", tz="UTC").astype(str))
            frame = pd.DataFrame({"FlrOnset": mixed_onsets,
                                  "event_type": [0]*8+[1]*4,
                                  "sep_peak_1": [0]*8+[5, 8, 20, 30],
                                  "sep_peak_2": [0]*8+[12]*4})
            frame = pd.concat([frame, pd.DataFrame(rng.normal(size=(12, 288)), columns=timeseries_columns("Xl"))], axis=1)
            frame.to_csv(dataset / "1998_2025_MEMSEP_dataset_with_Xl_filled.csv", index=False)
            pd.DataFrame({"feature": ["Xl"], "missing_fraction_before": [0.5], "missing_fraction_after": [0.0]}).to_csv(dataset / "quality_summary.csv", index=False)
            (dataset / "quality").mkdir()
            pd.DataFrame({"row_index": np.arange(12), "sample_id": ["sample{}".format(i) for i in range(12)],
                          "origin": ["baseline"]*8+["extension"]*4, "unavailable_channel": [False]*12,
                          "observed_points": [np.nan]*8+[144]*4, "median_filled_points": [np.nan]*8+[0]*4}).to_csv(dataset / "quality" / "Xl_quality.csv", index=False)
            # The existing cleaned data can retain provenance in numerical
            # tables without printing methods footnotes across every figure.
            (dataset / "dataset_manifest.json").write_text(json.dumps({"workflow": "repaired_goes_feature_release_v1"}))
            from matplotlib.figure import Figure
            from sep_dataset import compatible_figures
            drawn_text = []
            original_text = Figure.text
            original_save = compatible_figures._save

            def record_text(fig, x, y, text, *args, **kwargs):
                drawn_text.append(str(text))
                return original_text(fig, x, y, text, *args, **kwargs)

            def record_labels(fig, base, plt, artifacts):
                for ax in fig.axes:
                    drawn_text.extend([ax.get_title(), ax.get_xlabel(), ax.get_ylabel()])
                    if ax.get_legend() is not None:
                        drawn_text.extend(item.get_text() for item in ax.get_legend().get_texts())
                return original_save(fig, base, plt, artifacts)

            with patch.object(Figure, "text", record_text), patch.object(compatible_figures, "_save", side_effect=record_labels):
                result = run_compatible_figures(dataset, root / "figures", bands=(5, 10), features=("Xl",))
            manifest = json.loads(Path(result["manifest"]).read_text())
            self.assertEqual(manifest["features"]["Xl"]["bands"]["10"]["sep_samples"], 4)
            self.assertTrue(manifest["quality"]["prefill_quality_available"])
            self.assertTrue((root / "figures" / "figs_gt10" / "curves_Xl_gt10.png").is_file())
            self.assertTrue((root / "figures" / "figs_gt10" / "Xl_pca_loadings_heatmap.pdf").is_file())
            self.assertTrue((root / "figures" / "figs_gt5" / "curves_Xl_gt5.png").is_file())
            self.assertEqual(manifest["band_selection"]["5"], {"peak_column": "sep_peak_1", "minimum_peak_pfu": 5.0})
            quality = pd.read_csv(root / "figures" / "feature_quality_summary.csv")
            self.assertEqual(quality.prefill_rows_without_audit.iloc[0], 8)
            self.assertEqual(quality.audited_missing_fraction_before.iloc[0], 0.5)
            for band in (5, 10):
                stats = pd.read_csv(root / "figures" / f"figs_gt{band}" / "Xl_profile_statistics.csv")
                self.assertEqual(len(stats), 288)
                for column in ("p_value", "q_value_bh_within_feature_band", "sep_ci95_halfwidth", "nsep_ci95_halfwidth"):
                    self.assertTrue(np.isfinite(stats[column]).all(), column)
                np.testing.assert_allclose(stats.q_value_bh_within_feature_band, adjust_pvalues_bh(stats.p_value))
                self.assertIn("source_definition_note", stats.columns)
            rendered = "\n".join(drawn_text).lower()
            self.assertIn("Xl: >10 MeV SEP samples", drawn_text)
            for phrase in ("cohort", "pointwise cis", "bh correction across", "raw welch", "bh q <", "legacy measurements + flagged", "partial windows interpolated/edge-filled"):
                self.assertNotIn(phrase, rendered)
            scores = pd.read_csv(root / "figures" / "figs_gt10" / "Xl_pca_scores.csv")
            self.assertEqual(scores.sample_id.iloc[0], "sample0")
            self.assertEqual(scores.origin.iloc[-1], "extension")
            self.assertTrue((root / "figures" / "feature_quality_by_origin.csv").exists())


if __name__ == "__main__":
    unittest.main()
