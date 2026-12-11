import matplotlib
import numpy as np
import pandas as pd

from sep_dataset.proton_diagnostics import POINT_FRACTIONS, plot_proton_years, summarize_proton_years


def _windows():
    summary = pd.DataFrame({"event_type": [0, 0, 1, 1, 1], "filled_mean": [0., 4., 18., 26., np.nan],
                            "filled_valid_points": [288, 288, 288, 288, 0]})
    for code in POINT_FRACTIONS:
        summary["points_" + code] = 0
    summary.loc[0, ["points_U", "points_I"]] = [216, 72]
    summary.loc[1, "points_O"] = 288
    summary.loc[2, ["points_D", "points_H", "points_E"]] = [144, 72, 72]
    summary.loc[3, "points_D"] = 288
    summary.loc[4, "points_S"] = 288
    return summary


def test_yearly_proton_summary_keeps_zeros_missing_years_and_quality_fractions():
    table = summarize_proton_years("P4", [2019, 2019, 2021, 2021, 2021], _windows()).set_index(["year", "class"])
    nsep = table.loc[(2019, "NSEP")]
    assert nsep.valid_window_means == 2
    assert nsep.zero_window_means == 1
    assert nsep.median_window_mean == 2
    assert nsep.q25_window_mean == 1
    assert nsep.q75_window_mean == 3
    assert nsep.interpolated_fraction == .125
    assert nsep.historical_provenance_unknown_fraction == .375
    assert nsep.observed_fraction == .5
    missing = table.loc[(2020, "NSEP")]
    assert missing.sample_windows == 0
    assert np.isnan(missing.median_window_mean)
    sep = table.loc[(2021, "SEP")]
    assert sep.sample_windows == 3
    assert sep.valid_window_means == 2
    assert sep.mean_window_mean == 22
    assert sep.estimated_fraction == .5
    assert sep.held_fraction == 1 / 12
    assert sep.structurally_unavailable_fraction == 1 / 3


def test_incomplete_window_cannot_contribute_a_24_hour_mean():
    summary = _windows()
    summary.loc[1, "filled_valid_points"] = 287
    table = summarize_proton_years("P4", [2019] * len(summary), summary)
    assert table.iloc[0].sample_windows == 2
    assert table.iloc[0].valid_window_means == 1
    assert table.iloc[0].mean_window_mean == 0


def test_plot_preserves_zero_and_marks_instrument_boundary(tmp_path):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    tables = [summarize_proton_years(feature, [2019, 2020, 2021, 2021, 2021], _windows())
              for feature in ("P3", "P4", "P5", "P6", "P7")]
    figure = plot_proton_years(pd.concat(tables), plt)
    assert [ax.get_title(loc="left") for ax in figure.axes] == ["P3", "P4", "P5", "P6", "P7"]
    assert all(ax.get_yscale() == "symlog" for ax in figure.axes)
    assert figure.axes[0].lines[0].get_ydata()[0] == 0
    assert 2020 < figure.axes[0].lines[-1].get_xdata()[0] < 2021
    path = tmp_path / "proton.pdf"
    figure.savefig(path)
    plt.close(figure)
    assert path.read_bytes().startswith(b"%PDF-")


def test_verified_inherited_measurements_enter_annual_observed_fractions_without_changing_values(tmp_path):
    from sep_dataset.paper_figures import load_feature
    from test_measurement_provenance import _audited_fixture, _sha

    _, values, _, _, path, quality_path = _audited_fixture(tmp_path)
    before = {p: _sha(p) for p in tmp_path.rglob('*') if p.is_file()}
    metadata, _, _, summary, _ = load_feature(path, quality_path, 'P4')
    years = pd.to_datetime(metadata.FlrOnset, format='mixed').dt.year
    table = summarize_proton_years('P4', years, summary).set_index(['year', 'class'])
    inherited = table.loc[(2013, 'NSEP')]
    assert inherited.observed_fraction == inherited.verified_inherited_measured_fraction == 287 / 288
    assert inherited.historical_provenance_unknown_fraction == 0
    assert inherited.interpolated_fraction == 1 / 288
    assert inherited.mean_window_mean == values[0].mean()
    modern = table.loc[(2025, 'SEP')]
    assert modern.observed_fraction == modern.verified_inherited_measured_fraction == 0
    assert modern.estimated_fraction == 284 / 288
    assert modern.held_fraction == modern.interpolated_fraction == modern.edge_filled_fraction == modern.median_filled_fraction == 1 / 288
    assert before == {p: _sha(p) for p in tmp_path.rglob('*') if p.is_file()}


def test_unverified_inherited_measurements_remain_unknown_in_annual_stats(tmp_path):
    from sep_dataset.paper_figures import load_feature
    from test_measurement_provenance import _audited_fixture

    _, _, _, _, path, quality_path = _audited_fixture(tmp_path)
    (tmp_path / 'dataset_manifest.json').unlink()
    metadata, _, _, summary, _ = load_feature(path, quality_path, 'P4')
    years = pd.to_datetime(metadata.FlrOnset, format='mixed').dt.year
    table = summarize_proton_years('P4', years, summary).set_index(['year', 'class'])
    inherited = table.loc[(2013, 'NSEP')]
    assert inherited.observed_fraction == inherited.verified_inherited_measured_fraction == 0
    assert inherited.historical_provenance_unknown_fraction == 287 / 288
    assert inherited.interpolated_fraction == 1 / 288


def test_verified_trace_counts_cannot_reclassify_unknown_points_by_themselves():
    import pytest

    summary = _windows()
    summary['verified_inherited_measured_points'] = [216, 0, 0, 0, 0]
    with pytest.raises(ValueError, match='subset of the effective observed counts'):
        summarize_proton_years('P4', [2013, 2013, 2021, 2021, 2021], summary)
