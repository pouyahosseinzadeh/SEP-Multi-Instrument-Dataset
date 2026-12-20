"""Observed upturn association tests; these do not infer physical injections.

A new upturn follows three complete non-increasing five-minute comparisons
(four measurements). Flare-specific coverage and enhancement thresholds stay
unchanged, and only one preceding flare is selected for each observed upturn.
"""

import numpy as np
import pandas as pd
import pytest

from sep_dataset import compatible_catalogs as cc


def _flux(start="2024-12-30", stop="2025-01-06", value=0.5):
    index = pd.date_range(start, stop, freq="5min", inclusive="left", tz="UTC")
    return pd.DataFrame(value, index=index, columns=cc.INTEGRAL_COLUMNS)


def _flare(onset, cls="C1.0", **extra):
    frame = cc.parse_hek_flares([{
        "frm_name": "SWPC", "obs_observatory": "GOES",
        "event_starttime": onset, "event_peaktime": onset,
        "event_endtime": onset, "fl_goescls": cls,
        "kb_archivid": "distinct-rise-" + onset,
    }])
    for key, value in extra.items():
        frame[key] = value
    return frame


def _two_steps():
    flux = _flux()
    flux.loc["2025-01-02T01:00:00Z":"2025-01-03T05:55:00Z", "GT10"] = 8.0
    flux.loc["2025-01-03T01:00:00Z":"2025-01-03T01:55:00Z", "GT10"] = 20.0
    flares = pd.concat([
        _flare("2025-01-02T00:00:00"),
        _flare("2025-01-03T00:00:00", "M1.0"),
    ], ignore_index=True)
    return flux, flares


def test_elevated_plateau_allows_a_distinct_second_upturn_without_below_five_reset():
    flux, flares = _two_steps()
    labels, audit = cc.label_flare_events(flares, flux)
    assert labels.event_type.tolist() == [1, 1]
    assert audit.enhancement_id.nunique() == 2
    assert audit.observed_rise_start.tolist() == [
        pd.Timestamp("2025-01-02T01:00:00Z"),
        pd.Timestamp("2025-01-03T01:00:00Z"),
    ]
    # This retained end describes the continuous elevated interval; it is not
    # evidence that there was only one observed upturn or one physical injection.
    assert labels.sep_end.nunique() == 1


def test_multiple_flare_threshold_crossings_on_one_smooth_ramp_share_one_upturn():
    flux = _flux()
    ramp = pd.date_range("2025-01-02T01:00:00Z", "2025-01-02T09:55:00Z", freq="5min")
    flux.loc[ramp, "GT10"] = np.linspace(8.0, 30.0, len(ramp))
    flares = pd.concat([
        _flare("2025-01-02T00:00:00"),
        _flare("2025-01-02T04:00:00", "X1.0"),
    ], ignore_index=True)
    labels, audit = cc.label_flare_events(flares, flux)
    assert audit.candidate_sep_start.notna().all()
    assert labels.FlrOnset.tolist() == [pd.Timestamp("2025-01-02T00:00:00Z")]
    assert labels.event_type.tolist() == [1]
    assert audit.enhancement_id.nunique() == 1
    assert audit.status.tolist() == ["positive", "competing_flare_not_selected"]


def test_two_competing_flares_before_the_same_upturn_keep_only_largest_xray_flare():
    flux = _flux()
    flux.loc["2025-01-02T01:00:00Z":"2025-01-02T01:55:00Z", "GT10"] = 8.0
    flares = pd.concat([
        _flare("2025-01-02T00:00:00"),
        _flare("2025-01-02T00:30:00", "M1.0"),
    ], ignore_index=True)
    labels, audit = cc.label_flare_events(flares, flux)
    assert labels.FlrOnset.tolist() == [pd.Timestamp("2025-01-02T00:30:00Z")]
    assert audit.status.tolist() == ["competing_flare_not_selected", "positive"]
    assert audit.event_type.isna().sum() == 1
    assert audit.enhancement_id.nunique() == 1


@pytest.mark.parametrize("plateau_bins, expected_positive", [(3, 1), (4, 2)])
def test_rearm_needs_three_comparisons_not_merely_three_measurements(plateau_bins, expected_positive):
    flux = _flux()
    first_start = pd.Timestamp("2025-01-02T01:00:00Z")
    next_start = first_start + pd.Timedelta(minutes=5 * plateau_bins)
    flux.loc[first_start:pd.Timestamp("2025-01-02T03:55:00Z"), "GT10"] = 20.0
    plateau = pd.date_range(first_start, periods=plateau_bins, freq="5min")
    flux.loc[plateau, "GT10"] = 8.0
    flares = pd.concat([
        _flare("2025-01-02T00:00:00"),
        _flare((next_start - pd.Timedelta(minutes=1)).isoformat(), "M1.0"),
    ], ignore_index=True)
    labels, audit = cc.label_flare_events(flares, flux)
    assert labels.event_type.eq(1).sum() == expected_positive
    assert audit.enhancement_id.nunique() == expected_positive
    assert audit.event_type.eq(0).sum() == 0


def test_local_recovery_does_not_override_the_original_three_hour_background_maximum():
    flux = _flux()
    flux.loc["2025-01-02T01:00:00Z":"2025-01-02T01:55:00Z", "GT10"] = 20.0
    flux.loc["2025-01-02T02:00:00Z":"2025-01-02T05:55:00Z", "GT10"] = 8.0
    flux.loc["2025-01-02T04:00:00Z":"2025-01-02T04:55:00Z", "GT10"] = 15.0
    labels, audit = cc.label_flare_events(_flare("2025-01-02T03:00:00"), flux)
    assert audit.background_max_gt10_pfu.tolist() == [20.0]
    assert labels.event_type.tolist() == [0]
    assert audit.candidate_sep_start.isna().all()


def test_a_gap_cannot_establish_a_new_upturn_when_no_measured_rearm_follows_it():
    flux = _flux()
    flux.loc["2025-01-02T01:00:00Z":"2025-01-02T23:30:00Z", "GT10"] = 8.0
    ramp = pd.date_range("2025-01-02T23:40:00Z", "2025-01-03T03:55:00Z", freq="5min")
    flux.loc[ramp, "GT10"] = np.linspace(8.1, 20.0, len(ramp))
    flux = flux.drop(pd.Timestamp("2025-01-02T23:35:00Z"))
    labels, audit = cc.label_flare_events(_flare("2025-01-03T03:00:00"), flux)
    # The gap precedes the flare's complete three-hour background. Exclusion
    # therefore tests knowledge of the upturn boundary, not missing label bins.
    assert audit.background_valid_fraction.tolist() == [1.0]
    assert audit.forecast_valid_fraction.tolist() == [1.0]
    assert audit.candidate_sep_start.notna().all()
    assert labels.empty
    assert audit.event_type.isna().all()


def test_a_measured_pause_after_a_gap_can_establish_a_later_upturn():
    flux = _flux()
    flux.loc["2025-01-02T01:00:00Z":"2025-01-03T05:55:00Z", "GT10"] = 8.0
    flux.loc["2025-01-03T04:00:00Z":"2025-01-03T04:55:00Z", "GT10"] = 20.0
    flux = flux.drop(pd.Timestamp("2025-01-02T23:35:00Z"))
    labels, audit = cc.label_flare_events(_flare("2025-01-03T03:00:00"), flux)
    assert labels.event_type.tolist() == [1]
    assert audit.observed_rise_start.tolist() == [pd.Timestamp("2025-01-03T04:00:00Z")]


def test_constant_elevated_background_remains_nsep():
    labels, audit = cc.label_flare_events(_flare("2025-01-02T00:00:00"), _flux(value=9.0))
    assert labels.event_type.tolist() == [0]
    assert audit.candidate_sep_start.isna().all()


def test_cross_month_full_frame_and_range_provider_produce_identical_upturn_ids():
    flux = _flux(start="2025-01-29", stop="2025-02-05")
    flux.loc["2025-01-31T23:00:00Z":"2025-02-01T05:55:00Z", "GT10"] = 8.0
    flux.loc["2025-02-01T01:00:00Z":"2025-02-01T01:55:00Z", "GT10"] = 20.0
    flares = pd.concat([
        _flare("2025-01-31T22:00:00"),
        _flare("2025-02-01T00:00:00", "M1.0"),
    ], ignore_index=True)

    def provider(start, stop):
        return flux.loc[(flux.index >= start) & (flux.index < stop)].copy()

    fixed_labels, fixed_audit = cc.label_flare_events(flares, flux)
    ranged_labels, ranged_audit = cc.label_flare_events(flares, flux_provider=provider)
    assert fixed_labels.event_type.tolist() == [1, 1]
    columns = ["FlrOnset", "event_type", "sep_start", "sep_end"]
    pd.testing.assert_frame_equal(fixed_labels[columns], ranged_labels[columns])
    pd.testing.assert_series_equal(fixed_audit.enhancement_id, ranged_audit.enhancement_id)

