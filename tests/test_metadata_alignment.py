"""Only inherited scalar metadata may differ at CSV round-trip precision."""
import numpy as np
import pandas as pd
import pytest

from sep_dataset.compatible_baseline import assert_metadata_equal


def metadata():
    return pd.DataFrame({
        "Unnamed: 0": [0, 1, 2, 3],
        "FlrOnset": ["1998-01-01 00:00:00", "2013-12-31 00:00:00", "2014-01-01 00:00:00", "2025-01-01 00:00:00"],
        "event_type": [0, 1, 0, 1],
        "noaa_active_region": [8105., 11944., 11945., np.nan],
        "other_flare": [0., 1., np.nan, 0.],
        "SEP_Server_Association": [100., 101., np.nan, 103.],
        "Rise Time": [0.18333333333333332, 0.1, 0.2, 0.3],
        "Fe Lo": [1e-4, np.nan, 2e-4, 3e-4],
        "count": [3, 4, 5, 6],
        "text": ["original", "unchanged", "extension", "extension"],
    })


def test_historical_float_csv_roundtrip_is_allowed_without_mutation():
    expected = metadata()
    observed = expected.copy()
    observed.loc[0, "Rise Time"] = 0.1833333333333333
    observed.loc[1, "Rise Time"] = np.nextafter(expected.loc[1, "Rise Time"], np.inf)
    # Published scalar metadata can differ by more than a few binary ULPs.
    observed.loc[0, "Fe Lo"] *= 1 + 3e-14
    before_expected, before_observed = expected.copy(), observed.copy()
    assert_metadata_equal(expected, observed)
    pd.testing.assert_frame_equal(expected, before_expected, check_exact=True)
    pd.testing.assert_frame_equal(observed, before_observed, check_exact=True)


@pytest.mark.parametrize("row", [2, 3])
def test_extension_numeric_metadata_remains_exact(row):
    expected = metadata()
    observed = expected.copy()
    observed.loc[row, "Rise Time"] = np.nextafter(observed.loc[row, "Rise Time"], np.inf)
    with pytest.raises((ValueError, AssertionError)):
        assert_metadata_equal(expected, observed)


@pytest.mark.parametrize("column,row", [("event_type", 1), ("Unnamed: 0", 1), ("noaa_active_region", 1),
                                        ("other_flare", 1), ("SEP_Server_Association", 1), ("count", 1)])
def test_labels_ids_flags_and_integer_metadata_are_exact(column, row):
    expected = metadata()
    observed = expected.copy()
    observed[column] = observed[column].astype(float)
    observed.loc[row, column] = np.nextafter(float(observed.loc[row, column]), np.inf)
    with pytest.raises((ValueError, AssertionError)):
        assert_metadata_equal(expected, observed)


@pytest.mark.parametrize("column,value", [("FlrOnset", "1998-01-01 00:00:01"), ("text", "changed"),
                                          ("Rise Time", 0.18334), ("Rise Time", np.nan), ("Fe Lo", 0.0)])
def test_actual_historical_changes_and_missingness_are_rejected(column, value):
    expected = metadata()
    observed = expected.copy()
    observed.loc[0, column] = value
    with pytest.raises((ValueError, AssertionError)):
        assert_metadata_equal(expected, observed)


def test_zero_does_not_gain_an_absolute_tolerance():
    expected = metadata()
    expected.loc[0, "Fe Lo"] = 0.
    observed = expected.copy()
    observed.loc[0, "Fe Lo"] = np.finfo(float).tiny
    with pytest.raises((ValueError, AssertionError)):
        assert_metadata_equal(expected, observed)


@pytest.mark.parametrize("change", ["columns", "rows", "order", "index"])
def test_schema_and_row_alignment_remain_exact(change):
    expected = metadata()
    observed = expected.copy()
    if change == "columns":
        observed = observed.rename(columns={"Fe Lo": "different"})
    elif change == "rows":
        observed = observed.iloc[:-1]
    elif change == "order":
        observed = observed.iloc[::-1].reset_index(drop=True)
    else:
        observed.index = np.arange(len(observed)) + 1
    with pytest.raises((ValueError, AssertionError)):
        assert_metadata_equal(expected, observed)


@pytest.mark.parametrize("feature", ["Xs", "Xl", "P3", "P4", "P5", "P6", "P7"])
def test_metadata_helper_cannot_relax_a_time_series_value(feature):
    expected = metadata()
    expected[f"{feature}_288"] = 1.
    observed = expected.copy()
    observed.loc[0, f"{feature}_288"] = np.nextafter(1., np.inf)
    with pytest.raises((ValueError, AssertionError)):
        assert_metadata_equal(expected, observed)
