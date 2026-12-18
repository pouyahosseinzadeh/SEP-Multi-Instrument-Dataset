import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from sep_dataset import uniform_labels as ul
from sep_dataset.compatible_catalogs import INTEGRAL_COLUMNS


def _frame(onsets, labels=None, classes=None, regions=None):
    n = len(onsets)
    frame = pd.DataFrame({"FlrOnset": onsets, "xrsclass": classes or ["C1.0"] * n,
                          "Peak Flux": [1e-6] * n,
                          "noaa_active_region": regions or [0] * n})
    if labels is not None:
        frame["event_type"] = labels
    return frame


def _candidate_frame(onsets, labels, classes=None):
    frame = ul._prepare(_frame(onsets, labels, classes), "test_original", references=True)
    result = ul._deduplicate([frame])
    result["_in_requested_range"] = True
    return result


def _provider(onsets, *, missing=None):
    onsets = pd.to_datetime(onsets, utc=True)

    def fetch(low, high):
        index = pd.date_range(low, high, freq="5min", inclusive="left", tz="UTC")
        values = pd.DataFrame(.5, index=index, columns=INTEGRAL_COLUMNS)
        for onset in onsets:
            start, stop = onset + pd.Timedelta(hours=1), onset + pd.Timedelta(hours=2)
            values.loc[(values.index >= start) & (values.index < stop), "GT10"] = 8.
        if missing is not None:
            values.loc[values.index == pd.Timestamp(missing), "GT10"] = np.nan
        return values

    return fetch


def test_missing_historical_years_are_explicitly_queried_without_redownloading_other_years(tmp_path):
    historical = _frame(["2007-01-02", "2010-01-02"], [0, 1])
    calls = []

    def fetch(start, end, cache):
        calls.append((start.year, end.year))
        return _frame(["{}-01-02".format(start.year)])

    candidates, report = ul.assemble_uniform_candidates(
        cache_dir=tmp_path, start_date="2007-01-01", end_date="2010-12-31",
        historical_metadata=historical, fetcher=fetch, fetch_boundary_halos=False)
    assert calls == [(2008, 2008), (2009, 2009)]
    assert len(candidates) == report["target_candidates"] == 4
    assert set(candidates.FlrOnset.dt.year) == {2007, 2008, 2009, 2010}
    assert "event_type" not in candidates
    assert historical.event_type.tolist() == [0, 1]


def test_uncertified_candidate_file_does_not_claim_full_year_coverage(tmp_path):
    root = tmp_path / "existing"
    root.mkdir()
    _frame(["2014-07-01"]).to_csv(root / "flare_cohort.csv", index=False)
    calls = []

    def fetch(start, end, cache):
        calls.append(start.year)
        return _frame(["2014-01-02", "2014-12-01"])

    candidates, _ = ul.assemble_uniform_candidates(
        [root], cache_dir=tmp_path / "cache", start_date="2014-01-01", end_date="2014-12-31",
        historical_metadata=_frame(["2013-01-02"], [0]), fetcher=fetch, fetch_boundary_halos=False)
    assert calls == [2014]
    assert len(candidates) == 3


def test_checksummed_complete_candidate_inventory_is_reused(tmp_path):
    root = tmp_path / "existing"
    root.mkdir()
    path = root / "flare_cohort.csv"
    _frame(["2014-07-01"]).to_csv(path, index=False)
    (root / "label_checkpoint.json").write_text(json.dumps({
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
        "config": {"extension_start": "2014-01-01", "end_date_inclusive": "2014-12-31"}}))

    def no_fetch(*args):
        raise AssertionError("The completed candidate inventory must be reused")

    candidates, report = ul.assemble_uniform_candidates(
        [root], cache_dir=tmp_path / "cache", start_date="2014-01-01", end_date="2014-12-31",
        historical_metadata=_frame(["2013-01-02"], [0]), fetcher=no_fetch, fetch_boundary_halos=False)
    assert len(candidates) == 1
    assert report["queries"] == []


def test_exact_aliases_keep_original_reference_disagreement_without_using_it_as_target():
    first = ul._prepare(_frame(["2007-01-02"], [0]), "historical", references=True)
    second = ul._prepare(_frame(["2007-01-02"], [1], regions=[10940]), "existing", references=True)
    candidate = ul._deduplicate([first, second])
    assert len(candidate) == 1
    assert candidate.noaa_active_region.tolist() == ["10940"]
    assert "event_type" not in candidate
    references = json.loads(candidate._reference_labels.iloc[0])
    assert {row["event_type"] for row in references} == {0, 1}


def test_distinct_known_regions_at_one_onset_are_not_silently_collapsed():
    frames = [ul._prepare(_frame(["2007-01-02"], [label], regions=[region]), str(region), references=True)
              for label, region in [(0, 10940), (1, 10941)]]
    candidates = ul._deduplicate(frames)
    assert len(candidates) == 2
    assert candidates[ul.SOURCE_ID].is_unique


def test_one_observed_rule_changes_old_and_new_labels_and_records_agreement():
    onsets = ["2007-01-02", "2025-01-02"]
    candidates = _candidate_frame(onsets, [0, 0])
    columns = ["Unnamed: 0", "FlrOnset", "event_type", "sep_peak_2", "sep_fluence_2"]
    labels, audit, report = ul.relabel_uniform_candidates(candidates, flux_provider=_provider(onsets), metadata_columns=columns)
    assert labels.columns.tolist() == columns
    assert labels.event_type.tolist() == [1, 1]
    assert labels["Unnamed: 0"].tolist() == [0, 1]
    assert labels.sep_peak_2.tolist() == [8., 8.]
    assert labels.sep_fluence_2.isna().all()
    assert audit.original_event_type.tolist() == [0, 0]
    assert audit.label_comparison.tolist() == ["changed", "changed"]
    assert audit.uniform_row_index.tolist() == [0, 1]
    assert report["strict_label_coverage"] is True
    assert report["original_label_fallback"] is False
    assert {row["period"] for row in report["periods"]} == {"1998_2013", "2014_onward"}
    assert all(row["changed"] == 1 for row in report["periods"])


def test_missing_observations_do_not_fall_back_to_an_original_positive_or_negative():
    onset = "2007-01-02"
    for original in (0, 1):
        candidates = _candidate_frame([onset], [original])
        labels, audit, report = ul.relabel_uniform_candidates(
            candidates, flux_provider=_provider([onset], missing="2007-01-02T04:00:00Z"))
        assert labels.empty
        assert audit.event_type.isna().all()
        assert audit.original_event_type.tolist() == [original]
        assert audit.label_comparison.tolist() == ["unresolved_observed_label"]
        assert audit.status.tolist() == ["excluded_missing_label_flux"]
        assert report["periods"][0]["agreement_fraction"] is None


def test_same_competing_flare_rule_is_used_in_both_periods():
    onsets = ["2007-01-02T00:00:00", "2007-01-02T00:30:00", "2025-01-02T00:00:00", "2025-01-02T00:30:00"]
    candidates = _candidate_frame(onsets, [0, 0, 0, 0], ["C1.0", "M1.0", "C1.0", "M1.0"])
    # Peak fluxes are actual ranking inputs when present.
    candidates["Peak Flux"] = [1e-6, 1e-5, 1e-6, 1e-5]
    labels, audit, _ = ul.relabel_uniform_candidates(candidates, flux_provider=_provider([onsets[0], onsets[2]]))
    assert labels.event_type.tolist() == [1, 1]
    assert audit.status.tolist() == ["competing_flare_not_selected", "positive", "competing_flare_not_selected", "positive"]
    assert audit.loc[audit.status.eq("competing_flare_not_selected"), "event_type"].isna().all()
    assert audit.loc[audit.status.eq("competing_flare_not_selected"), "label_comparison"].eq("excluded_competing_flare").all()
    for _, group in audit.groupby("label_period"):
        assert group.competing_winner_id.nunique() == 1


def test_boundary_halo_can_win_without_becoming_an_exported_target(tmp_path):
    historical = _frame(["2008-01-01T00:00:00"], [1])

    def fetch(*args):
        frame = _frame(["2007-12-31T23:50:00", "2008-01-01T00:00:00"], classes=["M1.0", "C1.0"])
        frame["Peak Flux"] = [1e-5, 1e-6]
        return frame

    candidates, _ = ul.assemble_uniform_candidates(
        cache_dir=tmp_path, start_date="2008-01-01", end_date="2008-01-01",
        historical_metadata=historical, fetcher=fetch)
    assert candidates._in_requested_range.tolist() == [False, True]
    labels, audit, _ = ul.relabel_uniform_candidates(candidates, flux_provider=_provider(["2008-01-01T00:00:00"]))
    assert labels.empty
    assert len(audit) == 1
    assert audit.status.tolist() == ["competing_flare_not_selected"]


def test_source_ids_are_required_for_traceable_relabeling():
    with pytest.raises(ValueError, match="source identifiers"):
        ul.relabel_uniform_candidates(_frame(["2007-01-02"], [0]), flux_provider=_provider([]))


def _noaa_record(year=2008, *, month=3, day=25, start="1836", end="1913", peak="1856", major="M", tenths="17"):
    # NOAA's documented fixed-width output fields (one-based columns in docs).
    record = list(" " * 100)
    record[0:11] = "31777{:02d}{:02d}{:02d}".format(year % 100, month, day)
    for offset, value in [(13, start), (18, end), (23, peak), (28, "S13E78"),
                          (59, major), (61, tenths), (67, "GOES"), (72, "2.1E-02"), (80, "10989")]:
        record[offset:offset + len(value)] = value
    return "".join(record)


def test_official_noaa_fixed_width_fields_provide_actual_candidates_and_provenance():
    # This record is also present in the official annual 2008 report, line 33.
    text = "31777080325  1836 1913 1856 S13E781F                       M 17    GOES 2.1E-02 10989               "
    result = ul.parse_noaa_xrs_report(text + "\n\x1a", year=2008)
    row = result.iloc[0]
    assert row.FlrOnset == pd.Timestamp("2008-03-25T18:36:00Z")
    assert row.Flrmaxtime == pd.Timestamp("2008-03-25T18:56:00Z")
    assert row.Flrendtime == pd.Timestamp("2008-03-25T19:13:00Z")
    assert row.xrsclass == "M1.7"
    assert row["Peak Flux"] == pytest.approx(1.7e-5)
    assert row.Fluence == .021
    assert row.FlrLat == -13 and row.FlrLon == -78
    assert row.noaa_active_region == 10989
    assert result.attrs["annual_report"]["selected_C_M_X_records"] == 1
    assert result.attrs["annual_report"]["format_url"].endswith("xraydatareports.pro")


def test_real_1998_alternate_station_record_is_preserved():
    # Physical line 1440 of the official 1998 annual report, retained verbatim.
    record = "31403980901  0701 0722 0713 S23E38SF                       C 28    GOES 3.3E-03  8323"
    result = ul.parse_noaa_xrs_report(_noaa_record(year=1998) + "\n" + record, year=1998)
    row = result.iloc[1]
    assert row.FlrOnset == pd.Timestamp("1998-09-01T07:01:00Z")
    assert row.Flrmaxtime == pd.Timestamp("1998-09-01T07:13:00Z")
    assert row.Flrendtime == pd.Timestamp("1998-09-01T07:22:00Z")
    assert row.xrsclass == "C2.8" and row["Peak Flux"] == pytest.approx(2.8e-6)
    assert row._source_station_code == "403" and row._source_report_type == "31"
    assert row._source_record_line == 2
    assert result.attrs["annual_report"]["station_record_counts"] == {"777": 1, "403": 1}


@pytest.mark.parametrize("prefix,source", [("32403", "GOES"), ("31A03", "GOES"), ("31403", "TEST")])
def test_alternate_station_still_requires_xrs_type_and_goes_source(prefix, source):
    record = list(_noaa_record())
    record[:5] = prefix
    record[67:71] = source
    with pytest.raises(ul.CandidateCoverageError):
        ul.parse_noaa_xrs_report("".join(record), year=2008)


def test_noaa_times_roll_over_at_midnight_without_creating_negative_durations():
    result = ul.parse_noaa_xrs_report(_noaa_record(start="2355", end="0020", peak="0008"), year=2008)
    row = result.iloc[0]
    assert row.Flrmaxtime == pd.Timestamp("2008-03-26T00:08:00Z")
    assert row.Flrendtime == pd.Timestamp("2008-03-26T00:20:00Z")
    assert row.Duration == pytest.approx(25 / 60.)
    assert row["Rise Time"] == pytest.approx(13 / 60.)


def test_a_verified_annual_report_with_only_small_flares_is_distinct_from_missing_catalog_data():
    result = ul.parse_noaa_xrs_report(_noaa_record(major="B"), year=2008)
    assert result.empty
    assert result.attrs["annual_report"]["total_verified_records"] == 1
    assert result.attrs["annual_report"]["selected_C_M_X_records"] == 0
    for text in ("", "<html>not found</html>", _noaa_record(year=2009), _noaa_record(start="2399")):
        with pytest.raises(ul.CandidateCoverageError):
            ul.parse_noaa_xrs_report(text, year=2008)


def test_alternate_station_report_reuses_verified_cache(tmp_path):
    body = "31403980901  0701 0722 0713 S23E38SF                       C 28    GOES 3.3E-03  8323\n"
    calls = []
    def download(url):
        calls.append(url)
        return body.encode("ascii")
    first = ul.fetch_noaa_xrs_flares("1998-09-01", "1998-09-01", tmp_path, downloader=download)
    second = ul.fetch_noaa_xrs_flares("1998-09-01", "1998-09-01", tmp_path, downloader=download)
    assert len(calls) == 1 and len(second) == 1
    pd.testing.assert_frame_equal(first, second)
    assert second.attrs["source_records"][0]["station_record_counts"] == {"403": 1}


def test_noaa_cache_is_verified_reused_and_traced_by_sha256(tmp_path):
    calls = []
    body = _noaa_record().encode("ascii")

    def download(url):
        calls.append(url)
        return body

    first = ul.fetch_noaa_xrs_flares("2008-03-25", "2008-03-25", tmp_path, downloader=download)
    second = ul.fetch_noaa_xrs_flares("2008-03-25", "2008-03-25", tmp_path, downloader=download)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)
    provenance = second.attrs["source_records"][0]
    assert provenance["sha256"] == hashlib.sha256(body).hexdigest()
    assert provenance["total_verified_records"] == 1
    assert (tmp_path / "noaa_xrs" / "goes-xrs-report_2008.source.json").is_file()


def test_malformed_cached_noaa_content_is_refetched_and_never_accepted_as_zero_flares(tmp_path):
    root = tmp_path / "noaa_xrs"
    root.mkdir()
    (root / "goes-xrs-report_2008.txt").write_text("<html>temporary outage</html>")
    result = ul.fetch_noaa_xrs_flares("2008-03-25", "2008-03-25", tmp_path,
                                      downloader=lambda url: _noaa_record(), retries=1)
    assert len(result) == 1
    with pytest.raises(ul.CandidateCoverageError, match="unavailable for 2009"):
        ul.fetch_noaa_xrs_flares("2009-03-25", "2009-03-25", tmp_path,
                                  downloader=lambda url: "<html>not found</html>", retries=1)


def test_historical_default_uses_verified_noaa_records_instead_of_empty_hek(monkeypatch, tmp_path):
    frame = ul.parse_noaa_xrs_report(_noaa_record(), year=2008)
    frame.attrs["source_records"] = [frame.attrs.pop("annual_report")]

    def no_hek(*args):
        raise AssertionError("An empty pre-SDO HEK query cannot establish historical completeness")

    monkeypatch.setattr(ul, "fetch_noaa_xrs_flares", lambda *args: frame)
    monkeypatch.setattr(ul, "fetch_goes_flares", no_hek)
    candidates, report = ul.assemble_uniform_candidates(
        cache_dir=tmp_path, start_date="2008-01-01", end_date="2008-12-31",
        historical_metadata=_frame(["2007-01-02"], [0]), fetch_boundary_halos=False)
    assert len(candidates) == 1
    assert report["queries"][0]["source_records"][0]["year"] == 2008
    assert candidates.FlrOnset.dt.year.tolist() == [2008]


def test_empty_unverified_candidate_queries_cannot_certify_historical_year_coverage(tmp_path):
    with pytest.raises(ul.CandidateCoverageError, match="coverage remains unresolved"):
        ul.assemble_uniform_candidates(
            cache_dir=tmp_path, start_date="2008-01-01", end_date="2008-12-31",
            historical_metadata=_frame(["2007-01-02"], [0]),
            fetcher=lambda *args: _frame([]), fetch_boundary_halos=False)
