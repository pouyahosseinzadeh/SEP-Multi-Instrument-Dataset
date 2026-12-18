#!/usr/bin/env python3
"""Build a data-linked SEPFLOW manuscript without downloading observations.

Author proofs can be generated before the full-period build. Production counts
and figures require a completed release with uniform observed-label audits.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
FEATURES = ("Xs", "Xl", "P3", "P4", "P5", "P6", "P7")
CATEGORIES = (("O", "Measured", "#2879aa"), ("D", "Estimated", "#19afbd"),
              ("I", "Interpolated", "#56a255"), ("E", "Edge-filled", "#c08447"))
AUDITS = ("uniform_metadata.csv", "uniform_label_audit.csv", "uniform_label_report.json",
          "uniform_candidate_report.json", "uniform_label_sources.json", "source_recovery_by_year.csv")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tex(value):
    translation = {"\\": r"\textbackslash{}", "_": r"\_", "&": r"\&", "%": r"\%",
                   "#": r"\#", "{": r"\{", "}": r"\}", "$": r"\$"}
    return "".join(translation.get(char, char) for char in str(value))


def macro(name, value):
    return "\\newcommand{\\" + name + "}{" + value + "}\n"


def _require_uniform(manifest):
    if (manifest.get("workflow") != "repaired_goes_feature_release_v1"
            or manifest.get("status") != "complete_repaired_gap_free_derivative"
            or not manifest.get("config", {}).get("uniform_labeling", {}).get("strict_coverage")):
        raise ValueError("The manuscript requires a completed full-period observed-label release. Run science-build and validate first; earlier selected releases cannot supply these counts.")
    if [entry["feature"] for entry in manifest["feature_files"]] != list(FEATURES):
        raise ValueError("Expected exactly Xs, Xl, P3, P4, P5, P6 and P7")


def calibration_table(output):
    evidence = REPO / "calibration" / "independent_validation"
    metrics = pd.read_csv(evidence / "independent_pooled_metrics.csv")
    rows = metrics.loc[metrics.regime.eq("quiet") & metrics.source_detector.eq("SGPS-X physical west")].set_index("feature")
    if set(rows.index) != set(FEATURES[2:]):
        raise ValueError("Independent quiet validation must report all five proton channels")
    quiet_days = int(rows.whole_days.min())
    lines = [r"\begin{table}[tbp]", r"\centering\small", r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"\textbf{Channel} & \textbf{Valid/planned} & \textbf{Coverage (\%)} & \textbf{Bias (\%)} & \textbf{MARE (\%)} & \textbf{MAE}\\", r"\midrule"]
    for feature in FEATURES[2:]:
        row = rows.loc[feature]
        lines.append(f"{feature} & {int(row.valid_pairs):,}/{int(row.requested_rows):,} & {100*row.coverage:.1f} & {100*row.median_relative_bias:.2f} & {100*row.median_absolute_relative_error:.2f} & {row.mae:.5f}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}",
        r"\caption{Independent quiet-condition comparisons of the frozen GOES-16 Level~1b bridge with simultaneous measured GOES-15 flux. " + str(quiet_days) + r" complete quiet days from the independent 2020 test plan are pooled. Bias is median relative bias. Absolute error uses protons cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$. Complete numerical records include measured-zero counts, daily results, RMSE and all $R^2$ values.}",
        r"\label{tab:calibration}", r"\end{table}"]
    (output / "calibration_table.tex").write_text("\n".join(lines) + "\n")
    supplementary = output / "supplementary"
    supplementary.mkdir(exist_ok=True)
    for path in evidence.glob("*"):
        if path.suffix in (".csv", ".json"):
            shutil.copy2(path, supplementary / path.name)
    # Keep the unadjusted comparisons and fit evidence as distinct records;
    # the active table never replaces unfavorable baseline results.
    for dirname in ("baseline_independent_validation", "repair_experiment"):
        directory = REPO / "calibration" / dirname
        if directory.is_dir():
            target = supplementary / dirname
            target.mkdir(exist_ok=True)
            for path in directory.rglob("*"):
                if path.is_file() and path.suffix in (".csv", ".json"):
                    relative = path.relative_to(directory)
                    (target / relative).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target / relative)
    for name in ("seven_feature_validation_summary.csv", "goes15_reference_validation_v2.csv", "reference_post_event_validation_v2.csv"):
        shutil.copy2(REPO / "calibration" / name, supplementary / name)
    bank = REPO / "calibration" / "proton_calibration_bank.json"
    report = json.loads((evidence / "independent_validation_manifest.json").read_text())
    if sha256(bank) != report["bank_sha256"]:
        raise ValueError("Active calibration evidence does not match the active bank")
    shutil.copy2(bank, supplementary / bank.name)
    baseline_bank = REPO / "calibration" / "baseline_proton_calibration_bank.json"
    if baseline_bank.is_file():
        shutil.copy2(baseline_bank, supplementary / baseline_bank.name)
    return report


def simple_table(path, columns, rows, caption, label, alignment=None):
    alignment = alignment or "l" + "r" * (len(columns) - 1)
    lines = [r"\begin{table}[tbp]", r"\centering\small", r"\renewcommand{\arraystretch}{1.15}",
             "\\begin{tabular}{" + alignment + "}", r"\toprule",
             " & ".join("\\textbf{" + col + "}" for col in columns) + r"\\", r"\midrule"]
    lines += [" & ".join(row) + r"\\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", "\\caption{" + caption + "}",
              "\\label{" + label + "}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n")


def _plots(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    (output / "figures").mkdir(exist_ok=True)
    return plt


def release_content(dataset, output, manifest, archive_doi=None):
    by_feature = {entry["feature"]: entry for entry in manifest["feature_files"]}
    entry = by_feature["Xl"]
    metadata = pd.read_csv(dataset / entry["filename"], usecols=manifest["metadata_columns"], float_precision="round_trip", low_memory=False)
    onsets = pd.to_datetime(metadata.FlrOnset, utc=True, format="mixed")
    rows = len(metadata)
    sep = metadata.event_type.eq(1)
    nsep = metadata.event_type.eq(0)
    if rows != manifest["total_rows_per_feature"] or not (sep | nsep).all():
        raise ValueError("Manuscript metadata counts/labels disagree with the release")
    num = lambda value: f"{int(value):,}"
    counts = []
    for name, mask in (("1998--2013", onsets.dt.year.le(2013)), ("2014--2025", onsets.dt.year.ge(2014)), ("Total", np.ones(rows, dtype=bool))):
        total = int(mask.sum())
        positives = int((sep & mask).sum())
        counts.append([name, num(positives), num((nsep & mask).sum()), num(total), f"{100*positives/total:.2f}" if total else "--"])
    simple_table(output / "sample_counts_table.tex", ["Period", "SEP", "NSEP", "Total", r"SEP (\%)"], counts,
        "Retained flare samples after the common full-period observed-label procedure and shared quality/overlap selection. Periods describe observation eras, not different labeling algorithms.", "tab:counts")
    energy = []
    for band, index, threshold in ((5, 1, 5), (10, 2, 10), (30, 3, 5), (60, 4, 5), (100, 5, 5)):
        field = "sep_peak_" + str(index)
        peaks = pd.to_numeric(metadata[field], errors="coerce")
        energy.append([f"$>{band}$ MeV", r"\texttt{" + tex(field) + "}", f"{threshold} pfu", num((sep & peaks.ge(threshold)).sum())])
    simple_table(output / "energy_selection_table.tex", ["Integral energy", "Peak field", "Minimum peak", "SEP samples"], energy,
        "Energy-specific SEP selections require the binary SEP label and the indicated finite integral peak. Selections can overlap; all comparisons use the same " + num(nsep.sum()) + " retained NSEP controls.", "tab:energy", "lllr")
    annual = pd.crosstab(onsets.dt.year, metadata.event_type).reindex(range(1998, 2026), fill_value=0).reindex(columns=[0, 1], fill_value=0)
    annual.columns = ["NSEP", "SEP"]
    annual.to_csv(output / "annual_sample_counts.csv", index_label="year")
    recovery = pd.read_csv(dataset / "source_recovery_by_year.csv", low_memory=False)
    recovery.to_csv(output / "supplementary" / "source_recovery_by_year.csv", index=False)
    candidates = json.loads((dataset / "uniform_candidate_report.json").read_text())
    audit = pd.read_csv(dataset / "uniform_label_audit.csv", low_memory=False)
    label_report = json.loads((dataset / "uniform_label_report.json").read_text())
    table = []
    candidate_counts = candidates["candidate_counts_by_year"]
    audit_dates = pd.to_datetime(audit.FlrOnset, utc=True, format="mixed")
    for year in range(2005, 2010):
        subset = audit.loc[audit_dates.dt.year.eq(year)]
        table.append([str(year), num(candidate_counts.get(str(year), candidate_counts.get(year, 0))),
                      num(subset.uniform_row_index.notna().sum()), num(annual.loc[year, "SEP"]), num(annual.loc[year, "NSEP"])])
    simple_table(output / "coverage_recovery_table.tex", ["Year", "Candidates", "Resolved labels", "Retained SEP", "Retained NSEP"], table,
        "Historical-year accounting. Candidate counts precede label observations and feature screening. Unresolved labels and remaining feature or overlap exclusions are documented separately; counts reflect measured support and the recorded selection rules.", "tab:recovery")
    plt = _plots(output)
    figure, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, constrained_layout=True)
    for ax, name, color in zip(axes, ["SEP", "NSEP"], ["#c94c4c", "#74869a"]):
        ax.bar(annual.index, annual[name], color=color, width=.8)
        ax.set_ylabel(name + " samples")
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[-1].set_xticks(range(1998, 2026, 2))
    axes[-1].tick_params(axis="x", rotation=45)
    axes[-1].set_xlabel("Flare year")
    figure.savefig(output / "figures" / "figure_03_annual_counts.pdf")
    plt.close(figure)
    quality_rows = []
    for feature in FEATURES:
        q = pd.read_csv(dataset / "quality" / (feature + "_quality.csv"), usecols=["point_status"], dtype=str)
        counter = Counter("".join(q.point_status))
        if len(q) != rows or sum(counter.values()) != rows*288 or set(counter) - set("ODIE"):
            raise ValueError("Manuscript requires verified O/D/I/E provenance: " + feature)
        quality_rows.append({"feature": feature, **{code: counter[code] for code, _, _ in CATEGORIES}})
    quality = pd.DataFrame(quality_rows).set_index("feature")
    quality.to_csv(output / "value_category_counts.csv")
    fractions = quality / (rows*288)
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    left = np.zeros(len(FEATURES))
    for code, title, color in CATEGORIES:
        ax.barh(FEATURES, fractions[code], left=left, label=title, color=color, height=.62)
        left += fractions[code].to_numpy()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction of time-series values")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=4, frameon=False)
    fig.savefig(output / "figures" / "figure_04_value_categories.pdf")
    plt.close(fig)
    eligible = sep & pd.to_numeric(metadata.sep_peak_4, errors="coerce").ge(5)
    cut_text = r"The SEP example has recorded $>60$~MeV integral peak flux of at least 5~pfu."
    if not eligible.any():
        eligible = sep
        cut_text = "The SEP example is selected using the binary association label without an additional energy cut."
    if not eligible.any() or not nsep.any():
        raise ValueError("At least one SEP and one NSEP sample are required for the paired example figure")
    def first_index(mask):
        preferred = mask & onsets.dt.year.ge(2014)
        valid = preferred if preferred.any() else mask
        return int(onsets.loc[valid].sort_values().index[0])
    examples = [first_index(eligible), first_index(nsep)]
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, constrained_layout=True)
    for feature, ax, units in zip(["Xl", "P4"], axes, [r"W m$^{-2}$", r"protons cm$^{-2}$ s$^{-1}$ sr$^{-1}$ MeV$^{-1}$"]):
        columns = [f"{feature}_{step}" for step in range(288, 0, -1)]
        values = pd.read_csv(dataset / by_feature[feature]["filename"], usecols=columns, float_precision="round_trip").iloc[examples]
        for row, label, color in zip(values.to_numpy(), ["SEP", "NSEP"], ["#c94c4c", "#74869a"]):
            ax.plot(np.arange(288, 0, -1)/12, row, label=label, color=color, lw=1.1)
        ax.set_ylabel(feature + " (" + units + ")")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False, ncol=2)
    axes[-1].set_xlim(24, 0)
    axes[-1].set_xlabel("Hours before aligned flare onset")
    fig.savefig(output / "figures" / "figure_02_examples.pdf")
    plt.close(fig)
    metadata.iloc[examples].to_csv(output / "example_samples.csv", index=False)
    total_bins = rows*288*7
    category_totals = quality.sum()
    summary = ("The release contains " + num(rows) + " flare samples: " + num(sep.sum()) + " SEP-associated and " + num(nsep.sum()) + " NSEP samples.")
    coverage_summary = ("The observed-label source population contains " + num(manifest["source_total_rows"]) + " resolved flare associations; shared feature, identity and overlap screening excludes " + num(manifest["excluded_rows"]) + " rows. Table~\\ref*{tab:counts} summarizes the retained samples. Annual coverage is shown in Fig.~\\ref*{fig:annual}, and the historical recovery interval is detailed in Table~\\ref*{tab:recovery}.")
    quality_summary = "The seven matrices contain " + num(total_bins) + " predictor values. " + "; ".join(title + " values account for " + num(category_totals[code]) + f" ({100*category_totals[code]/total_bins:.3f}\\%)" for code, title, _ in CATEGORIES) + ". Figure~\\ref*{fig:quality} gives per-feature fractions."
    periods = label_report.get("periods", [])
    agreement = []
    for period in periods:
        agreement.append(tex(period["period"]).replace("1998\\_2013", "1998--2013").replace("2014\\_onward", "2014 onward") + ": " + num(period["agreement"]) + " agreeing and " + num(period["changed"]) + " changed assignments among " + num(period["original_labels_comparable"]) + " comparable original labels")
    agreement_text = "Original-label comparisons report " + "; ".join(agreement) + ". Unresolved observations are recorded separately and are not assigned a negative label." if agreement else "The original-label agreement audit accompanies the release."
    doi = archive_doi or manifest.get("archive_doi")
    if doi:
        doi = str(doi)
        doi = doi[len("https://doi.org/"):] if doi.startswith("https://doi.org/") else doi
        if not re.fullmatch(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", doi):
            raise ValueError("Supply a valid DOI for this seven-feature release")
    archive = r"\href{https://doi.org/" + doi + "}{" + tex(doi) + "}" if doi else r"\textit{the permanent identifier to be assigned to the completed seven-feature deposit}"
    notice = "" if doi else r"\begin{center}\fbox{\parbox{0.9\textwidth}{\small Author proof: the data-linked counts and figures below are verified against the completed release. Insert its permanent repository identifier before submission.}}\end{center}"
    results = "\\newif\\ifreleaseverified\n\\releaseverifiedtrue\n"
    for name, value in [("AuthorBuildNotice", notice), ("ReleaseSummary", summary),
            ("ReleaseDataDescription", "Each feature CSV contains " + num(rows) + " rows and " + num(len(manifest["metadata_columns"])+288) + " columns: " + num(len(manifest["metadata_columns"])) + " shared metadata fields followed by 288 predictor values."),
            ("ReleaseCoverageSummary", coverage_summary), ("ReleaseLabelAgreement", agreement_text),
            ("ReleaseQualitySummary", quality_summary), ("ReleaseArchive", archive),
            ("ExampleCaption", "Xl and P4 for an SEP-associated flare on " + onsets.iloc[examples[0]].strftime("%d %B %Y at %H:%M UTC") + " and an NSEP flare on " + onsets.iloc[examples[1]].strftime("%d %B %Y at %H:%M UTC") + ". " + cut_text + " Traces retain their physical units. These deterministic examples illustrate file structure and are not selected as typical class behavior.")]:
        results += macro(name, value)
    (output / "release_results.tex").write_text(results)
    return {"rows_per_feature": rows, "SEP": int(sep.sum()), "NSEP": int(nsep.sum()), "archive_doi": doi,
            "source_manifest_sha256": sha256(dataset / "dataset_manifest.json"), "examples": examples}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="data/processed/goes_uniform_1998_2025")
    parser.add_argument("--outdir", default="reports/manuscript_goes_uniform_1998_2025")
    parser.add_argument("--archive-doi", help="Permanent identifier of this completed seven-feature release")
    parser.add_argument("--compile", action="store_true", help="Compile with installed tectonic or pdflatex")
    parser.add_argument("--proof", action="store_true", help="Create an author proof without data-linked counts or figures")
    args = parser.parse_args(argv)
    output = Path(args.outdir).resolve()
    dataset = Path(args.dataset_dir).resolve()
    if not args.proof and (dataset == output or dataset in output.parents):
        raise ValueError("Choose a manuscript output directory outside the immutable dataset")
    output.mkdir(parents=True, exist_ok=True)
    template = REPO / "manuscript"
    if output == template.resolve():
        raise ValueError("Choose a manuscript output directory separate from the source template")
    shutil.copy2(template / "SEPFLOW.tex", output / "SEPFLOW.tex")
    evidence = calibration_table(output)
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "author_proof": args.proof,
              "template_sha256": sha256(template / "SEPFLOW.tex"),
              "generator_sha256": sha256(Path(__file__)),
              "calibration_status": evidence["status"],
              "negative_r2_values_retained": True, "classification_results_included": False}
    if args.proof:
        shutil.copy2(template / "release_results.tex", output / "release_results.tex")
    else:
        manifest = json.loads((dataset / "dataset_manifest.json").read_text())
        _require_uniform(manifest)
        from sep_dataset.repaired_builder import validate_repaired_dataset
        validate_repaired_dataset(dataset)
        missing = [name for name in AUDITS if name not in manifest["audit_files_sha256"]]
        if missing:
            raise ValueError("Missing full-period manuscript audits: " + str(missing))
        if sha256(dataset / "calibration_bank.json") != evidence["bank_sha256"]:
            raise ValueError("Independent evidence does not describe this release's calibration bank; supply matching evidence before constructing the manuscript")
        for name in AUDITS:
            shutil.copy2(dataset / name, output / "supplementary" / name)
        record.update(release_content(dataset, output, manifest, args.archive_doi))
    (output / "manuscript_build.json").write_text(json.dumps(record, indent=2) + "\n")
    if args.compile:
        if shutil.which("tectonic"):
            subprocess.run(["tectonic", "--keep-logs", "SEPFLOW.tex"], cwd=output, check=True)
        elif shutil.which("pdflatex"):
            for _ in range(2):
                subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "SEPFLOW.tex"], cwd=output, check=True)
        else:
            raise RuntimeError("LaTeX source and figures were created. Install tectonic or a TeX distribution, or upload this complete folder to Overleaf, to produce the PDF.")
    print("[DONE] Manuscript source, figures and complete validation records: " + str(output))
    if args.proof:
        print("[AUTHOR PROOF] Final full-period counts and annual figures await the completed dataset.")
    if evidence["status"] != "independent_validation_passed":
        print("[CALIBRATION] Independent evidence includes limitations; see the manuscript and supplementary records.")
    return record


if __name__ == "__main__":
    main()
