"""Recognize audited inherited measurements without modifying release files.

The original U code records incomplete source-processing history. In a
completed repaired release, the raw-availability audit also verifies the
nonmissing original measurement anchors. Those anchors count as measured in
analysis, while interpolation, channel-response estimates and unverified U
values remain separate. Checksummed release artifacts establish this link.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .compatible_baseline import FROZEN_FEATURES
from .historical_masks import _keys


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def measurement_masks(dataset_dir, feature, metadata, values, quality, masks,
                      *, dataset_path=None, quality_path=None):
    """Return effective analysis masks and evidence for verified U anchors.

    Values and source quality sidecars are never changed. External inputs
    without a completed repaired-release audit retain U. If a release claims
    verification but its evidence is inconsistent, analysis stops rather than
    labelling an unsupported point as measured.
    """
    root = Path(dataset_dir)
    result = np.array(masks, dtype="U1", copy=True)
    values = np.asarray(values, dtype=float)
    if result.shape != values.shape or result.shape != (len(metadata), 288) or len(quality) != len(metadata):
        raise ValueError("Measurement provenance requires aligned 288-point rows")
    counts = np.zeros(len(metadata), dtype=int)
    evidence = {"status": "no_verified_inherited_points", "verified_points_per_row": counts,
                "verified_inherited_measured_points": 0}
    if feature not in FROZEN_FEATURES or not np.any(result == "U"):
        return result, evidence
    manifest_path = root / "dataset_manifest.json"
    if not manifest_path.is_file():
        return result, evidence
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("status") != "complete_repaired_gap_free_derivative"
            or manifest.get("workflow") != "repaired_goes_feature_release_v1"):
        return result, evidence

    def require(condition, detail):
        if not condition:
            raise ValueError("Unverified inherited measurement provenance for {}: {}".format(feature, detail))

    entries = [entry for entry in manifest.get("feature_files", []) if entry.get("feature") == feature]
    require(len(entries) == 1, "feature manifest entry")
    entry = entries[0]
    dataset_path = Path(dataset_path) if dataset_path is not None else root / entry["filename"]
    quality_path = Path(quality_path) if quality_path is not None else root / "quality" / (feature + "_quality.csv")
    require(dataset_path.is_file() and _sha256(dataset_path) == entry.get("sha256"), "feature checksum")
    require(quality_path.is_file() and _sha256(quality_path) == entry.get("quality_sha256"), "quality checksum")

    audit_hashes = manifest.get("audit_files_sha256", {})
    names = ("historical_mask_report.json", "historical_raw_masks.json.gz",
             "historical_raw_masks.json.manifest.json")
    for name in names:
        path = root / name
        require(path.is_file() and _sha256(path) == audit_hashes.get(name), name + " checksum")
    report = json.loads((root / names[0]).read_text())
    bundle = json.loads(gzip.decompress((root / names[1]).read_bytes()))
    bundle_manifest = json.loads((root / names[2]).read_text())
    record = report.get("features", {}).get(feature, {})
    raw_record = bundle.get("features", {}).get(feature, {})
    bundle_sha = audit_hashes[names[1]]
    require(report.get("status") == "passed" and record.get("observed_anchor_hash_verified") is True,
            "original measurement anchor verification")
    require(report.get("bundle_sha256") == record.get("availability_bundle_sha256")
            == bundle_manifest.get("bundle_sha256") == bundle_sha, "availability bundle identity")
    require(record.get("original_raw_sha256") == raw_record.get("raw_file_sha256")
            and isinstance(record.get("original_raw_sha256"), str)
            and len(record["original_raw_sha256"]) == 64, "original measurement source identity")
    require({k: v for k, v in raw_record.items() if k != "missing_bits"}
            == bundle_manifest.get("features", {}).get(feature), "availability feature record")

    keys = bundle.get("keys", [])
    require(len(keys) == len(set(keys)) and raw_record.get("shape") == [len(keys), 288], "availability identities")
    packed = base64.b64decode(raw_record.get("missing_bits", ""), validate=True)
    require(len(packed) == len(keys) * 36, "availability mask size")
    source_missing = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).reshape(len(keys), 288).astype(bool)
    dates = pd.to_datetime(metadata["FlrOnset"], utc=True, format="mixed", errors="raise")
    inherited_rows = np.flatnonzero((dates < pd.Timestamp("2014-01-01", tz="UTC")).to_numpy()
                                & np.any(result == "U", axis=1))
    require(not np.any((result == "U")[dates.ge(pd.Timestamp("2014-01-01", tz="UTC")).to_numpy()]),
            "U-coded values outside the original measurement period")
    required = {"historical_raw_mask_applied", "historical_raw_missing_points"}
    require(required.issubset(quality), "per-row raw-availability evidence")
    lookup = {key: i for i, key in enumerate(keys)}
    current_keys = _keys(metadata.iloc[inherited_rows]).tolist()
    require(len(current_keys) == len(set(current_keys)) and all(key in lookup for key in current_keys),
            "retained historical measurement identities")
    matched = source_missing[[lookup[key] for key in current_keys]]
    applied = quality.iloc[inherited_rows]["historical_raw_mask_applied"].astype(str).str.lower().isin(["true", "1", "1.0"])
    missing_counts = pd.to_numeric(quality.iloc[inherited_rows]["historical_raw_missing_points"], errors="coerce").to_numpy()
    require(applied.all() and np.array_equal(missing_counts, matched.sum(axis=1)), "retained raw-availability counts")
    inherited = result[inherited_rows] == "U"
    finite = np.isfinite(values[inherited_rows]) & (values[inherited_rows] >= 0) & (values[inherited_rows] < 1e29)
    require(not np.any(inherited & (matched | ~finite)), "U point is missing or invalid in the original measurements")
    subset = result[inherited_rows].copy()
    subset[inherited] = "O"
    result[inherited_rows] = subset
    counts[inherited_rows] = inherited.sum(axis=1)
    evidence.update(status="verified_original_measurement_anchors", verified_inherited_measured_points=int(counts.sum()),
                    availability_bundle_sha256=bundle_sha, original_raw_sha256=record["original_raw_sha256"])
    return result, evidence
