import base64
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from sep_dataset.historical_masks import _keys, anchor_digest
from sep_dataset.measurement_provenance import measurement_masks


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _audited_fixture(root):
    feature = "P4"
    metadata = pd.DataFrame({"FlrOnset": ["2013-01-01 00:00:00", "2013-01-02 00:00:00", "2025-01-01 00:00:00"],
                             "event_type": [0, 1, 1]})
    values = np.arange(3 * 288, dtype=float).reshape(3, 288) / 100 + 1
    columns = ["P4_{}".format(i) for i in range(288, 0, -1)]
    path = root / "1998_2025_MEMSEP_dataset_with_P4_filled.csv"
    pd.concat([metadata, pd.DataFrame(values, columns=columns)], axis=1).to_csv(path, index=False)
    quality = pd.DataFrame({"row_index": [0, 1, 2],
                            "point_status": ["UI" + "U" * 286, "U" * 287 + "E", "DHIEM" + "D" * 283],
                            "historical_raw_mask_applied": [True, True, False],
                            "historical_raw_missing_points": [1, 1, 0]})
    quality_path = root / "quality" / "P4_quality.csv"
    quality_path.parent.mkdir()
    quality.to_csv(quality_path, index=False)
    missing = np.zeros((2, 288), dtype=bool)
    missing[0, 1] = missing[1, -1] = True
    record = {"shape": [2, 288], "missing_bits": base64.b64encode(np.packbits(missing).tobytes()).decode(),
              "raw_file_sha256": "a" * 64, "observed_anchor_sha256_float32": anchor_digest(values[:2], missing)}
    bundle = {"keys": _keys(metadata.iloc[:2]).tolist(), "features": {feature: record}}
    bundle_path = root / "historical_raw_masks.json.gz"
    bundle_path.write_bytes(gzip.compress(json.dumps(bundle).encode()))
    bundle_sha = _sha(bundle_path)
    bundle_manifest = {"bundle_sha256": bundle_sha,
                       "features": {feature: {k: v for k, v in record.items() if k != "missing_bits"}}}
    (root / "historical_raw_masks.json.manifest.json").write_text(json.dumps(bundle_manifest))
    report = {"status": "passed", "bundle_sha256": bundle_sha,
              "features": {feature: {"observed_anchor_hash_verified": True,
                                     "original_raw_sha256": record["raw_file_sha256"],
                                     "availability_bundle_sha256": bundle_sha}}}
    (root / "historical_mask_report.json").write_text(json.dumps(report))
    manifest = {"workflow": "repaired_goes_feature_release_v1", "status": "complete_repaired_gap_free_derivative",
                "feature_files": [{"feature": feature, "filename": path.name,
                                   "sha256": _sha(path), "quality_sha256": _sha(quality_path)}],
                "audit_files_sha256": {name: _sha(root / name) for name in (
                    "historical_mask_report.json", "historical_raw_masks.json.gz",
                    "historical_raw_masks.json.manifest.json")}}
    (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    masks = np.array([list(s) for s in quality.point_status], dtype="U1")
    return metadata, values, quality, masks, path, quality_path


class MeasurementProvenanceTests(unittest.TestCase):
    def test_audited_anchors_are_measured_and_all_calculated_categories_remain_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, values, quality, masks, path, quality_path = _audited_fixture(root)
            before = {p: _sha(p) for p in root.rglob("*") if p.is_file()}
            effective, evidence = measurement_masks(root, "P4", metadata, values, quality, masks,
                                                        dataset_path=path, quality_path=quality_path)
            np.testing.assert_array_equal(effective == "O", masks == "U")
            np.testing.assert_array_equal(effective[masks != "U"], masks[masks != "U"])
            np.testing.assert_array_equal(evidence["verified_points_per_row"], [287, 287, 0])
            self.assertEqual(evidence["verified_inherited_measured_points"], 574)
            self.assertTrue((masks[:2] == "U").any())
            self.assertEqual(before, {p: _sha(p) for p in root.rglob("*") if p.is_file()})

    def test_external_unknown_values_are_not_silently_called_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, values, quality, masks, _, _ = _audited_fixture(root)
            (root / "dataset_manifest.json").unlink()
            effective, evidence = measurement_masks(root, "P4", metadata, values, quality, masks)
            np.testing.assert_array_equal(effective, masks)
            self.assertEqual(evidence["verified_inherited_measured_points"], 0)

    def test_changed_feature_or_quality_file_is_rejected(self):
        for target in ("feature", "quality"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                metadata, values, quality, masks, path, quality_path = _audited_fixture(root)
                changed = path if target == "feature" else quality_path
                with changed.open("a") as handle:
                    handle.write("\n")
                with self.assertRaisesRegex(ValueError, target + " checksum"):
                    measurement_masks(root, "P4", metadata, values, quality, masks)

    def test_raw_missing_point_cannot_be_promoted_even_with_a_new_quality_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, values, quality, masks, _, quality_path = _audited_fixture(root)
            quality.loc[0, "point_status"] = "U" * 288
            quality.to_csv(quality_path, index=False)
            manifest_path = root / "dataset_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["feature_files"][0]["quality_sha256"] = _sha(quality_path)
            manifest_path.write_text(json.dumps(manifest))
            masks[0] = "U"
            with self.assertRaisesRegex(ValueError, "missing or invalid"):
                measurement_masks(root, "P4", metadata, values, quality, masks)

    def test_missing_audit_and_false_row_evidence_are_rejected(self):
        for target in ("report", "row"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                metadata, values, quality, masks, _, _ = _audited_fixture(root)
                if target == "report":
                    (root / "historical_mask_report.json").unlink()
                else:
                    quality.loc[0, "historical_raw_mask_applied"] = False
                with self.assertRaisesRegex(ValueError, "checksum|raw-availability counts"):
                    measurement_masks(root, "P4", metadata, values, quality, masks)

    def test_paper_measured_only_summaries_use_verified_original_measurements(self):
        from sep_dataset.paper_figures import load_feature
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, _, path, quality_path = _audited_fixture(root)
            _, _, native, summary, counts = load_feature(path, quality_path, "P4")
            np.testing.assert_array_equal(counts["O"], [287, 287, 0])
            np.testing.assert_array_equal(counts["U"], [0, 0, 0])
            self.assertTrue(np.isfinite(summary.native_mean.iloc[:2]).all())
            self.assertTrue(np.isnan(native[2]).all())
            self.assertEqual(counts["D"][2], 284)


if __name__ == "__main__":
    unittest.main()
