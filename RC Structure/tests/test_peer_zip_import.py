"""Exercise PEER imports with synthetic records and an isolated catalog."""

import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Ground_Motions import import_peer_zip as importer
from Loads import Ground_Motion as motions
import Structure_Parameters as sp


def peer_archive(path, rsn, filename=None, scale=1.0):
    # Each new PEER download numbers its first result 1, even for different RSNs.
    x = filename or f"RSN{rsn}_TEST_H000.AT2"
    y = f"RSN{rsn}_TEST_H090.AT2"
    row = ["1", "", str(rsn), "", str(scale)] + [""] * 14 + [x, y, ""]
    with ZipFile(path, "w") as archive:
        archive.writestr("_SearchResults.csv", "Result ID,Other fields\n" + ",".join(row))
        archive.writestr(x, "NPTS=3, DT=0.01 SEC\n0 0.1 -0.1\n")
        archive.writestr(y, "NPTS=3, DT=0.01 SEC\n0 -0.2 0.2\n")
    return path


class PeerImportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.catalog = self.root / "catalog"
        self.enterContext(patch.object(importer, "GROUND_MOTION_DIR", self.catalog))
        self.enterContext(patch.object(motions, "GROUND_MOTION_DIR", self.catalog))
        self.first = peer_archive(self.root / "first.zip", 12)

    def test_dry_run_leaves_no_catalog_even_on_failure(self):
        summary = importer.import_peer_zip(self.first, dry_run=True)
        self.assertTrue(summary["wrote_nothing"])
        self.assertEqual(summary["new_record_pairs"], 1)
        self.assertEqual(Path(summary["raw_dir"]), self.catalog / "raw")
        self.assertFalse(self.catalog.exists())
        with patch.object(importer, "read_peer_at2", side_effect=ValueError) as read:
            with self.assertRaises(ValueError):
                importer.import_peer_zip(self.first, dry_run=True)
        self.assertFalse(read.call_args.args[0].exists())
        self.assertFalse(self.catalog.exists())

    def test_merge_keeps_existing_pairs_and_offsets_new_ids(self):
        first = importer.import_peer_zip(self.first)
        manifest = Path(first["manifest_path"])
        sets = Path(first["record_sets_path"])
        original = manifest.read_bytes()
        second = peer_archive(self.root / "second.zip", 13)
        with self.assertRaises(RuntimeError):
            importer.import_peer_zip(second)
        preview = importer.import_peer_zip(self.first, merge=True, dry_run=True)
        self.assertEqual(preview["skipped_existing_rsns"], [12])
        self.assertEqual(preview["new_record_pairs"], 0)
        self.assertEqual(manifest.read_bytes(), original)

        merged = importer.import_peer_zip(second, merge=True)
        self.assertEqual(Path(merged["manifest_backup"]).read_bytes(), original)
        self.assertEqual(merged["total_manifest_rows"], 4)
        with manifest.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                for field in ("raw_file", "processed_file"):
                    self.assertFalse(Path(row[field]).is_absolute())
                    self.assertTrue((self.catalog / row[field]).is_file())
        pairs = motions.load_ground_motion_pairs(manifest_path=manifest, record_sets_path=sets)
        self.assertEqual([(key, x.record_id) for key, x, _ in pairs], [
            ("peer_result_id:1", "RSN12_TEST_H000"),
            ("peer_result_id:2", "RSN13_TEST_H000"),
        ])
        for _, x, y in pairs:
            np.testing.assert_allclose(x.acceleration, np.array([0, 0.1, -0.1]) * sp.G)
            np.testing.assert_allclose(y.acceleration, np.array([0, -0.2, 0.2]) * sp.G)

    def test_component_cannot_redirect_writes_outside_raw_directory(self):
        importer.import_peer_zip(self.first)
        report = self.catalog / "metadata" / "_SearchResults.csv"
        original = report.read_bytes()
        archive = peer_archive(self.root / "bad.zip", 14, "../bad.AT2")
        with self.assertRaisesRegex(ValueError, "without a path"):
            importer.import_peer_zip(archive, merge=True)
        self.assertFalse((self.catalog / "bad.AT2").exists())
        self.assertEqual(report.read_bytes(), original)

    def test_raw_and_processed_pairs_apply_the_selected_scale_once(self):
        archive = peer_archive(self.root / "scaled.zip", 15, scale=2.0)
        summary = importer.import_peer_zip(archive)
        manifest = Path(summary["manifest_path"])
        sets = Path(summary["record_sets_path"])
        for path in (manifest, sets):
            with path.open(newline="", encoding="utf-8") as stream:
                self.assertEqual([float(r["scale_factor"]) for r in csv.DictReader(stream)], [2.0, 2.0])
        for override, expected_scale in ((None, 2.0), (0.5, 0.5)):
            for processed in (True, False):
                with self.subTest(override=override, processed=processed):
                    _, x, y = motions.load_ground_motion_pair_by_result_id(
                        1, prefer_processed=processed, scale_factor=override,
                        manifest_path=manifest, record_sets_path=sets,
                    )
                    for record, peak in ((x, 0.1), (y, -0.2)):
                        expected = np.array([0, peak, -peak]) * sp.G
                        self.assertEqual(record.units, "in/sec^2" if processed else "g")
                        self.assertAlmostEqual(record.pga_g, abs(peak) * expected_scale)
                        np.testing.assert_allclose(
                            motions.to_in_per_sec2(record.scaled_acceleration, record.units),
                            expected * expected_scale,
                        )
