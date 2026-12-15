"""Checks of the held-out test buildings in SeisFrame Studio (surrogate.attach_test), added 2026-11-29.

The test buildings are attached only after the one scoring of the test set (OPENED.json beside the test inventory,
status complete), never overlap a training or validation building, and their stored runs are the scored records.
Temporary inventories are written to a temporary folder; the real test inventory is only read.

    python -X utf8 -B -m unittest discover -s tests -v        (from the SeisFrame Studio folder)
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from seisframe_studio import paths, recorded                  # noqa: E402
from seisframe_studio.surrogate import (Inventory, SurrogateError, TEST_SCHEMA, attach_test,  # noqa: E402
                                        load_inventory_of)


def small_inventory():
    data = {"samples": [{"design_id": "a", "run_id": "r1", "split": "train"},
                        {"design_id": "b", "run_id": "r1", "split": "validation"}]}
    return Inventory(Path("inventory.json"), "0" * 64, data, frozenset({"a"}), frozenset({"b"}))


def write_test(folder, samples, status="complete", opened=True):
    path = Path(folder) / "test_inventory.json"
    path.write_text(json.dumps({"schema": TEST_SCHEMA, "samples": samples}), encoding="utf-8")
    if opened:
        (Path(folder) / "OPENED.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    return path


class AttachTest(unittest.TestCase):
    def test_attached_after_the_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_test(folder, [{"design_id": "t", "run_id": "r1", "split": "test"}])
            inventory = attach_test(small_inventory(), path)
        self.assertEqual(inventory.split_of("t"), "test")
        self.assertEqual(inventory.require_allowed("t"), "test")
        self.assertEqual(inventory.allowed, frozenset({"a", "b", "t"}))
        self.assertEqual([e["run_id"] for e in inventory.samples("t")], ["r1"])
        self.assertEqual(len(inventory.samples()), 3)
        self.assertIn("_test_", inventory.catalog_key)

    def test_not_attached_before_the_scoring(self):
        for kwargs in ({"opened": False}, {"status": "running"}):
            with tempfile.TemporaryDirectory() as folder:
                path = write_test(folder, [{"design_id": "t", "run_id": "r1", "split": "test"}], **kwargs)
                inventory = attach_test(small_inventory(), path)
            self.assertEqual(inventory.test_designs, frozenset())
            self.assertEqual(inventory.catalog_key, "0" * 12)
            with self.assertRaises(SurrogateError):
                inventory.require_allowed("t")

    def test_a_test_building_in_training_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_test(folder, [{"design_id": "a", "run_id": "r9", "split": "test"}])
            with self.assertRaises(SurrogateError):
                attach_test(small_inventory(), path)

    def test_an_entry_of_another_split_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_test(folder, [{"design_id": "t", "run_id": "r1", "split": "validation"}])
            with self.assertRaises(SurrogateError):
                attach_test(small_inventory(), path)


class RealTestInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (paths.TEST_INVENTORY.exists() and paths.TEST_INVENTORY.with_name("OPENED.json").exists()):
            raise unittest.SkipTest("the test set has not been scored on this computer")
        cls.inventory = load_inventory_of()

    def test_64_buildings_319_records_none_in_training_or_validation(self):
        inv = self.inventory
        self.assertEqual(len(inv.test_designs), 64)
        self.assertEqual(len(inv.test_samples), 319)
        self.assertFalse(inv.test_designs & (inv.train_designs | inv.validation_designs))

    def test_left_out_records_are_not_offered(self):
        """The near-collapse record and the failed analyses the scoring left out have no stored case here."""
        data = json.loads(paths.TEST_INVENTORY.read_text(encoding="utf-8"))
        left_out = {(r["design_id"], r["run_id"]) for r in data.get("near_collapse_removed_records", [])}
        near = json.loads(paths.TEST_INVENTORY.with_name("near_collapse_removed.json").read_text(encoding="utf-8"))
        left_out |= {(r["design_id"], r["run_id"]) for r in near["data"]}
        left_out |= {tuple(r["job_id"].split("__")) for r in data["excluded"]}
        offered = {(e["design_id"], e["run_id"]) for e in self.inventory.test_samples}
        self.assertEqual(len(left_out), 4)
        self.assertFalse(left_out & offered)

    def test_cases_of_a_test_building(self):
        design = "sfp1000b_case_0699_o0001"
        cases = recorded.cases(self.inventory, design)
        self.assertTrue(cases)
        self.assertEqual({c["split"] for c in cases}, {"test"})
        self.assertIn("c1_peer22", {c["run_id"] for c in cases})


if __name__ == "__main__":
    unittest.main()
