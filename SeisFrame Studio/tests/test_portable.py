"""Checks of the path map that lets SeisFrame Studio run from a portable copy (paths.local, settings.json path_map),
added 2026-11-30.

The inventories keep the full paths of the computer that made the dataset and are read as stored (their SHA-256 is
the checkpoint's); only the paths taken from them are moved. A recorded case whose OpenSees history file is not in
the copy gives a reason instead of an error. Temporary files go to a temporary folder.

    python -X utf8 -B -m unittest discover -s tests -v        (from the SeisFrame Studio folder)
"""

import hashlib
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
from seisframe_studio.surrogate import TEST_SCHEMA, attach_test, load_inventory  # noqa: E402

RULES = [(r"C:\Users\someone\Documents\SeisFrame_Data", "data"),
         (r"C:\Users\someone\Documents\SeisFrame_Data\NTHA1000B_EXT1", "ext"),
         (r"C:\Repo", "."),
         (r"C:\Elsewhere", r"E:\moved")]


class PathMap(unittest.TestCase):
    def test_relative_target_is_taken_from_root(self):
        got = paths.local(r"C:\Users\someone\Documents\SeisFrame_Data\NTHA1000B\outputs\device_01\d1", RULES)
        self.assertEqual(got, paths.ROOT / "data" / "NTHA1000B" / "outputs" / "device_01" / "d1")

    def test_longest_rule_wins(self):
        got = paths.local(r"C:\Users\someone\Documents\SeisFrame_Data\NTHA1000B_EXT1\outputs\x", RULES)
        self.assertEqual(got, paths.ROOT / "ext" / "outputs" / "x")

    def test_letter_case_and_slashes_are_ignored(self):
        got = paths.local("c:/users/SOMEONE/documents/seisframe_data/a/b.json", RULES)
        self.assertEqual(got, paths.ROOT / "data" / "a" / "b.json")

    def test_whole_folder_names_only(self):
        text = r"C:\Users\someone\Documents\SeisFrame_DataX\a"
        self.assertEqual(paths.local(text, RULES), Path(text))

    def test_the_folder_itself_and_dot(self):
        self.assertEqual(paths.local(r"C:\Repo", RULES), paths.ROOT)
        self.assertEqual(paths.local(r"C:\Repo\research\x.json", RULES), paths.ROOT / "research" / "x.json")

    def test_absolute_target(self):
        self.assertEqual(paths.local(r"C:\Elsewhere\a\b", RULES), Path(r"E:\moved") / "a" / "b")

    def test_unmatched_and_empty_map(self):
        text = r"D:\other\file.json"
        self.assertEqual(paths.local(text, RULES), Path(text))
        self.assertEqual(paths.local(text, []), Path(text))

    def test_rooted(self):
        self.assertEqual(paths.rooted("data/x"), paths.ROOT / "data" / "x")
        self.assertEqual(paths.rooted(r"E:\x"), Path(r"E:\x"))


class InventoryPaths(unittest.TestCase):
    def setUp(self):
        self.saved = paths.PATH_MAP
        paths.PATH_MAP = RULES
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        paths.PATH_MAP = self.saved
        self.tmp.cleanup()

    def test_sample_folders_move_and_the_digest_is_of_the_stored_bytes(self):
        stored = {"train_designs": ["a"], "validation_designs": ["b"], "samples": [
            {"design_id": "a", "run_id": "r1", "split": "train",
             "design_folder": r"C:\Users\someone\Documents\SeisFrame_Data\NTHA1000B\outputs\device_01\a"}]}
        path = self.folder / "inventory.json"
        path.write_text(json.dumps(stored), encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        inventory = load_inventory(path, digest)
        self.assertEqual(inventory.sha256, digest)
        self.assertEqual(inventory.samples("a")[0]["design_folder"],
                         str(paths.ROOT / "data" / "NTHA1000B" / "outputs" / "device_01" / "a"))
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), stored)      # the file is unchanged

    def test_test_samples_move_too(self):
        path = self.folder / "inventory.json"
        path.write_text(json.dumps({"train_designs": ["a"], "validation_designs": [], "samples": []}), encoding="utf-8")
        inventory = load_inventory(path)
        test = self.folder / "test_inventory.json"
        test.write_text(json.dumps({"schema": TEST_SCHEMA, "samples": [
            {"design_id": "t", "run_id": "r1", "split": "test", "design_folder": r"C:\Repo\data\t"}]}), encoding="utf-8")
        (self.folder / "OPENED.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
        inventory = attach_test(inventory, test)
        self.assertEqual(inventory.samples("t")[0]["design_folder"], str(paths.ROOT / "data" / "t"))


class MissingHistory(unittest.TestCase):
    def test_a_recorded_case_without_its_history_file_gives_a_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "a"
            runs = folder / recorded.hs.RUNS_DIR
            runs.mkdir(parents=True)
            (runs / "r1.json").write_text(json.dumps({"ground_motion": {
                "record_x": "X", "record_y": "Y", "scale_factor": 1.5}}), encoding="utf-8")
            path = Path(tmp) / "inventory.json"
            path.write_text(json.dumps({"train_designs": ["a"], "validation_designs": [], "samples": [
                {"design_id": "a", "run_id": "r1", "split": "train", "event": "E", "rows": 11,
                 "design_folder": str(folder)}]}), encoding="utf-8")
            inventory = load_inventory(path)
            found, reason = recorded.find(inventory, {"design_id": "a"},
                                          {"motion": {"record_x": "X", "record_y": "Y", "scale_x": 1.5, "scale_y": 1.5}},
                                          {}, None)
            self.assertIsNone(found)
            self.assertIn("not on this computer", reason)


if __name__ == "__main__":
    unittest.main()
