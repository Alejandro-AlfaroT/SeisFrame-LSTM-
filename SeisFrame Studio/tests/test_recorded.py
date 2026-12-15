"""Checks of the OpenSees comparison (seisframe_studio.recorded and the opensees block of results.scene).

They read one stored run of a training building (sfp1000b_case_0413_o0030, run c2_peer151, 1002 steps); nothing is
analysed or written. A prediction equal to the stored run must be matched to it and score no error, and every
condition of the match must refuse a prediction that breaks it.

    python -X utf8 -B -m unittest discover -s tests -v        (from the SeisFrame Studio folder)
"""

import os
import sys
import unittest
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np                                            # noqa: E402

from seisframe_studio import recorded, results                # noqa: E402
from seisframe_studio.surrogate import load_inventory_of      # noqa: E402
from rc_hybrid_surrogate import hinge_sample as hs            # noqa: E402

DESIGN, RUN = "sfp1000b_case_0413_o0030", "c2_peer151"


class Recorded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventory = load_inventory_of()
        entry = next(e for e in cls.inventory.samples(DESIGN) if e["run_id"] == RUN)
        cls.design = hs.load_design(Path(entry["design_folder"]))
        cls.stored_run = hs.load_run(cls.design, RUN)
        ratio, plastic = hs.targets(cls.design, cls.stored_run)
        disp = np.nan_to_num(np.asarray(cls.stored_run.arrays["floor_disp_in"], dtype=float)[:, :, :2])   # the gravity row is blank
        elevation = cls.design.arrays["floor_elevation_in"]
        gm = cls.stored_run.meta["ground_motion"]
        cls.prediction = {"moment_ratio": ratio, "plastic": plastic,
                          "floor_drift": (100.0 * disp / elevation[None, :, None]).astype(np.float32),
                          "acc_x_in_s2": cls.stored_run.arrays["gm_acc_x_in_s2"], "acc_y_in_s2": cls.stored_run.arrays["gm_acc_y_in_s2"],
                          "dt_sec": float(gm["dt_sec"])}
        cls.run_meta = {"motion": {"record_x": gm["record_x"], "record_y": gm["record_y"], "scale_x": float(gm["scale_factor"]),
                                   "scale_y": float(gm.get("scale_factor_y", gm["scale_factor"]))}}
        cls.project = {"design_id": DESIGN}

    def find(self, project=None, run_meta=None, prediction=None):
        return recorded.find(self.inventory, project or self.project, run_meta or self.run_meta,
                             prediction or self.prediction, self.design)

    def test_cases_of_a_training_building(self):
        cases = recorded.cases(self.inventory, DESIGN)
        self.assertEqual(len(cases), len(self.inventory.samples(DESIGN)))
        self.assertIn(RUN, [c["run_id"] for c in cases])
        for c in cases:
            self.assertIn(c["split"], recorded.SPLITS)
            self.assertGreater(c["scale_x"], 0.0)

    def test_a_prediction_equal_to_the_record_scores_no_error(self):
        found, reason = self.find()
        self.assertIsNone(reason)
        self.assertEqual(found.entry["run_id"], RUN)
        block = results.scene(self.design, self.prediction, found)["opensees"]
        self.assertEqual(block["blank_steps"], 1)
        for c in block["errors"]["classes"]:
            if c["past_1_mrad"]:
                self.assertLess(c["plastic_nrmse_p90"], 1e-6, c["role"])
                self.assertGreater(c["plastic_r2_pooled"], 1 - 1e-9, c["role"])
            self.assertGreater(c["moment_r2_pooled"], 1 - 1e-9, c["role"])
            self.assertEqual(c["past_1_mrad"], c["past_1_mrad_predicted"], c["role"])
        for v in block["errors"]["roof_nrmse"]:
            self.assertLess(v, 1e-5)
        for v in block["errors"]["story_drift_r2"]:
            self.assertGreater(v, 1 - 1e-6)

    def test_every_condition_refuses(self):
        motion = dict(self.run_meta["motion"])
        motion["scale_x"] *= 1 + 1e-6
        self.assertIn("another scale", self.find(run_meta={"motion": motion})[1])
        self.assertIn("edited", self.find(project={"design_id": DESIGN + "__edited", "base_design_id": DESIGN,
                                                   "edits": {"tie": {"b_in": 20}}})[1])
        self.assertIn("typed", self.find(project={"design_id": "typed_x", "spec": {"stories": 4}})[1])
        changed = dict(self.prediction)
        changed["acc_x_in_s2"] = self.prediction["acc_x_in_s2"].copy()
        changed["acc_x_in_s2"][100] += 1e-3
        self.assertIn("bit-identical", self.find(prediction=changed)[1])
        shorter = dict(self.prediction)
        shorter["moment_ratio"] = self.prediction["moment_ratio"][:-1]
        self.assertIn("steps", self.find(prediction=shorter)[1])

    def test_error_measures(self):
        self.assertEqual(recorded.nrmse_peak([1.0, 2.0], [1.0, 2.0]), 0.0)
        self.assertAlmostEqual(recorded.nrmse_peak([0.0, 0.0], [0.0, 2.0]), np.sqrt(2.0) / 2.0)
        self.assertIsNone(recorded.nrmse_peak([1.0], [0.0]))
        self.assertAlmostEqual(recorded.r2([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)


if __name__ == "__main__":
    unittest.main()
