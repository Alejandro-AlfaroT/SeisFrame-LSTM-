"""Checks of SeisFrame Studio's core that need no OpenSees build (processor only, a few seconds).

    python -X utf8 -B -m unittest discover -s tests -v        (from the SeisFrame Studio folder)

The end-to-end check (a building rebuilt by the program gives the same inputs and prediction as its stored sample)
is seisframe_studio.acceptance; its reports are in acceptance/.
"""

import json
import os
import sys
import unittest
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np                                            # noqa: E402

from seisframe_studio import inference, paths, projects, ranges  # noqa: E402
from seisframe_studio.surrogate import SurrogateError, load, load_inventory_of  # noqa: E402


class ClockAndMotion(unittest.TestCase):
    def test_rows_rule(self):
        self.assertEqual(inference.clock_rows(3000, 0.01), 1501)
        self.assertEqual(inference.clock_rows(8903, 0.01), 4452)        # a stored validation run: 4452 rows
        self.assertEqual(inference.clock_rows(24000, 0.005), 6001)

    def test_shorter_component_is_zero_padded(self):
        x, y = inference.padded_pair([1.0, 2.0, 3.0], [4.0])
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_array_equal(y, [4.0, 0.0, 0.0])

    def test_padding_changes_the_last_interval(self):
        """Folding the unpadded pair would differ from the analysis's stored pair in the last interval."""
        rng = np.random.default_rng(1)
        ax, ay = rng.normal(size=400).astype(np.float32), rng.normal(size=397).astype(np.float32)
        folded, peak, rows = inference.motion_inputs(ax, ay, 0.01)
        self.assertEqual(folded.shape, (rows, 8))
        self.assertTrue(np.all(folded[0] == 0.0))
        np.testing.assert_allclose(peak, [np.abs(ax).max() / 386.088, np.abs(ay).max() / 386.088], rtol=1e-6)
        unpadded = inference.hs.fold_ground_motion(ax, ay, 0.01, rows, dtype=np.float64) / inference.hd.G_IN_S2
        differ = np.flatnonzero(np.any(unpadded.astype(np.float32) != folded, axis=1))
        self.assertTrue(differ.size > 0)
        self.assertGreaterEqual(differ.min(), rows - 3)        # only where the shorter component has ended


class Checkpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.best = load(paths.DEFAULT_CHECKPOINT, threads=1)

    def test_best_and_last_hold_the_same_selected_weights(self):
        last_path = paths.DEFAULT_CHECKPOINT.with_name("last.pt")
        if not last_path.exists():
            self.skipTest("no last.pt beside the default checkpoint")
        last = load(last_path, threads=1)
        self.assertEqual(self.best.weights_key, "model")
        self.assertEqual(last.weights_key, "best_model")
        a, b = self.best.model.state_dict(), last.model.state_dict()
        self.assertEqual(set(a), set(b))
        for key in a:
            self.assertTrue(np.array_equal(a[key].numpy(), b[key].numpy()), key)

    def test_sizes_come_from_the_checkpoint(self):
        self.assertEqual(self.best.model_config["spring_dim"], len(self.best.spring_inputs))
        self.assertEqual(tuple(self.best.blocks), ("base", "members", "modal"))
        self.assertGreater(len(self.best.inventory.train_designs), 0)

    def test_a_building_outside_the_inventory_is_refused(self):
        with self.assertRaises(SurrogateError):
            self.best.inventory.require_allowed("sfp1000b_case_9999_o0001")


class Ranges(unittest.TestCase):
    def test_outside_values_are_flagged(self):
        limits = {"geometry": {name: {"min": 1, "max": 2} for name, _, _ in ranges.GEOMETRY},
                  "sites": [{"sds": 1.0, "sd1": 0.6}], "members": {}, "motion": {"pga_g": [0.1, 2.0], "rows": [478, 15001],
                                                                               "scale": [0.28, 8.3]}}

        class Design:
            meta = {"geometry": {"NUM_BAY_X": 3, "NUM_BAY_Y": 2, "NUM_FLOOR": 2, "STORY_H": 24.0, "BAY_X": 24.0, "BAY_Y": 24.0},
                    "site": {"sds": 0.5, "sd1": 0.2}}
            arrays = {"modal_period_sec": np.zeros(12), "member_type": np.array([0]), "member_system": np.array([0])}
        found = {w["item"] for w in ranges.check_building(Design, limits, modal_slots=11)}
        self.assertIn("bays along X", found)
        self.assertIn("site SDS / SD1", found)
        self.assertIn("saved modes", found)
        self.assertNotIn("stories", found)
        motion = {w["item"] for w in ranges.check_motion([2.5, 0.3], 20000, 9.0, limits)}
        self.assertEqual(motion, {"peak ground acceleration X (g)", "record length (0.02 s steps)", "scale factor"})


class Edits(unittest.TestCase):
    """The Assign step's rules, on the ties of a real accepted design (its library description; no build)."""

    @classmethod
    def setUpClass(cls):
        from seisframe_studio import buildings
        cls.b = buildings
        cls.rows = buildings.library_tie_rows("sfp1000b_case_0037_o0001")

    def test_ties_of_a_three_story_building(self):
        self.assertEqual([r["tie"] for r in self.rows], ["s01_03__sfrs_column", "s01_03__sfrs_beam", "s01_03__gravity_column",
                                                         "s01_03__gravity_beam"])
        self.assertEqual(self.rows[1]["groups"], ["s01_03__beam_x__edge", "s01_03__beam_y__edge"])

    def test_unchanged_values_are_dropped_and_types_fixed(self):
        top = self.rows[1]["design"]["top_bars"]
        clean = self.b.normalise_edits({"s01_03__sfrs_beam": {"top_bars": str(top + 2), "bot_bars": self.rows[1]["design"]["bot_bars"]}}, self.rows)
        self.assertEqual(clean, {"s01_03__sfrs_beam": {"top_bars": top + 2}})

    def test_refusals(self):
        for edits in ({"s01_03__nothing": {"b_in": 20}}, {"s01_03__sfrs_beam": {"top_bars": 2.5}},
                      {"s01_03__sfrs_beam": {"bar_size": 12}}, {"s01_03__sfrs_beam": {"cover_in": 2}},
                      {"s01_03__sfrs_beam": {"stirrup_legs_by_direction": [2, 2]}},
                      {"s01_03__sfrs_beam": {"fc_ksi": 8.0}}):              # one beam grade per band: the gravity beams stay
            with self.assertRaises(ValueError, msg=str(edits)):
                self.b.normalise_edits(edits, self.rows)

    def test_one_beam_grade_per_band_when_both_change(self):
        clean = self.b.normalise_edits({"s01_03__sfrs_beam": {"fc_ksi": 8}, "s01_03__gravity_beam": {"fc_ksi": 8}}, self.rows)
        self.assertEqual({tie: f["fc_ksi"] for tie, f in clean.items()}, {"s01_03__sfrs_beam": 8.0, "s01_03__gravity_beam": 8.0})


class NewBuilding(unittest.TestCase):
    """Milestone 3's rules without a build: the typed geometry, the template choice, the full tie designs."""

    @classmethod
    def setUpClass(cls):
        from seisframe_studio import buildings, catalog
        cls.b = buildings
        cls.rows = catalog.load(load_inventory_of(paths.DEFAULT_CHECKPOINT))["buildings"]["rows"]

    def spec(self, **change):
        return {"bays_x": 4, "bays_y": 3, "stories": 5, "story_height_ft": 14, "bay_x_ft": 29.5, "bay_y_ft": 21.5,
                "site": "sdc_c", **change}

    def test_geometry_checks(self):
        self.assertEqual(self.b.check_spec(self.spec())["bay_x_ft"], 29.5)
        for bad in (self.spec(bays_x=2.5), self.spec(bay_x_ft=29.3), self.spec(site="sdc_z"), self.spec(stories=0)):
            with self.assertRaises(ValueError):
                self.b.check_spec(bad)

    def test_template_has_the_same_stories_and_is_a_training_building(self):
        for stories in (3, 5, 9):
            template = self.b.nearest_design(self.b.check_spec(self.spec(stories=stories)), self.rows)
            row = next(r for r in self.rows if r["design_id"] == template)
            self.assertEqual((row["stories"], row["split"]), (stories, "train"))
        with self.assertRaises(ValueError):
            self.b.nearest_design(self.b.check_spec(self.spec(stories=12)), self.rows)

    def test_full_tie_designs(self):
        template = self.b.nearest_design(self.b.check_spec(self.spec()), self.rows)
        reference = self.b.library_tie_rows(template)
        full = {r["tie"]: dict(r["design"]) for r in reference}
        self.assertEqual(set(self.b.typed_ties(full, reference)), set(full))
        missing = {tie: {k: v for k, v in d.items() if k != "h_in"} for tie, d in full.items()}
        with self.assertRaises(ValueError):
            self.b.typed_ties(missing, reference)
        with self.assertRaises(ValueError):
            self.b.typed_ties({k: v for k, v in list(full.items())[1:]}, reference)


class Projects(unittest.TestCase):
    def test_project_names_stay_inside_the_projects_folder(self):
        self.assertEqual(projects.project_folder("..\\..\\x").parent, paths.PROJECTS.resolve())
        self.assertEqual(projects.safe("a b/c"), "a_b_c")


if __name__ == "__main__":
    unittest.main()
