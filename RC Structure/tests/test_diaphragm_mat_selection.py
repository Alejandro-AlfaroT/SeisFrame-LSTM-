"""The slab mats are selected for the diaphragm in-plane flexure and interface-transfer rows that check them
(2026-11-08). No solve."""
import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from Design import SMRF_Conventional_Floor as floor  # noqa: E402
from Design.SMRF_Slab_Reinforcement import design_slab_reinforcement, evaluate_slab_reinforcement  # noqa: E402
from test_smrf_slab_reinforcement import evidence, inputs  # noqa: E402


def requirement(fpx_kip, flange_in=24.0):
    # A 100 x 75 ft plan, the 8 in, 4 ksi fixture slab, Grade 60 mats, gravity share 0.9.
    return {"version": floor.DIAPHRAGM_REQUIREMENT_VERSION, "fpx_kip": fpx_kip, "plan_in": {"x": 1200.0, "y": 900.0},
            "thickness_in": 8.0, "slab_fc_ksi": 4.0, "fy_ksi": 60.0, "gravity_ratio": 0.9,
            "edge_flange_in": {"x": flange_in, "y": flange_in}}


def design(fpx_kip=None, flange_in=24.0, **policy):
    if fpx_kip is not None:
        policy["diaphragm"] = requirement(fpx_kip, flange_in)
    return design_slab_reinforcement(inputs(), evidence(), policy=policy or None)


def rows_met(layout, req):
    for axis in ("x", "y"):
        mat = floor.diaphragm_mat_capacity(layout, axis, req)
        if (mat["flexure"]["demand_kip"] > mat["flexure"]["capacity_kip"]
                or mat["transfer"]["demand_kip_per_in"] > mat["transfer"]["capacity_kip_per_in"]):
            return False
    return True


def steel(layout):
    return sum(layer["area_in2_per_ft"] for layer in layout["layers"].values())


class MatCapacity(unittest.TestCase):
    def test_the_rows_numbers_match_a_hand_calculation(self):
        layout = design()["layout"]
        req = requirement(600.0)
        mat = floor.diaphragm_mat_capacity(layout, "x", req)
        layers = [layout["layers"]["x_top"], layout["layers"]["x_bottom"]]
        per_ft = sum(layer["area_in2_per_ft"] for layer in layers)
        reserve = max(0.0, min(1.0 - 0.9 * layer["demand_envelope"]["mu_kip_in_per_ft"]
                               / layer["flexure"]["phi_mn_kip_in_per_ft"] for layer in layers))
        moment = 600.0 * 1200.0 / 8.0                                   # the diaphragm spans along x
        width = 900.0 / 4.0 - 24.0                                      # within h/4 of the edge, outside the flange
        force = floor.PHI_TENSION * 60.0 * (per_ft / 12.0) * width * reserve
        lever = 900.0 - (24.0 + width / 2.0) - (force / (0.85 * 4.0 * 8.0)) / 2.0
        self.assertAlmostEqual(mat["flexure"]["mu_kip_in"], moment)
        self.assertAlmostEqual(mat["flexure"]["mat_width_in"], width)
        self.assertAlmostEqual(mat["flexure"]["mat_reserve"], reserve)
        self.assertAlmostEqual(mat["flexure"]["capacity_kip"], force)
        self.assertAlmostEqual(mat["flexure"]["demand_kip"], moment / lever)
        avf = (per_ft / 12.0) * reserve
        transfer = floor.PHI_DIAPHRAGM_SHEAR * min(floor.SHEAR_FRICTION_MU * avf * 60.0, min(0.8, 0.48 + 0.32, 1.6) * 8.0)
        self.assertAlmostEqual(mat["transfer"]["demand_kip_per_in"], 300.0 / 900.0)
        self.assertAlmostEqual(mat["transfer"]["capacity_kip_per_in"], transfer)
        self.assertEqual(mat["transfer"]["force_along"], "y")


class Selection(unittest.TestCase):
    def test_without_a_requirement_the_policy_and_record_are_as_before(self):
        plain = design()
        self.assertEqual(design_slab_reinforcement(inputs(), evidence(), policy={}), plain)
        self.assertEqual(design_slab_reinforcement(inputs(), evidence(), policy={"diaphragm": None}), plain)
        self.assertNotIn("diaphragm", plain["inputs"]["policy"])
        self.assertNotIn("diaphragm_selection", plain)
        self.assertTrue(all("diaphragm" not in trial for trial in plain["trial_history"]))

    def test_a_met_requirement_keeps_the_strip_layout(self):
        plain, record = design(), design(100.0)
        self.assertEqual(record["layout"], plain["layout"])
        selection = record["diaphragm_selection"]
        self.assertTrue(selection["met"])
        self.assertIsNone(selection["reason"])
        self.assertEqual({axis: item["steps"] for axis, item in selection["axes"].items()}, {"x": [], "y": []})

    def test_failing_rows_tighten_the_governing_mats_within_the_selection_checks(self):
        plain, record = design(), design(600.0)
        self.assertFalse(rows_met(plain["layout"], requirement(600.0)))
        self.assertTrue(record["diaphragm_selection"]["met"])
        self.assertTrue(rows_met(record["layout"], requirement(600.0)))
        self.assertTrue(record["strip_screen_passed"])                     # every strip check still passes
        for key, layer in record["layout"]["layers"].items():
            self.assertLessEqual(layer["spacing_in"], plain["layout"]["layers"][key]["spacing_in"])
            self.assertIn(layer["spacing_in"], range(3, 13))
        steps = record["diaphragm_selection"]["axes"]["x"]["steps"]
        self.assertTrue(steps)
        for step in steps:
            self.assertLess(step["to_spacing_in"], step["from_spacing_in"])

    def test_the_least_steel_bar_size_that_meets_the_rows_is_chosen(self):
        record = design(2000.0)
        self.assertTrue(record["diaphragm_selection"]["met"])
        by_bar = {bar: design(2000.0, bar_sizes=[bar]) for bar in (4, 5, 6)}
        met = {bar: steel(r["layout"]) for bar, r in by_bar.items() if r["diaphragm_selection"]["met"]}
        self.assertEqual(record["layout"]["bar_size"], min(met, key=lambda bar: (met[bar], bar)))

    def test_an_unmet_requirement_keeps_the_strip_layout_and_states_why(self):
        # A 220 in edge flange leaves 5 in of mat inside h/4: both x faces reach the end of the catalog.
        plain, record = design(), design(600.0, flange_in=220.0)
        selection = record["diaphragm_selection"]
        self.assertFalse(selection["met"])
        self.assertEqual(record["layout"], plain["layout"])               # no steel is added that does not meet the rows
        cause = selection["causes"]["x"]
        self.assertEqual(cause["failing_rows"], ["in_plane_flexure"])
        self.assertIsNone(cause["steel_independent_limit"])
        self.assertEqual({face: stop["blocked_by"] for face, stop in cause["stops"].items()},
                         {"top": "catalog_end", "bottom": "catalog_end"})
        self.assertNotIn("y", selection["causes"])                         # the y rows are met
        self.assertIn("x (in_plane_flexure)", selection["reason"])
        self.assertIn("catalog_end", selection["reason"])

    def test_a_row_steel_cannot_raise_stops_at_once_with_its_cause(self):
        # A 225 in flange leaves no mat inside h/4 along x: no spacing step is taken and the cause says why.
        record = design(600.0, flange_in=225.0)
        selection = record["diaphragm_selection"]
        self.assertFalse(selection["met"])
        self.assertEqual(selection["axes"]["x"]["steps"], [])
        self.assertIn("no slab mat lies within h/4", selection["causes"]["x"]["steel_independent_limit"])
        self.assertIn("not the slab steel", selection["reason"])

    def test_a_transfer_at_the_concrete_limit_names_it(self):
        # Fpx 9000 kip: the x transfer demand (5.0 kip/in) exceeds the 22.9.4.4 concrete term (0.6 x 0.8 x 8 = 3.84).
        record = design(9000.0)
        cause = record["diaphragm_selection"]["causes"]["x"]
        self.assertIn("22.9.4.4", cause["steel_independent_limit"])
        self.assertEqual(record["layout"], design()["layout"])

    def test_a_malformed_requirement_selects_nothing(self):
        bad = requirement(600.0)
        bad.pop("gravity_ratio")
        for value in (bad, {**requirement(600.0), "extra": 1}, {**requirement(600.0), "fpx_kip": -1.0}):
            record = design_slab_reinforcement(inputs(), evidence(), policy={"diaphragm": value})
            self.assertIsNone(record["layout"])
            self.assertEqual(record["checks"][0]["status"], "not_evaluated")


class Replay(unittest.TestCase):
    def test_the_saved_selection_replays_from_its_own_policy(self):
        record = design(600.0)
        saved = json.loads(json.dumps(record, allow_nan=False))
        rows = evaluate_slab_reinforcement(saved)
        self.assertIn("slab_strip_saved_evidence", json.dumps(rows[0]))
        self.assertEqual(rows[0]["status"], "pass")
        tampered = copy.deepcopy(saved)
        tampered["layout"]["layers"]["x_top"]["spacing_in"] += 1.0
        self.assertEqual(evaluate_slab_reinforcement(tampered)[0]["status"], "fail")

    def test_a_record_without_a_requirement_replays_as_before(self):
        saved = json.loads(json.dumps(design(), allow_nan=False))
        self.assertEqual(evaluate_slab_reinforcement(saved)[0]["status"], "pass")


if __name__ == "__main__":
    unittest.main()
