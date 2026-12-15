"""Hinge training samples from a built model (Data_Generation.Hinge_Sample_Export, 2026-11-12).

The grouped fixture frame (2 x 3 bays, four stories, two changed groups) is built on the frozen member spring
calibration, brought to its gravity state and analysed for its modes; the design part is read from that domain. Two
short biaxial pulses are then run: a weak one that keeps every spring elastic, and a strong one that yields hinges.

What is checked: the design part against the fixture's hand-written designs and geometry; the run part against the
analysis result; that every spring's stored moment is recomputed exactly from its stored rotation; and that the
springs' modal shares reproduce the elastic moment histories by modal superposition, which fixes their sign, their
participation factors and their units. These are checks of the export on a synthetic frame, not a calibration, and
they launch no screening analysis.
"""
import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                   # noqa: E402  (puts RC Structure on the path)
import Ground_Motion_Main as gm                                                # noqa: E402
import Structure_Parameters as sp                                              # noqa: E402
from Analysis import NTHA as ntha                                               # noqa: E402
from Data_Generation import Hinge_Sample as hs                                 # noqa: E402
from Data_Generation import Hinge_Sample_Export as export                      # noqa: E402
from Loads.Ground_Motion import GroundMotionRecord                             # noqa: E402
from Model import IMK_Materials as mm                                          # noqa: E402
from Model import IMK_Spring_Mapping as mapping                                # noqa: E402
from Model import Member_Groups as mg                                           # noqa: E402
from Model import Member_Properties as mp                                       # noqa: E402

DT, POINTS = 0.01, 240
MEMBERS = gf.hand_members()
COLUMNS = sum(1 for m in MEMBERS if m[1] == "column")
BEAMS = len(MEMBERS) - COLUMNS


def pulse(scale, phase=0.0):
    t = np.arange(POINTS) * DT
    return scale * np.sin(2.0 * np.pi * t / 0.5 + phase) * np.exp(-((t - 0.8) / 0.45) ** 2)


def analysed(scale_x, scale_y):
    """Design part, run part and what the comparison needs, for one pulse on a freshly built fixture."""
    with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION, IMK_MEMBER_SPRING_CALIBRATION=mapping.FROZEN_V2,
                  NTHA_HINGE_HISTORY_STRIDE=1):
        mg.install(gf.changed_state())
        _gravity, reference_modes, modes, _check, _tangent = gm.build_gravity_modal_state()
        design, design_meta = export.design_from_domain("fixture", modes)
        weights = [mp.floor_seismic_weight_kip(k) for k in range(1, gf.NZ + 1)]      # the model's own weight ledger
        record_x = GroundMotionRecord("PULSE_X", DT, pulse(scale_x), units="g")
        record_y = GroundMotionRecord("PULSE_Y", DT, pulse(scale_y, phase=0.7), units="g")
        results = ntha.run_ntha(record_x, record_y=record_y, modal_results=reference_modes, hinge_history_stride=1)
        kept = copy.deepcopy({k: results[k] for k in ("hinge_history_stride", "hinge_tag_order", "status", "rayleigh_a0",
                                                     "rayleigh_a1", "hinge_gravity_state")})
        run, run_meta = export.run_from_results(results, design, record_x, record_y, dt_sec=DT, event="pulse")
        return {"design": design, "design_meta": design_meta, "run": run, "run_meta": run_meta, "results": results,
                "kept": kept, "records": (record_x, record_y), "floor_weight": np.array(weights),
                "g": float(sp.G)}


def oscillator(acceleration, omega, damping, dt):
    """Relative displacement of a unit-mass oscillator under base acceleration (Newmark average acceleration)."""
    u = np.zeros(len(acceleration) + 1)
    v = a = 0.0
    k_eff = omega ** 2 + 2.0 * damping * omega * 2.0 / dt + 4.0 / dt ** 2
    for n, ground in enumerate(acceleration):
        rhs = -ground + (4.0 / dt ** 2) * u[n] + (4.0 / dt) * v + a + 2.0 * damping * omega * ((2.0 / dt) * u[n] + v)
        u[n + 1] = rhs / k_eff
        v_new = (2.0 / dt) * (u[n + 1] - u[n]) - v
        a = (4.0 / dt ** 2) * (u[n + 1] - u[n]) - (4.0 / dt) * v - a
        v = v_new
    return u


class DesignPart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = analysed(0.02, 0.015)
        cls.design, cls.meta = cls.case["design"], cls.case["design_meta"]

    def test_the_design_meets_the_format_and_is_written_and_read_back(self):
        with tempfile.TemporaryDirectory() as folder:
            written = hs.write_design(Path(folder) / "fixture", self.design, dict(self.meta))
            self.assertEqual(written["counts"]["springs"], 4 * COLUMNS + 2 * BEAMS)
            self.assertEqual(written["counts"]["members"], len(MEMBERS))
            self.assertEqual(written["counts"]["nodes"], (gf.NZ + 1) * (gf.NX + 1) * (gf.NY + 1) + gf.NZ)
            self.assertEqual(written["counts"]["floors"], gf.NZ)
            back, _ = hs.read_design(Path(folder) / "fixture")
            self.assertTrue(np.array_equal(back["spring_command"], self.design["spring_command"]))

    def test_only_the_beam_local_z_springs_are_dropped_and_they_are_zero(self):
        dropped = self.meta["dropped_springs"]
        self.assertEqual(dropped["count"], 2 * BEAMS)
        self.assertLess(dropped["largest_rotation_rad"], hs.DROPPED_ROTATION_LIMIT)
        self.assertTrue(np.all(hs.active_mask(self.design["spring_member_type"], self.design["spring_axis_direction"])))

    def test_members_carry_the_fixture_designs(self):
        d = self.design
        for row, (tag, kind, k, i, j) in enumerate(MEMBERS):
            hand = gf.hand_design(kind, k, i, j)
            self.assertEqual(int(d["member_tag"][row]), tag)
            self.assertEqual(hs.MEMBER_TYPES[int(d["member_type"][row])], kind)
            self.assertEqual((float(d["member_b_in"][row]), float(d["member_h_in"][row])), (hand.b_in, hand.h_in), tag)
            self.assertEqual((int(d["member_bar_size"][row]), int(d["member_top_bars"][row]), int(d["member_bot_bars"][row]),
                              int(d["member_side_bars"][row])), (hand.bar_size, hand.top_bars, hand.bot_bars, hand.side_bars))
            self.assertEqual(float(d["member_tie_spacing_in"][row]), hand.stirrup_spacing_in)
            self.assertEqual((int(d["member_level"][row]), int(d["member_grid_i"][row]), int(d["member_grid_j"][row])), (k, i, j))
        self.assertAlmostEqual(float(d["member_length_in"][0]), gf.STORY_H)
        beam = COLUMNS                                             # the first beam_x
        self.assertAlmostEqual(float(d["member_flange_width_in"][beam]), gf.hand_flange_width(*MEMBERS[beam][1:]), places=9)
        self.assertTrue(np.all(np.isnan(d["member_flange_width_in"][:COLUMNS])))

    def test_the_system_follows_the_location_class_without_a_record_and_the_record_with_one(self):
        self.assertEqual(self.meta["system_rule"], hs.LOCATION_SYSTEM_RULE)
        interior = [(0 < i < gf.NX and 0 < j < gf.NY) for _t, kind, _k, i, j in MEMBERS if kind == "column"]
        self.assertTrue(np.array_equal(self.design["member_system"][:COLUMNS] == hs.SYSTEMS.index("gravity"), interior))
        record = {"member_groups": {"assignments": {"members": [{"member_tag": 1, "system": "sfrs"}, {"member_tag": 2, "system": "gravity"}]}}}
        self.assertEqual(export.systems_from_record(record), {1: 0, 2: 1})

    def test_springs_carry_identity_the_installed_command_and_the_gravity_state(self):
        d = self.design
        first = np.flatnonzero(d["spring_member_tag"] == 1)
        self.assertEqual(d["spring_end_id"][first].tolist(), [1, 1, 2, 2])
        self.assertEqual(d["spring_axis_direction"][first].tolist(), [5, 6, 5, 6])
        ke, k0, kb = d["spring_command"][:, hs.KE], d["spring_k0"], d["spring_kb"]
        self.assertTrue(np.allclose(ke, 20.0 * k0, rtol=1e-12))
        self.assertTrue(np.allclose(kb, 1.05 * k0, rtol=1e-12))
        self.assertTrue(np.all(d["spring_command"][:, hs.COMMAND_FIELDS.index("fmax_fy_pos")] == 1.1))
        self.assertTrue(np.allclose(d["spring_gravity_moment_kip_in"], ke * d["spring_gravity_rotation_rad"], rtol=1e-9, atol=1e-9))
        ratio = np.abs(d["spring_gravity_moment_kip_in"]) / np.minimum(d["spring_command"][:, hs.FY_POS], d["spring_command"][:, hs.FY_NEG])
        self.assertLess(float(ratio.max()), 0.9)
        self.assertGreater(float(ratio.max()), 0.01)
        self.assertTrue(np.all(np.isfinite(d["spring_lambda"])) and np.all(d["spring_theta_p"] > 0))

    def test_nodes_and_floors(self):
        d = self.design
        kinds = np.bincount(d["node_kind"], minlength=3).tolist()
        per_level = (gf.NX + 1) * (gf.NY + 1)
        self.assertEqual(kinds, [per_level, gf.NZ * per_level, gf.NZ])
        last_joint = np.flatnonzero(d["node_kind"] == 1)[-1]
        self.assertTrue(np.allclose(d["node_xyz_in"][last_joint], [gf.NX * gf.BAY_X, gf.NY * gf.BAY_Y, gf.NZ * gf.STORY_H]))
        master = np.flatnonzero(d["node_kind"] == 2)[0]
        self.assertTrue(np.allclose(d["node_xyz_in"][master], [gf.NX * gf.BAY_X / 2, gf.NY * gf.BAY_Y / 2, gf.STORY_H]))
        self.assertTrue(np.array_equal(d["floor_elevation_in"], gf.STORY_H * np.arange(1, gf.NZ + 1)))
        # The weight of a floor is read from the masses on the model's nodes; the weight ledger says the same.
        self.assertTrue(np.allclose(d["floor_weight_kip"], self.case["floor_weight"], rtol=1e-9),
                        (d["floor_weight_kip"], self.case["floor_weight"]))
        self.assertTrue(np.all(d["floor_weight_kip"] > 400.0))
        self.assertTrue(np.array_equal(d["floor_master_node"], d["node_tag"][d["node_kind"] == 2]))

    def test_modes(self):
        d = self.design
        periods = d["modal_period_sec"]
        self.assertEqual(len(periods), 6)
        self.assertTrue(np.all(np.diff(periods) <= 1e-12) and periods[-1] > 0)
        self.assertEqual(d["spring_modal_share"].shape, (len(d["spring_material_tag"]), 6, 2))
        self.assertEqual(d["modal_floor_shape"].shape, (6, gf.NZ, 3))
        self.assertGreater(float(d["modal_mass_ratio"][:, 0].sum()), 0.8)       # six modes hold most of the X mass
        self.assertGreater(float(d["modal_mass_ratio"][:, 1].sum()), 0.8)
        self.assertTrue(np.all(np.isnan(d["modal_mass_ratio"][:, 2])))


class ElasticRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = analysed(0.02, 0.015)
        cls.design, cls.sample, cls.meta = cls.case["design"], cls.case["run"], cls.case["run_meta"]

    def test_the_run_meets_the_format(self):
        with tempfile.TemporaryDirectory() as folder:
            hs.write_design(Path(folder) / "fixture", self.design, dict(self.case["design_meta"]))
            written = hs.write_run(Path(folder) / "fixture", "pulse_weak", self.sample, self.meta)
            self.assertEqual(written["counts"]["rows"], POINTS // 2 + 1)
            self.assertEqual(written["counts"]["not_finite"], 0)
            self.assertEqual(hs.list_runs(Path(folder) / "fixture"), ["pulse_weak"])

    def test_status_thinning_and_the_applied_motion(self):
        analysis = self.meta["analysis"]
        self.assertTrue(analysis["completed"])
        self.assertEqual((analysis["steps_requested"], analysis["steps_completed"], analysis["subdivided_steps"]), (POINTS, POINTS, 0))
        self.assertEqual(self.meta["thinning"]["method"], "rows")
        self.assertAlmostEqual(self.meta["thinning"]["source_dt_sec"], DT)
        self.assertEqual(self.meta["ground_motion"]["event"], "pulse")
        self.assertTrue(np.allclose(self.sample["gm_acc_x_in_s2"], pulse(0.02) * self.case["g"], rtol=1e-6))
        self.assertEqual(self.sample["floor_disp_in"].shape, (POINTS // 2 + 1, gf.NZ, 3))
        self.assertTrue(np.all(np.isnan(self.sample["floor_disp_in"][:, :, 2])) and np.all(np.isnan(self.sample["floor_disp_in"][0])))
        self.assertTrue(np.all(np.isfinite(self.sample["floor_disp_in"][1:, :, :2])))
        self.assertTrue(np.all(np.isfinite(self.sample["base_shear_kip"][1:])))

    def test_nothing_yields_and_every_moment_follows_from_its_rotation(self):
        self.assertTrue(np.all(np.isnan(self.sample["first_yield_time_pos_sec"])) and np.all(np.isnan(self.sample["first_yield_time_neg_sec"])))
        rule = self.meta["rule_check"]
        self.assertEqual(rule["exact"], rule["checked"])
        self.assertEqual((rule["checked"], rule["passed"]), (len(self.design["spring_material_tag"]), True))
        ke = self.design["spring_command"][:, hs.KE]
        self.assertTrue(np.allclose(self.sample["moment_kip_in"], self.sample["rotation_rad"] * ke, rtol=2e-6, atol=1e-3))

    def test_row_0_is_the_gravity_state_of_the_design(self):
        self.assertTrue(np.array_equal(self.sample["moment_kip_in"][0], self.design["spring_gravity_moment_kip_in"].astype(np.float32)))
        self.assertTrue(np.array_equal(self.sample["rotation_rad"][0], self.design["spring_gravity_rotation_rad"].astype(np.float32)))

    def test_modal_shares_reproduce_the_elastic_moments_by_modal_superposition(self):
        d, kept = self.design, self.case["kept"]
        omega = 2.0 * np.pi / d["modal_period_sec"]
        damping = kept["rayleigh_a0"] / (2.0 * omega) + kept["rayleigh_a1"] * omega / 2.0
        ground = [pulse(0.02) * self.case["g"], pulse(0.015, phase=0.7) * self.case["g"]]
        predicted = np.zeros((POINTS + 1, len(d["spring_material_tag"])))
        for mode in range(len(omega)):
            for direction in range(2):
                response = oscillator(ground[direction], omega[mode], damping[mode], DT)
                predicted += np.outer(response, d["spring_modal_share"][:, mode, direction])
        measured = self.sample["moment_kip_in"].astype(float) - d["spring_gravity_moment_kip_in"]
        predicted = predicted[::2]
        residual = ((measured - predicted) ** 2).sum(axis=0)
        total = (measured ** 2).sum(axis=0)
        r2 = 1.0 - residual / total
        correlation = np.array([np.corrcoef(measured[:, s], predicted[:, s])[0, 1] for s in range(measured.shape[1])])
        # Six modes of a four-story frame, damping taken from the reference modes: close, not exact (measured on
        # this fixture: R2 0.92 at the worst spring, 0.976 at the median). A wrong sign, participation factor or unit
        # would give no agreement at all.
        self.assertGreater(float(np.median(r2)), 0.95, np.percentile(r2, [0, 10, 50, 90]))
        self.assertGreater(float(r2.min()), 0.85, np.percentile(r2, [0, 10, 50, 90]))
        self.assertGreater(float(correlation.min()), 0.9)                # no spring has the opposite sign

    def test_refusals(self):
        results = dict(self.case["results"], **self.case["kept"])
        records = self.case["records"]
        coarse = dict(results, hinge_history_stride=8)
        with self.assertRaises(hs.SampleError):
            export.run_from_results(coarse, self.design, *records, dt_sec=DT, check_rule=False)
        other = dict(self.design, spring_gravity_moment_kip_in=self.design["spring_gravity_moment_kip_in"] + 1.0)
        with self.assertRaises(hs.SampleError):
            export.run_from_results(results, other, *records, dt_sec=DT, check_rule=False)
        foreign = dict(self.design, spring_material_tag=self.design["spring_material_tag"] + 7)
        with self.assertRaises(hs.SampleError):
            export.run_from_results(results, foreign, *records, dt_sec=DT, check_rule=False)
        again, _ = export.run_from_results(results, self.design, *records, dt_sec=DT, check_rule=False)
        self.assertTrue(np.array_equal(again["moment_kip_in"], self.sample["moment_kip_in"]))
        self.assertTrue(np.all(np.isnan(again["rule_error_over_my"])))


class YieldingRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = analysed(1.4, 1.0)
        cls.design, cls.sample, cls.meta = cls.case["design"], cls.case["run"], cls.case["run_meta"]

    def test_hinges_yield_and_the_moment_still_follows_from_the_rotation(self):
        yielded = np.isfinite(self.sample["first_yield_time_pos_sec"]) | np.isfinite(self.sample["first_yield_time_neg_sec"])
        self.assertGreater(int(yielded.sum()), 20)
        self.assertLess(int(yielded.sum()), len(yielded))
        rule, analysis = self.meta["rule_check"], self.meta["analysis"]
        self.assertTrue(analysis["completed"])
        if analysis["subdivided_steps"] == 0:
            self.assertEqual(rule["exact"], rule["checked"])
        else:
            self.assertIsNotNone(rule["note"])
        self.assertGreater(float(self.sample["dissipated_kip_in_rad"][yielded].min()), 0.0)

    def test_the_design_part_does_not_depend_on_the_run(self):
        other = analysed(0.02, 0.015)["design"]
        for name in ("spring_material_tag", "spring_command", "spring_gravity_moment_kip_in", "floor_weight_kip"):
            self.assertTrue(np.array_equal(other[name], self.design[name]), name)
        # The eigen solution of two builds agrees to rounding, and the shares do not depend on the sign it returns.
        self.assertTrue(np.allclose(other["modal_period_sec"], self.design["modal_period_sec"], rtol=1e-9))
        scale = np.abs(self.design["spring_modal_share"]).max()
        difference = float(np.abs(other["spring_modal_share"] - self.design["spring_modal_share"]).max() / scale)
        self.assertLess(difference, 1e-5, difference)

    def test_peaks_come_from_the_full_rate_history(self):
        clock_peak = np.abs(self.sample["rotation_rad"].astype(float)).max(axis=0)
        full_peak = np.maximum(self.sample["peak_rotation_pos_rad"], self.sample["peak_rotation_neg_rad"])
        self.assertTrue(np.all(full_peak >= clock_peak * (1.0 - 1e-6)))
        self.assertTrue(np.any(full_peak > clock_peak * (1.0 + 1e-4)))


if __name__ == "__main__":
    unittest.main()
