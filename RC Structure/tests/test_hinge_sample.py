"""The hinge training sample format (Data_Generation.Hinge_Sample, 2026-11-12).

Checks of the transforms and of the files on synthetic data: thinning to the 0.02 s clock (stored rows where the clock
falls on them, linear interpolation otherwise), the full-rate scalars of a run, the rule that only zero springs may be
dropped, the recomputation of the moment from the rotation with one material on its own, and the refusals of the
reader and the writer. One uniaxial material is evaluated with the material tester; no frame model is built and no
analysis is run.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openseespy.opensees as ops                                              # noqa: E402
from Data_Generation import Hinge_Sample as hs                                 # noqa: E402

# An asymmetric beam spring (sagging positive, hogging negative) and a symmetric column spring.
BEAM = [4.7188e7, 0.06592, 0.10258, 0.17116, 5805.4, 1.1, 0.2, 0.06582, 0.10366, 0.17116, 8249.6, 1.1, 0.2,
        0.52496, 0.52496, 1.0e12, 1.0e12, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
COLUMN = [4.9742e7, 0.09819, 0.10248, 0.20242, 5879.3, 1.1, 0.2, 0.09819, 0.10248, 0.20242, 5879.3, 1.1, 0.2,
          0.26626, 0.26626, 1.0e12, 1.0e12, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def driven(command, rotation, tag=7):
    """Moment history of one material driven with ``rotation`` from the virgin state (the test's own loop)."""
    ops.wipe()
    ops.uniaxialMaterial(hs.MATERIAL, tag, *command)
    ops.testUniaxialMaterial(tag)
    out = []
    for value in rotation.tolist():
        ops.setStrain(value)
        out.append(ops.getStress())
    ops.wipe()
    return np.array(out)


def cyclic(amplitude, rows=801, dt=0.01, gravity=2.0e-5):
    time = np.arange(rows) * dt
    return time, gravity + amplitude * np.sin(2.0 * np.pi * time / 0.8) * np.minimum(time / 4.0, 1.0)


def design_arrays(commands, member_type=None, axis=None):
    n = len(commands)
    command = np.array(commands, dtype=float)
    return {
        "spring_material_tag": 3000000 + np.arange(n), "spring_member_tag": np.arange(n) + 1,
        "spring_end_id": np.ones(n, dtype=int), "spring_axis_direction": np.full(n, 5) if axis is None else np.array(axis),
        "spring_member_type": np.zeros(n, dtype=int) if member_type is None else np.array(member_type),
        "spring_system": np.zeros(n, dtype=int), "spring_level": np.ones(n, dtype=int),
        "spring_grid_i": np.zeros(n, dtype=int), "spring_grid_j": np.zeros(n, dtype=int),
        "spring_joint_node": np.arange(n) + 10, "spring_command": command,
        "spring_k0": command[:, hs.KE] / 20.0, "spring_kb": 1.05 * command[:, hs.KE] / 20.0,
        "spring_theta_p": np.full(n, 0.066), "spring_theta_pc": np.full(n, 0.10), "spring_lambda": np.full(n, 100.0),
        "spring_gravity_moment_kip_in": np.zeros(n), "spring_gravity_rotation_rad": np.zeros(n),
    }


META = {"design_id": "fixture", "blocks": []}
RUN_META = {"ground_motion": {"event": "none", "record_x": "x", "record_y": "y", "scale_factor": 1.0, "dt_sec": 0.01},
            "analysis": {"dt_sec": 0.01, "completed": True}, "thinning": {}, "rule_check": {}}


class Thinning(unittest.TestCase):
    def test_stored_rows_are_taken_where_the_clock_falls_on_them(self):
        for dt, stride in ((0.01, 2), (0.005, 4), (0.02, 1)):
            time = np.arange(0, 401) * dt
            values = np.arange(401.0 * 3).reshape(401, 3)
            clock, thinned, info = hs.thin(time, values)
            self.assertEqual(info["method"], "rows")
            self.assertTrue(np.array_equal(thinned, values[::stride]))
            self.assertTrue(np.allclose(clock, np.arange(len(clock)) * hs.CLOCK_DT, atol=1e-12))
            self.assertAlmostEqual(info["source_dt_sec"], dt)

    def test_a_last_time_just_below_the_clock_keeps_its_row(self):
        time = np.cumsum(np.r_[0.0, np.full(4400, 0.01)])          # ends at 43.99999999999982, as a real run does
        self.assertLess(time[-1], 44.0)
        clock, thinned, info = hs.thin(time, time.copy())
        self.assertEqual((info["method"], len(clock)), ("rows", 2201))
        self.assertEqual(thinned[-1], time[-1])

    def test_a_step_that_does_not_divide_the_clock_is_interpolated(self):
        time = np.arange(0, 3000) * 0.00145
        values = np.stack([3.0 * time - 1.0, -0.5 * time], axis=1)
        clock, thinned, info = hs.thin(time, values)
        self.assertEqual(info["method"], "interpolated")
        self.assertTrue(np.allclose(thinned, np.stack([3.0 * clock - 1.0, -0.5 * clock], axis=1), atol=1e-12))
        self.assertLessEqual(clock[-1], time[-1] + 1e-9)

    def test_histories_with_an_axis_of_pairs_keep_it(self):
        time = np.arange(0, 201) * 0.01
        values = np.random.default_rng(1).normal(size=(201, 4, 2))
        _, thinned, _ = hs.thin(time, values)
        self.assertEqual(thinned.shape, (101, 4, 2))

    def test_refusals(self):
        with self.assertRaises(hs.SampleError):
            hs.thin(np.array([0.01, 0.02, 0.03]), np.zeros((3, 1)))        # no state at time zero
        with self.assertRaises(hs.SampleError):
            hs.thin(np.array([0.0, 0.02, 0.02]), np.zeros((3, 1)))         # time does not increase
        with self.assertRaises(hs.SampleError):
            hs.thin(np.array([0.0, 0.02]), np.zeros((3, 1)))               # lengths differ


class Scalars(unittest.TestCase):
    def setUp(self):
        self.time, theta = cyclic(0.004)
        elastic = 0.5 * BEAM[hs.FY_POS] / BEAM[hs.KE] * np.sin(2.0 * np.pi * self.time / 0.8)
        self.rotation = np.stack([theta, elastic], axis=1)
        self.moment = np.stack([driven(BEAM, theta), driven(BEAM, elastic)], axis=1)
        self.command = np.array([BEAM, BEAM])
        self.scalars = hs.run_scalars(self.time, self.rotation, self.moment, self.command)

    def test_every_scalar_is_present_with_one_value_per_spring(self):
        self.assertEqual(set(self.scalars), set(hs.SCALAR_NAMES))
        for name, value in self.scalars.items():
            self.assertEqual(value.shape, (2,), name)

    def test_peaks_and_residual(self):
        s = self.scalars
        self.assertAlmostEqual(s["peak_rotation_pos_rad"][0], self.rotation[:, 0].max())
        self.assertAlmostEqual(s["peak_rotation_neg_rad"][0], -self.rotation[:, 0].min())
        self.assertAlmostEqual(s["peak_moment_neg_kip_in"][0], -self.moment[:, 0].min())
        self.assertEqual(s["residual_rotation_rad"][0], self.rotation[-1, 0])
        self.assertLess(s["peak_moment_pos_kip_in"][0], 1.02 * BEAM[hs.FY_POS])     # the moment sits near yield

    def test_the_elastic_spring_has_no_plastic_rotation_no_yield_and_no_dissipation(self):
        s = self.scalars
        self.assertLess(s["peak_plastic_rotation_pos_rad"][1], 1e-18)
        self.assertLess(s["peak_plastic_rotation_neg_rad"][1], 1e-18)
        self.assertTrue(np.isnan(s["first_yield_time_pos_sec"][1]) and np.isnan(s["first_yield_time_neg_sec"][1]))
        self.assertLess(abs(s["dissipated_kip_in_rad"][1]), 1e-9 * BEAM[hs.FY_POS] ** 2 / BEAM[hs.KE])

    def test_first_yield_is_the_first_row_beyond_the_yield_rotation_of_that_sign(self):
        theta = self.rotation[:, 0]
        positive = np.flatnonzero(theta > BEAM[hs.FY_POS] / BEAM[hs.KE])[0]
        negative = np.flatnonzero(-theta > BEAM[hs.FY_NEG] / BEAM[hs.KE])[0]
        self.assertEqual(self.scalars["first_yield_time_pos_sec"][0], self.time[positive])
        self.assertEqual(self.scalars["first_yield_time_neg_sec"][0], self.time[negative])
        self.assertNotEqual(positive, negative)                     # the two signs yield at different rotations

    def test_work_is_the_trapezoid_and_the_yielded_spring_dissipates(self):
        expected = sum(0.5 * (self.moment[i + 1, 0] + self.moment[i, 0]) * (self.rotation[i + 1, 0] - self.rotation[i, 0])
                       for i in range(len(self.time) - 1))
        self.assertAlmostEqual(self.scalars["work_kip_in_rad"][0], expected, places=6)
        self.assertGreater(self.scalars["dissipated_kip_in_rad"][0], 50.0 * BEAM[hs.FY_POS] ** 2 / BEAM[hs.KE])

    def test_plastic_rotation_of_the_yielded_spring_is_nearly_its_rotation(self):
        plastic = hs.plastic_rotation(self.rotation[:, 0], self.moment[:, 0], BEAM[hs.KE])
        self.assertGreater(np.corrcoef(plastic, self.rotation[:, 0])[0, 1], 0.99)


class DroppedSprings(unittest.TestCase):
    def test_only_beam_local_z_is_dropped(self):
        types = np.array([0, 0, 1, 1, 2, 2])                        # column, beam_x, beam_y
        axes = np.array([5, 6, 5, 6, 5, 6])
        self.assertEqual(hs.active_mask(types, axes).tolist(), [True, True, True, False, True, False])

    def test_a_dropped_spring_must_be_zero(self):
        keep = np.array([True, False])
        self.assertLess(hs.check_dropped_are_zero(np.array([[0.01, 2e-10], [0.02, -5e-10]]), keep), 1e-9)
        with self.assertRaises(hs.SampleError):
            hs.check_dropped_are_zero(np.array([[0.01, 2e-10], [0.02, 3e-6]]), keep)
        with self.assertRaises(hs.SampleError):
            hs.check_dropped_are_zero(np.array([[0.01, np.nan]]), keep)       # an unknown value is not zero


class RuleCheck(unittest.TestCase):
    def setUp(self):
        self.time, theta = cyclic(0.004)
        self.rotation = np.stack([theta, -0.6 * theta], axis=1)
        self.command = np.array([BEAM, COLUMN])
        self.moment = np.stack([driven(BEAM, self.rotation[:, 0]), driven(COLUMN, self.rotation[:, 1])], axis=1)
        self.tags = np.array([3000115, 3000216])

    def test_the_stored_moment_follows_from_the_stored_rotation_exactly(self):
        errors = hs.rule_errors(self.tags, self.command, self.rotation, self.moment)
        self.assertTrue(np.array_equal(errors, np.zeros(2)))

    def test_a_changed_moment_is_found(self):
        moment = self.moment.copy()
        moment[400, 1] += 0.01 * COLUMN[hs.FY_POS]
        errors = hs.rule_errors(self.tags, self.command, self.rotation, moment)
        self.assertEqual(errors[0], 0.0)
        self.assertAlmostEqual(errors[1], 0.01, places=9)

    def test_a_shifted_rotation_a_swapped_sign_and_a_dropped_row_are_found(self):
        yield_rotation = BEAM[hs.FY_POS] / BEAM[hs.KE]
        shifted = self.rotation + np.array([yield_rotation, 0.0])
        self.assertGreater(hs.rule_errors(self.tags, self.command, shifted, self.moment)[0], 0.2)
        self.assertGreater(hs.rule_errors(self.tags, self.command, -self.rotation, self.moment)[0], 0.2)
        thinner = hs.rule_errors(self.tags, self.command, self.rotation[::8], self.moment[::8])
        self.assertGreater(thinner[0], 1e-6)                        # reversal points between the kept rows are missed

    def test_the_domain_is_left_empty(self):
        hs.rule_errors(self.tags, self.command, self.rotation, self.moment)
        self.assertEqual(ops.getNodeTags(), [])


class Files(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())) / "fixture"
        self.design = design_arrays([BEAM, COLUMN, COLUMN], member_type=[1, 0, 0], axis=[5, 5, 6])
        self.time, theta = cyclic(0.004)
        self.rotation = np.stack([theta, 0.5 * theta, 1e-5 * np.sin(self.time)], axis=1)
        self.moment = np.stack([driven(c, self.rotation[:, i]) for i, c in enumerate([BEAM, COLUMN, COLUMN])], axis=1)

    def run_arrays(self, **options):
        arrays, info, summary = hs.make_run(self.time, self.rotation, self.moment, self.design, **options)
        arrays["gm_acc_x_in_s2"] = arrays["gm_acc_y_in_s2"] = np.zeros(10, dtype=np.float32)
        return arrays, {**RUN_META, "thinning": info, "rule_check": summary}

    def test_a_design_and_its_run_are_written_and_read_back(self):
        meta = hs.write_design(self.folder, self.design, dict(META))
        self.assertEqual(meta["counts"], {"springs": 3})
        arrays, run_meta = self.run_arrays()
        written = hs.write_run(self.folder, "pair_a", arrays, run_meta)
        self.assertEqual(written["counts"], {"rows": 401, "springs": 3, "not_finite": 0})
        self.assertEqual(written["rule_check"], {"checked": 3, "exact": 3, "worst_error_over_my": 0.0})
        self.assertEqual(written["thinning"]["method"], "rows")
        back, back_meta = hs.read_run(self.folder, "pair_a", springs=3)
        self.assertEqual(back["rotation_rad"].dtype, np.float32)
        self.assertTrue(np.array_equal(back["rotation_rad"], self.rotation[::2].astype(np.float32)))
        self.assertTrue(np.array_equal(back["moment_kip_in"], self.moment[::2].astype(np.float32)))
        self.assertEqual(back_meta["design_id"], "fixture")
        self.assertEqual(hs.list_runs(self.folder), ["pair_a"])
        design, design_meta = hs.read_design(self.folder)
        self.assertTrue(np.array_equal(design["spring_command"], self.design["spring_command"]))
        self.assertEqual(design_meta["schema"], hs.SCHEMA)

    def test_the_scalars_come_from_the_full_rate_history_not_from_the_clock(self):
        arrays, _ = self.run_arrays(check_rule=False)
        self.assertEqual(arrays["peak_rotation_pos_rad"][0], self.rotation[:, 0].max())
        self.assertGreaterEqual(arrays["peak_rotation_pos_rad"][0], float(arrays["rotation_rad"][:, 0].max()))
        self.assertTrue(np.all(np.isnan(arrays["rule_error_over_my"])))

    def test_nothing_is_overwritten(self):
        hs.write_design(self.folder, self.design, dict(META))
        with self.assertRaises(FileExistsError):
            hs.write_design(self.folder, self.design, dict(META))
        arrays, run_meta = self.run_arrays(check_rule=False)
        hs.write_run(self.folder, "pair_a", arrays, run_meta)
        with self.assertRaises(FileExistsError):
            hs.write_run(self.folder, "pair_a", arrays, run_meta)
        hs.write_run(self.folder, "pair_a", arrays, run_meta, replace=True)

    def test_a_run_needs_its_design(self):
        arrays, run_meta = self.run_arrays(check_rule=False)
        with self.assertRaises(FileNotFoundError):
            hs.write_run(self.folder, "pair_a", arrays, run_meta)

    def test_a_beam_local_z_spring_is_refused(self):
        design = design_arrays([BEAM, BEAM], member_type=[1, 1], axis=[5, 6])
        with self.assertRaises(hs.SampleError):
            hs.write_design(self.folder, design, dict(META))

    def test_a_declared_block_must_be_complete(self):
        with self.assertRaises(hs.SampleError):
            hs.write_design(self.folder, self.design, {"design_id": "fixture", "blocks": ["modal"]})
        design = dict(self.design, modal_period_sec=np.array([0.8, 0.7]), modal_mass_ratio=np.zeros((2, 3)),
                      modal_gamma=np.ones((2, 2)), modal_floor_shape=np.zeros((2, 1, 3)),
                      spring_modal_share=np.zeros((3, 2, 2)))
        meta = hs.write_design(self.folder, design, {"design_id": "fixture", "blocks": ["modal"]})
        self.assertEqual(meta["counts"], {"springs": 3, "modal": 2})

    def test_a_run_off_the_clock_or_of_the_wrong_size_is_refused(self):
        hs.write_design(self.folder, self.design, dict(META))
        arrays, run_meta = self.run_arrays(check_rule=False)
        for change in ({"time_sec": arrays["time_sec"] * 0.5}, {"moment_kip_in": arrays["moment_kip_in"][:, :2]},
                       {"residual_rotation_rad": np.zeros(2)}, {"gm_acc_y_in_s2": np.zeros(3)},
                       {"base_shear_kip": np.zeros((5, 2))}):
            with self.assertRaises(hs.SampleError, msg=str(list(change))):
                hs.write_run(self.folder, "bad", {**arrays, **change}, run_meta)
        incomplete = {k: v for k, v in run_meta.items() if k != "ground_motion"}
        with self.assertRaises(hs.SampleError):
            hs.write_run(self.folder, "bad", arrays, incomplete)
        self.assertEqual(hs.list_runs(self.folder), [])

    def test_histories_that_do_not_match_the_design_are_refused(self):
        with self.assertRaises(hs.SampleError):
            hs.make_run(self.time, self.rotation[:, :2], self.moment[:, :2], self.design, check_rule=False)


if __name__ == "__main__":
    unittest.main()
