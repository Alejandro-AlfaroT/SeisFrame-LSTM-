"""Contract tests of the hinge sample reader and of the transform to the learning target.

The fixtures are written here with numpy and json in the layout the structural code writes
(seisframe_hinge_sample_v1): a design folder with design.npz / design.json and runs/<run_id>.npz / .json. The same
reader is exercised on real converted runs by the study scripts; these tests need no such data.
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

MODEL_ROOT = Path(__file__).resolve().parents[1]
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from rc_hybrid_surrogate import hinge_sample as hs  # noqa: E402

KE, MY_POS, MY_NEG = 4.0e7, 6000.0, 8000.0


def command(ke=KE, my_pos=MY_POS, my_neg=MY_NEG):
    row = np.ones(len(hs.COMMAND_FIELDS))
    row[hs.KE], row[hs.FY_POS], row[hs.FY_NEG] = ke, my_pos, my_neg
    return row


def write_design(folder, springs=4, blocks=(), schema=hs.SCHEMA, design_id=None):
    folder.mkdir(parents=True)
    types = np.array([0, 0, 1, 2][:springs])
    arrays = {
        "spring_material_tag": 3000000 + np.arange(springs), "spring_member_tag": np.array([1, 1, 2, 3][:springs]),
        "spring_end_id": np.array([1, 2, 1, 2][:springs]), "spring_axis_direction": np.array([5, 6, 5, 5][:springs]),
        "spring_member_type": types, "spring_system": np.array([0, 0, 0, 1][:springs]),
        "spring_level": np.array([1, 1, 1, 2][:springs]),
        "spring_command": np.stack([command(my_neg=MY_POS), command(my_neg=MY_POS), command(), command(ke=2.0e7)][:springs]),
        "spring_k0": np.array([KE / 20, KE / 20, np.nan, 1.0e6][:springs]),
        "spring_theta_p": np.full(springs, 0.06), "spring_theta_pc": np.full(springs, 0.10),
        "spring_lambda": np.full(springs, 100.0),
        "spring_gravity_moment_kip_in": np.array([60.0, -30.0, -2400.0, 1200.0][:springs]),
        "spring_gravity_rotation_rad": np.array([60.0, -30.0, -2400.0, 1200.0][:springs]) / KE,
    }
    if "members" in blocks:
        arrays.update({"member_tag": np.array([1, 2, 3]), "member_flange_width_in": np.array([np.nan, 30.0, 42.0])})
        arrays.update({name: np.array([10.0, 20.0, 30.0]) for name in hs.MEMBER_FEATURES})
    if "modal" in blocks:
        arrays.update({"modal_period_sec": np.array([0.9, 0.8]),
                       "spring_modal_share": np.arange(springs * 4, dtype=float).reshape(springs, 2, 2) * 100.0})
    meta = {"schema": schema, "design_id": design_id or folder.name, "blocks": list(blocks),
            "member_types": list(hs.MEMBER_TYPES), "systems": list(hs.SYSTEMS), "command_fields": list(hs.COMMAND_FIELDS)}
    np.savez(folder / hs.DESIGN_NPZ, **arrays)
    (folder / hs.DESIGN_JSON).write_text(json.dumps(meta), encoding="utf-8")
    return arrays


def write_run(folder, run_id, moment, rotation, event="Landers", design_id=None, time=None):
    runs = folder / hs.RUNS_DIR
    runs.mkdir(exist_ok=True)
    rows = len(moment)
    arrays = {"time_sec": np.arange(rows) * hs.CLOCK_DT if time is None else time,
              "moment_kip_in": moment.astype(np.float32), "rotation_rad": rotation.astype(np.float32),
              "gm_acc_x_in_s2": np.zeros(8, dtype=np.float32), "gm_acc_y_in_s2": np.zeros(8, dtype=np.float32)}
    meta = {"schema": hs.SCHEMA, "design_id": design_id or folder.name, "run_id": run_id,
            "ground_motion": {"event": event, "dt_sec": 0.02}}
    np.savez(runs / f"{run_id}.npz", **arrays)
    (runs / f"{run_id}.json").write_text(json.dumps(meta), encoding="utf-8")


def histories(arrays, rows=60):
    """A moment and rotation history per spring: springs 0 and 1 stay elastic, 2 and 3 carry plastic rotation."""
    t = np.arange(rows)[:, None] / rows
    cmd = arrays["spring_command"]
    ke, my_pos, my_neg = cmd[:, hs.KE], cmd[:, hs.FY_POS], cmd[:, hs.FY_NEG]
    moment = np.sin(2 * np.pi * 3 * t) * np.where(np.sin(2 * np.pi * 3 * t) >= 0, my_pos, my_neg) * np.array([0.4, 0.2, 1.0, 0.95])
    plastic = np.cumsum(np.abs(np.sin(2 * np.pi * t)), axis=0) * np.array([0.0, 0.0, 2.0e-4, -1.0e-4])
    return moment, moment / ke + plastic, plastic


class Loading(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.root / "design_a"
        self.arrays = write_design(self.folder)
        self.moment, self.rotation, self.plastic = histories(self.arrays)
        write_run(self.folder, "pair_1", self.moment, self.rotation)

    def test_a_sample_is_found_and_loaded(self):
        self.assertEqual(hs.discover(self.root), [(self.folder, "pair_1")])
        design = hs.load_design(self.folder)
        run = hs.load_run(design, "pair_1")
        self.assertEqual((design.springs, run.rows, run.event), (4, 60, "Landers"))
        self.assertTrue(np.array_equal(design.my_neg, [MY_POS, MY_POS, MY_NEG, MY_NEG]))
        self.assertFalse(design.has("modal"))

    def test_a_run_without_its_description_is_not_discovered(self):
        (self.folder / hs.RUNS_DIR / "pair_1.json").unlink()
        self.assertEqual(hs.discover(self.root), [])

    def test_other_schemas_and_incomplete_designs_are_refused(self):
        write_design(self.root / "old", schema="hybrid_gnn_lstm_v3")
        with self.assertRaises(hs.SampleError):
            hs.load_design(self.root / "old")
        folder = self.root / "short"
        arrays = write_design(folder)
        del arrays["spring_k0"]
        np.savez(folder / hs.DESIGN_NPZ, **arrays)
        with self.assertRaises(hs.SampleError):
            hs.load_design(folder)

    def test_a_run_of_another_design_off_the_clock_or_of_the_wrong_size_is_refused(self):
        design = hs.load_design(self.folder)
        write_run(self.folder, "other", self.moment, self.rotation, design_id="design_b")
        write_run(self.folder, "slow", self.moment, self.rotation, time=np.arange(60) * 0.04)
        write_run(self.folder, "narrow", self.moment[:, :3], self.rotation[:, :3])
        for run_id in ("other", "slow", "narrow"):
            with self.assertRaises(hs.SampleError, msg=run_id):
                hs.load_run(design, run_id)


class LearningTarget(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.arrays = write_design(self.root / "d")
        self.moment, self.rotation, self.plastic = histories(self.arrays)
        write_run(self.root / "d", "r", self.moment, self.rotation)
        self.design = hs.load_design(self.root / "d")
        self.run = hs.load_run(self.design, "r")

    def test_the_moment_ratio_uses_the_yield_moment_of_the_acting_sign(self):
        ratio, _ = hs.targets(self.design, self.run, dtype=np.float64)
        self.assertAlmostEqual(float(ratio[:, 2].max()), 1.0, places=6)      # +My+ of the asymmetric spring
        self.assertAlmostEqual(float(ratio[:, 2].min()), -1.0, places=6)     # -My-, a larger moment, is also -1
        self.assertLess(float(np.abs(ratio[:, 0]).max()), 0.41)

    def test_elastic_springs_have_no_plastic_rotation_and_the_others_have_the_one_put_in(self):
        _, plastic = hs.targets(self.design, self.run, dtype=np.float64)
        scale = np.abs(self.rotation).max()
        self.assertLess(np.abs(plastic[:, :2]).max() * hs.ROTATION_UNIT, 1e-6 * scale)   # float32 storage noise only
        self.assertTrue(np.allclose(plastic[:, 2:] * hs.ROTATION_UNIT, self.plastic[:, 2:], atol=2e-7 * scale))

    def test_the_target_is_returned_as_float32_by_default(self):
        ratio, plastic = hs.targets(self.design, self.run)
        self.assertEqual((ratio.dtype, plastic.dtype, ratio.shape), (np.float32, np.float32, (60, 4)))

    def test_recomposing_the_target_gives_back_the_stored_moment_and_rotation(self):
        ratio, plastic = hs.targets(self.design, self.run, dtype=np.float64)
        moment, rotation = hs.recompose(ratio, plastic, self.design)
        stored_m = self.run.arrays["moment_kip_in"].astype(float)
        stored_r = self.run.arrays["rotation_rad"].astype(float)
        self.assertTrue(np.allclose(moment, stored_m, rtol=1e-12, atol=1e-9))
        self.assertTrue(np.allclose(rotation, stored_r, rtol=1e-12, atol=1e-15))

    def test_the_float32_target_recomposes_within_storage_precision(self):
        moment, rotation = hs.recompose(*hs.targets(self.design, self.run), self.design)
        self.assertLess(np.abs(moment - self.moment).max(), 1e-6 * MY_NEG)
        self.assertLess(np.abs(rotation - self.rotation).max(), 1e-6 * np.abs(self.rotation).max())

    def test_another_rotation_unit_only_rescales_the_plastic_part(self):
        _, a = hs.targets(self.design, self.run, dtype=np.float64)
        _, b = hs.targets(self.design, self.run, rotation_unit=0.005, dtype=np.float64)
        self.assertTrue(np.allclose(b, 2.0 * a))

    def test_gravity_ratio_by_sign(self):
        self.assertTrue(np.allclose(hs.gravity_ratio(self.design), [0.01, -0.005, -0.3, 0.2]))


class GroundMotion(unittest.TestCase):
    def test_each_clock_step_carries_the_samples_of_the_interval_that_ends_at_it(self):
        fine = np.arange(41, dtype=float)                           # a record at 0.005 s whose value is its index
        folded = hs.fold_ground_motion(fine, -fine, 0.005, rows=11, dtype=np.float64)
        self.assertEqual(folded.shape, (11, 8))
        self.assertTrue(np.array_equal(folded[0], np.zeros(8)))
        self.assertTrue(np.allclose(folded[1], [1, 2, 3, 4, -1, -2, -3, -4]))
        self.assertTrue(np.allclose(folded[10, :4], [37, 38, 39, 40]))

    def test_a_coarser_record_is_interpolated_linearly_and_is_zero_after_its_end(self):
        record = np.array([0.0, 4.0, 8.0])                          # at 0.02 s: ends at 0.04 s
        folded = hs.fold_ground_motion(record, record, 0.02, rows=5, dtype=np.float64)
        self.assertTrue(np.allclose(folded[1, :4], [1, 2, 3, 4]))
        self.assertTrue(np.allclose(folded[2, :4], [5, 6, 7, 8]))
        self.assertTrue(np.array_equal(folded[3:], np.zeros((2, 8))))

    def test_a_later_part_of_the_record_does_not_change_an_earlier_step(self):
        rng = np.random.default_rng(3)
        a = rng.normal(size=200)
        b = a.copy()
        b[100:] += 5.0
        fa, fb = (hs.fold_ground_motion(x, x, 0.01, rows=101) for x in (a, b))
        self.assertTrue(np.array_equal(fa[:49], fb[:49]))            # up to 0.96 s the record is the same
        self.assertFalse(np.array_equal(fa[60:], fb[60:]))


class Features(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_basic_columns(self):
        write_design(self.root / "d")
        table, names = hs.spring_features(hs.load_design(self.root / "d"))
        self.assertEqual(table.shape, (4, len(names)))
        self.assertEqual(table.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(table)))
        column = dict(zip(names, table.T))
        self.assertTrue(np.array_equal(column["is_column"], [1, 1, 0, 0]))
        self.assertTrue(np.array_equal(column["is_gravity_system"], [0, 0, 0, 1]))
        self.assertTrue(np.allclose(column["log10_my_neg_over_pos"], np.log10([1, 1, MY_NEG / MY_POS, MY_NEG / MY_POS])))
        self.assertAlmostEqual(float(column["member_yield_rotation_unit"][2]), MY_POS / (KE / 20) / 0.01, places=4)
        self.assertNotIn("member_b_in", names)
        self.assertFalse(any(name.startswith("mode_") for name in names))

    def test_member_and_modal_columns_follow_their_blocks(self):
        write_design(self.root / "d", blocks=("members", "modal"))
        design = hs.load_design(self.root / "d")
        table, names = hs.spring_features(design)
        column = dict(zip(names, table.T))
        self.assertTrue(np.array_equal(column["member_b_in"], [10, 10, 20, 30]))     # joined by member tag
        self.assertTrue(np.array_equal(column["member_has_flange"], [0, 0, 1, 1]))
        self.assertTrue(np.array_equal(column["member_flange_width_in"], [0, 0, 30, 42]))
        self.assertAlmostEqual(float(column["mode_2_share_y_over_my"][3]), 1500.0 / MY_POS, places=6)
        self.assertTrue(np.all(np.isfinite(table)))


class Split(unittest.TestCase):
    SAMPLES = [(d, e) for d in ("b1", "b2", "b3", "b4") for e in ("Landers", "Northridge", "Kobe")]

    def test_cells(self):
        cells = hs.split(self.SAMPLES, test_events=["Kobe"], validation_events=["Northridge"], test_designs=["b4"],
                         validation_designs=["b3"])
        self.assertEqual(set(cells), set(hs.SPLIT_CELLS))
        self.assertEqual(cells["train"], [("b1", "Landers"), ("b2", "Landers")])
        self.assertEqual(sorted(cells["validation"]), [("b1", "Northridge"), ("b2", "Northridge"), ("b3", "Landers"),
                                                       ("b3", "Northridge")])
        self.assertEqual(sorted(cells["test_seen_design_new_event"]), [("b1", "Kobe"), ("b2", "Kobe"), ("b3", "Kobe")])
        self.assertEqual(sorted(cells["test_new_design_seen_event"]), [("b4", "Landers"), ("b4", "Northridge")])
        self.assertEqual(cells["test_new_design_new_event"], [("b4", "Kobe")])
        self.assertEqual(sum(len(v) for v in cells.values()), len(self.SAMPLES))

    def test_no_test_event_or_test_design_reaches_training_or_validation(self):
        cells = hs.split(self.SAMPLES, test_events=["Kobe"], test_designs=["b4"], validation_events=["Northridge"])
        for name in ("train", "validation"):
            self.assertFalse(any(event == "Kobe" or design == "b4" for design, event in cells[name]), name)

    def test_an_event_cannot_be_both_validation_and_test(self):
        with self.assertRaises(hs.SampleError):
            hs.split(self.SAMPLES, test_events=["Kobe"], validation_events=["Kobe"])


if __name__ == "__main__":
    unittest.main()
