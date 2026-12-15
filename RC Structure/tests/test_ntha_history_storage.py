"""History storage of the response-history analysis (Analysis.NTHA history_storage, 2026-11-16).

The grouped fixture frame is analysed twice under the same biaxial pulse, strong enough to yield hinges: once with the
histories held in Python lists (the earlier way) and once in preallocated arrays. Every returned history must be the
same bit for bit, everything else returned must be the same, and the run part the sample exporter makes from each
result must be the same, array for array and in its description. An unknown storage is refused before any analysis,
and the exporter holds arrays by default.

A run that stops early (2026-11-17) is checked the same way: the analysis step fails at a given scheduled step (the
step function is replaced for that one call), so the arrays hold fewer rows than were allocated. Both storages must
return the same truncated histories, the hinge buffers must hold the gravity row and one row per completed step, and
the run parts must be the same.

Both analyses get the same Rayleigh coefficients (RAYLEIGH): the eigen analysis is not repeatable to the last bit
within one process (its periods move by about 1e-9 between successive builds, measured 2026-11-16), and coefficients
from each build's own modes would make the two histories differ for that reason alone.
"""
import json
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                   # noqa: E402  (puts RC Structure on the path)
import Ground_Motion_Main as gm                                                # noqa: E402
from Analysis import NTHA as ntha                                               # noqa: E402
from Data_Generation import Hinge_Sample as hs                                 # noqa: E402
from Data_Generation import Hinge_Sample_Export as export                      # noqa: E402
from Loads.Ground_Motion import GroundMotionRecord                             # noqa: E402
from Model import IMK_Materials as mm                                          # noqa: E402
from Model import IMK_Spring_Mapping as mapping                                # noqa: E402
from Model import Member_Groups as mg                                           # noqa: E402

RC = Path(__file__).resolve().parents[1]
DT, POINTS = 0.01, 240
HISTORIES = ("hinge_rotation_history", "hinge_moment_history", "element_force_history", "joint_force_history")
WITH_GRAVITY = ("hinge_rotation_with_gravity", "hinge_moment_with_gravity")
RAYLEIGH = (0.48213780647869015, 0.005139311596762881)       # 5 % at modes 1 and 3 of the fixture frame
# The frozen spring calibration requires this mode. It is set explicitly because a test run earlier in the same
# process can leave Structure_Parameters on another mode (seen in the whole suite, 2026-11-16).
DETERIORATION = "haselton_2008"
STOP_AT = 150                                                 # scheduled step (0-based) that fails in the early stop


def pulse(scale, phase=0.0):
    t = np.arange(POINTS) * DT
    return scale * np.sin(2.0 * np.pi * t / 0.5 + phase) * np.exp(-((t - 0.8) / 0.45) ** 2)


def failing_at(step_index):
    """A replacement of Analysis.NTHA._try_step that fails at its ``step_index``-th call (one call per scheduled
    step) and runs the real step otherwise."""
    real, calls = ntha._try_step, [0]

    def attempt(dt):
        index = calls[0]
        calls[0] += 1
        return (-3, "failed") if index == step_index else real(dt)
    return attempt


def analysed(storage, stop_at=None):
    """(results, copies of the histories as analysed, run arrays, run description) of one storage."""
    with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION, IMK_MEMBER_SPRING_CALIBRATION=mapping.FROZEN_V2,
                  NTHA_HINGE_HISTORY_STRIDE=1, IMK_DETERIORATION_MODE=DETERIORATION):
        mg.install(gf.changed_state())
        _gravity, reference_modes, modes, _check, _tangent = gm.build_gravity_modal_state()
        design, _ = export.design_from_domain("fixture", modes)
        record_x = GroundMotionRecord("PULSE_X", DT, pulse(1.4), units="g")
        record_y = GroundMotionRecord("PULSE_Y", DT, pulse(1.0, phase=0.7), units="g")
        step = mock.patch.object(ntha, "_try_step", failing_at(stop_at)) if stop_at is not None else nullcontext()
        with step:
            results = ntha.run_ntha(record_x, record_y=record_y, modal_results=reference_modes, hinge_history_stride=1,
                                    rayleigh_coefficients=RAYLEIGH, history_storage=storage)
        histories = {name: np.array(results[name], dtype=float) for name in HISTORIES}
        run, meta = export.run_from_results(results, design, record_x, record_y, dt_sec=DT, event="pulse")
    return results, histories, run, meta


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


class ListsAgainstArrays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lists = analysed("lists")
        cls.arrays = analysed("arrays")

    def test_the_pulse_yields_hinges(self):
        run = self.lists[2]
        yielded = np.isfinite(run["first_yield_time_pos_sec"]) | np.isfinite(run["first_yield_time_neg_sec"])
        self.assertGreater(int(yielded.sum()), 0)
        self.assertTrue(self.lists[3]["analysis"]["completed"])

    def test_the_histories_are_the_same_bit_for_bit(self):
        for name in HISTORIES:
            with self.subTest(name=name):
                self.assertGreater(self.lists[1][name].size, 0)
                self.assertTrue(same_bits(self.lists[1][name], self.arrays[1][name]))
        self.assertIsInstance(self.lists[0]["hinge_rotation_history"], list)
        self.assertIsInstance(self.arrays[0]["hinge_rotation_history"], np.ndarray)

    def test_the_buffers_carry_the_gravity_state_in_front(self):
        results = self.arrays[0]
        gravity = results["hinge_gravity_state"]
        for name, key in zip(WITH_GRAVITY, ("rotation", "moment")):
            full = results[name]
            self.assertEqual(len(full), len(results["hinge_history_time"]) + 1)
            self.assertTrue(same_bits(full[0], np.asarray(gravity[key], dtype=float)))
        for name in WITH_GRAVITY:
            self.assertNotIn(name, self.lists[0])

    def test_everything_else_returned_is_the_same(self):
        lists, arrays = self.lists[0], self.arrays[0]
        self.assertEqual(set(arrays) - set(lists), set(WITH_GRAVITY))
        for key in sorted(set(lists) - set(HISTORIES)):
            with self.subTest(key=key):
                self.assertEqual(repr(lists[key]), repr(arrays[key]))

    def test_the_run_part_is_the_same(self):
        run_l, meta_l = self.lists[2], self.lists[3]
        run_a, meta_a = self.arrays[2], self.arrays[3]
        self.assertEqual(sorted(run_l), sorted(run_a))
        for name in run_l:
            with self.subTest(name=name):
                self.assertTrue(same_bits(run_l[name], run_a[name]))
        self.assertEqual(json.dumps(meta_l, default=hs._plain, sort_keys=True),
                         json.dumps(meta_a, default=hs._plain, sort_keys=True))

    def test_buffers_that_do_not_start_from_the_gravity_state_are_refused(self):
        results = dict(self.arrays[0])
        moved = np.array(results["hinge_rotation_with_gravity"], copy=True)
        moved[0, 0] += 1.0
        results["hinge_rotation_with_gravity"] = moved
        with self.assertRaises(hs.SampleError):
            export._histories_with_gravity(results, results["hinge_gravity_state"])


class EarlyStop(unittest.TestCase):
    """A run whose step STOP_AT fails: the arrays are trimmed to the completed steps (2026-11-17)."""

    @classmethod
    def setUpClass(cls):
        cls.lists = analysed("lists", stop_at=STOP_AT)
        cls.arrays = analysed("arrays", stop_at=STOP_AT)

    def test_the_run_stopped_at_the_failing_step(self):
        for results, _histories, _run, meta in (self.lists, self.arrays):
            self.assertTrue(results["status"]["failed"])
            self.assertEqual(results["status"]["completed_steps"], STOP_AT)
            self.assertEqual(len(results["hinge_history_time"]), STOP_AT)
            self.assertFalse(meta["analysis"]["completed"])
            self.assertEqual(meta["analysis"]["steps_completed"], STOP_AT)

    def test_the_truncated_histories_are_the_same_bit_for_bit(self):
        for name in HISTORIES:
            with self.subTest(name=name):
                self.assertGreater(self.lists[1][name].size, 0)
                self.assertTrue(same_bits(self.lists[1][name], self.arrays[1][name]))
        self.assertEqual(len(self.arrays[1]["hinge_rotation_history"]), STOP_AT)

    def test_the_buffers_hold_the_gravity_row_and_one_row_per_completed_step(self):
        results = self.arrays[0]
        gravity = results["hinge_gravity_state"]
        for name, key in zip(WITH_GRAVITY, ("rotation", "moment")):
            full = results[name]
            self.assertEqual(len(full), STOP_AT + 1)
            self.assertTrue(same_bits(full[0], np.asarray(gravity[key], dtype=float)))
            self.assertTrue(same_bits(full[1:], self.lists[1][name.replace("_with_gravity", "_history")]))

    def test_everything_else_returned_is_the_same(self):
        lists, arrays = self.lists[0], self.arrays[0]
        self.assertEqual(set(arrays) - set(lists), set(WITH_GRAVITY))
        for key in sorted(set(lists) - set(HISTORIES)):
            with self.subTest(key=key):
                self.assertEqual(repr(lists[key]), repr(arrays[key]))

    def test_the_run_part_is_the_same(self):
        run_l, meta_l = self.lists[2], self.lists[3]
        run_a, meta_a = self.arrays[2], self.arrays[3]
        self.assertEqual(sorted(run_l), sorted(run_a))
        for name in run_l:
            with self.subTest(name=name):
                self.assertTrue(same_bits(run_l[name], run_a[name]))
        self.assertEqual(json.dumps(meta_l, default=hs._plain, sort_keys=True),
                         json.dumps(meta_a, default=hs._plain, sort_keys=True))


class Refusals(unittest.TestCase):
    def test_an_unknown_storage_is_refused_before_the_analysis(self):
        with self.assertRaises(ValueError):
            ntha.run_ntha(None, history_storage="columns")

    def test_the_exporter_holds_arrays_by_default(self):
        sys.path.insert(0, str(RC / "tools" / "hinge_samples"))
        import export_design as ed
        captured = []
        common = ["run", "r.json.gz", "out", "--design-id", "d", "--result-id", "11", "--scale", "0.5", "--diagnostic"]
        with mock.patch.object(ed, "command_run", side_effect=lambda args: captured.append(args) or 0):
            ed.main(common)
            ed.main(common + ["--history-storage", "lists"])
        self.assertEqual([args.history_storage for args in captured], ["arrays", "lists"])


if __name__ == "__main__":
    unittest.main()
