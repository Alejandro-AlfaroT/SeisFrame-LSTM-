"""The sample exporter's damping-policy plumbing (2026-11-14): the gravity-state match between the policy's own domains
and the built model, and the count of steps recovered by subdivision (recorded as "KrylovNewton+subdivide(10x)")."""
import sys
import unittest
from pathlib import Path

RC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RC))
sys.path.insert(0, str(RC / "tools" / "hinge_samples"))
import export_design as ed                                                       # noqa: E402
from Data_Generation import Hinge_Sample as hs                                   # noqa: E402
from Data_Generation import Hinge_Sample_Export as export                        # noqa: E402


def _record(periods, ux=0.001, uy=-0.002, uz=-0.3):
    return {"gravity_state": {"periods_sec": list(periods), "analysis": {"ok": 0, "ux": ux, "uy": uy, "uz": uz}}}


class GravityStateMatch(unittest.TestCase):
    def test_same_solve_and_periods_within_1e_6(self):
        modes = [{"valid": True, "period": p} for p in (1.2, 1.1, 0.9)]
        gravity = {"ux": 0.001, "uy": -0.002, "uz": -0.3}
        self.assertTrue(ed.gravity_state_matches(_record([1.2 * (1 + 2e-9), 1.1, 0.9]), gravity, modes))
        with self.assertRaises(hs.SampleError):
            ed.gravity_state_matches(_record([1.2 * (1 + 1e-4), 1.1, 0.9]), gravity, modes)
        with self.assertRaises(hs.SampleError):
            ed.gravity_state_matches(_record([1.2, 1.1, 0.9], uz=-0.31), gravity, modes)


class SubdividedSteps(unittest.TestCase):
    def test_counted_by_prefix(self):
        strategies = ["Newton", "KrylovNewton", "KrylovNewton+subdivide(10x)", "Newton", "KrylovNewton+subdivide(10x)"]
        self.assertEqual(export._subdivided_steps(strategies), 2)
        self.assertEqual(strategies.count(export.STRATEGY_SUBDIVIDED), 0)          # the exact match counted none


if __name__ == "__main__":
    unittest.main()
