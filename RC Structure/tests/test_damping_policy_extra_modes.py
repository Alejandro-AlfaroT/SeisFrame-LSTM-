"""More extra modes for the capped damping policy when the first extra mode is unresolved (Analysis.Damping_Policy,
proposed 2026-11-17).

On large plans the eigen solver stops at its iteration limit before it converges the modes after the diaphragm
spectrum and returns 0 or leftover values for them; the first extra mode is then not valid and the spectrum gap cannot
be measured. The policy then computes both states again with more extra modes. Checked here: the resolution rule on
written-out modes; on the fixture frame a run with nothing unresolved is the earlier computation (one count, no
attempts recorded, the same coefficients as an unmodified measurement); and an unresolved first count, simulated by
blanking the first extra mode of the eigen results at that count, is retried and established with the larger count.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                     # noqa: E402
import Structure_Parameters as sp                                               # noqa: E402
from Analysis import Damping_Policy as damping                                   # noqa: E402
from Analysis.Modal import run_modal_analysis                                    # noqa: E402
from Model import Member_Groups as mg                                            # noqa: E402


def mode(number, lam, valid=True):
    return {"mode": number, "lambda": lam, "valid": valid}


class Resolution(unittest.TestCase):
    def test_the_first_extra_mode_must_be_valid_and_not_below_the_last_retained(self):
        retained = [mode(1, 40.0), mode(2, 50.0), mode(3, 9000.0)]
        self.assertTrue(damping._first_extra_resolved(retained + [mode(4, 2.3e9)], 3))
        self.assertFalse(damping._first_extra_resolved(retained + [mode(4, 0.0, valid=False)], 3))
        self.assertFalse(damping._first_extra_resolved(retained + [mode(4, 1.6e-310, valid=False)], 3))
        self.assertFalse(damping._first_extra_resolved(retained + [mode(4, 1080.0)], 3))   # a leftover below mode 3
        self.assertFalse(damping._first_extra_resolved(retained, 3))


class OnTheFixtureFrame(unittest.TestCase):
    def measure(self, blank_counts=()):
        """The policy on the fixture frame; eigen results at a count in ``blank_counts`` get their first extra mode
        blanked as an unconverged ARPACK mode comes back (eigenvalue 0, not valid)."""
        counts = []

        def modal():
            modes = run_modal_analysis()
            counts.append(len(modes))
            if len(modes) in blank_counts:
                retained = damping.MODES_PER_FLOOR * int(sp.NUM_FLOOR)
                modes[retained] = dict(modes[retained], **{"lambda": 0.0, "valid": False, "omega": None, "period": None})
            return modes
        with gf.frame():
            mg.install(gf.uniform_state())
            record = damping.measure_cap_policy(verify_domain=lambda: None, modal=modal)
        return record, counts

    def test_nothing_unresolved_is_the_earlier_computation(self):
        record, counts = self.measure()
        retained = record["retained_modes"]
        self.assertEqual(counts, [retained + damping.EXTRA_MODES] * 2)
        self.assertEqual(record["computed_modes"], retained + damping.EXTRA_MODES)
        self.assertNotIn("extra_mode_attempts", record)

    def test_an_unresolved_first_count_is_retried_with_more_extra_modes(self):
        retained = 3 * gf.NZ
        first, second = retained + damping.EXTRA_MODES, retained + damping.EXTRA_MODE_RETRIES[0]
        record, counts = self.measure(blank_counts=(first,))
        self.assertEqual(counts, [first, first, second, second])
        self.assertEqual(record["computed_modes"], second)
        self.assertEqual([a["computed_modes"] for a in record["extra_mode_attempts"]], [first])
        self.assertEqual(sorted(record["extra_mode_attempts"][0]["unresolved_first_extra_eigenvalue"]),
                         ["gravity", "reference"])
        for state in ("reference", "gravity"):
            self.assertTrue(record["completeness"][state]["passed"])
            self.assertGreaterEqual(record["completeness"][state]["spectrum_gap"], damping.MIN_SPECTRUM_GAP)
        self.assertLessEqual(record["largest_final_ratio"], damping.CAP_RATIO)

    def test_still_unresolved_after_every_count_is_refused_as_before(self):
        retained = 3 * gf.NZ
        counts = tuple(retained + extra for extra in (damping.EXTRA_MODES,) + damping.EXTRA_MODE_RETRIES)
        with self.assertRaises(damping.DampingPolicyError) as raised:
            self.measure(blank_counts=counts)
        self.assertIn("gap None", str(raised.exception))
        self.assertIn(f"{list(counts)} computed modes", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
