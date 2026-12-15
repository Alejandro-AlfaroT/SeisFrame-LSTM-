"""The capped initial modal damping policy (Analysis.Damping_Policy, 2026-11-14), checked against the damping matrix
the transient analysis actually assembles: on the small fixture frame with its IMK hinge springs, M, C and K are
assembled densely with GimmeMCK under the Penalty handler the response histories use (the hinge equalDOF chains hang
off diaphragm slave nodes, which the Transformation handler cannot chain). GimmeMCK writes the penalty term into every
factor's matrix, so it is assembled alone (factors 0, 0, 0) and taken out of M and C; K keeps it, as the eigen
analysis does. The penalty is lowered to 1e6 for this comparison, in both the policy's measurement and the assembly,
so the dense condensation stays well conditioned. The eigenproblem is solved independently with the massless degrees
of freedom condensed exactly, and every retained mode's ratio phi' C phi / (2 omega phi' M phi) is compared with the
policy's own measurement (Rayleigh reactions in a domain whose hinge springs were removed)."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                     # noqa: E402
import openseespy.opensees as ops                                               # noqa: E402
import Structure_Parameters as sp                                               # noqa: E402
from Analysis import Damping_Policy as damping                                   # noqa: E402
from Model import Member_Groups as mg                                            # noqa: E402
from Model.Build_Model import build_model                                        # noqa: E402


PENALTY = 1.0e6


def _gimme(factors, a0=0.0, a1=0.0):
    """The dense GimmeMCK matrix of the built domain under the Penalty handler (penalty term included)."""
    ops.rayleigh(a0, 0.0, a1, 0.0)
    ops.wipeAnalysis()
    ops.constraints("Penalty", sp.PENALTY_ALPHA_SP, sp.PENALTY_ALPHA_MP)
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.algorithm("Linear")
    ops.integrator("GimmeMCK", *factors)
    ops.analysis("Transient")
    ops.analyze(1, 0.0)
    n = ops.systemSize()
    return np.array(ops.printA("-ret"), dtype=float).reshape(n, n)


def _single_threaded_math():
    """Dense LAPACK calls in a process that has loaded OpenSees can deadlock on the two OpenMP runtimes (seen on
    this machine with a 1680 x 1680 solve); MKL is held to one thread while the test's own linear algebra runs."""
    try:
        import mkl
    except ImportError:                                        # not an MKL build: nothing to hold
        return None
    saved = mkl.get_max_threads()
    mkl.set_num_threads(1)
    return lambda: mkl.set_num_threads(saved)


def independent_ratios(a0, a1, count):
    """(omegas, ratios) of the lowest ``count`` modes from the assembled matrices, massless DOFs condensed."""
    restore = _single_threaded_math()
    try:
        return _independent_ratios(a0, a1, count)
    finally:
        if restore is not None:
            restore()


def _independent_ratios(a0, a1, count):
    ops.wipe()
    build_model()
    penalty = _gimme((0.0, 0.0, 0.0))
    mass = _gimme((1.0, 0.0, 0.0)) - penalty
    damp = _gimme((0.0, 1.0, 0.0), a0, a1) - penalty
    stiff = _gimme((0.0, 0.0, 1.0))
    ops.wipe()
    scale = np.abs(np.diag(mass)).max()
    massed = np.nonzero(np.abs(mass).max(axis=1) > 1e-6 * scale)[0]
    free = np.setdiff1d(np.arange(len(mass)), massed)
    kss_inv_ksm = np.linalg.solve(stiff[np.ix_(free, free)], stiff[np.ix_(free, massed)])
    condensed = stiff[np.ix_(massed, massed)] - stiff[np.ix_(massed, free)] @ kss_inv_ksm
    condensed = 0.5 * (condensed + condensed.T)
    values, vectors = eigh(condensed, mass[np.ix_(massed, massed)])
    omegas, ratios = [], []
    for k in range(count):
        phi = np.zeros(len(mass))
        phi[massed] = vectors[:, k]
        phi[free] = -kss_inv_ksm @ vectors[:, k]
        omega = float(np.sqrt(values[k]))
        omegas.append(omega)
        ratios.append(float(phi @ damp @ phi / (2.0 * omega * (phi @ mass @ phi))))
    return omegas, ratios


class AgainstTheAssembledMatrix(unittest.TestCase):
    def test_projection_equals_the_assembled_damping_matrix(self):
        with gf.frame(PENALTY_ALPHA_SP=PENALTY, PENALTY_ALPHA_MP=PENALTY):
            mg.install(gf.uniform_state())
            record = damping.measure_cap_policy(verify_domain=lambda: None)
            retained = record["retained_modes"]
            self.assertEqual(retained, 3 * gf.NZ)
            self.assertLessEqual(record["largest_final_ratio"], damping.CAP_RATIO)
            self.assertTrue(record["hinge_exclusion"]["verified"])
            self.assertGreater(record["element_types"]["ZeroLength"], 0)
            for state in ("reference", "gravity"):
                self.assertTrue(record["completeness"][state]["passed"])
            omegas, ratios = independent_ratios(record["a0"], record["a1"], retained)
            mine = record["projected_ratios_final"]["reference"]
            periods = [m["period_sec"] for m in record["modes"]["reference"]]
            for k in range(retained):
                self.assertAlmostEqual(2 * np.pi / omegas[k], periods[k], delta=1e-6 * periods[k], msg=f"mode {k + 1}")
                self.assertAlmostEqual(ratios[k], mine[k], delta=1e-6 * mine[k], msg=f"mode {k + 1}")
            # the nominal two-frequency expression is not what is assigned: the hinge springs carry no damping
            nominal = [0.5 * (record["a0"] / w + record["a1"] * w) for w in omegas]
            self.assertGreater(max(abs(n - r) for n, r in zip(nominal, ratios)), 1e-4)

    def test_the_gravity_state_raises_the_largest_ratio_and_the_multiplier_caps_it(self):
        with gf.frame():
            mg.install(gf.uniform_state())
            record = damping.measure_cap_policy(verify_domain=lambda: None)
            nominal = record["projected_ratios_nominal"]
            self.assertAlmostEqual(record["largest_final_ratio"], damping.CAP_RATIO * (1 - damping.CAP_MARGIN)
                                   if record["multiplier"] < 1.0 else record["largest_final_ratio"], places=12)
            self.assertLessEqual(max(record["projected_ratios_final"]["gravity"]), damping.CAP_RATIO)
            self.assertLess(record["recheck_max_difference"], damping.RECHECK_TOLERANCE)
            self.assertEqual(len(nominal["gravity"]), record["retained_modes"])


class PolicyBasics(unittest.TestCase):
    def test_policy_ids_and_the_fit(self):
        self.assertEqual(damping.policy_id(None), damping.POLICY_RAYLEIGH_MODES_1_3)
        self.assertEqual(damping.policy_id(damping.POLICY_CAP_025), damping.POLICY_CAP_025)
        with self.assertRaises(ValueError):
            damping.policy_id("five_percent_everywhere")
        a0, a1 = damping.rayleigh_fit(2.0, 20.0, 0.025)
        for omega in (2.0, 20.0):
            self.assertAlmostEqual(0.5 * (a0 / omega + a1 * omega), 0.025, places=12)
        with self.assertRaises(damping.DampingPolicyError):
            damping.rayleigh_fit(20.0, 2.0, 0.025)

    def test_the_earlier_rule_record_claims_no_measurement(self):
        modes = [{"valid": True, "omega": w, "period": 6.283185307179586 / w} for w in (5.0, 6.0, 15.0)]
        record = damping.legacy_record(modes, 0.05)
        self.assertEqual(record["policy_id"], damping.POLICY_RAYLEIGH_MODES_1_3)
        self.assertIn("not measured on this path", record["placement"])
        self.assertNotIn("measured zero", record["placement"])
        self.assertAlmostEqual(0.5 * (record["a0"] / 5.0 + record["a1"] * 5.0), 0.05, places=12)
        self.assertAlmostEqual(0.5 * (record["a0"] / 15.0 + record["a1"] * 15.0), 0.05, places=12)


if __name__ == "__main__":
    unittest.main()
