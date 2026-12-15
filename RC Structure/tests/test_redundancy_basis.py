"""The declared redundancy basis (2026-11-10): ASCE 7-22 12.3.4.1, 12.3.4.2 condition 2 and the 12.12.1.1 limit.

No solves. The conservative basis (rho = 1.3 in every SDC) must be untouched; the demonstrated basis uses rho = 1.0
and each design then shows condition 2 on its own evidence or fails its demands.redundancy row.
"""
import os
import sys
import unittest
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Design import SMRF_Demands as demands                                        # noqa: E402
from Design.Config import DemandPolicy, DesignConfig                              # noqa: E402

CONSERVATIVE = demands.REDUNDANCY_BASIS_CONSERVATIVE
DEMONSTRATED = demands.REDUNDANCY_BASIS_DEMONSTRATED


def drift(rho=1.0, limit_sdc="D", model="perimeter_sfrs"):
    return {"rho_for_limit": rho, "limit_seismic_design_category": limit_sdc, "lateral_design_model": model}


def screen(rho, sdc, effective):
    """A saved drift screen as Design_Driver._drift_screen writes it: 2 stories, 2 x 1 bays, both directions."""
    nodes = [f"{i},{j}" for j in range(2) for i in range(3)]
    checks, rows = [], []
    for axis in ("x", "y"):
        stories = [{"id": f"{k}/Q{axis}", "height_in": 168.0, "node_deltas_in": {n: {"x": 0.2, "y": 0.2} for n in nodes},
                    "expected_node_ids": nodes, "directions": [axis], "story_shear_kip": {axis: 100.0 * (3 - k)},
                    "gravity_above_kip": 800.0 * (3 - k)} for k in (1, 2)]
        result = demands.evaluate_drift_and_stability(stories, importance_factor=1.0, risk_category="II",
                                                      drift_limit_ratio=0.02, redundancy_factor=rho,
                                                      seismic_design_category=sdc, second_order_included=True)
        checks += result["checks"]
        rows += result["stories"]
    return {"checks": checks, "stories": rows,
            "assumptions": {"cd": 5.5, "rho_for_drift_load": 1.0, "rho_for_limit": rho, "risk_category": "II",
                            "importance_factor": 1.0, "base_drift_limit_ratio": 0.02,
                            "effective_drift_limit_ratio": effective, "limit_seismic_design_category": sdc}}


class BasisAndFactors(unittest.TestCase):
    def test_the_default_policy_is_the_conservative_basis(self):
        self.assertEqual(DemandPolicy().redundancy_basis, CONSERVATIVE)
        self.assertEqual(demands.redundancy_basis_id(DemandPolicy()), CONSERVATIVE)
        self.assertEqual(demands.redundancy_basis_id(None), CONSERVATIVE)
        self.assertEqual(demands.redundancy_basis_id({"risk_category": "III"}), CONSERVATIVE)      # a policy saved earlier

    def test_an_unknown_basis_is_refused(self):
        with self.assertRaises(ValueError):
            demands.redundancy_basis_id({"redundancy_basis": "rho_1_0"})
        with self.assertRaises(ValueError):
            demands.redundancy_strength_factor("rho_1_0")
        policy = {**vars(DemandPolicy()), "declared_by": "a", "declaration_date": "2026-11-10", "declaration_basis": "b",
                  "redundancy_basis": "rho_1_0"}
        self.assertTrue(any("redundancy_basis" in problem for problem in demands.demand_policy_problems(policy)))

    def test_the_conservative_basis_keeps_1_3_and_limits_every_design_as_sdc_d(self):
        self.assertEqual(demands.redundancy_strength_factor(CONSERVATIVE), 1.3)
        for sdc, limit_sdc in (("B", "D"), ("C", "D"), ("D", "D"), ("E", "E"), (None, "D")):
            factors = demands.redundancy_factors(CONSERVATIVE, sdc)
            self.assertEqual((factors["strength"], factors["drift_limit"], factors["limit_sdc"]), (1.3, 1.3, limit_sdc))

    def test_the_demonstrated_basis_uses_1_0_with_the_designs_own_category(self):
        self.assertEqual(demands.redundancy_strength_factor(DEMONSTRATED), 1.0)
        for sdc in ("B", "C", "D", "E", "F"):
            factors = demands.redundancy_factors(DEMONSTRATED, sdc)
            self.assertEqual((factors["strength"], factors["drift_limit"], factors["limit_sdc"]), (1.0, 1.0, sdc))
        with self.assertRaises(ValueError):
            demands.redundancy_factors(DEMONSTRATED, None)

    def test_the_strength_combinations_carry_the_declared_factor(self):
        for basis, rho in ((CONSERVATIVE, 1.3), (DEMONSTRATED, 1.0)):
            combinations = demands.strength_load_combinations(1.0, redundancy_factor=demands.redundancy_strength_factor(basis))
            self.assertEqual(max(abs(c["ex"]) for c in combinations if c["family"].startswith("seismic")), rho)


class ConditionTwo(unittest.TestCase):
    def test_condition_2_needs_no_type_1_two_bays_each_way_and_perimeter_framing(self):
        self.assertTrue(demands.redundancy_condition_2(3, 4, "perimeter_sfrs", "none")["verified"])
        self.assertTrue(demands.redundancy_condition_2(2, 2, "all_frames", "none")["verified"])
        self.assertFalse(demands.redundancy_condition_2(1, 4, "perimeter_sfrs", "none")["verified"])
        self.assertFalse(demands.redundancy_condition_2(3, 4, "perimeter_sfrs", "type_1")["verified"])
        self.assertFalse(demands.redundancy_condition_2(3, 4, "perimeter_sfrs", "unresolved")["verified"])
        self.assertFalse(demands.redundancy_condition_2(3, 4, None, "none")["verified"])
        self.assertFalse(demands.redundancy_condition_2(3, True, "perimeter_sfrs", "none")["verified"])

    def test_a_demonstrated_design_in_sdc_d_passes_at_1_0(self):
        row = demands.redundancy_demonstration_check("D", DEMONSTRATED, 1.0, drift(), 4, 3, "none")
        self.assertEqual((row["status"], row["demand"], row["capacity"]), ("pass", 1.0, 1.0))
        self.assertTrue(row["details"]["condition_2"]["verified"])

    def test_an_established_type_1_or_a_one_bay_side_fails_at_1_0(self):
        for label, bays in (("type_1", (4, 3)), ("none", (1, 3))):
            row = demands.redundancy_demonstration_check("D", DEMONSTRATED, 1.0, drift(), *bays, label)
            self.assertEqual((row["status"], row["capacity"]), ("fail", 1.3))

    def test_an_open_classification_is_not_evaluated_never_a_pass(self):
        for label in ("unresolved", None):
            row = demands.redundancy_demonstration_check("D", DEMONSTRATED, 1.0, drift(), 4, 3, label)
            self.assertEqual(row["status"], "not_evaluated")

    def test_sdc_c_needs_no_demonstration(self):
        row = demands.redundancy_demonstration_check("C", DEMONSTRATED, 1.0, drift(limit_sdc="C"), 4, 3, "unresolved")
        self.assertEqual((row["status"], row["capacity"]), ("pass", 1.0))

    def test_a_limit_taken_for_another_category_or_missing_numbers_do_not_pass(self):
        self.assertEqual(demands.redundancy_demonstration_check("C", DEMONSTRATED, 1.0, drift(limit_sdc="D"), 4, 3, "none")["status"],
                         "fail")
        self.assertEqual(demands.redundancy_demonstration_check("D", DEMONSTRATED, None, drift(), 4, 3, "none")["status"],
                         "not_evaluated")
        self.assertEqual(demands.redundancy_demonstration_check("D", DEMONSTRATED, 1.0, {}, 4, 3, "none")["status"],
                         "not_evaluated")
        self.assertEqual(demands.redundancy_demonstration_check("D", "rho_1_0", 1.0, drift(), 4, 3, "none")["status"],
                         "not_evaluated")

    def test_a_strength_factor_of_1_3_with_an_undivided_limit_is_judged_on_the_smaller(self):
        # SDC D, Type 1 established: 1.3 is required of both the combinations and the drift limit.
        row = demands.redundancy_demonstration_check("D", DEMONSTRATED, 1.3, drift(rho=1.0), 4, 3, "type_1")
        self.assertEqual((row["status"], row["demand"]), ("fail", 1.0))


class DriftReconstruction(unittest.TestCase):
    def test_the_conservative_reconstruction_is_unchanged(self):
        saved = screen(1.3, "D", 0.02 / 1.3)
        self.assertEqual(demands.reconstruct_drift_checks(saved, 2, 168.0, 2, 1)["integrity"]["status"], "pass")
        self.assertEqual(demands.reconstruct_drift_checks(saved, 2, 168.0, 2, 1, redundancy_basis=CONSERVATIVE)["integrity"]["status"],
                         "pass")
        forged = screen(1.0, "D", 0.02)
        self.assertEqual(demands.reconstruct_drift_checks(forged, 2, 168.0, 2, 1)["integrity"]["status"], "fail")
        self.assertEqual(demands.reconstruct_drift_checks(screen(1.3, "C", 0.02), 2, 168.0, 2, 1)["integrity"]["status"], "fail")

    def test_the_demonstrated_reconstruction_takes_the_table_row_and_refuses_1_3(self):
        for sdc in ("C", "D"):
            saved = screen(1.0, sdc, 0.02)
            self.assertEqual(demands.reconstruct_drift_checks(saved, 2, 168.0, 2, 1, redundancy_basis=DEMONSTRATED)["integrity"]["status"],
                             "pass")
        self.assertEqual(demands.reconstruct_drift_checks(screen(1.3, "D", 0.02 / 1.3), 2, 168.0, 2, 1,
                                                          redundancy_basis=DEMONSTRATED)["integrity"]["status"], "fail")
        self.assertEqual(demands.reconstruct_drift_checks(screen(1.0, "D", 0.02), 2, 168.0, 2, 1,
                                                          redundancy_basis="rho_1_0")["integrity"]["status"], "fail")


class ContractInventory(unittest.TestCase):
    def test_the_redundancy_row_is_required_only_under_the_demonstrated_basis(self):
        from Design import Code_Check_Contract as contract
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import grouped_fixture as gf
        key = ("regularity", "demands.redundancy", "")
        with gf.frame():
            state = gf.uniform_state()
            cfg = DesignConfig()
            self.assertNotIn(key, contract.expected_inventory(state, cfg)["exact"])
            declared = replace(cfg, demands=replace(cfg.demands, redundancy_basis=DEMONSTRATED))
            self.assertIn(key, contract.expected_inventory(state, declared)["exact"])


if __name__ == "__main__":
    unittest.main()
