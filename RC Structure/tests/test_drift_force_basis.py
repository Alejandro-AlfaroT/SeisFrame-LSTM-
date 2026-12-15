"""The declared drift force basis and lateral model of a comparison (2026-11-12). No solves.

ASCE 7-22 12.8.6 permits, for drift only, forces from the computed period without the Cu Ta limit and without the lower
bound 0.044 SDS Ie; the lower bound 0.5 S1 / (R / Ie) stays. The design route passes none of the new arguments, so its
strength-level forces, its screen and its solver are untouched; a comparison that declares a basis gets the reduced
forces, the declared provenance, and a beta demand that stays at the strength-level story shear.
"""
import os
import sys
import unittest
from dataclasses import replace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import Structure_Parameters as sp                                                 # noqa: E402
from Design import Config as config                                               # noqa: E402
from Design import Perimeter_Systems as systems                                   # noqa: E402
from Design import SMRF_Demands as demands                                        # noqa: E402
from Design.Config import DesignConfig                                            # noqa: E402
from Loads import Seismic_ELF as elf                                              # noqa: E402

R_OVER_I = 8.0 / 1.25
LOW = {"ASCE_SDS": 0.40, "ASCE_SD1": 0.19, "ASCE_S1": 0.19}                        # no near-fault lower bound
HIGH = {"ASCE_SDS": 1.00, "ASCE_SD1": 0.60, "ASCE_S1": 0.60}                       # the 0.5 S1 lower bound applies


def site(values):
    return mock.patch.multiple(sp, ASCE_R=8.0, ASCE_IE=1.25, ASCE_TL=8.0, **values)


def building(ta=0.6, cu=1.5):
    """Four equal floors of 1000 kip at 12 ft, with a fixed Ta and Cu (no model)."""
    return (mock.patch.object(elf, "seismic_weight_per_floor", return_value=[1000.0] * 4),
            mock.patch.object(elf, "floor_heights_ft", return_value=[12.0, 24.0, 36.0, 48.0]),
            mock.patch.object(sp, "asce_approx_fundamental_period_sec", return_value=ta),
            mock.patch.object(sp, "asce_cu", return_value=cu))


class DriftCoefficient(unittest.TestCase):
    def test_the_0_044_lower_bound_is_not_applied_for_drift(self):
        with site(LOW):
            strength, drift = elf.seismic_response_coefficient(2.0), elf.drift_response_coefficient(2.0)
        self.assertAlmostEqual(strength["cs"], 0.044 * 0.40 * 1.25, places=15)       # the strength forces keep it
        self.assertAlmostEqual(drift["cs"], 0.19 / (2.0 * R_OVER_I), places=15)
        self.assertLess(drift["cs"], strength["cs"])
        self.assertEqual((drift["minimum_0_044_sds_ie_applied"], drift["minimum_0_5_s1_applied"], drift["cs_min"]),
                         (False, False, 0.0))

    def test_the_0_5_s1_lower_bound_stays_for_drift(self):
        with site(HIGH):
            strength, drift = elf.seismic_response_coefficient(3.0), elf.drift_response_coefficient(3.0)
        self.assertAlmostEqual(drift["cs"], 0.5 * 0.60 / R_OVER_I, places=15)        # above 0.6 / (3 R/Ie)
        self.assertGreater(drift["cs"], 0.60 / (3.0 * R_OVER_I))
        self.assertAlmostEqual(strength["cs"], 0.044 * 1.00 * 1.25, places=15)
        self.assertTrue(drift["minimum_0_5_s1_applied"])
        self.assertIn("0.5 S1", drift["governing_bound"])

    def test_a_short_period_keeps_the_basic_coefficient(self):
        with site(LOW):
            drift = elf.drift_response_coefficient(0.2)
        self.assertAlmostEqual(drift["cs"], 0.40 / R_OVER_I, places=15)
        self.assertEqual(drift["governing_bound"], "Cs_basic")

    def test_a_period_that_is_not_positive_is_refused(self):
        with site(LOW):
            for value in (0.0, -1.0, float("nan")):
                with self.assertRaises(ValueError):
                    elf.drift_response_coefficient(value)


class DriftForces(unittest.TestCase):
    def forces(self, *arguments, values=LOW, **keywords):
        patches = building()
        with site(values), patches[0], patches[1], patches[2], patches[3]:
            return elf.elf_drift_forces(*arguments, **keywords), elf.elf_story_forces(arguments[0])

    def test_the_computed_period_is_used_without_the_cu_ta_limit(self):
        drift, strength = self.forces(2.0, period_model="all_frames")
        self.assertAlmostEqual(strength["design_period_sec"], 0.9, places=14)         # Cu Ta = 1.5 x 0.6
        self.assertTrue(strength["period_capped_at_cu_ta"])
        self.assertEqual((drift["design_period_sec"], drift["period_capped_at_cu_ta"]), (2.0, False))
        self.assertAlmostEqual(drift["period_over_cu_ta"], 2.0 / 0.9, places=14)
        self.assertAlmostEqual(drift["base_shear_kip"], 0.19 / (2.0 * R_OVER_I) * 4000.0, places=10)
        self.assertLess(drift["base_shear_kip"], strength["base_shear_kip"])
        self.assertAlmostEqual(sum(drift["story_forces_kip"]), drift["base_shear_kip"], places=10)
        self.assertEqual(drift["vertical_distribution_k"], elf.vertical_distribution_exponent(2.0))

    def test_the_basis_and_the_period_model_are_recorded(self):
        drift, _ = self.forces(2.0, period_model="perimeter_sfrs", strength_period_sec=0.9)
        self.assertEqual((drift["drift_force_basis"], drift["period_model"], drift["model_period_sec"],
                          drift["strength_period_sec"], drift["period_factor"], drift["period_raised_to_strength_period"]),
                         (elf.DRIFT_FORCES_COMPUTED_PERIOD, "perimeter_sfrs", 2.0, 0.9, 1.0, False))

    def test_the_period_factor_shortens_the_period_but_not_below_the_strength_period(self):
        shortened, _ = self.forces(2.0, period_model="all_frames", strength_period_sec=0.9, period_factor=0.85)
        self.assertAlmostEqual(shortened["design_period_sec"], 1.7, places=15)
        raised, _ = self.forces(1.0, period_model="all_frames", strength_period_sec=0.9, period_factor=0.85)
        self.assertEqual((raised["design_period_sec"], raised["period_raised_to_strength_period"]), (0.9, True))

    def test_the_0_5_s1_bound_reaches_the_story_forces(self):
        drift, strength = self.forces(3.0, period_model="all_frames", values=HIGH)
        self.assertAlmostEqual(drift["base_shear_kip"], 0.5 * 0.60 / R_OVER_I * 4000.0, places=10)
        # The strength forces of the same building are at the Cu Ta period (0.9 s), far above the drift forces.
        self.assertAlmostEqual(strength["base_shear_kip"], 0.60 / (0.9 * R_OVER_I) * 4000.0, places=9)

    def test_bad_declarations_are_refused(self):
        for arguments, keywords in (((2.0,), {"period_model": ""}), ((0.0,), {"period_model": "all_frames"}),
                                    ((2.0,), {"period_model": "all_frames", "period_factor": 1.2}),
                                    ((2.0,), {"period_model": "all_frames", "period_factor": 0.0})):
            with self.assertRaises(ValueError):
                self.forces(*arguments, **keywords)

    def test_the_strength_forces_are_what_they_were(self):
        _, strength = self.forces(2.0, period_model="all_frames")
        self.assertAlmostEqual(strength["cs"], 0.19 / (0.9 * R_OVER_I), places=14)   # the Cu Ta period, as before
        self.assertEqual(strength["governing_bound"], "Cs_max (12.8-3)")
        self.assertNotIn("drift_force_basis", strength)
        with site(LOW):                                                            # and both lower bounds, as before
            self.assertEqual(elf.seismic_response_coefficient(5.0)["governing_bound"], "Cs_min (12.8-5/6)")


class StabilityDemand(unittest.TestCase):
    """evaluate_drift_and_stability: theta from the run's own shear, beta from the declared strength-level shear."""
    NODES = [f"{i},{j}" for j in range(2) for i in range(3)]

    def story(self, shear, strength_shear=None, capacity=400.0):
        row = {"id": "1/Qx", "height_in": 144.0, "node_deltas_in": {n: {"x": 0.25, "y": 0.25} for n in self.NODES},
               "expected_node_ids": self.NODES, "directions": ["x"], "story_shear_kip": {"x": shear},
               "gravity_above_kip": 10000.0, "story_shear_capacity_kip": {"x": capacity}}
        if strength_shear is not None:
            row["stability_demand_shear_kip"] = strength_shear
        return row

    def evaluate(self, story):
        return demands.evaluate_drift_and_stability([story], importance_factor=1.0, risk_category="II",
                                                    drift_limit_ratio=0.02, redundancy_factor=1.0,
                                                    seismic_design_category="D", second_order_included=True,
                                                    stability_beta_basis=demands.STABILITY_BETA_STORY_STRENGTH,
                                                    strength_redundancy_factor=1.0)

    def test_reduced_drift_forces_do_not_reduce_beta(self):
        strength_level = self.evaluate(self.story(300.0))["stories"][0]
        reduced = self.evaluate(self.story(150.0, {"x": 300.0}))["stories"][0]
        self.assertEqual(reduced["story_shear_demand_for_beta_kip"], 300.0)
        self.assertEqual((reduced["beta"], reduced["theta_limit"]), (strength_level["beta"], strength_level["theta_limit"]))
        self.assertAlmostEqual(reduced["beta"], 300.0 / 400.0, places=15)
        # theta is the ratio of the run's own displacement and shear: here the same displacement at half the shear.
        self.assertAlmostEqual(reduced["theta_raw"], 2.0 * strength_level["theta_raw"], places=12)

    def test_without_the_declaration_the_runs_own_shear_is_the_demand(self):
        row = self.evaluate(self.story(150.0))["stories"][0]
        self.assertEqual(row["story_shear_demand_for_beta_kip"], 150.0)

    def test_a_declared_demand_without_the_direction_is_not_evaluated(self):
        result = self.evaluate(self.story(150.0, {"y": 300.0}))
        stability = [c for c in result["checks"] if c["id"] == "demands.stability"]
        self.assertEqual([c["status"] for c in stability], ["not_evaluated"])


class DriftScreenWiring(unittest.TestCase):
    """Design_Driver._drift_screen with the analysis replaced by fixed displacements (no solve)."""

    def run_screen(self, drift_forces, basis=demands.STABILITY_BETA_UNITY, stability=None):
        import grouped_fixture as gf
        from Design import Design_Driver as driver
        with gf.frame():
            cfg = DesignConfig()
            cfg = replace(cfg, demands=replace(cfg.demands, stability_beta_basis=basis,
                                               redundancy_basis=demands.REDUNDANCY_BASIS_DEMONSTRATED))
            run_forces = [5.0 * k for k in range(1, sp.NUM_FLOOR + 1)]
            strength_forces = [10.0 * k for k in range(1, sp.NUM_FLOOR + 1)]
            nodes = [f"{i},{j}" for j in range(sp.NUM_BAY_Y + 1) for i in range(sp.NUM_BAY_X + 1)]
            with mock.patch.object(driver, "_analyze_combination", return_value={"story_forces_kip": run_forces}) as solve, \
                    mock.patch("Loads.Seismic_ELF.elf_story_forces", return_value={"story_forces_kip": strength_forces}), \
                    mock.patch("Design.SMRF_Elastic.floor_xy_displacements",
                               side_effect=lambda k: {n: {"x": 0.25 * k, "y": 0.25 * k} for n in nodes}), \
                    mock.patch("Design.SMRF_Elastic.gravity_weight_above_story",
                               side_effect=lambda k: 900.0 * (sp.NUM_FLOOR - k + 1)):
                arguments = (1.0, None, cfg, stability) + (() if drift_forces is None else (drift_forces,))
                return driver._drift_screen(*arguments), solve, sum(run_forces), sum(strength_forces)

    def declared(self, **extra):
        return {"elf": {"drift_force_basis": elf.DRIFT_FORCES_COMPUTED_PERIOD, "design_period_sec": 2.0,
                        "model_period_sec": 2.0, "period_model": "all_frames", "period_factor": 1.0,
                        "base_shear_kip": 50.0, "governing_bound": "Cs_max (period)",
                        "minimum_0_044_sds_ie_applied": False, "minimum_0_5_s1_applied": False, **extra}}

    def test_the_default_screen_passes_and_declares_nothing_new(self):
        screen, solve, _, _ = self.run_screen(None)
        self.assertFalse([key for key in screen["assumptions"] if key.startswith("drift_force") or key == "stability_demand_shear"])
        self.assertTrue(all(call.args[1:] == (1.0, None) and not call.kwargs for call in solve.call_args_list))
        self.assertEqual(len(solve.call_args_list), 2)

    def test_declared_forces_reach_both_runs_and_the_assumptions(self):
        forces = self.declared()
        screen, solve, _, _ = self.run_screen(forces)
        self.assertTrue(all(call.kwargs == {"forces": forces["elf"]} for call in solve.call_args_list))
        assumptions = screen["assumptions"]
        self.assertEqual((assumptions["drift_force_basis"], assumptions["drift_force_period_model"],
                          assumptions["drift_force_period_sec"], assumptions["drift_force_minimum_0_044_sds_ie_applied"]),
                         (elf.DRIFT_FORCES_COMPUTED_PERIOD, "all_frames", 2.0, False))
        self.assertEqual(assumptions["drift_force_declared_by"], "comparison")           # not the design policy

    def test_beta_keeps_the_strength_level_story_shear(self):
        capacities = {1: {"x": 500.0, "y": 500.0}}
        screen, _, run_base, strength_base = self.run_screen(self.declared(), demands.STABILITY_BETA_STORY_STRENGTH,
                                                             {"capacity_kip": capacities, "source": "m", "problem": None})
        first = {row["location"]: row for row in screen["stories"]}["story:1/Qx/x"]
        self.assertAlmostEqual(first["story_shear_kip"], run_base, places=12)                       # theta: the run's shear
        self.assertAlmostEqual(first["story_shear_demand_for_beta_kip"], strength_base, places=12)   # beta: strength level
        self.assertAlmostEqual(first["beta"], max(1.25 / 3.0, strength_base / 500.0), places=15)

    def test_an_undeclared_basis_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_screen({"elf": {"drift_force_basis": "something_else", "story_forces_kip": [1.0]}})


class ModelProvenance(unittest.TestCase):
    """Perimeter_Systems: the model of a comparison is named, set for the solve and recorded; the default is untouched."""

    def test_the_drift_screen_runs_on_the_named_model_and_records_it(self):
        seen = []

        def screen(*arguments):
            seen.append((sp.LATERAL_DESIGN_MODEL, len(arguments)))
            return {"assumptions": {"model": "m"}}

        forces = {"elf": {"drift_force_basis": elf.DRIFT_FORCES_COMPUTED_PERIOD}}
        with mock.patch.object(systems, "two_system", return_value=True), \
                mock.patch.object(systems.driver, "_drift_screen", side_effect=screen):
            default = systems.drift_screen(1.0, None, None, state="s")
            other = systems.drift_screen(1.0, None, None, state="s", model=systems.CONTINUOUS_MODEL, drift_forces=forces)
        self.assertEqual(seen, [(systems.RELEASED_MODEL, 4), (systems.CONTINUOUS_MODEL, 5)])
        self.assertEqual(default["assumptions"]["lateral_design_model"], systems.RELEASED_MODEL)
        self.assertEqual(other["assumptions"]["lateral_design_model"], systems.CONTINUOUS_MODEL)
        self.assertNotIn("released", other["assumptions"]["model"])

    def test_the_torsion_assessment_runs_on_the_named_model(self):
        seen = []
        with mock.patch.object(systems, "two_system", return_value=True), \
                mock.patch.object(systems.driver, "_torsion_assessment",
                                  side_effect=lambda *a: seen.append(sp.LATERAL_DESIGN_MODEL) or {}):
            default = systems.torsion_assessment(1.0, None, None, "s")
            other = systems.torsion_assessment(1.0, None, None, "s", model=systems.CONTINUOUS_MODEL)
        self.assertEqual(seen, [systems.RELEASED_MODEL, systems.CONTINUOUS_MODEL])
        self.assertEqual((default["lateral_design_model"], other["lateral_design_model"]),
                         (systems.RELEASED_MODEL, systems.CONTINUOUS_MODEL))

    def test_a_single_model_solver_reads_every_member_from_that_model(self):
        combination = {"id": "c", "dead": 1.2, "live": 1.0, "ex": 1.0, "ey": 0.0}
        with mock.patch.object(systems, "two_system", return_value=True), \
                mock.patch.object(systems.checks, "capture_member_actions", return_value={"1": {}}):
            solver = systems.CombinationSolver(1.0, {"ratio": 0.05}, "s", single_model=systems.CONTINUOUS_MODEL)
            with mock.patch.object(solver, "_solve", return_value={"base_shear_kip": 1.0}) as solve:
                solved = solver.analyze(combination)
            default = systems.CombinationSolver(1.0, None, "s")
        self.assertFalse(solver.two_system)
        self.assertTrue(default.two_system)
        self.assertEqual(solved["models"], {"all": systems.CONTINUOUS_MODEL})
        solve.assert_called_once_with(combination, systems.CONTINUOUS_MODEL, {"ratio": 0.05})

    def test_an_unknown_model_is_refused(self):
        with mock.patch.object(systems, "two_system", return_value=True):
            with self.assertRaises(ValueError):
                systems.CombinationSolver(1.0, None, "s", single_model="some_other_model")


class BeamReinforcementCap(unittest.TestCase):
    """The practical beam reinforcement ceiling of 0.0175 is not part of this change and still holds."""

    def test_the_ceiling_is_0_0175_and_a_larger_value_is_refused(self):
        cfg = DesignConfig()
        self.assertEqual(config.BEAM_PRACTICAL_RATIO_AUTHORIZED_MAX, 0.0175)
        self.assertEqual(config.validate_beam_practical_ceiling(cfg), 0.0175)
        with self.assertRaises(ValueError):
            config.validate_beam_practical_ceiling(replace(cfg, rebar=replace(cfg.rebar, rho_beam_practical_max=0.02)))
        with self.assertRaises(ValueError):
            config.with_beam_practical_ratio(cfg, 0.0180)


if __name__ == "__main__":
    unittest.main()
