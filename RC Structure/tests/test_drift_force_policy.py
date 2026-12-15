"""The drift force basis as a declared option of the design policy (2026-11-13). No solves.

Default: the strength-level ELF forces on the drift runs, nothing new declared. Under the design-model-period basis
the forces come from the computed period of the lateral design model (ASCE 7-22 12.8.6.1 exception, 12.8.6.2), the
screen declares them, and the saved-record verifier rebuilds the declaration: against the policy, Cs from the site
values, the base shear, every row's story shear and the strength-level shear beta keeps.
"""
import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import Structure_Parameters as sp                                                 # noqa: E402
from Design import Grouped_Design as gd                                           # noqa: E402
from Design import Perimeter_Systems as systems                                   # noqa: E402
from Design import SMRF_Demands as demands                                        # noqa: E402
from Design.Config import DemandPolicy, DesignConfig                              # noqa: E402
from Loads import Seismic_ELF as elf                                              # noqa: E402

STRENGTH_LEVEL = demands.DRIFT_FORCES_STRENGTH_LEVEL
DESIGN_MODEL = demands.DRIFT_FORCES_DESIGN_MODEL_PERIOD
COMPUTED = demands.DRIFT_FORCES_COMPUTED_PERIOD
POLICY = {"drift_force_basis": DESIGN_MODEL, "drift_period_factor": 1.0}
SITE = {"sds": 1.0, "sd1": 0.16, "s1": 0.2, "r": 8.0}


class Policy(unittest.TestCase):
    def test_the_default_policy_applies_the_strength_level_forces(self):
        self.assertEqual((DemandPolicy().drift_force_basis, DemandPolicy().drift_period_factor), (STRENGTH_LEVEL, 1.0))
        for policy in (DemandPolicy(), None, {"risk_category": "III"}):                 # the last: a policy saved earlier
            self.assertEqual(demands.drift_force_basis_id(policy), STRENGTH_LEVEL)
            self.assertEqual(demands.drift_period_factor(policy), 1.0)

    def test_the_names_of_the_forces_agree_between_the_modules(self):
        self.assertEqual(demands.DRIFT_FORCES_COMPUTED_PERIOD, elf.DRIFT_FORCES_COMPUTED_PERIOD)
        self.assertEqual(demands.DRIFT_FORCES_STRENGTH_LEVEL, elf.DRIFT_FORCES_STRENGTH_LEVEL)

    def test_the_basis_and_its_factor_are_read_and_checked(self):
        chosen = replace(DemandPolicy(), drift_force_basis=DESIGN_MODEL, drift_period_factor=0.85)
        self.assertEqual((demands.drift_force_basis_id(chosen), demands.drift_period_factor(chosen)), (DESIGN_MODEL, 0.85))
        with self.assertRaises(ValueError):
            demands.drift_force_basis_id({"drift_force_basis": "computed"})
        for bad in ({"drift_force_basis": DESIGN_MODEL, "drift_period_factor": 1.2},
                    {"drift_force_basis": DESIGN_MODEL, "drift_period_factor": 0.0},
                    {"drift_force_basis": DESIGN_MODEL, "drift_period_factor": True},
                    {"drift_period_factor": 0.85}):                                      # a factor without its basis
            with self.assertRaises(ValueError):
                demands.drift_period_factor(bad)

    def test_the_policy_validation_names_what_is_wrong(self):
        def drift_problems(**changes):
            return [p for p in demands.demand_policy_problems({**asdict(DemandPolicy()), **changes}) if "drift_" in p]

        self.assertEqual(drift_problems(), [])
        self.assertEqual(drift_problems(drift_force_basis=DESIGN_MODEL, drift_period_factor=0.85), [])
        self.assertEqual(len(drift_problems(drift_force_basis="computed")), 1)
        self.assertEqual(len(drift_problems(drift_force_basis=DESIGN_MODEL, drift_period_factor=1.5)), 1)
        self.assertEqual(len(drift_problems(drift_period_factor=0.85)), 1)
        old = {k: v for k, v in asdict(DemandPolicy()).items() if not k.startswith("drift_")}   # saved before the basis
        self.assertEqual([p for p in demands.demand_policy_problems(old) if "drift_" in p], [])


def screen_on_declared_forces(declared_by="design policy", factor=1.0, computed=2.0, strength_period=None,
                              basis=demands.STABILITY_BETA_STORY_STRENGTH):
    """A drift screen of the fixture frame on consistent declared forces, the analysis replaced by fixed displacements.
    Returns (screen, strength-level story forces)."""
    import grouped_fixture as gf
    from Design import Design_Driver as driver
    with gf.frame():
        cfg = DesignConfig()
        cfg = replace(cfg, demands=replace(cfg.demands, stability_beta_basis=basis,
                                           redundancy_basis=demands.REDUNDANCY_BASIS_DEMONSTRATED))
        ie = sp.seismic_design_basis(risk_category=cfg.demands.risk_category)["importance_factor"]
        period = max(factor * computed, strength_period or 0.0)
        cs = SITE["sd1"] / (period * SITE["r"] / ie)
        run_forces = [5.0 * k for k in range(1, sp.NUM_FLOOR + 1)]
        strength_forces = [10.0 * k for k in range(1, sp.NUM_FLOOR + 1)]
        forces = {"drift_force_basis": COMPUTED, "design_period_sec": period, "model_period_sec": computed,
                  "period_model": systems.CONTINUOUS_MODEL, "period_factor": factor, "strength_period_sec": strength_period,
                  "cs": cs, "seismic_weight_kip": sum(run_forces) / cs, "base_shear_kip": sum(run_forces),
                  "story_forces_kip": run_forces, "governing_bound": "Cs_max (period)",
                  "minimum_0_044_sds_ie_applied": False, "minimum_0_5_s1_applied": False}
        nodes = [f"{i},{j}" for j in range(sp.NUM_BAY_Y + 1) for i in range(sp.NUM_BAY_X + 1)]
        capacities = {k: {"x": 500.0, "y": 500.0} for k in range(1, sp.NUM_FLOOR + 1)}
        with mock.patch.object(driver, "_analyze_combination", return_value={"story_forces_kip": run_forces}), \
                mock.patch("Loads.Seismic_ELF.elf_story_forces", return_value={"story_forces_kip": strength_forces}), \
                mock.patch("Design.SMRF_Elastic.floor_xy_displacements",
                           side_effect=lambda k: {n: {"x": 0.05 * k, "y": 0.05 * k} for n in nodes}), \
                mock.patch("Design.SMRF_Elastic.gravity_weight_above_story",
                           side_effect=lambda k: 900.0 * (sp.NUM_FLOOR - k + 1)):
            screen = systems.drift_screen(1.0, None, cfg, None,
                                          stability={"capacity_kip": capacities, "source": "m", "problem": None},
                                          drift_forces={"elf": forces, "declared_by": declared_by})
        return json.loads(json.dumps(screen)), strength_forces, (sp.NUM_FLOOR, sp.STORY_H, sp.NUM_BAY_X, sp.NUM_BAY_Y), \
            cfg.demands.risk_category


class Reconstruction(unittest.TestCase):
    """SMRF_Demands.reconstruct_drift_checks on a screen that declares drift forces of ASCE 7-22 12.8.6."""

    def rebuild(self, screen, frame, risk, strength_forces, declared=None, policy=POLICY, site=SITE):
        declared = copy.deepcopy(screen["assumptions"]) if declared is None else declared
        return demands.reconstruct_drift_checks(screen, *frame, declared=declared, risk_category=risk,
                                                redundancy_basis=demands.REDUNDANCY_BASIS_DEMONSTRATED,
                                                drift_force_policy=policy, strength_story_forces=strength_forces,
                                                seismic=site)

    def status(self, result):
        return result["integrity"]["status"]

    def test_an_unchanged_screen_rebuilds(self):
        screen, strength_forces, frame, risk = screen_on_declared_forces()
        result = self.rebuild(screen, frame, risk, strength_forces)
        self.assertEqual(self.status(result), "pass", result["problems"] + result["differences"])
        stability = [c for c in result["checks"] if c["id"] == "demands.stability"]
        self.assertTrue(stability and all(c["status"] in ("pass", "fail") for c in stability))
        first = next(row for row in screen["stories"] if row["location"] == "story:1/Qx/x")
        self.assertAlmostEqual(first["story_shear_kip"], sum(screen["assumptions"]["drift_force_story_forces_kip"]), places=12)
        self.assertAlmostEqual(first["stability_demand_shear_kip"], sum(strength_forces), places=12)
        self.assertAlmostEqual(first["story_shear_demand_for_beta_kip"], sum(strength_forces), places=12)

    def test_the_period_factor_and_the_strength_period_are_part_of_the_declaration(self):
        screen, strength_forces, frame, risk = screen_on_declared_forces(factor=0.85, computed=2.0, strength_period=1.0)
        self.assertAlmostEqual(screen["assumptions"]["drift_force_period_sec"], 1.7, places=15)
        policy = {"drift_force_basis": DESIGN_MODEL, "drift_period_factor": 0.85}
        self.assertEqual(self.status(self.rebuild(screen, frame, risk, strength_forces, policy=policy)), "pass")
        self.assertEqual(self.status(self.rebuild(screen, frame, risk, strength_forces)), "fail")     # the policy says 1.0
        raised, strength_forces, frame, risk = screen_on_declared_forces(factor=0.85, computed=1.0, strength_period=0.95)
        self.assertEqual(raised["assumptions"]["drift_force_period_sec"], 0.95)
        self.assertEqual(self.status(self.rebuild(raised, frame, risk, strength_forces, policy=policy)), "pass")

    def test_a_changed_declaration_fails_the_integrity_row(self):
        screen, strength_forces, frame, risk = screen_on_declared_forces()

        def changed(**changes):
            other = copy.deepcopy(screen)
            other["assumptions"].update(changes)
            return self.status(self.rebuild(other, frame, risk, strength_forces))

        forces = list(screen["assumptions"]["drift_force_story_forces_kip"])
        self.assertEqual(changed(drift_force_story_forces_kip=[forces[0] / 2.0] + forces[1:]), "fail")       # not the base shear
        self.assertEqual(changed(drift_force_base_shear_kip=40.0), "fail")
        self.assertEqual(changed(drift_force_cs=screen["assumptions"]["drift_force_cs"] / 2.0), "fail")      # not Cs W
        self.assertEqual(changed(drift_force_period_sec=3.0), "fail")                   # not the factored computed period
        self.assertEqual(changed(drift_force_minimum_0_044_sds_ie_applied=True), "fail")
        self.assertEqual(changed(drift_force_period_model=systems.RELEASED_MODEL), "fail")   # not the model of the drift
        self.assertEqual(changed(drift_force_declared_by="comparison"), "fail")
        self.assertEqual(changed(drift_force_basis="something_else"), "fail")

    def test_the_policy_the_site_and_the_record_basis_must_agree_with_the_screen(self):
        screen, strength_forces, frame, risk = screen_on_declared_forces()
        self.assertEqual(self.status(self.rebuild(screen, frame, risk, strength_forces,
                                                  policy={"drift_force_basis": STRENGTH_LEVEL})), "fail")
        self.assertEqual(self.status(self.rebuild(screen, frame, risk, strength_forces, site={**SITE, "sd1": 0.32})), "fail")
        self.assertEqual(self.status(self.rebuild(screen, frame, risk, strength_forces, site={**SITE, "s1": 0.7})), "fail")
        declared = {**copy.deepcopy(screen["assumptions"]), "drift_force_period_factor": 0.85}
        self.assertEqual(self.status(self.rebuild(screen, frame, risk, strength_forces, declared=declared)), "fail")

    def test_a_row_must_carry_the_shear_of_the_declared_forces_and_the_strength_level_demand(self):
        screen, strength_forces, frame, risk = screen_on_declared_forces()
        other = copy.deepcopy(screen)
        row = next(r for r in other["stories"] if r["location"] == "story:2/Qx/x")
        row["story_shear_kip"] *= 0.5
        result = self.rebuild(other, frame, risk, strength_forces)
        self.assertEqual(self.status(result), "fail")
        self.assertTrue(any("declared drift forces" in item for item in result["differences"]))
        other = copy.deepcopy(screen)
        row = next(r for r in other["stories"] if r["location"] == "story:2/Qx/x")
        row["stability_demand_shear_kip"] *= 0.5                       # a smaller demand would lower beta
        rebuilt = {(c["id"], c["location"]): c for c in self.rebuild(other, frame, risk, strength_forces)["checks"]}
        self.assertEqual(rebuilt[("demands.stability", "story:2/Qx/x")]["status"], "not_evaluated")

    def test_a_screen_on_the_strength_level_forces_declares_nothing_and_needs_the_default_policy(self):
        screen, strength_forces, frame, risk = screen_on_declared_forces()
        plain = copy.deepcopy(screen)
        for key in [k for k in plain["assumptions"] if k.startswith("drift_force") or k == "stability_demand_shear"]:
            del plain["assumptions"][key]
        for row in plain["stories"]:
            row["story_shear_demand_for_beta_kip"] = row["story_shear_kip"]         # as a strength-level run saves it
            del row["stability_demand_shear_kip"]
        self.assertIsNone(demands.declared_drift_forces(plain["assumptions"], None, frame[0], 1.25,
                                                         {"drift_force_basis": STRENGTH_LEVEL}))
        with self.assertRaises(ValueError):
            demands.declared_drift_forces(plain["assumptions"], None, frame[0], 1.25, POLICY)
        forged = copy.deepcopy(plain)
        forged["stories"][0]["stability_demand_shear_kip"] = 1.0
        rebuilt = self.rebuild(forged, frame, risk, strength_forces, policy={"drift_force_basis": STRENGTH_LEVEL})
        location = forged["stories"][0]["location"]
        self.assertEqual({(c["id"], c["location"]): c for c in rebuilt["checks"]}[("demands.stability", location)]["status"],
                         "not_evaluated")


class DesignModelForces(unittest.TestCase):
    """Perimeter_Systems.design_model_drift_forces: the period of the model the drift is computed on."""

    def forces(self, two_system, factor=1.0, modes=None):
        cfg = DesignConfig()
        cfg = replace(cfg, demands=replace(cfg.demands, drift_force_basis=DESIGN_MODEL, drift_period_factor=factor))
        with mock.patch.multiple(sp, ASCE_R=8.0, ASCE_IE=1.25, ASCE_TL=8.0, ASCE_SDS=1.0, ASCE_SD1=0.6, ASCE_S1=0.6), \
                mock.patch.object(elf, "seismic_weight_per_floor", return_value=[1000.0] * 4), \
                mock.patch.object(elf, "floor_heights_ft", return_value=[12.0, 24.0, 36.0, 48.0]), \
                mock.patch.object(sp, "asce_approx_fundamental_period_sec", return_value=0.6), \
                mock.patch.object(sp, "asce_cu", return_value=1.4), \
                mock.patch.object(systems, "two_system", return_value=two_system), \
                mock.patch.object(systems.ops, "wipe"), mock.patch.object(systems.driver, "build_model") as build, \
                mock.patch.object(systems.driver, "run_modal_analysis", return_value=modes or []) as modal:
            return systems.design_model_drift_forces(0.70, cfg, "state"), build, modal

    def test_the_released_frame_gets_its_own_period_from_one_eigen_analysis(self):
        modes = [{"valid": False, "period": 9.0}, {"valid": True, "period": 1.10}, {"valid": True, "period": 0.90}]
        result, build, modal = self.forces(True, modes=modes)
        forces = result["elf"]
        self.assertEqual((result["declared_by"], result["solves"]), ("design policy", 1))
        self.assertEqual((build.call_count, modal.call_count), (1, 1))
        self.assertEqual((forces["model_period_sec"], forces["design_period_sec"], forces["period_model"]),
                         (1.10, 1.10, systems.RELEASED_MODEL))
        self.assertEqual(forces["strength_period_sec"], 0.70)             # min(0.70, Cu Ta = 0.84)
        self.assertEqual(forces["drift_force_basis"], COMPUTED)

    def test_the_factor_shortens_the_period_but_not_below_the_strength_period(self):
        result, _, _ = self.forces(True, factor=0.85, modes=[{"valid": True, "period": 1.10}])
        self.assertAlmostEqual(result["elf"]["design_period_sec"], 0.935, places=15)
        raised, _, _ = self.forces(True, factor=0.85, modes=[{"valid": True, "period": 0.80}])
        self.assertEqual((raised["elf"]["design_period_sec"], raised["elf"]["period_raised_to_strength_period"]), (0.70, True))

    def test_the_continuous_design_model_uses_the_period_already_computed(self):
        result, build, modal = self.forces(False)
        self.assertEqual((result["solves"], build.call_count, modal.call_count), (0, 0, 0))
        self.assertEqual((result["elf"]["model_period_sec"], result["elf"]["period_model"]), (0.70, systems.CONTINUOUS_MODEL))

    def test_a_model_without_a_valid_period_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.forces(True, modes=[{"valid": False, "period": 1.0}])


class Wiring(unittest.TestCase):
    def test_the_compatibility_run_takes_its_displacement_from_the_declared_forces(self):
        calls = []

        def displacements(*arguments, **keywords):
            calls.append(keywords)
            return {"axes": {}, "solves": 0}

        forces = {"elf": {"drift_force_basis": COMPUTED}}
        with mock.patch.object(systems, "two_system", return_value=True), \
                mock.patch.object(systems, "COMPATIBILITY_FAMILIES", ()), \
                mock.patch.object(systems, "design_displacements", side_effect=displacements):
            systems.compatibility_run(1.0, None, None, "s")
            systems.compatibility_run(1.0, None, None, "s", drift_forces=forces)
        self.assertEqual(calls, [{}, {"drift_forces": forces}])

    def test_the_vertical_stiffness_reads_the_story_shears_of_the_drift_runs(self):
        strength = {"story_forces_kip": [10.0, 20.0], "base_shear_kip": 30.0, "cs_basic": 0.1}
        self.assertIs(gd.drift_run_forces({"assumptions": {"cd": 5.5}}, strength), strength)
        self.assertIs(gd.drift_run_forces(None, strength), strength)
        declared = {"assumptions": {"drift_force_basis": COMPUTED, "drift_force_story_forces_kip": [4.0, 11.0],
                                    "drift_force_base_shear_kip": 15.0}}
        self.assertEqual(gd.drift_run_forces(declared, strength),
                         {"cs_basic": 0.1, "story_forces_kip": [4.0, 11.0], "base_shear_kip": 15.0})
        rows, shear, problems = gd.story_evidence({**declared, "stories": []}, gd.drift_run_forces(declared, strength), 2)
        self.assertEqual(shear, {1: 15.0, 2: 11.0})

    def test_the_evaluation_version_names_the_basis(self):
        self.assertEqual(gd.EVALUATION_VERSION, "grouped_candidate_evaluation_v11_drift_force_basis")


class TheRunner(unittest.TestCase):
    def test_the_runner_sets_the_basis_and_records_it_in_the_identity(self):
        import importlib.util
        import test_risk_category_option as risk
        from Model import Member_Groups as mg
        mg.clear()
        snapshot = dict(vars(sp))
        path = Path(gd.__file__).resolve().parents[1] / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_drift_forces", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        tmp = Path(tempfile.mkdtemp(prefix="ga_drift_"))
        try:
            (tmp / "case.json").write_text(json.dumps(risk.CASE), encoding="utf-8")
            common = ["--engine", "generation_v3", "--case-file", str(tmp / "case.json"), "--profile", risk.V2,
                      "--grouping", "system_three_story_v1", "--seed-column", "30", "30", "6", "--seed-beam", "16", "30", "5"]
            _s, default_cfg, _c, default = runner.prepare(runner.parser().parse_args(common))
            self.assertEqual((default_cfg.demands.drift_force_basis, default_cfg.demands.drift_period_factor),
                             (STRENGTH_LEVEL, 1.0))
            self.assertNotIn("design_config_overrides", default)
            _s, cfg, _c, request = runner.prepare(runner.parser().parse_args(
                common + ["--drift-force-basis", DESIGN_MODEL, "--drift-period-factor", "0.85"]))
            self.assertEqual((cfg.demands.drift_force_basis, cfg.demands.drift_period_factor), (DESIGN_MODEL, 0.85))
            self.assertEqual(request["design_config_overrides"],
                             {"demands.drift_force_basis": {"value": DESIGN_MODEL, "default": STRENGTH_LEVEL},
                              "demands.drift_period_factor": {"value": 0.85, "default": 1.0}})
            identity = request["evaluation_identity"]
            self.assertEqual((identity["policy"]["demands"]["drift_force_basis"],
                              identity["policy"]["demands"]["drift_period_factor"]), (DESIGN_MODEL, 0.85))
            self.assertNotEqual(identity["sha256"], default["evaluation_identity"]["sha256"])
            # Naming the defaults is the run without the options.
            _s, _cfg, _c, named = runner.prepare(runner.parser().parse_args(
                common + ["--drift-force-basis", STRENGTH_LEVEL, "--drift-period-factor", "1.0"]))
            self.assertNotIn("design_config_overrides", named)
            self.assertEqual(named["evaluation_identity"]["sha256"], default["evaluation_identity"]["sha256"])
            # A factor without its basis, or outside (0, 1], stops the run before any evaluation.
            for extra in (["--drift-period-factor", "0.85"],
                          ["--drift-force-basis", DESIGN_MODEL, "--drift-period-factor", "1.2"]):
                with self.assertRaises(ValueError):
                    runner.prepare(runner.parser().parse_args(common + extra))
            with self.assertRaises(SystemExit):
                runner.parser().parse_args(common + ["--drift-force-basis", "computed"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            mg.clear()
            for key in set(vars(sp)) - set(snapshot):
                delattr(sp, key)
            vars(sp).update(snapshot)


if __name__ == "__main__":
    unittest.main()
