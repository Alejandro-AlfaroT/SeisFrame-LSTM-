"""The perimeter-leaning lateral design basis (2026-11-14 design-basis correction): the interior (gravity) columns
released in bending in the design analyses, so the designated perimeter frames carry the whole lateral load while the
gravity system keeps its gravity load, its mass and its P-delta; the nonlinear model is never built that way."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                     # noqa: E402
import openseespy.opensees as ops                                               # noqa: E402
import Structure_Parameters as sp                                               # noqa: E402
from Analysis.Gravity import run_gravity_analysis                                # noqa: E402
from Design import Design_Driver as driver                                       # noqa: E402
from Design import Perimeter_Systems as systems                                  # noqa: E402
from Design import SMRF_Elastic as elastic                                       # noqa: E402
from Design.Config import DesignConfig                                           # noqa: E402
from Design.SMRF_Demands import (LATERAL_BASIS_PERIMETER_LEANING, LATERAL_BASIS_RELEASED_BEAMS,  # noqa: E402
                                 demand_policy_problems, lateral_design_basis_id)
from Loads import Gravity_Loads as gl                                            # noqa: E402
from Model import Build_Model as bm                                              # noqa: E402
from Model import Member_Groups as mg                                            # noqa: E402
from Model.Build_Model import floor_master_node, node_tag                         # noqa: E402

TOL = 1e-9


def system_state():
    return mg.GroupedDesign.uniform(gf.NX, gf.NY, gf.NZ, gf.COLUMN, gf.BEAM, policy_id=mg.SYSTEM_POLICY_ID)


def _interior(i, j):
    return 0 < i < gf.NX and 0 < j < gf.NY


def _solve(model, dead, live, axis=None, torsion=None, period=1.0):
    """One design-model solve: the combination's gravity and, along ``axis``, the strength-level ELF."""
    combination = {"id": "probe", "dead": dead, "live": live, "ex": float(axis == "x"), "ey": float(axis == "y"),
                   "live_pattern": "all"}
    with systems.lateral_model(model):
        elf = driver._analyze_combination(combination, period, torsion)
        ops.reactions()
    return elf


def _base_shares(dof):
    """(interior, perimeter) sums of the base reactions in ``dof`` (1 = x, 2 = y)."""
    interior = perimeter = 0.0
    for j in range(gf.NY + 1):
        for i in range(gf.NX + 1):
            value = ops.nodeReaction(node_tag(0, i, j), dof)
            if _interior(i, j):
                interior += value
            else:
                perimeter += value
    return interior, perimeter


class LeaningColumnsCarryNoLateralLoad(unittest.TestCase):
    def test_zero_gravity_elf_goes_to_the_perimeter_frames_only(self):
        with gf.frame():
            mg.install(system_state())
            shares = {}
            for model in ("perimeter_sfrs", "perimeter_leaning"):
                for axis, dof in (("x", 1), ("y", 2)):
                    elf = _solve(model, 0.0, 0.0, axis)
                    applied = sum(elf["story_forces_kip"])
                    interior, perimeter = _base_shares(dof)
                    # independent equilibrium: every base reaction against the applied base shear
                    self.assertAlmostEqual(interior + perimeter, -applied, delta=1e-6 * applied)
                    shares[(model, axis)] = interior / (interior + perimeter)
                    if model == "perimeter_leaning":
                        # story by story: the column shears of the story equal the story shear, interior columns none
                        for k in range(1, gf.NZ + 1):
                            story_shear = sum(elf["story_forces_kip"][k - 1:])
                            total = inner = 0.0
                            for member in mg.all_members():
                                if member.member_type != "column" or member.story_or_floor != k:
                                    continue
                                force = ops.eleForce(member.member_tag)[dof - 1]
                                total += force
                                if _interior(member.grid_i, member.grid_j):
                                    inner += force
                            self.assertAlmostEqual(abs(total), story_shear, delta=1e-6 * story_shear)
                            self.assertLess(abs(inner), TOL * story_shear)
            for axis in ("x", "y"):
                self.assertGreater(shares[("perimeter_sfrs", axis)], 0.01)     # the earlier model credits the interior
                self.assertLess(abs(shares[("perimeter_leaning", axis)]), TOL)

    def test_accidental_torsion_is_resisted_by_the_perimeter_alone(self):
        with gf.frame():
            mg.install(system_state())
            _solve("perimeter_leaning", 0.0, 0.0, "x", torsion={"ratio": 0.05, "amplification": 1.0})
            for member in mg.all_members():
                if member.member_type == "column" and _interior(member.grid_i, member.grid_j):
                    forces = ops.eleForce(member.member_tag)
                    self.assertLess(max(abs(forces[3]), abs(forces[4])), 1e-9)       # no bending moment
                    self.assertLess(abs(forces[5]), 1e-3)                            # negligible torque (kip-in)
                    self.assertLess(max(abs(forces[0]), abs(forces[1])), 1e-9)       # no shear


class GravityMassAndPDelta(unittest.TestCase):
    def test_gravity_load_and_mass_are_neither_lost_nor_duplicated(self):
        with gf.frame():
            mg.install(system_state())
            totals, masses = {}, {}
            for model in ("all_frames", "perimeter_sfrs", "perimeter_leaning"):
                _solve(model, 1.0, 1.0)
                totals[model] = sum(ops.nodeReaction(node_tag(0, i, j), 3)
                                    for j in range(gf.NY + 1) for i in range(gf.NX + 1))
                masses[model] = sum(ops.nodeMass(n)[0] for n in ops.getNodeTags())
                if model == "perimeter_leaning":
                    for member in mg.all_members():
                        if member.member_type == "column" and _interior(member.grid_i, member.grid_j):
                            self.assertGreater(abs(ops.eleForce(member.member_tag)[2]), 1.0)   # carries gravity load
            for model in totals:
                self.assertAlmostEqual(totals[model], totals["all_frames"], delta=1e-8 * abs(totals["all_frames"]))
                self.assertAlmostEqual(masses[model], masses["all_frames"], delta=1e-12 * masses["all_frames"])

    def test_leaning_columns_push_their_p_delta_onto_the_frames(self):
        with gf.frame():
            mg.install(system_state())
            _solve("perimeter_leaning", 1.0, 1.0, "x")
            pushed = 0.0
            for member in mg.all_members():
                if member.member_type != "column" or member.story_or_floor != 1 or not _interior(member.grid_i, member.grid_j):
                    continue
                forces = ops.eleForce(member.member_tag)
                # P delta / h, destabilizing; the column's own weight makes P vary along it, so the base shear lies
                # between the end axial forces times the chord rotation
                drift = ops.nodeDisp(member.node_j, 1) - ops.nodeDisp(member.node_i, 1)
                bounds = sorted(abs(forces[k] * drift / sp.STORY_H) for k in (2, 8))
                base = ops.nodeReaction(member.node_i, 1)
                self.assertGreaterEqual(abs(base), bounds[0] * (1 - 1e-6))
                self.assertLessEqual(abs(base), bounds[1] * (1 + 1e-6))
                self.assertGreater(base * drift, 0.0)                                  # in the direction of the drift
                pushed += base
            self.assertGreater(abs(pushed), 0.0)


class ReleasesAndLoads(unittest.TestCase):
    def test_interior_joints_are_fixed_against_rotation_only_in_the_leaning_model(self):
        with gf.frame():
            mg.install(system_state())
            with systems.lateral_model("perimeter_leaning"):
                nodes = elastic.leaning_joint_nodes()
            expected = [node_tag(k, i, j) for k in range(1, gf.NZ + 1) for j in range(gf.NY + 1)
                        for i in range(gf.NX + 1) if _interior(i, j)]
            self.assertEqual(sorted(nodes), sorted(expected))
            with systems.lateral_model("perimeter_sfrs"):
                self.assertEqual(elastic.leaning_joint_nodes(), [])

    def test_released_columns_and_negligible_torsion(self):
        with gf.frame():
            mg.install(system_state())
            tag = next(m.member_tag for m in mg.all_members()
                       if m.member_type == "column" and _interior(m.grid_i, m.grid_j))
            edge = next(m.member_tag for m in mg.all_members()
                        if m.member_type == "column" and m.grid_i == 0 and 0 < m.grid_j < gf.NY)
            with systems.lateral_model("perimeter_leaning"):
                self.assertEqual(elastic.beam_end_releases(tag, "column"), ("-releasez", 3, "-releasey", 3))
                self.assertEqual(elastic.beam_end_releases(edge, "column"), ())                # a frame column
                self.assertEqual(elastic.released_torsion_factor(tag, "column"), sp.LEANING_TORSION_RATIO)
                self.assertEqual(elastic.released_torsion_factor(edge, "column"), 1.0)
            with systems.lateral_model("perimeter_sfrs"):
                self.assertEqual(elastic.beam_end_releases(tag, "column"), ())
                self.assertEqual(elastic.released_torsion_factor(tag, "column"), 1.0)

    def test_a_released_transfer_beam_is_loaded_at_its_joints(self):
        with gf.frame():
            mg.install(system_state())
            beams = {("x", 1, 0): {0.25: 10.0}}
            couples = {("x", 1, 0): {0.5: 100.0}}
            for model in ("perimeter_sfrs", "perimeter_leaning"):
                with systems.lateral_model(model), mock.patch.object(gl.ops, "load") as load, \
                        mock.patch.object(gl.ops, "eleLoad") as ele_load:
                    gl._apply_floor_transfer(1, beams, couples, {}, {})
                if model == "perimeter_sfrs":
                    self.assertEqual(load.call_count, 0)
                    self.assertEqual(ele_load.call_count, 3)                           # the load and the couple pair
                    continue
                self.assertEqual(ele_load.call_count, 0)
                calls = {c.args[0]: c.args[3] for c in load.call_args_list}
                fz_i, fz_j = calls[node_tag(1, 0, 1)], calls[node_tag(1, 1, 1)]
                self.assertAlmostEqual(fz_i + fz_j, -10.0, places=12)                  # the couple pair sums to zero
                self.assertAlmostEqual(fz_j, -10.0 * 0.25 - 100.0 / gf.BAY_X, places=9)  # moments about the i joint

    def test_the_nonlinear_model_refuses_the_leaning_model(self):
        with gf.frame():
            mg.install(system_state())
            with systems.lateral_model("perimeter_leaning"):
                with self.assertRaises(mg.GroupedStateError):
                    bm.build_model()


class BasisSelection(unittest.TestCase):
    def test_the_policy_selects_the_model(self):
        cfg = DesignConfig()
        self.assertEqual(lateral_design_basis_id(cfg.demands), LATERAL_BASIS_RELEASED_BEAMS)
        self.assertEqual(lateral_design_basis_id({}), LATERAL_BASIS_RELEASED_BEAMS)        # saved before the basis
        leaning = replace(cfg, demands=replace(cfg.demands, lateral_design_basis=LATERAL_BASIS_PERIMETER_LEANING))
        with gf.frame():
            mg.install(system_state())
            self.assertEqual(systems.apply_lateral_design_basis(leaning), "perimeter_leaning")
            self.assertEqual(systems.design_model_for(), "perimeter_leaning")
            self.assertEqual(systems.apply_lateral_design_basis(cfg), "perimeter_sfrs")
            self.assertEqual(systems.design_model_for(), "perimeter_sfrs")
            mg.install(gf.uniform_state())
            self.assertEqual(systems.design_model_for(), "all_frames")                     # band policy
        with self.assertRaises(ValueError):
            lateral_design_basis_id({"lateral_design_basis": "no_such_basis"})
        self.assertTrue(any("lateral_design_basis" in p for p in demand_policy_problems({"lateral_design_basis": "x"})))

    def test_periods_order_continuous_released_leaning(self):
        with gf.frame():
            state = system_state()
            mg.install(state)
            periods = {}
            for model in ("perimeter_sfrs", "perimeter_leaning"):
                sp.SYSTEM_LATERAL_DESIGN_MODEL = model
                periods[model], used, _ = systems.design_model_period(1.0, state)
                self.assertEqual(used, model)
            whole = systems.model_period(state)
            self.assertLess(whole, periods["perimeter_sfrs"])
            self.assertLess(periods["perimeter_sfrs"], periods["perimeter_leaning"])

    def test_the_combination_solver_superposes_on_the_leaning_model(self):
        with gf.frame():
            state = system_state()
            mg.install(state)
            sp.SYSTEM_LATERAL_DESIGN_MODEL = "perimeter_leaning"
            solver = systems.CombinationSolver(1.0, None, state)
            solved = solver.analyze({"id": "e", "dead": 1.2, "live": 0.5, "ex": 1.0, "ey": 0.3, "live_pattern": "all"})
            self.assertEqual(solved["models"][mg.SYSTEM_SFRS], systems.MODEL_SFRS_LEANING)
            labels = {row["analysis_model"] for row in solved["members"].values()}
            self.assertEqual(labels, {systems.MODEL_SFRS_LEANING, systems.MODEL_GRAVITY})


if __name__ == "__main__":
    unittest.main()
