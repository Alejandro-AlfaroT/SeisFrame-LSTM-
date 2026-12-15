"""Stiffness-sized H5 drift steps and the severity_preferred_jumps_v2 branch guard (2026-11-08).

Synthetic diagnostics on the fixture frame's real catalogs: routing and selection semantics only. A member stiffness
ratio is never a building drift result; the full evaluation decides.
"""
import argparse
import copy
import dataclasses
import importlib.util
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import genetic_fixture as gfx  # noqa: E402
import grouped_fixture as gf  # noqa: E402
from Design import Genetic_Diagnostics as dg  # noqa: E402
from Design import Genetic_Generation as gen  # noqa: E402
from Design import Genetic_Operators as ops  # noqa: E402
from Design import Genetic_Search as ga  # noqa: E402

BASIS = "fixture-basis"
COLUMN_GENE, BEAM_GENE = "s01_03__sfrs_column", "s01_03__sfrs_beam"


def drift(ctx, demand, story=1, axis="x"):
    deps = dg.RULES["story_drift"][1]
    return {"id": "synthetic:story_drift", "reason": "story_drift", "status": "fail", "applicable": True,
            "evidence_valid": True, "parent_identity": ctx["parent_identity"], "basis_identity": ctx["basis_identity"],
            "dependencies": {k: True for k in deps}, "demand": demand, "capacity": 1.0, "comparison": "<=",
            "units": "synthetic_test_units", "synthetic": True, "story": story, "axis": axis}


def sized_origins(routed):
    return [o for p in routed["proposals"] for o in p["origins"] if o.get("step") == "drift_sized"]


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gf.frame():
            cls.seed = gfx.seed_state()
            cls.space = ga.DesignSpace(cls.seed)
            cls.base = dg.parent_context(cls.space, cls.seed, basis_identity=BASIS, realized_identity="parent-A",
                                         capacity=gfx.capacity_evidence(cls.seed))

    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.ctx = copy.deepcopy(self.base)

    def tearDown(self):
        self.fixture.__exit__(None, None, None)

    def gene(self, name):
        index = next(i for i, g in enumerate(self.ctx["genes"]) if g["name"] == name)
        return index, self.ctx["genes"][index], [tuple(o) for o in self.ctx["genes"][index]["options"]]

    def group_of(self, name):
        return self.gene(name)[1]["groups"][0]


class SizedOption(Fixture):
    def test_the_smallest_larger_column_whose_stiffness_reaches_the_utilization(self):
        index, _gene, options = self.gene(COLUMN_GENE)
        self.ctx["genome"][index] = 0
        old = options[0]
        larger = sorted((x for x in options if x[0] == x[1] and x[0] > old[0]), key=lambda x: x[0] ** 4)
        self.assertGreater(len(larger), 2)
        for k, x in enumerate(larger):
            ratio = x[0] ** 4 / old[0] ** 4
            sized = ops.stiffness_sized_option(self.ctx, self.group_of(COLUMN_GENE), "column_up", ratio)
            self.assertEqual(tuple(sized["option"]), x)
            self.assertEqual(sized["outcome"], "reaches_utilization_estimated")
            self.assertAlmostEqual(sized["estimate"]["estimated_utilization"], 1.0)
            self.assertEqual(sized["estimate"]["rank_in_direction"], k + 1)

    def test_beyond_the_catalog_the_stiffest_option_is_asked_and_said_so(self):
        index, _gene, options = self.gene(COLUMN_GENE)
        self.ctx["genome"][index] = 0
        sized = ops.stiffness_sized_option(self.ctx, self.group_of(COLUMN_GENE), "column_up", 1.0e6)
        self.assertEqual(tuple(sized["option"]), max((x for x in options if x[0] == x[1]), key=lambda x: x[0]))
        self.assertEqual(sized["outcome"], "stiffest_within_bound")
        self.assertGreater(sized["estimate"]["estimated_utilization"], 1.0)

    def test_a_parent_at_the_catalog_end_has_no_larger_option(self):
        index, _gene, options = self.gene(COLUMN_GENE)
        self.ctx["genome"][index] = options.index(max((x for x in options if x[0] == x[1]), key=lambda x: x[0]))
        sized = ops.stiffness_sized_option(self.ctx, self.group_of(COLUMN_GENE), "column_up", 2.0)
        self.assertEqual((sized["option"], sized["outcome"], sized["estimate"]), (None, "no_larger_option", None))

    def test_a_deeper_beam_keeps_at_least_its_width(self):
        index, _gene, options = self.gene(BEAM_GENE)
        old = options[self.ctx["genome"][index]]
        sized = ops.stiffness_sized_option(self.ctx, self.group_of(BEAM_GENE), "depth", 1.5)
        if sized["option"] is None:
            self.skipTest("the fixture beam is at its deepest option")
        new = tuple(sized["option"])
        self.assertGreater(new[1], old[1])
        self.assertGreaterEqual(new[0], old[0])
        self.assertAlmostEqual(sized["estimate"]["stiffness_ratio"], new[0] * new[1] ** 3 / (old[0] * old[1] ** 3))

    def test_only_size_genes_and_drift_levers(self):
        self.assertIsNone(ops.stiffness_sized_option(self.ctx, "no_such_group", "column_up", 2.0))
        self.assertIsNone(ops.stiffness_sized_option(self.ctx, self.group_of(BEAM_GENE), "width", 2.0))


class H5Routing(Fixture):
    def routed(self, policy, demand):
        ctx = copy.deepcopy(self.ctx)
        if policy is not None:
            ctx["guided_policy"] = {**(ctx.get("guided_policy") or {}), "drift_jump": policy}
        return ops.route(ctx, drift(ctx, demand))

    def test_without_the_policy_h5_is_unchanged(self):
        plain = self.routed(None, 2.0)
        self.assertEqual(self.routed(ops.DRIFT_NONE, 2.0), plain)
        self.assertEqual(sized_origins(plain), [])
        self.assertNotIn("drift_sized", plain)

    def test_a_severe_drift_adds_sized_options_and_keeps_the_local_steps(self):
        plain, sized = self.routed(None, 2.0), self.routed(ops.DRIFT_SIZED, 2.0)
        local = {tuple(p["requested_genome"]) for p in plain["proposals"]}
        offered = {tuple(p["requested_genome"]) for p in sized["proposals"]}
        self.assertTrue(local <= offered)
        origins = sized_origins(sized)
        self.assertTrue(origins)
        for origin in origins:
            self.assertEqual(origin["reason"], "story_drift")
            estimate = origin["drift"]
            self.assertAlmostEqual(estimate["estimated_utilization"], 2.0 / estimate["stiffness_ratio"])
        self.assertEqual({row["lever"] for row in sized["drift_sized"]} - {"column_up", "depth"}, set())
        for p in sized["proposals"]:
            self.assertEqual(sum(a != b for a, b in zip(self.ctx["genome"], p["requested_genome"])), 1)

    def test_below_the_trigger_no_sized_option(self):
        routed = self.routed(ops.DRIFT_SIZED, ops.DRIFT_SIZED_TRIGGER * 0.99)
        self.assertEqual(sized_origins(routed), [])
        self.assertEqual(routed["proposals"], self.routed(None, ops.DRIFT_SIZED_TRIGGER * 0.99)["proposals"])


class BranchGuard(unittest.TestCase):
    POOL = {"eligible": [{"key": "beam_flexure|g", "genome": [1, 2]}]}

    def test_v1_keeps_its_share(self):
        table = [{"key": "beam_flexure|g", "weight": 1.0, "genomes": [[1, 2]]},
                 {"key": "story_drift|1", "weight": 1.0, "genomes": [[3, 4]]}]
        self.assertEqual(ops._preferred_alpha({"policy": ops.PREFERRED, "preferred_share": 0.8}, self.POOL, table),
                         (0.8, None))

    def test_v2_scales_by_the_weight_the_pool_addresses(self):
        v2 = {"policy": ops.PREFERRED_V2, "preferred_share": 0.8}
        alone = [{"key": "beam_flexure|g", "weight": 1.0, "genomes": [[1, 2]]}]
        self.assertAlmostEqual(ops._preferred_alpha(v2, self.POOL, alone)[0], 0.8)
        apart = alone + [{"key": "story_drift|1", "weight": 1.0, "genomes": [[3, 4]]}]
        alpha, guard = ops._preferred_alpha(v2, self.POOL, apart)
        self.assertAlmostEqual(alpha, 0.4)
        self.assertEqual(guard["addressed_keys"], ["beam_flexure|g"])
        shared = alone + [{"key": "story_drift|1", "weight": 1.0, "genomes": [[3, 4], [1, 2]]}]
        alpha, guard = ops._preferred_alpha(v2, self.POOL, shared)                  # the jump also addresses drift
        self.assertAlmostEqual(alpha, 0.8)
        self.assertEqual(guard["addressed_keys"], ["beam_flexure|g", "story_drift|1"])
        self.assertEqual(ops._preferred_alpha(v2, {"eligible": []}, apart), (0.0, None))

    def test_v2_keeps_v1_when_beam_flexure_is_the_only_failure_family(self):
        # Two beam-flexure keys, one without an eligible pool genome (below the severe utilization, or its jumps
        # excluded): the demand-sized jumps serve that family, so the allocation stays v1's.
        v2 = {"policy": ops.PREFERRED_V2, "preferred_share": 0.8}
        table = [{"key": "member_strength|s01_03__sfrs_beam", "reason": "beam_flexure", "weight": 0.8, "genomes": [[1, 2]]},
                 {"key": "member_strength|s04_04__sfrs_beam", "reason": "beam_flexure", "weight": 0.32,
                  "genomes": [[5, 6]]}]
        alpha, guard = ops._preferred_alpha(v2, self.POOL, table)
        self.assertAlmostEqual(alpha, 0.8)
        self.assertEqual(guard["addressed_weight_share"], 1.0)
        self.assertEqual(guard["neutral_keys"], ["member_strength|s04_04__sfrs_beam"])
        drift = table + [{"key": "story_drift|s01_03", "reason": "story_drift", "weight": 1.12, "genomes": [[7, 8]]}]
        alpha, _guard = ops._preferred_alpha(v2, self.POOL, drift)
        # The unaddressed beam key stays neutral; the drift key moves its share into the normal branch.
        self.assertAlmostEqual(alpha, 0.8 * 0.8 / (0.8 + 1.12))


class GoverningDrift(unittest.TestCase):
    def test_the_record_keeps_the_governing_drift_before_and_after(self):
        def checks(*pairs):
            return {f"drift|demands.story_drift|story:{k}/Qx/x": {"s": "fail" if u > 1 else "pass", "u": u, "v": 0.0,
                                                                  "b": "b"} for k, u in pairs}
        parent = {"checks": {**checks((3, 3.0165), (7, 1.6021)), "joints|scwb|j": {"s": "fail", "u": 1.2, "v": 0.2}}}
        child = {"checks": checks((3, 1.8909), (7, 1.1759))}
        drift = gen._governing_drift(parent, child)
        self.assertEqual((drift["parent_utilization"], drift["child_utilization"], drift["lower"]), (3.0165, 1.8909, True))
        self.assertEqual(drift["parent_row"], "drift|demands.story_drift|story:3/Qx/x")
        self.assertIsNone(gen._governing_drift(parent, {"checks": {}})["lower"])


class DrawKinds(unittest.TestCase):
    JUMP = {"step": "demand_sized", "jump": {"matched": {"scope": "shortlisted_option"}}}

    def test_a_drift_sized_step_is_not_a_local_step(self):
        self.assertEqual(gen.jump_draw_kind([self.JUMP]), "jump")
        self.assertEqual(gen.jump_draw_kind([self.JUMP, {"step": "drift_sized"}]), "jump")
        self.assertEqual(gen.jump_draw_kind([self.JUMP, {"step": "drift_sized"}, {"reason": "beam_flexure"}]),
                         "annotated_local_step")
        self.assertIsNone(gen.jump_draw_kind([{"step": "drift_sized"}]))


class Configuration(unittest.TestCase):
    def test_the_policy_is_validated_and_declared_only_when_used(self):
        base = gen.GenerationConfig()
        self.assertEqual(base.drift_jump_policy, ops.DRIFT_NONE)
        base.validate()
        with self.assertRaises(ValueError):
            dataclasses.replace(base, drift_jump_policy="bigger_please").validate()
        self.assertNotIn("drift_jump", gen.proposal_policy(base))
        sized = dataclasses.replace(base, drift_jump_policy=ops.DRIFT_SIZED)
        sized.validate()
        declared = gen.proposal_policy(sized)["drift_jump"]
        self.assertEqual((declared["policy"], declared["trigger_utilization"]), (ops.DRIFT_SIZED, ops.DRIFT_SIZED_TRIGGER))

    def test_v2_needs_the_demand_sized_beam_jumps_like_v1(self):
        with self.assertRaises(ValueError):
            dataclasses.replace(gen.GenerationConfig(), guided_selection=ops.PREFERRED_V2).validate()

    def test_the_runner_option(self):
        path = HERE.parent / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_drift_steps", path)
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        action = next(a for a in run.parser()._actions if "--drift-jumps" in a.option_strings)
        self.assertEqual((tuple(action.choices), action.default), (ops.DRIFT_POLICIES, None))
        self.assertEqual(run.V3_ONLY["drift_jumps"], ops.DRIFT_NONE)
        guided = next(a for a in run.parser()._actions if "--guided-selection" in a.option_strings)
        self.assertIn(ops.PREFERRED_V2, guided.choices)
        self.assertIsInstance(run.parser(), argparse.ArgumentParser)


if __name__ == "__main__":
    unittest.main()
