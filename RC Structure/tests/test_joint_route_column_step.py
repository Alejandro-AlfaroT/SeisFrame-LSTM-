"""The joint route column_step_removed_v1 (Genetic_Operators v14, 2026-11-14).

At a joint shear failure whose column above is smaller than the joint core, the column above takes the core's size
and the core's own size step is withheld; everywhere else, and under the earlier routes, the proposals are the earlier
ones. Synthetic rows on the fixture frame: these tests establish the route's behaviour, not a structural benefit.
"""
import copy
import dataclasses
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import genetic_fixture as gfx  # noqa: E402
import grouped_fixture as gf  # noqa: E402
from Design.Config import DesignConfig  # noqa: E402
from Design import Genetic_Diagnostics as dg  # noqa: E402
from Design import Genetic_Generation as gen  # noqa: E402
from Design import Genetic_Operators as ops  # noqa: E402
from Design import Genetic_Search as ga  # noqa: E402

BASIS = "fixture-basis"


class Route(unittest.TestCase):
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
        pair = next(((tid, t) for tid, t in sorted(self.ctx["joint_types"].items())
                     if t.get("column_above_group") and t["column_above_group"] != t.get("core_group")), None)
        if pair is None:
            self.skipTest("the fixture frame has no joint with a column of another group above")
        self.tid, kind = pair
        self.core, self.above = kind["core_group"], kind["column_above_group"]
        self.above_index = self.size_gene(self.above)
        self.core_index = self.size_gene(self.core)
        if self.above_index == self.core_index:
            self.skipTest("the column above shares the core's size gene in the fixture")
        self.options = [tuple(o) for o in self.ctx["genes"][self.above_index]["options"]]
        self.core_size = tuple(self.ctx["genes"][self.core_index]["options"][self.ctx["genome"][self.core_index]])
        self.above_gene = self.ctx["genes"][self.above_index]["name"]
        self.core_gene = self.ctx["genes"][self.core_index]["name"]

    def tearDown(self):
        self.fixture.__exit__(None, None, None)

    def size_gene(self, gid):
        return next(i for i, g in enumerate(self.ctx["genes"]) if g["kind"] == "size" and gid in g["groups"])

    def make_step(self, steps_below=2):
        """The column above set ``steps_below`` square options under the core (fewer when the ladder is short)."""
        smaller = [i for i, o in enumerate(self.options) if o[0] == o[1] and o[0] < self.core_size[0]]
        if not smaller:
            self.skipTest("no smaller square option for the column above")
        self.ctx["genome"][self.above_index] = smaller[max(0, len(smaller) - steps_below)]
        return self.options[self.ctx["genome"][self.above_index]]

    def row(self):
        return {"id": "joint:shear", "reason": "joint_shear", "status": "fail", "applicable": True, "evidence_valid": True,
                "parent_identity": self.ctx["parent_identity"], "basis_identity": self.ctx["basis_identity"],
                "dependencies": {k: True for k in dg.RULES["joint_shear"][1]}, "demand": 2.0, "capacity": 1.0,
                "comparison": "<=", "units": "kip", "joint_type_id": self.tid, "joint_id": self.tid, "axis": "x"}

    def routed(self, policy):
        self.ctx["guided_policy"] = {} if policy is None else {"joint_route": policy}
        return ops.route(self.ctx, self.row())

    def levers(self, result):
        return sorted((p["requested_gene"], tuple(p["to"]) if isinstance(p["to"], (list, tuple)) else p["to"],
                       tuple(sorted(o["lever"] for o in p["origins"]))) for p in result["proposals"])

    def test_the_column_above_takes_the_size_of_the_joint_core(self):
        old = self.make_step(2)
        self.assertLess(old[0], self.core_size[0])
        result = self.routed(ops.JOINT_ROUTE_STEP)
        self.assertEqual(result["status"], "proposed")
        (step,) = [p for p in result["proposals"] if p["requested_gene"] == self.above_gene]
        self.assertEqual(tuple(step["to"]), self.core_size)                 # the core's size, whatever the distance
        self.assertEqual(tuple(step["from"]), old)
        self.assertEqual(sum(a != b for a, b in zip(self.ctx["genome"], step["requested_genome"])), 1)
        (origin,) = step["origins"]
        self.assertEqual((origin["lever"], origin["operator"], origin["reason"]), (ops.COLUMN_TO_CORE, "H4", "joint_shear"))
        self.assertEqual(origin["transition"], {"core_group": self.core, "above_group": self.above, "band": "upper_band"})
        # More than one square option apart: the step is removed in one move, not narrowed by one option.
        between = [o for o in self.options if o[0] == o[1] and old[0] < o[0] < self.core_size[0]]
        if between:
            self.assertNotEqual(tuple(step["to"]), min(between))

    def test_the_core_keeps_its_grade_step_and_its_size_step_is_withheld(self):
        self.make_step(1)
        result = self.routed(ops.JOINT_ROUTE_STEP)
        genes = {p["requested_gene"] for p in result["proposals"]}
        self.assertNotIn(self.core_gene, genes)                             # no larger core for this joint
        core_options = [tuple(o) for o in self.ctx["genes"][self.core_index]["options"]]
        has_larger_core = any(o[0] == o[1] and o[0] > self.core_size[0] for o in core_options)
        withheld = [w for w in result["withheld"] if w["lever"] == "column_up" and w["group"] == self.core]
        self.assertEqual(len(withheld), 1 if has_larger_core else 0)       # only a step that exists is withheld
        for item in withheld:
            self.assertTrue(item["reason"].startswith("column_size_step"))
        grade = next(g for g in self.ctx["genes"] if g["kind"] == "grade" and self.core in g["groups"])
        index = self.ctx["genes"].index(grade)
        if any(option > grade["options"][self.ctx["genome"][index]] for option in grade["options"]):
            self.assertIn(grade["name"], genes)

    def test_without_a_smaller_column_above_the_proposals_are_core_only(self):
        # The fixture seed has one column size over the height: nothing to remove.
        above = tuple(self.options[self.ctx["genome"][self.above_index]])
        if above[0] < self.core_size[0]:
            self.skipTest("the fixture seed already has a smaller column above")
        new, old = self.routed(ops.JOINT_ROUTE_STEP), self.routed(ops.JOINT_ROUTE_CORE)
        self.assertEqual(self.levers(new), self.levers(old))
        self.assertEqual(new["withheld"], old["withheld"])
        self.assertNotIn(ops.COLUMN_TO_CORE, {o["lever"] for p in new["proposals"] for o in p["origins"]})

    def test_the_earlier_routes_are_unchanged(self):
        old = self.make_step(2)
        larger = [o for o in self.options if o[0] == o[1] and o[0] > old[0]]
        above_route = self.routed(ops.JOINT_ROUTE_ABOVE)
        # core_and_column_above_v1: the core's own step and one square step of the column above, as before.
        (one_step,) = [p for p in above_route["proposals"] if p["requested_gene"] == self.above_gene]
        self.assertEqual(tuple(one_step["to"]), min(larger))
        self.assertEqual([o["lever"] for o in one_step["origins"]], ["column_up"])
        for policy in (None, ops.JOINT_ROUTE_CORE):
            result = self.routed(policy)
            self.assertNotIn(self.above_gene, {p["requested_gene"] for p in result["proposals"]})
        for policy in (None, ops.JOINT_ROUTE_CORE, ops.JOINT_ROUTE_ABOVE):
            result = self.routed(policy)
            self.assertNotIn(ops.COLUMN_TO_CORE, {o["lever"] for p in result["proposals"] for o in p["origins"]})
            self.assertFalse([w for w in result["withheld"] if str(w.get("reason", "")).startswith("column_size_step")])

    def test_only_a_joint_shear_failure_takes_the_route(self):
        self.make_step(2)
        self.ctx["guided_policy"] = {"joint_route": ops.JOINT_ROUTE_STEP}
        for reason in ("through_bar_depth", "hook_embedment"):
            row = {**self.row(), "id": f"joint:{reason}", "reason": reason,
                   "dependencies": {k: True for k in dg.RULES[reason][1]}}
            result = ops.route(self.ctx, row)
            self.assertNotIn(ops.COLUMN_TO_CORE, {o["lever"] for p in result["proposals"] for o in p["origins"]})
            self.assertNotIn(self.above_gene, {p["requested_gene"] for p in result["proposals"]})

    def test_the_proposal_passes_the_final_validation(self):
        self.make_step(2)
        result = self.routed(ops.JOINT_ROUTE_STEP)
        (step,) = [p for p in result["proposals"] if p["requested_gene"] == self.above_gene]
        ready = ops.finalize(self.ctx, step, step["requested_genome"], [])
        self.assertEqual(ready["status"], "ready_for_evaluation")
        self.assertEqual(tuple(ready["requested_change"]["to"]), self.core_size)
        self.assertIs(ready["engineering_accepted"], False)                 # a proposal, never a pass
        # A repair that left the column above smaller than requested but larger than before is still this lever's
        # direction; one that moved it down is refused.
        lower = [i for i, o in enumerate(self.options) if o[0] == o[1] and o[0] < self.options[self.ctx["genome"][self.above_index]][0]]
        if lower:
            moved_down = list(step["requested_genome"])
            moved_down[self.above_index] = lower[-1]
            refused = ops.finalize(self.ctx, step, moved_down, [])
            self.assertEqual((refused["status"], refused["reason"]), ("rejected", "repair_changed_intervention_direction"))


class Controller(unittest.TestCase):
    """The controller with the synthetic rule evaluator of the generation tests: under the declared route a step removal
    drawn from a stepped parent passes the profile repair and the final validation, reaches the proposal log with its
    lever and is evaluated as requested."""

    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.seed = gfx.seed_state()
        self.tmp = Path(tempfile.mkdtemp(prefix="ga_joint_route_"))

    def tearDown(self):
        self.fixture.__exit__(None, None, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def joint_row(ctx, tid):
        return {"id": f"joint:shear:{ctx['parent_identity'][:8]}", "reason": "joint_shear", "status": "fail",
                "applicable": True, "evidence_valid": True, "parent_identity": ctx["parent_identity"],
                "basis_identity": ctx["basis_identity"], "dependencies": {k: True for k in dg.RULES["joint_shear"][1]},
                "demand": 2.0, "capacity": 1.0, "comparison": "<=", "units": "kip", "joint_type_id": tid, "joint_id": tid,
                "axis": "x"}

    def propose(self, run, proposal, ctx, parent):
        chosen = copy.deepcopy(proposal)
        chosen["selected_operator"] = chosen["operator"]
        before = len(run.history)
        run._propose(chosen, phase="generation", ctx=ctx, parent=parent)
        return run.history[-1] if len(run.history) > before else None

    def test_a_step_removal_reaches_the_proposal_log_and_the_observation(self):
        from test_genetic_generation import RuleEvaluator
        config = gen.GenerationConfig(random_seed=11, population_size=2, offspring_per_generation=2, max_generations=3,
                                      max_evaluations=7, initialization_evaluations=1, guided_probability=1.0,
                                      joint_route_policy=ops.JOINT_ROUTE_STEP)
        run = gen.GenerationRun(self.seed, DesignConfig(), config, self.tmp / "run", case_id="fixture_case",
                                basis={"fixture": "synthetic evaluator", "seed": self.seed.identity()},
                                evaluator=RuleEvaluator(drift_column=34.0), verbose=False).start()
        self.addCleanup(run.close)
        run._initialization_step()                       # the seed, evaluated by the synthetic evaluator
        parent = run.history[0]
        ctx = run._parent_context(parent)
        self.assertEqual(ctx["guided_policy"]["joint_route"], ops.JOINT_ROUTE_STEP)
        # The synthetic evaluator keeps no capacity evidence, so the joint types are the fixture frame's own.
        reference = dg.parent_context(run.space, self.seed, basis_identity=BASIS, realized_identity="reference",
                                      capacity=gfx.capacity_evidence(self.seed))
        joint_types = ctx["joint_types"] or reference["joint_types"]

        def size_gene(gid):
            return next(i for i, g in enumerate(ctx["genes"]) if g["kind"] == "size" and gid in g["groups"])

        pair = next(((tid, t) for tid, t in sorted(joint_types.items())
                     if t.get("column_above_group") and t["column_above_group"] != t.get("core_group")
                     and size_gene(t["column_above_group"]) != size_gene(t["core_group"])), None)
        if pair is None:
            self.skipTest("the fixture frame has no joint whose column above has its own size gene")
        tid, kind = pair
        core_index, above_index = size_gene(kind["core_group"]), size_gene(kind["column_above_group"])
        core_gene, above_gene = ctx["genes"][core_index]["name"], ctx["genes"][above_index]["name"]
        ctx["joint_types"] = joint_types
        # A larger core from the one-size seed (the route's proposal where there is no step): this makes the step.
        larger_core = next((p for p in ops.route(ctx, self.joint_row(ctx, tid))["proposals"]
                            if p["requested_gene"] == core_gene), None)
        if larger_core is None:
            self.skipTest("the fixture seed has no larger core option")
        stepped = self.propose(run, larger_core, ctx, parent)
        if stepped is None:
            self.skipTest("the stepped design was not evaluated")
        options = [tuple(o) for o in ctx["genes"][core_index]["options"]]
        core_size = options[stepped["genome"][core_index]]
        self.assertLess(tuple(ctx["genes"][above_index]["options"][stepped["genome"][above_index]])[0], core_size[0])
        ctx2 = run._parent_context(stepped)
        ctx2["joint_types"] = ctx2["joint_types"] or joint_types
        routed = ops.route(ctx2, self.joint_row(ctx2, tid))
        (step,) = [p for p in routed["proposals"] if any(o["lever"] == ops.COLUMN_TO_CORE for o in p["origins"])]
        self.assertNotIn(core_gene, {p["requested_gene"] for p in routed["proposals"]})
        child = self.propose(run, step, ctx2, stepped)
        logged = [json.loads(line) for line in (self.tmp / "run" / "proposals.jsonl").read_text(encoding="utf-8").splitlines()][-1]
        self.assertEqual(logged["requested_gene"], above_gene)
        self.assertIn(ops.COLUMN_TO_CORE, [o["lever"] for o in logged["origins"]])
        if child is None:
            self.skipTest("the proposal was logged; its child was a known input and was not evaluated again")
        self.assertEqual(tuple(ctx["genes"][above_index]["options"][child["genome"][above_index]]), core_size)
        self.assertEqual(child["genome"][core_index], stepped["genome"][core_index])
        self.assertEqual(child["intervention"]["requested"]["gene"], above_gene)
        self.assertEqual(child["parent"], stepped["id"])


class Declaration(unittest.TestCase):
    def test_the_policy_is_one_of_the_joint_routes(self):
        self.assertEqual(ops.JOINT_ROUTE_POLICIES, (ops.JOINT_ROUTE_CORE, ops.JOINT_ROUTE_ABOVE, ops.JOINT_ROUTE_STEP))
        self.assertEqual(ops.JOINT_ROUTE_STEP, "column_step_removed_v1")
        self.assertTrue(ops._direction_valid(ops.COLUMN_TO_CORE, (30.0, 30.0), (36.0, 36.0)))
        self.assertFalse(ops._direction_valid(ops.COLUMN_TO_CORE, (36.0, 36.0), (36.0, 36.0)))
        self.assertFalse(ops._direction_valid(ops.COLUMN_TO_CORE, (36.0, 36.0), (30.0, 30.0)))

    def test_the_controller_accepts_it_and_declares_it_only_when_used(self):
        base = gen.GenerationConfig()
        base.validate()
        self.assertEqual(base.joint_route_policy, ops.JOINT_ROUTE_CORE)       # the default is the earlier rule
        self.assertNotIn("joint_route", gen.proposal_policy(base))
        declared = dataclasses.replace(base, joint_route_policy=ops.JOINT_ROUTE_STEP)
        declared.validate()
        self.assertEqual(gen.proposal_policy(declared)["joint_route"],
                         {"policy": ops.JOINT_ROUTE_STEP, "version": ops.VERSION})
        with self.assertRaises(ValueError):
            dataclasses.replace(base, joint_route_policy="one_size_always").validate()

    def test_the_runner_option(self):
        path = HERE.parent / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_joint_route", path)
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        action = next(a for a in run.parser()._actions if "--joint-route" in a.option_strings)
        self.assertEqual((tuple(action.choices), action.default), (ops.JOINT_ROUTE_POLICIES, None))
        self.assertEqual(run.V3_ONLY["joint_route"], ops.JOINT_ROUTE_CORE)


if __name__ == "__main__":
    unittest.main()
