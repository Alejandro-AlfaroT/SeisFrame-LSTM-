"""The column order grade_first_v1 (Genetic_Operators v15, owner decision 2026-11-14).

Where a failing column is offered its own size step beside its family's grade step (the strong-column row, the column
strength and capacity shear rows, joint shear), the size step is withheld while that family has a higher concrete
grade left, and proposed again at the top grade. The drift and stability route, the column moves that answer geometry
and every beam row are untouched, and without the policy (or with the default named) the proposals are the earlier
ones. Synthetic rows on the fixture frame: these tests establish the route's behaviour, not a structural benefit.
"""
import copy
import dataclasses
import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import genetic_fixture as gfx  # noqa: E402
import grouped_fixture as gf  # noqa: E402
import test_genetic_operators as base  # noqa: E402
from Design.Config import DesignConfig  # noqa: E402
from Design import Genetic_Diagnostics as dg  # noqa: E402
from Design import Genetic_Generation as gen  # noqa: E402
from Design import Genetic_Operators as ops  # noqa: E402
from Design import Genetic_Search as ga  # noqa: E402

# The rows that offer a column its own size step beside its family grade step.
COLUMN_REASONS = ("scwb", "column_pm", "column_capacity_shear", "column_line_exhausted", "joint_shear")


class Route(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gf.frame():
            cls.seed = gfx.seed_state()
            cls.space = ga.DesignSpace(cls.seed)
            cls.base = dg.parent_context(cls.space, cls.seed, basis_identity=base.BASIS, realized_identity="parent-A",
                                         capacity=gfx.capacity_evidence(cls.seed))

    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.ctx = copy.deepcopy(self.base)
        self.rows = {d["reason"]: d for d in base.all_diagnostics(self.ctx)}

    def tearDown(self):
        self.fixture.__exit__(None, None, None)

    def routed(self, reason, policy, **other):
        self.ctx["guided_policy"] = {**other, **({} if policy is None else {"column_order": policy})}
        return ops.route(self.ctx, self.rows[reason])

    @staticmethod
    def by_lever(result, lever):
        return sorted((p["requested_gene"], str(p["to"]), o["target_group"]) for p in result["proposals"]
                      for o in p["origins"] if o["lever"] == lever)

    @staticmethod
    def without(result, lever):
        """The proposals that are not ``lever`` steps, order kept."""
        return [p for p in result["proposals"] if all(o["lever"] != lever for o in p["origins"])]

    def column_grade_genes(self):
        columns = {gid for gid, g in self.ctx["groups"].items() if g["member_type"] == "column"}
        return [i for i, g in enumerate(self.ctx["genes"]) if g["kind"] == "grade" and columns & set(g["groups"])]

    def test_the_size_step_is_withheld_while_the_family_has_a_higher_grade_left(self):
        for reason in COLUMN_REASONS:
            with self.subTest(reason=reason):
                earlier, first = self.routed(reason, None), self.routed(reason, ops.COLUMN_ORDER_GRADE_FIRST)
                sizes = self.by_lever(earlier, "column_up")
                self.assertTrue(sizes)                                   # the fixture seed has a larger column
                self.assertTrue(self.by_lever(earlier, "grade_up"))      # and a higher grade
                self.assertEqual(self.by_lever(first, "column_up"), [])
                self.assertEqual(self.by_lever(first, "grade_up"), self.by_lever(earlier, "grade_up"))
                self.assertEqual(self.without(first, "column_up"), self.without(earlier, "column_up"))
                held = [w for w in first["withheld"] if str(w["reason"]).startswith("grade_step_available")]
                self.assertEqual(sorted(w["group"] for w in held), sorted(group for _g, _t, group in sizes))
                self.assertTrue(all(w["lever"] == "column_up" for w in held))
                self.assertEqual([w for w in first["withheld"] if w not in held], earlier["withheld"])

    def test_at_the_top_grade_the_size_step_is_proposed_as_before(self):
        for index in self.column_grade_genes():
            self.ctx["genome"][index] = len(self.ctx["genes"][index]["options"]) - 1
        for reason in COLUMN_REASONS:
            with self.subTest(reason=reason):
                earlier, first = self.routed(reason, None), self.routed(reason, ops.COLUMN_ORDER_GRADE_FIRST)
                self.assertTrue(self.by_lever(first, "column_up"))
                self.assertEqual(self.by_lever(first, "grade_up"), [])   # nothing left to raise
                self.assertEqual((first["proposals"], first["withheld"]), (earlier["proposals"], earlier["withheld"]))

    def test_without_the_policy_and_with_the_default_named_the_proposals_are_the_earlier_ones(self):
        for reason in dg.RULES:
            with self.subTest(reason=reason):
                self.assertEqual(self.routed(reason, ops.COLUMN_ORDER_BOTH), self.routed(reason, None))

    def test_drift_geometry_and_beam_rows_are_untouched(self):
        for reason in dg.RULES:
            if reason in COLUMN_REASONS:
                continue
            with self.subTest(reason=reason):
                self.assertEqual(self.routed(reason, ops.COLUMN_ORDER_GRADE_FIRST), self.routed(reason, None))
        # the drift route keeps its own order under its own policy: the section first, the grades held back
        for drift in ("story_drift", "story_stability"):
            with self.subTest(reason=drift):
                earlier = self.routed(drift, None, drift_jump=ops.DRIFT_SIZED_V3)
                first = self.routed(drift, ops.COLUMN_ORDER_GRADE_FIRST, drift_jump=ops.DRIFT_SIZED_V3)
                self.assertEqual(first, earlier)
                self.assertTrue(self.by_lever(first, "column_up"))
                self.assertFalse([w for w in first["withheld"] if str(w["reason"]).startswith("grade_step_available")])

    def test_the_capacity_shear_floor_rule_keeps_its_own_reason(self):
        self.rows["column_capacity_shear"]["cage_at_ratio_floor"] = True
        earlier = self.routed("column_capacity_shear", None)
        first = self.routed("column_capacity_shear", ops.COLUMN_ORDER_GRADE_FIRST)
        self.assertEqual(first, earlier)
        self.assertEqual(self.by_lever(first, "column_up"), [])
        self.assertTrue(all(str(w["reason"]).startswith("cage_at_minimum_ratio") for w in first["withheld"]))

    def test_the_column_above_still_takes_the_size_of_the_joint_core(self):
        kind_id = self.rows["joint_shear"]["joint_type_id"]
        pair = next(((tid, t) for tid, t in sorted(self.ctx["joint_types"].items())
                     if t.get("column_above_group") and t["column_above_group"] != t.get("core_group")), None)
        if pair is None:
            self.skipTest("the fixture frame has no joint with a column of another group above")
        tid, kind = pair

        def size_gene(gid):
            return next(i for i, g in enumerate(self.ctx["genes"]) if g["kind"] == "size" and gid in g["groups"])
        core_index, above_index = size_gene(kind["core_group"]), size_gene(kind["column_above_group"])
        if core_index == above_index:
            self.skipTest("the column above shares the core's size gene in the fixture")
        options = [tuple(o) for o in self.ctx["genes"][above_index]["options"]]
        core_size = tuple(self.ctx["genes"][core_index]["options"][self.ctx["genome"][core_index]])
        smaller = [i for i, o in enumerate(options) if o[0] == o[1] and o[0] < core_size[0]]
        if not smaller:
            self.skipTest("no smaller square option for the column above")
        self.ctx["genome"][above_index] = smaller[-1]
        self.rows["joint_shear"] = {**self.rows["joint_shear"], "joint_type_id": tid, "joint_id": tid}
        step = self.routed("joint_shear", None, joint_route=ops.JOINT_ROUTE_STEP)
        both = self.routed("joint_shear", ops.COLUMN_ORDER_GRADE_FIRST, joint_route=ops.JOINT_ROUTE_STEP)
        self.assertEqual(both, step)                                     # the step removal is geometry, not strength
        self.assertTrue(self.by_lever(both, ops.COLUMN_TO_CORE))
        self.assertNotEqual(kind_id, None)


class BlockedCage(Route):
    """grade_first_v2 (operators v16): a threading blockage at a column short of its own strength takes the column's
    grade step in place of a larger column; without such a strength row, and under grade_first_v1, the threading
    levers are the earlier ones."""

    def threading_core(self):
        row = self.rows["beam_threading"]
        return self.ctx["joint_types"][row["joint_type_id"]]["core_group"]

    def routed_threading(self, policy, short=None):
        self.ctx["guided_policy"] = {} if policy is None else {"column_order": policy}
        if short is None:
            self.ctx.pop("strength_short_columns", None)
        else:
            self.ctx["strength_short_columns"] = list(short)
        return ops.route(self.ctx, self.rows["beam_threading"])

    def test_the_grade_step_replaces_the_larger_column_where_the_core_is_short_of_strength(self):
        core = self.threading_core()
        earlier = self.routed_threading(None)
        if not self.by_lever(earlier, "column_up"):
            self.skipTest("the fixture's threading row proposes no larger core")
        second = self.routed_threading(ops.COLUMN_ORDER_GRADE_FIRST_V2, short=[core])
        self.assertEqual([p for p in second["proposals"] if any(o["target_group"] == core and o["lever"] in ops.COLUMN_LEVERS
                                                                  for o in p["origins"])], [])
        (grade,) = [p for p in second["proposals"] if any(o["lever"] == "grade_up" for o in p["origins"])]
        (origin,) = grade["origins"]
        self.assertEqual((origin["target_group"], origin["reason"], origin["lever"]), (core, "beam_threading", "grade_up"))
        self.assertEqual(sum(a != b for a, b in zip(self.ctx["genome"], grade["requested_genome"])), 1)
        self.assertEqual(ops.finalize(self.ctx, grade, grade["requested_genome"], [])["status"], "ready_for_evaluation")
        held = [w for w in second["withheld"] if str(w["reason"]).startswith("grade_step_available")]
        self.assertEqual([(w["lever"], w["group"]) for w in held], [("column_up", core)])

    def test_a_column_of_the_same_grade_family_counts(self):
        core = self.threading_core()
        family = next(g for g in self.ctx["genes"] if g["kind"] == "grade" and core in g["groups"])
        other = next((gid for gid in family["groups"] if gid != core), None)
        if other is None:
            self.skipTest("the core's grade family has one group")
        second = self.routed_threading(ops.COLUMN_ORDER_GRADE_FIRST_V2, short=[other])
        self.assertTrue(self.by_lever(second, "grade_up"))
        self.assertEqual([g for _gene, _to, g in self.by_lever(second, "column_up") if g == core], [])

    def test_without_a_strength_row_and_under_the_first_policy_the_threading_levers_are_the_earlier_ones(self):
        core = self.threading_core()
        earlier = self.routed_threading(None)
        beam = next(gid for gid, g in self.ctx["groups"].items() if g["member_type"] != "column")
        for policy, short in ((ops.COLUMN_ORDER_GRADE_FIRST_V2, None), (ops.COLUMN_ORDER_GRADE_FIRST_V2, []),
                              (ops.COLUMN_ORDER_GRADE_FIRST_V2, [beam]), (ops.COLUMN_ORDER_GRADE_FIRST, [core]),
                              (ops.COLUMN_ORDER_BOTH, [core]), (None, [core])):
            with self.subTest(policy=policy, short=short):
                self.assertEqual(self.routed_threading(policy, short), earlier)

    def test_at_the_top_grade_the_larger_column_is_proposed_again(self):
        core = self.threading_core()
        for index in self.column_grade_genes():
            self.ctx["genome"][index] = len(self.ctx["genes"][index]["options"]) - 1
        self.assertEqual(self.routed_threading(ops.COLUMN_ORDER_GRADE_FIRST_V2, short=[core]), self.routed_threading(None))

    def test_the_strength_rows_come_from_the_parents_diagnostics(self):
        core = self.threading_core()
        threading = self.rows["beam_threading"]
        short = {**self.rows["column_pm"], "group_id": core}

        def sizes_and_grades(policy, diagnostics):
            self.ctx["guided_policy"] = {"column_order": policy}
            found = ops.guided_alternatives(self.ctx, diagnostics)
            origins = [o for proposals in found["by_operator"].values() for p in proposals for o in p["origins"]
                       if o["reason"] == "beam_threading" and o["target_group"] == core]
            return sorted({o["lever"] for o in origins})
        first = sizes_and_grades(ops.COLUMN_ORDER_GRADE_FIRST, [threading, short])
        if "column_up" not in first:
            self.skipTest("the fixture's threading row proposes no larger core")
        self.assertNotIn("grade_up", first)
        self.assertEqual(sizes_and_grades(ops.COLUMN_ORDER_GRADE_FIRST_V2, [threading, short]), ["grade_up"])
        # the same blockage with no strength row in the parent keeps its geometry levers
        self.assertEqual(sizes_and_grades(ops.COLUMN_ORDER_GRADE_FIRST_V2, [threading]), first)

    # The inherited tests of the first policy hold for the second as well where no strength row is in the context.


class Controller(unittest.TestCase):
    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.tmp = Path(tempfile.mkdtemp(prefix="ga_column_order_"))

    def tearDown(self):
        self.fixture.__exit__(None, None, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_declared_order_reaches_the_operators(self):
        from test_genetic_generation import RuleEvaluator
        seed = gfx.seed_state()
        for policy in ops.COLUMN_ORDER_POLICIES:
            config = gen.GenerationConfig(random_seed=11, population_size=2, offspring_per_generation=2, max_generations=2,
                                          max_evaluations=5, initialization_evaluations=1, guided_probability=1.0,
                                          column_order_policy=policy)
            run = gen.GenerationRun(seed, DesignConfig(), config, self.tmp / policy, case_id="fixture_case",
                                    basis={"fixture": "synthetic evaluator", "seed": seed.identity()},
                                    evaluator=RuleEvaluator(drift_column=34.0), verbose=False).start()
            self.addCleanup(run.close)
            run._initialization_step()
            self.assertEqual(run._parent_context(run.history[0])["guided_policy"]["column_order"], policy)


class Declaration(unittest.TestCase):
    def test_the_policy_and_the_versions(self):
        self.assertEqual(ops.COLUMN_ORDER_POLICIES,
                         (ops.COLUMN_ORDER_BOTH, ops.COLUMN_ORDER_GRADE_FIRST, ops.COLUMN_ORDER_GRADE_FIRST_V2))
        self.assertEqual(ops.COLUMN_ORDER_POLICIES, ("both_offered_v1", "grade_first_v1", "grade_first_v2"))
        self.assertEqual(ops.COLUMN_ORDER_GRADE_FIRST_POLICIES, ("grade_first_v1", "grade_first_v2"))
        self.assertEqual(ops.STRENGTH_SHORT_REASONS, ("column_pm", "column_line_exhausted"))
        self.assertEqual((ops.VERSION, gen.VERSION), ("seisframe_ga_operators_v16", "seisframe_ga_generation_v3_13"))

    def test_the_controller_accepts_it_and_declares_it_only_when_used(self):
        default = gen.GenerationConfig()
        default.validate()
        self.assertEqual(default.column_order_policy, ops.COLUMN_ORDER_BOTH)       # the default is the earlier rule
        self.assertNotIn("column_order", gen.proposal_policy(default))
        for policy in ops.COLUMN_ORDER_GRADE_FIRST_POLICIES:
            declared = dataclasses.replace(default, column_order_policy=policy)
            declared.validate()
            self.assertEqual(gen.proposal_policy(declared)["column_order"], {"policy": policy, "version": ops.VERSION})
        with self.assertRaises(ValueError):
            dataclasses.replace(default, column_order_policy="grade_first").validate()

    def test_the_runner_option(self):
        path = HERE.parent / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_column_order", path)
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        action = next(a for a in run.parser()._actions if "--column-order" in a.option_strings)
        self.assertEqual((tuple(action.choices), action.default), (ops.COLUMN_ORDER_POLICIES, None))
        self.assertEqual(run.V3_ONLY["column_order"], ops.COLUMN_ORDER_BOTH)


if __name__ == "__main__":
    unittest.main()
