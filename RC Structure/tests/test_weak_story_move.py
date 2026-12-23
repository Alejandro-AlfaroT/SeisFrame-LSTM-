"""The weak-story route of the design search (top_columns_down_v1, 2026-12-22).

Where the story just below the top is weaker than ASCE 7-22 12.3.3.1 permits in the building's Seismic Design Category, the
route proposes the next two smaller sizes of the top frame columns. The failing row comes from the production check on written
story strengths; the frame, the other evidence and the controller's evaluator are synthetic. These tests establish the
route's behaviour and that a run without it is unchanged, not that a smaller column repairs a real design.
"""
import copy
import dataclasses
import importlib.util
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import genetic_fixture as gfx  # noqa: E402
import grouped_fixture as gf  # noqa: E402
from Design import Code_Check_Contract as contract  # noqa: E402
from Design import Genetic_Diagnostics as dg  # noqa: E402
from Design import Genetic_Generation as gen  # noqa: E402
from Design import Genetic_Operators as ops  # noqa: E402
from Design import Genetic_Population as population  # noqa: E402
from Design import Genetic_Search as ga  # noqa: E402
from Design import Grouped_Design as gd  # noqa: E402
from Design import Grouped_Search as gs  # noqa: E402
from Design.Config import DesignConfig  # noqa: E402
from Model import Member_Groups as mg  # noqa: E402

BASIS, KEY = "fixture-basis", ("regularity", "demands.vertical_strength_regularity", "")
TOP = gf.NZ
TOP_COLUMN = "s04_04__column__corner"


def seed_state(gravity=20.0):
    """The fixture seed with smaller gravity columns, as in a designed building (a frame column is never the smaller one)."""
    state = gfx.seed_state()
    for tie in [t for t in state.ties() if mg.tie_kind(t) == "gravity_column"]:
        state = gs.resized(state, state.ties()[tie][0], (gravity, gravity))
    return gs.enforce_banded_section_order(state)[0]


def vertical(ratios):
    """The production vertical evidence of story strengths with ``ratios`` {(story, axis): strength over the story above}."""
    strength = {k: {} for k in range(1, TOP + 1)}
    for axis in ("x", "y"):
        value = 500.0
        for k in range(TOP, 0, -1):
            value *= 1.0 if k == TOP else ratios.get((k, axis), 1.1)
            strength[k][axis] = {"story_strength_kip": value}
    stories = [{"story": k, "by_direction": strength[k]} for k in sorted(strength)]
    return gd.vertical_regularity(None, None, {"stories": stories, "applicability": {"status": "verified", "verified": True}},
                                  {"floors": [{"floor": k, "seismic_weight_kip": 100.0} for k in range(1, TOP + 1)]})


def strength_check(evidence, category):
    check, = [c for c in gd.regularity_checks(evidence, category, strength_model_verified=True) if c["id"] == KEY[1]]
    return contract.compact_row(KEY[0], check)


def weak_record(state, cfg=None, ratios=None, category="E"):
    evidence = vertical({(TOP - 1, "x"): .74, (TOP - 1, "y"): .78} if ratios is None else ratios)
    record = gfx.record(state, cfg, replace={KEY: strength_check(evidence, category)})
    record["evidence"]["vertical"] = evidence
    return record


class Case(unittest.TestCase):
    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        self.seed = seed_state()
        self.space = ga.DesignSpace(self.seed)

    def diagnose(self, record, **options):
        assessed = contract.assess_evaluation(record, submitted_identity=self.seed.identity(), submitted_state=self.seed)
        ctx = dg.parent_context(self.space, record["state"], basis_identity=BASIS,
                                realized_identity=record["code_checks"]["realized_identity"], capacity=record["evidence"]["capacity"])
        ctx["guided_policy"] = {"weak_story": ops.WEAK_STORY_COLUMNS}
        return ctx, dg.diagnose(record, assessed, ctx, **options)

    def only(self, record):
        ctx, result = self.diagnose(record, weak_story=True)
        self.assertEqual(len(result["diagnostics"]), 1, result["diagnostics"])
        return ctx, result["diagnostics"][0]

    def top_gene(self, ctx):
        return next(i for i, g in enumerate(ctx["genes"]) if g["kind"] == "size" and TOP_COLUMN in g["groups"])


class Diagnosis(Case):
    def test_the_prohibited_story_below_the_top_is_read_from_the_record(self):
        _ctx, d = self.only(weak_record(self.seed))
        self.assertEqual((d["reason"], d["status"], d["evidence_valid"]), (dg.WEAK_STORY, "fail", True), d["evidence_problems"])
        self.assertEqual((d["demand"], d["capacity"], d["story"], d["axes"], d["other_stories"]), (2, 0, TOP - 1, ["x", "y"], []))
        self.assertAlmostEqual(d["strength_ratios"]["x"], .74)
        self.assertEqual(d["dependencies"], {"story_strength": True, "top_story_location": True})

    def test_the_row_stays_unsupported_where_the_run_does_not_declare_the_route(self):
        ctx, result = self.diagnose(weak_record(self.seed))
        d, = result["diagnostics"]
        self.assertEqual((d["reason"], d["evidence_valid"]), (None, False))
        self.assertEqual(result["unsupported"], {"regularity|demands.vertical_strength_regularity": 1})
        self.assertEqual(ops.route(ctx, d)["status"], "abstain")

    def test_category_d_permits_the_same_story_and_prohibits_an_extreme_one(self):
        _ctx, result = self.diagnose(weak_record(self.seed, category="D"), weak_story=True)
        self.assertEqual(result["diagnostics"], [])
        _ctx, d = self.only(weak_record(self.seed, ratios={(TOP - 1, "x"): .6, (TOP - 1, "y"): .78}, category="D"))
        self.assertEqual((d["demand"], d["axes"], d["evidence_valid"]), (1, ["x"], True))

    def test_a_weak_story_lower_down_is_not_routed(self):
        ctx, d = self.only(weak_record(self.seed, ratios={(1, "x"): .7}))
        self.assertEqual((d["story"], d["other_stories"], d["dependencies"]["top_story_location"]), (None, [1], False))
        self.assertEqual(ops.route(ctx, d)["reason"], "trigger_dependencies_incomplete")

    def test_evidence_that_does_not_account_for_the_row_is_invalid(self):
        record = weak_record(self.seed)
        record["evidence"]["vertical"] = vertical({(TOP - 1, "x"): .74})                     # one weak row, the check counts two
        ctx, d = self.only(record)
        self.assertFalse(d["evidence_valid"])
        self.assertEqual(ops.route(ctx, d)["reason"], "invalid_or_inapplicable_evidence")
        del record["evidence"]["vertical"]
        ctx, d = self.only(record)
        self.assertFalse(d["evidence_valid"])


class Move(Case):
    def setUp(self):
        super().setUp()
        self.ctx, self.row = self.only(weak_record(self.seed))

    def proposals(self, ctx=None, row=None):
        """The route's proposals, the smallest step first."""
        return sorted(ops.route(ctx or self.ctx, row or self.row)["proposals"], key=lambda p: p["to"], reverse=True)

    def test_the_next_two_smaller_top_frame_columns_are_the_proposals(self):
        result = ops.route(self.ctx, self.row)
        self.assertEqual((result["status"], result["operator"], len(result["proposals"])), ("proposed", "H1", 2))
        index = self.top_gene(self.ctx)
        options = self.ctx["genes"][index]["options"]
        now = options[self.ctx["genome"][index]]
        smaller = sorted((o for o in options if o[0] == o[1] and o[0] < now[0]), reverse=True)
        self.assertEqual([p["to"] for p in self.proposals()], smaller[:2])
        for p in result["proposals"]:
            changed = [i for i, (a, b) in enumerate(zip(self.ctx["genome"], p["requested_genome"])) if a != b]
            self.assertEqual(changed, [index])
            self.assertEqual({o["lever"] for o in p["origins"]}, {ops.COLUMN_DOWN})
            for gid in p["requested_scope_groups"]:
                group = self.ctx["groups"][gid]
                self.assertEqual((group["member_type"], group["system"], TOP in group["stories_or_floors"]), ("column", "sfrs", True))

    def test_the_child_is_the_smaller_column_alone(self):
        for p in self.proposals():
            genome, state, log = self.space.repair(p["requested_genome"])
            child = ops.finalize(self.ctx, p, genome, log)
            self.assertEqual((child["status"], child["induced_changes"]), ("ready_for_evaluation", []), child["reason"])
            self.assertEqual((state.designs[TOP_COLUMN].b_in, self.seed.designs[TOP_COLUMN].b_in), (p["to"][0], p["from"][0]))

    def test_a_gravity_column_of_the_same_size_undoes_the_step_and_the_child_is_refused(self):
        self.seed = seed_state(gravity=26.0)
        self.space = ga.DesignSpace(self.seed)
        ctx, row = self.only(weak_record(self.seed))
        proposals = self.proposals(ctx, row)
        self.assertEqual(len(proposals), 2)
        for p in proposals:
            genome, _state, log = self.space.repair(p["requested_genome"])
            self.assertIn(ops.finalize(ctx, p, genome, log)["reason"], ("repair_returned_parent", "repair_removed_requested_intervention"))

    def test_a_step_that_ends_larger_is_refused(self):
        p = self.proposals()[0]
        index, raw = self.top_gene(self.ctx), list(self.ctx["genome"])
        options = [tuple(o) for o in self.ctx["genes"][index]["options"]]
        raw[index] = options.index(min(o for o in options if o[0] == o[1] and o[0] > p["from"][0]))
        self.assertEqual(ops.finalize(self.ctx, p, raw, [])["reason"], "repair_changed_intervention_direction")

    def test_the_smallest_column_has_no_move(self):
        index = self.top_gene(self.ctx)
        options = [tuple(o) for o in self.ctx["genes"][index]["options"]]
        self.ctx["genome"][index] = options.index(min(options))
        self.assertEqual(ops.route(self.ctx, self.row)["reason"], "no_legal_move")
        self.ctx["genome"][index] = options.index(sorted(o for o in options if o[0] == o[1])[1])
        self.assertEqual([p["to"] for p in self.proposals()], [min(options)])

    def test_nothing_is_proposed_without_the_declared_policy(self):
        for policy in ({}, {"weak_story": ops.WEAK_STORY_NONE}):
            self.ctx["guided_policy"] = policy
            self.assertEqual(ops.route(self.ctx, self.row)["reason"], "weak_story_route_not_declared")

    def test_inputs_are_unchanged(self):
        before = copy.deepcopy((self.ctx, self.row))
        ops.route(self.ctx, self.row)
        self.assertEqual((self.ctx, self.row), before)

    def test_the_failure_is_one_key_of_categorical_weight(self):
        found = ops.guided_alternatives(self.ctx, [self.row])
        (key, failure), = found["failures"].items()
        self.assertEqual((key, failure["numeric"], failure["severity"]), (f"{dg.WEAK_STORY}|story:{TOP - 1}", False, None))
        selection = {"policy": ops.SEVERITY_WEIGHTED, "severity_floor": .2, "severity_cap": 1.0, "categorical_weight": .5}
        drawn = ops.choose_guided(found, random.Random(1), selection)
        self.assertEqual((drawn["selection"]["key"], drawn["selection"]["weight"]), (key, .5))


class TopColumnRule:
    """Synthetic: the story below the top is weak while the top frame column is larger than ``limit``."""

    def __init__(self, limit):
        self.limit, self.sizes = limit, []

    def __call__(self, state, cfg, context=None, label="candidate", keep_actions=True):
        self.sizes.append(state.designs[TOP_COLUMN].b_in)
        return weak_record(state, cfg, None if self.sizes[-1] > self.limit else {})          # {}: every story strong enough


class Controller(Case):
    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp(prefix="ga_weak_story_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_search(self, policy, evaluations=4):
        config = gen.GenerationConfig(random_seed=11, population_size=1, offspring_per_generation=1, max_generations=3,
                                      max_evaluations=evaluations, initialization_policy="seed_only_v1", initialization_evaluations=0,
                                      guided_probability=1.0, target_accepted_designs=1, weak_story_policy=policy)
        options = self.space.genes[self.top_gene({"genes": dg.gene_rows(self.space)})].options
        self.start = self.seed.designs[TOP_COLUMN].b_in
        self.first, self.second = sorted((o[0] for o in options if o[0] == o[1] and o[0] < self.start), reverse=True)[:2]
        evaluator = TopColumnRule(self.second)
        run = gen.GenerationRun(self.seed, DesignConfig(), config, self.tmp / policy, case_id="fixture_case",
                                basis={"fixture": "synthetic evaluator", "seed": self.seed.identity()}, evaluator=evaluator, verbose=False)
        self.addCleanup(run.close)
        return run, run.start().run(), evaluator

    def test_the_declared_route_leads_the_search_to_the_smaller_columns(self):
        run, result, evaluator = self.run_search(ops.WEAK_STORY_COLUMNS)
        # Only the second size clears the check; the population keeps one design, so the first size is no foothold.
        self.assertEqual((evaluator.sizes[0], evaluator.sizes[-1]), (self.start, self.second))
        self.assertLessEqual(set(evaluator.sizes), {self.start, self.first, self.second})
        self.assertEqual(result["stop"]["reason"], "accepted_target_reached")
        last = run.history[-1]
        self.assertEqual([r["classification"] for r in run.history], ["check_failed"] * (len(run.history) - 1) + ["accepted"])
        self.assertEqual({(o["operator"], o["reason"], o["lever"]) for o in last["origins"]}, {("H1", dg.WEAK_STORY, ops.COLUMN_DOWN)})
        self.assertEqual([t["improved"] for t in last["vs_parent"]["targets"]], [True])

    def test_without_the_route_the_failure_is_listed_without_an_operator(self):
        run, _result, _evaluator = self.run_search(ops.WEAK_STORY_NONE, evaluations=2)
        self.assertNotIn("weak_story", run._parent_context(run.history[0])["guided_policy"])
        listed = population.unroutable_failures(run.history, run.run_ctx)
        self.assertEqual([(e["kind"], e["check"]) for e in listed], [("no_operator", "|".join(KEY[:2]))])

    def test_a_weak_story_lower_down_is_listed_as_not_routed(self):
        run, _result, _evaluator = self.run_search(ops.WEAK_STORY_COLUMNS)
        record = copy.deepcopy(run.history[0])
        _ctx, d = self.only(weak_record(self.seed, ratios={(1, "x"): .7}))
        record["diagnostics"]["diagnostics"] = [d]
        listed = population.unroutable_failures([record], run.run_ctx)
        self.assertEqual([e["kind"] for e in listed], ["dependencies_incomplete"])


class Declaration(unittest.TestCase):
    def test_the_standing_rules_are_untouched(self):
        self.assertNotIn(dg.WEAK_STORY, dg.RULES)
        self.assertNotIn(dg.WEAK_STORY_SOURCE, dg.SOURCES)
        self.assertEqual([dg.rule_of(r) for r in dg.RULES], list(dg.RULES.values()))
        self.assertIsNone(dg.rule_of("cage_exhausted"))
        self.assertIsNone(dg.rule_of(None))
        self.assertEqual((dg.VERSION, ops.VERSION, gen.VERSION), ("seisframe_ga_diagnostic_adapter_v9", "seisframe_ga_operators_v16",
                                                                  "seisframe_ga_generation_v3_14"))

    def test_the_controller_accepts_it_and_declares_it_only_when_used(self):
        default = gen.GenerationConfig()
        default.validate()
        self.assertEqual(default.weak_story_policy, "none")
        self.assertNotIn("weak_story", gen.proposal_policy(default))
        declared = dataclasses.replace(default, weak_story_policy=ops.WEAK_STORY_COLUMNS)
        declared.validate()
        policy = gen.proposal_policy(declared)
        self.assertEqual(policy.pop("weak_story"), {"policy": "top_columns_down_v1", "version": "weak_story_route_v1"})
        self.assertEqual(policy, gen.proposal_policy(default))
        with self.assertRaises(ValueError):
            dataclasses.replace(default, weak_story_policy="columns_down").validate()

    def test_the_runner_option(self):
        path = HERE.parent / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_weak_story", path)
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        action, = [a for a in run.parser()._actions if "--weak-story" in a.option_strings]
        self.assertEqual((tuple(action.choices), action.default), (ops.WEAK_STORY_POLICIES, None))
        self.assertEqual(run.V3_ONLY["weak_story"], "none")
        required = next(a for a in run.parser()._actions if a.dest == "engine")
        self.assertIn("generation_v3", required.choices)


if __name__ == "__main__":
    unittest.main()
