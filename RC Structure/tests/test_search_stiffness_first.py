"""Search policies of 2026-11-11: the section before the concrete grade on a drift route (stiffness_sized_v3) and the
companion columns of a guided beam step (scwb_sized_v1).

Synthetic diagnostics on the fixture frame, no solves: these tests establish what the router proposes, not a structural
benefit. Undeclared, both policies leave every proposal as it was.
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
import genetic_fixture as gfx                                                     # noqa: E402
import grouped_fixture as gf                                                      # noqa: E402
from Design.Config import DesignConfig                                            # noqa: E402
from Design import Genetic_Diagnostics as dg                                      # noqa: E402
from Design import Genetic_Generation as gen                                      # noqa: E402
from Design import Genetic_Operators as ops                                       # noqa: E402
from Design import Genetic_Search as ga                                           # noqa: E402

BASIS = "fixture-basis"
BEAM, COLUMN = "s01_03__sfrs_beam", "s01_03__sfrs_column"
BEAM_GROUP = "s01_03__beam_x__edge"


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

    def index(self, name):
        return next(i for i, g in enumerate(self.ctx["genes"]) if g["name"] == name)

    def value(self, name, genome=None):
        i = self.index(name)
        return tuple(self.ctx["genes"][i]["options"][(self.ctx["genome"] if genome is None else genome)[i]])

    def put(self, name, value):
        i = self.index(name)
        self.ctx["genome"][i] = [tuple(o) if isinstance(o, (list, tuple)) else o
                                 for o in self.ctx["genes"][i]["options"]].index(value)

    def row(self, rid, reason, demand, **fields):
        return {"id": rid, "reason": reason, "status": "fail", "applicable": True, "evidence_valid": True,
                "parent_identity": self.ctx["parent_identity"], "basis_identity": self.ctx["basis_identity"],
                "dependencies": {k: True for k in dg.RULES[reason][1]}, "demand": demand, "capacity": 1.0,
                "comparison": "<=", "units": "ratio", **fields}

    def drift(self, story, demand, axis="x"):
        return self.row(f"drift:{story}:{axis}", "story_drift", demand, story=story, axis=axis)

    def flexure(self, demand, group=BEAM_GROUP, rid="flexure"):
        return self.row(rid, "beam_flexure", demand, group_id=group)

    def kind(self, proposal):
        return self.ctx["genes"][self.index(proposal["requested_gene"])]["kind"]

    def changed(self, proposal):
        return [self.ctx["genes"][i]["name"] for i, (a, b) in enumerate(zip(self.ctx["genome"], proposal["requested_genome"]))
                if a != b]


class SectionBeforeGrade(Fixture):
    def test_v3_holds_the_grades_back_while_a_larger_section_is_left(self):
        row = self.drift(1, 1.1)
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V2}
        v2 = ops.route(self.ctx, row)
        self.assertEqual({self.kind(p) for p in v2["proposals"]}, {"size", "grade"})
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V3}
        v3 = ops.route(self.ctx, row)
        self.assertEqual({self.kind(p) for p in v3["proposals"]}, {"size"})
        held = [w for w in v3["withheld"] if w["lever"] == "grade_up"]
        self.assertTrue(held)
        self.assertTrue(all(w["reason"].startswith("section_step_available") for w in held))
        # The size proposals are v2's own: nothing is added or resized, only the grades are held.
        sizes = lambda result: sorted(tuple(p["requested_genome"]) for p in result["proposals"] if self.kind(p) == "size")
        self.assertEqual(sizes(v3), sizes(v2))

    def test_v3_sizes_no_grade_option_it_holds_back(self):
        row = self.drift(1, 1.6)
        steps = lambda result: {o["lever"] for p in result["proposals"] for o in p["origins"] if o.get("step") == "drift_sized"}
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V2}
        self.assertIn("grade_up", steps(ops.route(self.ctx, row)))
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V3}
        self.assertEqual(steps(ops.route(self.ctx, row)), {"column_up", "depth"})

    def test_the_grades_return_only_when_the_route_has_no_larger_section_left(self):
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V3}
        for name in ("s01_03__sfrs_column", "s04_04__sfrs_column"):
            self.put(name, (36.0, 36.0))
        result = ops.route(self.ctx, self.drift(1, 1.1))
        genes = {p["requested_gene"] for p in result["proposals"]}
        # The columns are at the catalog end, the beams are not: the route still has a section, so no grade at all.
        self.assertEqual(genes, {BEAM})
        self.assertEqual({w["group"] for w in result["withheld"] if w["lever"] == "grade_up"},
                         {"s01_03__column__corner", "s01_03__column__x_boundary_edge", "s01_03__column__y_boundary_edge",
                          "s01_03__beam_x__edge"})
        for name in ("s01_03__sfrs_beam", "s04_04__sfrs_beam", "s01_03__gravity_beam", "s04_04__gravity_beam"):
            self.put(name, (26.0, 36.0))
        result = ops.route(self.ctx, self.drift(1, 1.1))
        self.assertEqual({self.kind(p) for p in result["proposals"]}, {"grade"})
        self.assertEqual({p["requested_gene"] for p in result["proposals"]}, {"sfrs_column_grade", "beam_grade"})

    def test_the_governing_row_still_sizes_a_v3_step(self):
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V3}
        low, high = self.drift(1, 1.3), self.drift(2, 1.9)
        found = 0
        for p in ops.guided_alternatives(self.ctx, [low, high])["by_operator"]["H5"]:
            for o in p["origins"]:
                if o.get("diagnostic_id") == low["id"] and o.get("step") == "drift_sized":
                    found += 1
                    self.assertEqual(o["drift"]["utilization"], max(1.3, o["drift"]["governing_utilization"]))
        self.assertTrue(found)


class CompanionColumns(Fixture):
    DECLARED = {"beam_companion": ops.COMPANION_SCWB}

    def beam_steps(self, alternatives):
        return [p for proposals in alternatives["by_operator"].values() for p in proposals if p["requested_gene"] == BEAM]

    def test_undeclared_every_proposal_is_one_gene_as_before(self):
        rows = [self.flexure(1.5), self.drift(1, 1.4)]
        plain = ops.guided_alternatives(self.ctx, rows)
        self.ctx["guided_policy"] = {"beam_companion": ops.COMPANION_NONE}
        declared_none = ops.guided_alternatives(self.ctx, rows)
        self.assertEqual(plain, declared_none)
        for proposals in plain["by_operator"].values():
            for p in proposals:
                self.assertEqual(self.changed(p), [p["requested_gene"]])
                self.assertNotIn("companions", p)

    def test_a_beam_short_in_flexure_takes_its_joint_columns_with_it(self):
        self.assertEqual(self.value(COLUMN), (26.0, 26.0))
        self.ctx["guided_policy"] = dict(self.DECLARED)
        steps = self.beam_steps(ops.guided_alternatives(self.ctx, [self.flexure(1.5)]))
        self.assertTrue(steps)
        for p in steps:
            self.assertEqual(sorted(self.changed(p)), sorted([BEAM, COLUMN]))
            # (30 / 26)^3 = 1.536 reaches 1.5; (28 / 26)^3 = 1.249 does not.
            self.assertEqual(self.value(COLUMN, p["requested_genome"]), (30.0, 30.0))
            (companion,) = p["companions"]
            self.assertEqual((companion["gene"], companion["from"], companion["to"]), (COLUMN, [26.0, 26.0], [30.0, 30.0]))
            self.assertEqual(companion["outcome"], "reaches_required_estimated")
            self.assertAlmostEqual(companion["required_strength_ratio"], 1.5)
            self.assertAlmostEqual(companion["strength_ratio"], (30.0 / 26.0) ** 3)
            self.assertIsNone(companion["strong_column_utilization"])
            self.assertNotIn("index", companion)
            self.assertTrue(all(o["companions"] == p["companions"] for o in p["origins"]))
            self.assertEqual(p["requested_gene"], BEAM)                   # the requested change stays the beam's

    def test_only_the_beam_size_steps_carry_a_companion(self):
        self.ctx["guided_policy"] = dict(self.DECLARED)
        alternatives = ops.guided_alternatives(self.ctx, [self.flexure(1.5)])
        others = [p for proposals in alternatives["by_operator"].values() for p in proposals if p["requested_gene"] != BEAM]
        self.assertTrue(others)                                           # the beam family's concrete grade
        for p in others:
            self.assertEqual(self.changed(p), [p["requested_gene"]])
            self.assertNotIn("companions", p)

    def test_a_beam_that_passes_in_flexure_takes_no_column(self):
        self.ctx["guided_policy"] = {**self.DECLARED, "drift_jump": ops.DRIFT_SIZED_V3}
        steps = self.beam_steps(ops.guided_alternatives(self.ctx, [self.drift(1, 1.6)]))
        self.assertTrue(steps)
        for p in steps:
            self.assertEqual(self.changed(p), [BEAM])
            self.assertNotIn("companions", p)

    def test_a_failing_strong_column_row_of_the_core_adds_to_the_size(self):
        joint = next(j for j, v in self.ctx["joints"].items() if v["core_group"] == "s01_03__column__corner")
        scwb = self.row("scwb", "scwb", 1.2, joint_id=joint, axis="x", sign="positive")
        self.ctx["guided_policy"] = dict(self.DECLARED)
        steps = self.beam_steps(ops.guided_alternatives(self.ctx, [self.flexure(1.5), scwb]))
        self.assertTrue(steps)
        for p in steps:
            (companion,) = p["companions"]
            self.assertAlmostEqual(companion["required_strength_ratio"], 1.5 * 1.2)
            self.assertAlmostEqual(companion["strong_column_utilization"], 1.2)
            self.assertEqual(companion["to"], [32.0, 32.0])              # (32 / 26)^3 = 1.864 reaches 1.8; 30 does not

    def test_one_beam_step_is_one_genome_whatever_row_proposes_it(self):
        self.ctx["guided_policy"] = dict(self.DECLARED)
        rows = [self.flexure(1.2, rid="positive"), self.flexure(1.5, rid="negative"),
                self.flexure(1.1, group="s01_03__beam_y__edge", rid="y")]
        steps = self.beam_steps(ops.guided_alternatives(self.ctx, rows))
        targets = [tuple(p["to"]) for p in steps]
        self.assertEqual(len(targets), len(set(targets)))                # the same step is never two genomes
        for p in steps:
            self.assertEqual(p["companions"][0]["beam_flexural_utilization"], 1.5)   # the gene's largest failing row
            self.assertEqual(self.value(COLUMN, p["requested_genome"]), (30.0, 30.0))
        self.assertTrue(any(len({o["diagnostic_id"] for o in p["origins"]}) > 1 for p in steps))

    def test_beyond_the_catalog_the_largest_column_is_taken_and_said_so(self):
        self.ctx["guided_policy"] = dict(self.DECLARED)
        for p in self.beam_steps(ops.guided_alternatives(self.ctx, [self.flexure(4.0)])):
            (companion,) = p["companions"]
            self.assertEqual((companion["to"], companion["outcome"]), ([36.0, 36.0], "largest_within_catalog"))
            self.assertGreater(companion["estimated_ratio_after"], 1.0)

    def test_a_column_at_the_catalog_end_gives_no_companion(self):
        self.ctx["guided_policy"] = dict(self.DECLARED)
        self.put(COLUMN, (36.0, 36.0))
        steps = self.beam_steps(ops.guided_alternatives(self.ctx, [self.flexure(1.5)]))
        self.assertTrue(steps)
        for p in steps:
            self.assertEqual(self.changed(p), [BEAM])
            self.assertNotIn("companions", p)

    def test_a_row_the_router_refuses_sizes_nothing(self):
        self.ctx["guided_policy"] = dict(self.DECLARED)
        refused = self.flexure(2.5, rid="refused")
        refused["dependencies"] = {}
        rows = ops.companion_rows(self.ctx, [self.flexure(1.3), refused])
        self.assertEqual(rows, {"beam": {BEAM_GROUP: 1.3}, "scwb": {}})

    def test_a_gravity_beam_step_takes_no_column(self):
        self.ctx["guided_policy"] = dict(self.DECLARED)
        alternatives = ops.guided_alternatives(self.ctx, [self.flexure(1.5, group="s01_03__beam_x__interior")])
        for proposals in alternatives["by_operator"].values():
            for p in proposals:
                self.assertEqual(self.changed(p), [p["requested_gene"]])

    def test_finalize_keeps_the_companion_apart_from_the_repair(self):
        self.ctx["guided_policy"] = dict(self.DECLARED)
        proposal = self.beam_steps(ops.guided_alternatives(self.ctx, [self.flexure(1.5)]))[0]
        repaired, _state, log = self.space.repair(tuple(proposal["requested_genome"]))
        final = ops.finalize(self.ctx, proposal, list(repaired), list(log))
        self.assertEqual(final["status"], "ready_for_evaluation")
        self.assertEqual(final["requested_change"]["gene"], BEAM)
        self.assertEqual([c["gene"] for c in final["companion_changes"]], [COLUMN])
        self.assertEqual(final["companion_changes"][0]["to"], (30.0, 30.0))
        self.assertNotIn(COLUMN, [c["gene"] for c in final["induced_changes"]])
        self.assertIn(COLUMN, final["effective_genes"])
        # A proposal without companions reports as before: no companion key at all.
        self.ctx["guided_policy"] = {}
        plain = self.beam_steps(ops.guided_alternatives(self.ctx, [self.flexure(1.5)]))[0]
        repaired, _state, log = self.space.repair(tuple(plain["requested_genome"]))
        self.assertNotIn("companion_changes", ops.finalize(self.ctx, plain, list(repaired), list(log)))


class Controller(unittest.TestCase):
    """The controller with the synthetic rule evaluator of the generation tests: the declared policies run, a run is
    reproducible, and a companion reaches the proposal log and the observation."""

    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.seed = gfx.seed_state()
        self.tmp = Path(tempfile.mkdtemp(prefix="ga_stiffness_first_"))

    def tearDown(self):
        self.fixture.__exit__(None, None, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def start(self, out, finish=True, **overrides):
        from test_genetic_generation import RuleEvaluator
        config = gen.GenerationConfig(**{**dict(
            random_seed=11, population_size=2, offspring_per_generation=2, max_generations=3, max_evaluations=7,
            initialization_evaluations=1, guided_probability=1.0, drift_jump_policy=ops.DRIFT_SIZED_V3,
            beam_companion_policy=ops.COMPANION_SCWB), **overrides})
        run = gen.GenerationRun(self.seed, DesignConfig(), config, self.tmp / out, case_id="fixture_case",
                                basis={"fixture": "synthetic evaluator", "seed": self.seed.identity()},
                                evaluator=RuleEvaluator(drift_column=34.0), verbose=False).start()
        if finish:
            run.run()
        return run

    def rows(self, out, name):
        return [json.loads(line) for line in (self.tmp / out / name).read_text(encoding="utf-8").splitlines()]

    def test_a_declared_run_is_reproducible_and_never_draws_a_held_grade_for_drift(self):
        a, b = self.start("a"), self.start("b")
        sequence = lambda run: [(o["id"], o["genome"], o["classification"]) for o in run.history]
        self.assertEqual(sequence(a), sequence(b))
        self.assertGreater(len(a.history), 2)
        self.assertEqual(a.basis_id, b.basis_id)
        self.assertNotEqual(a.basis_id, self.start("c", beam_companion_policy=ops.COMPANION_NONE,
                                                   drift_jump_policy=ops.DRIFT_SIZED_V2).basis_id)
        for row in self.rows("a", "proposals.jsonl"):
            for origin in row.get("origins") or []:
                if origin.get("reason") in ops.DRIFT_REASONS:
                    self.assertNotEqual(origin.get("lever"), "grade_up", row.get("requested_gene"))

    def test_a_companion_reaches_the_proposal_log_and_the_observation(self):
        run = self.start("d", finish=False)              # the controller owns its folder until it is closed
        self.addCleanup(run.close)
        run._initialization_step()                       # the seed, evaluated by the synthetic evaluator
        parent = run.history[0]
        ctx = run._parent_context(parent)
        self.assertEqual(ctx["guided_policy"]["beam_companion"], ops.COMPANION_SCWB)
        flexure = {"id": "flexure", "reason": "beam_flexure", "status": "fail", "applicable": True, "evidence_valid": True,
                   "parent_identity": ctx["parent_identity"], "basis_identity": ctx["basis_identity"],
                   "dependencies": {k: True for k in dg.RULES["beam_flexure"][1]}, "demand": 1.5, "capacity": 1.0,
                   "comparison": "<=", "units": "ratio", "group_id": BEAM_GROUP}
        alternatives = ops.guided_alternatives(ctx, [flexure])
        known = set(run.by_input)
        for proposal in (p for ps in alternatives["by_operator"].values() for p in ps if p.get("companions")):
            before = len(run.history)
            chosen = copy.deepcopy(proposal)
            chosen["selected_operator"] = chosen["operator"]
            run._propose(chosen, phase="generation", ctx=ctx, parent=parent)
            logged = self.rows("d", "proposals.jsonl")[-1]
            self.assertEqual([c["gene"] for c in logged["companions"]], [COLUMN])
            self.assertEqual(logged["requested_gene"], BEAM)
            if len(run.history) > before:                              # evaluated: not a cache hit or a duplicate
                child = run.history[-1]
                self.assertEqual(child["intervention"]["requested"]["gene"], BEAM)
                self.assertEqual([c["gene"] for c in child["intervention"]["companions"]], [COLUMN])
                self.assertNotIn(COLUMN, [c["gene"] for c in child["intervention"]["induced"]])
                return
        self.fail(f"no companion proposal was evaluated ({len(known)} inputs known before)")


class Configuration(unittest.TestCase):
    def test_the_policies_are_validated_and_declared_only_when_used(self):
        base = gen.GenerationConfig()
        self.assertEqual(base.beam_companion_policy, ops.COMPANION_NONE)
        base.validate()
        self.assertNotIn("beam_companion", gen.proposal_policy(base))
        with self.assertRaises(ValueError):
            dataclasses.replace(base, beam_companion_policy="every_column").validate()
        declared = dataclasses.replace(base, beam_companion_policy=ops.COMPANION_SCWB, drift_jump_policy=ops.DRIFT_SIZED_V3)
        declared.validate()
        policy = gen.proposal_policy(declared)
        self.assertEqual(policy["beam_companion"]["policy"], ops.COMPANION_SCWB)
        self.assertEqual(policy["beam_companion"]["levers"], ["depth", "width"])
        self.assertEqual(policy["drift_jump"]["policy"], ops.DRIFT_SIZED_V3)
        self.assertIn(ops.DRIFT_SIZED_V3, ops.DRIFT_SIZED_POLICIES)
        self.assertEqual((ops.VERSION, gen.VERSION), ("seisframe_ga_operators_v16", "seisframe_ga_generation_v3_14"))

    def test_the_runner_options(self):
        path = HERE.parent / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_stiffness_first", path)
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        action = next(a for a in run.parser()._actions if "--beam-companion" in a.option_strings)
        self.assertEqual((tuple(action.choices), action.default), (ops.COMPANION_POLICIES, None))
        self.assertEqual(run.V3_ONLY["beam_companion"], ops.COMPANION_NONE)
        drift = next(a for a in run.parser()._actions if "--drift-jumps" in a.option_strings)
        self.assertIn(ops.DRIFT_SIZED_V3, drift.choices)


if __name__ == "__main__":
    unittest.main()
