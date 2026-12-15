"""Search changes of 2026-11-08 (C04P generation review): survival v3, H5 concrete grades and governing row, H4 column
above, the strong-column requirement's torsion side bars, the cycle diagnosis and the cycle repair route.

Synthetic records and the fixture frame: these tests establish the rules' behaviour, not a structural benefit.
"""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import genetic_fixture as gfx
import grouped_fixture as gf
import Structure_Parameters as sp
from Design import Genetic_Diagnostics as dg
from Design.Config import DesignConfig
from Design import Genetic_Generation as gen
from Design import Genetic_Operators as ops
from Design import Genetic_Population as population
from Design import Genetic_Search as ga
from Design import Grouped_Design as gd
from Model import Member_Groups as mg

V2, V3 = population.SELECTION_POLICY, population.SELECTION_POLICY_V3
BASIS = "fixture-basis"


def run_ctx(policy):
    return {"case_id": "c", "basis_id": "b", "feature_weights": [1.0], "gene_kinds": ["size"], "selection_policy": policy}


def fail(u):
    return {"s": "fail", "v": u - 1.0, "u": u, "b": "basis-a"}


def passing(u=0.5):
    return {"s": "pass", "v": 0.0, "u": u, "b": "basis-a"}


def predicate():
    return {"s": "fail", "v": 1.0, "u": None, "b": "basis-p"}


def missing():
    return {"s": "missing", "v": 0.0, "u": None, "b": None}


def record(rid, checks, classification="check_failed", allele=0, inventory="inv"):
    known = sum(1 for e in checks.values() if e["s"] in population.KNOWN)
    return {"id": rid, "case_id": "c", "basis_id": "b", "valid": True, "realized_identity": "r-" + rid,
            "classification": classification, "numerical_complete": True, "checks": checks, "inventory_id": inventory,
            "known_items": known, "genome": [allele], "features": [allele / 10.0]}


class SurvivalV3(unittest.TestCase):
    def audits(self, policy, *records):
        return [population.audit(r, run_ctx(policy)) for r in records]

    def test_families_compare_across_rows_joint_types_and_signatures(self):
        a = record("o0001", {"drift|demands.story_drift|story:1/Qx/x": fail(1.3), "joints|scwb|joint_1/x/positive": fail(1.1)})
        b = record("o0002", {"drift|demands.story_drift|story:2/Qy/y": fail(1.5), "joints|scwb|joint_7/y/negative": fail(1.2),
                             "joints|scwb|joint_8/y/negative": passing()})
        x2, y2 = self.audits(V2, a, b)
        self.assertNotEqual(x2["signature"], y2["signature"])
        self.assertFalse(population.dominates(x2, y2) or population.dominates(y2, x2))
        x3, y3 = self.audits(V3, a, b)
        self.assertTrue(population.dominates(x3, y3))
        self.assertFalse(population.dominates(y3, x3))

    def test_an_incomplete_family_is_a_lower_bound_never_a_pass(self):
        low_but_incomplete = record("o0001", {"drift|demands.story_drift|story:1/Qx/x": fail(1.1),
                                              "joints|scwb|joint_1/x/positive": missing()},
                                    classification="unresolved", inventory="inv-1")
        complete = record("o0002", {"drift|demands.story_drift|story:1/Qx/x": fail(1.05),
                                    "joints|scwb|joint_1/x/positive": passing()},
                          classification="unresolved", inventory="inv-2")
        x, y = self.audits(V3, low_but_incomplete, complete)
        self.assertEqual(x["incomplete_families"], ["joints|scwb"])
        self.assertFalse(population.dominates(x, y))       # its missing row may fail: no claim for it
        self.assertTrue(population.dominates(y, x))        # its known exceedances only grow with evidence
        worse = record("o0003", {"drift|demands.story_drift|story:1/Qx/x": fail(1.4),
                                 "joints|scwb|joint_1/x/positive": passing()}, classification="unresolved",
                       inventory="inv-3")
        self.assertFalse(population.dominates(x, self.audits(V3, worse)[0]))

    def test_a_categorical_failure_is_counted_apart_from_ratios(self):
        a = record("o0001", {"drift|demands.story_drift|story:1/Qx/x": fail(1.1),
                             "reinforcement|reinforcement.selected_for_every_group|": predicate()})
        b = record("o0002", {"drift|demands.story_drift|story:1/Qx/x": fail(1.1)})
        x, y = self.audits(V3, a, b)
        self.assertEqual(x["quality"][0], 1)
        self.assertAlmostEqual(x["quality"][1], 0.1)        # the predicate's 1.0 does not saturate the ratio term
        self.assertTrue(population.dominates(y, x))

    def test_tiers_and_accepted_designs_keep_their_order(self):
        accepted = record("o0001", {"drift|demands.story_drift|story:1/Qx/x": passing()}, classification="accepted")
        other = record("o0002", {"drift|demands.story_drift|story:1/Qx/x": passing(0.4)}, classification="accepted",
                       allele=3)
        failed = record("o0003", {"drift|demands.story_drift|story:1/Qx/x": fail(1.01)})
        a, b, c = self.audits(V3, accepted, other, failed)
        self.assertTrue(population.dominates(a, c))
        self.assertFalse(population.dominates(a, b) or population.dominates(b, a))

    def test_the_elite_survives_and_parents_get_linear_rank_weights(self):
        rows = [record(f"o000{i}", {"drift|demands.story_drift|story:1/Qx/x": fail(1.0 + 0.1 * i),
                                     f"joints|scwb|joint_{i}/x/positive": fail(1.5 - 0.1 * i)}, allele=i)
                for i in range(1, 6)]
        decision = population.select(rows, 4, run_ctx(V3), 7, 0)
        self.assertEqual(decision["policy"], V3)
        self.assertEqual(decision["elite"], decision["parents"]["order"][0])
        self.assertIn(decision["elite"], decision["selected_ids"])
        weights = decision["parents"]["weights"]
        self.assertEqual(sorted(weights.values()), [1, 2, 3, 4])
        self.assertEqual(weights[decision["elite"]], 4)
        one = population.select(rows, 1, run_ctx(V3), 7, 0)
        best = min(rows, key=lambda r: population.rank_key(population.audit(r, run_ctx(V3)), r["id"]))
        self.assertEqual(one["selected_ids"], [best["id"]])

    def test_incomplete_survivors_are_not_ordered_by_their_lower_bounds(self):
        more_unknown = record("o0002", {"drift|demands.story_drift|story:1/Qx/x": fail(1.1),
                                        "joints|scwb|joint_1/x/positive": missing(), "joints|scwb|joint_2/x/positive": missing()},
                              classification="unresolved", inventory="inv-1", allele=2)
        fewer_unknown = record("o0003", {"drift|demands.story_drift|story:1/Qx/x": fail(1.3),
                                         "joints|scwb|joint_1/x/positive": fail(1.2), "joints|scwb|joint_2/x/positive": missing()},
                               classification="unresolved", inventory="inv-2", allele=5)
        complete = record("o0001", {"drift|demands.story_drift|story:1/Qx/x": fail(1.5)}, allele=8)
        decision = population.select([more_unknown, fewer_unknown, complete], 3, run_ctx(V3), 7, 0)
        self.assertEqual(decision["parents"]["order"], ["o0001", "o0002", "o0003"])   # observation order, not bounds
        a, b = (population.audit(r, run_ctx(V3)) for r in (more_unknown, fewer_unknown))
        self.assertEqual(population.rank_key(a, "o0002")[2], [])

    def test_the_elite_comes_from_the_lowest_tier_present(self):
        review = {"s": "review", "v": 0.0, "u": None, "b": None}
        accepted = [record(f"o000{i}", {"drift|demands.story_drift|story:1/Qx/x": passing(),
                                         "torsion|demands.torsional_irregularity_classification|": review},
                           classification="accepted", allele=i) for i in (1, 2, 3)]
        failed = record("o0009", {"drift|demands.story_drift|story:1/Qx/x": fail(1.01)}, allele=9)
        decision = population.select(accepted + [failed], 3, run_ctx(V3), 7, 0)
        self.assertIn(decision["elite"], {"o0001", "o0002", "o0003"})
        self.assertNotIn("o0009", decision["selected_ids"])

    def test_a_record_only_the_elite_dominates_does_not_crowd_the_first_front(self):
        drift = "drift|demands.story_drift|story:1/Qx/x"
        elite = record("o0001", {drift: fail(1.10), "joints|scwb|joint_1/x/positive": fail(1.05)}, allele=0)
        near = record("o0002", {drift: fail(1.12)}, allele=1)                     # nondominated beside the elite
        far = record("o0003", {drift: fail(1.11), "joints|scwb|joint_1/x/positive": fail(1.09)}, allele=9)
        decision = population.select([elite, near, far], 2, run_ctx(V3), 7, 0)
        self.assertEqual(decision["elite"], "o0001")
        self.assertEqual(sorted(decision["selected_ids"]), ["o0001", "o0002"])
        self.assertEqual(decision["fronts"][0]["ids"], ["o0001", "o0002"])

    def test_the_earlier_rule_is_unchanged_and_policies_do_not_mix(self):
        rows = [record("o0001", {"drift|demands.story_drift|story:1/Qx/x": fail(1.2)}),
                record("o0002", {"drift|demands.story_drift|story:2/Qx/x": fail(1.1)}, allele=2)]
        decision = population.select(rows, 1, run_ctx(V2), 7, 0)
        self.assertIsNone(decision["elite"])
        self.assertEqual(decision["parents"]["rule"], population.PARENT_RULE_V2)
        a = population.audit(rows[0], run_ctx(V2))
        b = population.audit(rows[1], run_ctx(V3))
        with self.assertRaises(ValueError):
            population.dominates(a, b)


class ControllerV3(unittest.TestCase):
    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.seed = gfx.seed_state()
        self.tmp = Path(tempfile.mkdtemp(prefix="ga_c05_"))

    def tearDown(self):
        self.fixture.__exit__(None, None, None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_once(self, out, config):
        from test_genetic_generation import RuleEvaluator
        run = gen.GenerationRun(self.seed, DesignConfig(), config, self.tmp / out, case_id="fixture_case",
                                basis={"fixture": "synthetic evaluator", "seed": self.seed.identity()},
                                evaluator=RuleEvaluator(drift_column=34.0), verbose=False)
        return run.start().run()

    def test_a_v3_run_is_reproducible_and_records_its_parent_weights(self):
        config = gen.GenerationConfig(random_seed=11, population_size=2, offspring_per_generation=2, max_generations=4,
                                      max_evaluations=9, initialization_evaluations=1, guided_probability=1.0,
                                      selection_policy=V3, drift_jump_policy=ops.DRIFT_SIZED_V2,
                                      cycle_repair_policy=gen.CYCLE_REPAIR)
        self.run_once("a", config), self.run_once("b", config)

        def sequence(out):
            rows = [json.loads(line) for line in (self.tmp / out / "observations.jsonl").read_text(
                encoding="utf-8").splitlines()]
            return [(o["id"], o["genome"], o["classification"], o["proposal"]["operator"]) for o in rows
                    if o.get("type") == "observation"]
        self.assertEqual(sequence("a"), sequence("b"))
        self.assertGreater(len(sequence("a")), 2)
        decisions = [json.loads(line)["decision"] for line in (self.tmp / "a" / "generations.jsonl").read_text(
            encoding="utf-8").splitlines()]
        self.assertTrue(all(d["policy"] == V3 for d in decisions))
        checkpoint = json.loads((self.tmp / "a" / "checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(checkpoint["parent_weights"]), sorted(checkpoint["population"]))
        # The repair route is part of the proposal policy (the evaluation basis) only when it is declared.
        self.assertIn("cycle_repair", gen.proposal_policy(config, DesignConfig()))
        self.assertNotIn("cycle_repair", gen.proposal_policy(replace(config, cycle_repair_policy=gen.CYCLE_REPAIR_NONE),
                                                             DesignConfig()))

    def cycle_run(self):
        config = gen.GenerationConfig(random_seed=11, population_size=2, offspring_per_generation=2, max_generations=4,
                                      max_evaluations=4, initialization_evaluations=1, guided_probability=1.0,
                                      selection_policy=V3, cycle_repair_policy=gen.CYCLE_REPAIR)
        from test_genetic_generation import RuleEvaluator
        run = gen.GenerationRun(self.seed, DesignConfig(), config, self.tmp / "repair", case_id="fixture_case",
                                basis={"fixture": "synthetic evaluator", "seed": self.seed.identity()},
                                evaluator=RuleEvaluator(drift_column=34.0), verbose=False).start()
        run.run()
        unit = next(g["name"] for g in run.genes if g["kind"] == "size" and "s01_03__column__corner" in g["groups"])
        template = copy.deepcopy(next(r for r in run.history if any(e["s"] == "fail" for e in r["checks"].values())))
        # An unsettled record as the evaluator leaves it: every check known, the passes not settled.
        cycle = {**template, "id": "o0900", "classification": "unresolved", "numerical_complete": False,
                 "realized_identity": "cycle-state-A",
                 "incomplete_flags": ["reinforcement_settled is false", "hoops_settled is false"],
                 "reinforcement_cycle": {"resolution": "cycle_unresolved", "classification": "invariant_shortfall",
                                         "invariant_units": [unit, "rows"],
                                         "invariant_unmet_rules": [f"column:{unit}:no_feasible_chain", "rows"]}}
        return run, unit, cycle

    def test_the_cycle_repair_route_is_bounded_and_keeps_the_record_unresolved(self):
        run, unit, cycle = self.cycle_run()
        self.assertFalse(gen.population.audit(cycle, run.run_ctx)["eligible"])   # never a population parent
        run.history.append(cycle)
        run.state["generation"] = 99
        with mock.patch.object(run, "_propose") as proposed:
            self.assertTrue(run._cycle_repair())
            self.assertFalse(run._cycle_repair())          # one repair per generation
            run.state["generation"] = 100
            self.assertFalse(run._cycle_repair())          # one repair per record
        proposal = proposed.call_args[0][0]
        self.assertIs(proposed.call_args.kwargs["parent"], cycle)
        self.assertEqual(proposal["cycle_repair"]["record"], "o0900")
        self.assertEqual(proposal["selection"]["policy"], gen.CYCLE_REPAIR_DRAW)
        self.assertEqual(proposal["selected_operator"], "H2")
        grade = next(g["name"] for g in run.genes if g["kind"] == "grade" and "s01_03__column__corner" in g["groups"])
        self.assertIn(proposal["requested_gene"], (unit, grade))
        entry = run.state["cycle_repairs"]["o0900"]
        self.assertEqual(entry["unmatched"], ["rows"])
        self.assertEqual(entry["outcome"], "not_evaluated")             # the mocked proposal evaluated nothing
        self.assertEqual(cycle["classification"], "unresolved")

    def test_a_record_incomplete_for_another_reason_is_no_repair_parent(self):
        run, _unit, cycle = self.cycle_run()
        cycle["incomplete_flags"] = ["reinforcement_settled is false", "solver did not converge"]
        run.history.append(cycle)
        run.state["generation"] = 99
        with mock.patch.object(run, "_propose") as proposed:
            self.assertFalse(run._cycle_repair())
        proposed.assert_not_called()
        self.assertNotIn("o0900", run.state.get("cycle_repairs", {}))


class OperatorsV12(unittest.TestCase):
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

    def drift(self, story, demand, axis="x"):
        return {"id": f"drift:{story}:{axis}", "reason": "story_drift", "status": "fail", "applicable": True,
                "evidence_valid": True, "parent_identity": self.ctx["parent_identity"],
                "basis_identity": self.ctx["basis_identity"], "dependencies": {k: True for k in dg.RULES["story_drift"][1]},
                "demand": demand, "capacity": 1.0, "comparison": "<=", "units": "in/in", "story": story, "axis": axis}

    def kinds(self, proposals):
        return {next(g["kind"] for g in self.ctx["genes"] if g["name"] == p["requested_gene"]) for p in proposals}

    def test_v2_offers_the_existing_concrete_grades_and_v1_does_not(self):
        for policy, expected in ((ops.DRIFT_SIZED, {"size"}), (ops.DRIFT_SIZED_V2, {"size", "grade"})):
            self.ctx["guided_policy"] = {"drift_jump": policy}
            proposals = ops.route(self.ctx, self.drift(1, 1.1))["proposals"]
            self.assertEqual(self.kinds(proposals), expected, policy)

    def test_a_sized_grade_uses_the_models_concrete_modulus(self):
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V2}
        result = ops.route(self.ctx, self.drift(1, 1.6))
        sized = [o["drift"] for p in result["proposals"] for o in p["origins"]
                 if o.get("step") == "drift_sized" and o.get("lever") == "grade_up"]
        self.assertTrue(sized)
        for estimate in sized:
            ratio = sp.concrete_ec_ksi(estimate["to"]) / sp.concrete_ec_ksi(estimate["from"])
            self.assertAlmostEqual(estimate["stiffness_ratio"], ratio)
            self.assertAlmostEqual(estimate["estimated_utilization"], estimate["utilization"] / ratio)
            self.assertIn("concrete_ec_ksi", estimate["basis"])

    def test_a_sized_step_is_sized_on_the_governing_row_of_its_gene(self):
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V2}
        low, high = self.drift(1, 1.3), self.drift(2, 1.9)
        alternatives = ops.guided_alternatives(self.ctx, [low, high])
        for p in alternatives["by_operator"]["H5"]:
            for o in p["origins"]:
                if o.get("diagnostic_id") == low["id"] and o.get("step") == "drift_sized":
                    self.assertEqual(o["drift"]["row_utilization"], 1.3)
                    governing = o["drift"]["governing_utilization"]
                    self.assertIsNotNone(governing)
                    self.assertEqual(o["drift"]["utilization"], max(1.3, governing))

    def test_h4_grows_a_smaller_column_above_the_joint_core(self):
        pair = next(((tid, t) for tid, t in self.ctx["joint_types"].items()
                     if t.get("column_above_group") and t["column_above_group"] != t.get("core_group")), None)
        if pair is None:
            self.skipTest("the fixture frame has no joint with a column above")
        tid, kind = pair
        above = kind["column_above_group"]
        index = next(i for i, g in enumerate(self.ctx["genes"]) if g["kind"] == "size" and above in g["groups"])
        core_index = next(i for i, g in enumerate(self.ctx["genes"]) if g["kind"] == "size" and kind["core_group"] in g["groups"])
        if index == core_index:
            self.skipTest("the column above shares the core's size gene in the fixture")
        options = [tuple(o) for o in self.ctx["genes"][index]["options"]]
        core = tuple(self.ctx["genes"][core_index]["options"][self.ctx["genome"][core_index]])
        smaller = [i for i, o in enumerate(options) if o[0] == o[1] and o[0] < core[0]]
        if not smaller:
            self.skipTest("no smaller square option for the column above")
        self.ctx["genome"][index] = smaller[-1]
        row = {"id": "joint:shear", "reason": "joint_shear", "status": "fail", "applicable": True, "evidence_valid": True,
               "parent_identity": self.ctx["parent_identity"], "basis_identity": self.ctx["basis_identity"],
               "dependencies": {k: True for k in dg.RULES["joint_shear"][1]}, "demand": 2.0, "capacity": 1.0,
               "comparison": "<=", "units": "kip", "joint_type_id": tid, "joint_id": tid, "axis": "x"}
        above_gene = self.ctx["genes"][index]["name"]
        self.ctx["guided_policy"] = {"joint_route": ops.JOINT_ROUTE_ABOVE}
        self.assertIn(above_gene, {p["requested_gene"] for p in ops.route(self.ctx, row)["proposals"]})
        for policy in (None, ops.JOINT_ROUTE_CORE):           # undeclared: the earlier proposals exactly
            self.ctx["guided_policy"] = {} if policy is None else {"joint_route": policy}
            genes = {p["requested_gene"] for p in ops.route(self.ctx, row)["proposals"]}
            self.assertNotIn(above_gene, genes)

    def test_a_row_the_router_refuses_never_governs(self):
        self.ctx["guided_policy"] = {"drift_jump": ops.DRIFT_SIZED_V2}
        low = self.drift(1, 1.3)
        refused = self.drift(2, 2.4)
        refused["dependencies"] = {}                           # its analysis dependencies are not shown
        for p in ops.guided_alternatives(self.ctx, [low, refused])["by_operator"].get("H5", []):
            for o in p["origins"]:
                if o.get("step") == "drift_sized":
                    self.assertNotEqual(o["drift"].get("governing_utilization"), 2.4)

    def test_cycle_repair_alternatives_follow_the_rule_kind(self):
        column_gene = next(g for g in self.ctx["genes"] if g["kind"] == "size" and "s01_03__column__corner" in g["groups"])
        beam_gene = next(g for g in self.ctx["genes"] if g["kind"] == "size" and "s01_03__beam_x__edge" in g["groups"])
        result = ops.cycle_repair_alternatives(self.ctx, [f"column:{column_gene['name']}:no_feasible_chain",
                                                          f"beam:{beam_gene['name']}:strength_short", "rows"])
        self.assertEqual(result["unmatched"], ["rows"])
        by_gene = {}
        for p in result["proposals"]:
            self.assertEqual(sum(a != b for a, b in zip(self.ctx["genome"], p["requested_genome"])), 1)
            by_gene.setdefault(p["requested_gene"], set()).add(p["operator"])
        self.assertEqual(by_gene.get(column_gene["name"]), {"H2"})
        self.assertEqual(by_gene.get(beam_gene["name"]), {"H3"})
        self.assertTrue(any(next(g for g in self.ctx["genes"] if g["name"] == gene)["kind"] == "grade" for gene in by_gene))


class StrongColumnRequirement(unittest.TestCase):
    def test_the_requirement_adds_the_side_bars_the_check_adds(self):
        from Design import Group_Selection as selection
        with gf.frame():
            state = gfx.seed_state()
            mg.install(state)
            saved = sp.BEAM_TORSION_DESIGN
            try:
                sp.BEAM_TORSION_DESIGN = None
                before = selection._joint_requirements(state, True)
                beam_group = next(gid for gid, g in sorted(state.groups.items()) if g["member_type"] != "column")
                sp.BEAM_TORSION_DESIGN = {beam_group: {"side_bars": {"area_per_side_in2": 0.6}}}
                after = selection._joint_requirements(state, True)
            finally:
                sp.BEAM_TORSION_DESIGN = saved
        raised = [(key, axis) for key in before for axis in before[key] if after[key][axis] > before[key][axis] + 1e-9]
        lowered = [(key, axis) for key in before for axis in before[key] if after[key][axis] < before[key][axis] - 1e-9]
        self.assertTrue(raised)
        self.assertFalse(lowered)


@dataclass(frozen=True)
class Cage:
    b_in: float
    stirrup_legs: int


class FakeState:
    def __init__(self, name, designs):
        self.name, self.designs = name, designs

    def identity(self):
        return self.name


class CycleDiagnosis(unittest.TestCase):
    def test_rules_unmet_in_every_tried_state_are_named_as_the_shortfall(self):
        window = [FakeState("A", {"col": Cage(30.0, 4), "beam": Cage(20.0, 2)}),
                  FakeState("B", {"col": Cage(30.0, 5), "beam": Cage(20.0, 2)}),
                  FakeState("A", {"col": Cage(30.0, 4), "beam": Cage(20.0, 2)})]
        record = {"candidates": [{"unmet_rules": ["beam:s01_03__sfrs_beam:strength_short", "column:sfrs_column:no_feasible_chain"]},
                                 {"unmet_rules": ["beam:s01_03__sfrs_beam:strength_short"]},
                                 {"verification_error": "ValueError: rows"}], "not_tried": 1}
        result = gd.cycle_diagnosis(window, record)
        self.assertEqual(result["classification"], "invariant_shortfall")
        self.assertEqual(result["invariant_unmet_rules"], ["beam:s01_03__sfrs_beam:strength_short"])
        self.assertEqual(result["varying_unmet_rules"], ["column:sfrs_column:no_feasible_chain"])
        self.assertEqual(result["invariant_units"], ["s01_03__sfrs_beam"])
        self.assertEqual(result["alternating_groups"], {"col": {"fields": ["stirrup_legs"], "hoops_only": True}})
        self.assertEqual((result["distinct_states"], result["tried_with_rules"], result["not_tried"]), (2, 2, 1))

    def test_per_direction_hoop_legs_are_hoop_fields_and_early_stops_are_not_tried_states(self):
        import dataclasses
        with gf.frame():
            base = gfx.seed_state().designs["s01_03__column__corner"]      # a real MemberDesign of the fixture frame
        a = dataclasses.replace(base, stirrup_legs_by_direction={"across_b_face": 4, "across_h_face": 4})
        b = dataclasses.replace(base, stirrup_legs_by_direction={"across_b_face": 5, "across_h_face": 5})
        window = [FakeState("A", {"col": a}), FakeState("B", {"col": b})]
        record = {"candidates": [{"unmet_rules": ["beam:u:strength_short"]}, {"unmet_rules": ["rows"]}]}
        result = gd.cycle_diagnosis(window, record)
        self.assertTrue(result["alternation_hoops_only"])
        self.assertEqual(result["invariant_unmet_rules"], ["beam:u:strength_short"])
        self.assertEqual(result["tried_incomplete"], 1)

    def test_a_state_stopped_at_the_strong_column_sums_still_tests_the_beam_rules(self):
        window = [FakeState("A", {"col": Cage(30.0, 4)}), FakeState("B", {"col": Cage(30.0, 5)})]
        record = {"candidates": [{"unmet_rules": ["beam:b:strength_short", "column:c:no_feasible_chain"]},
                                 {"unmet_rules": ["strong_column_sums"]}]}   # B met the beam rule, then stopped
        result = gd.cycle_diagnosis(window, record)
        self.assertNotIn("beam:b:strength_short", result["invariant_unmet_rules"])
        self.assertEqual(result["invariant_unmet_rules"], ["column:c:no_feasible_chain"])
        self.assertEqual((result["tried_with_rules"], result["tried_incomplete"]), (2, 1))

    def test_no_state_that_reached_the_members_establishes_nothing(self):
        window = [FakeState("A", {"col": Cage(30.0, 4)}), FakeState("B", {"col": Cage(30.0, 5)})]
        record = {"candidates": [{"unmet_rules": ["rows"]}, {"verification_error": "ValueError: rows"}]}
        result = gd.cycle_diagnosis(window, record)
        self.assertEqual(result["classification"], "not_established")
        self.assertEqual(result["tried_error"], 1)

    def test_a_cycle_with_no_shared_rule_is_alternation_only(self):
        window = [FakeState("A", {"col": Cage(30.0, 4)}), FakeState("B", {"col": Cage(32.0, 4)})]
        record = {"candidates": [{"unmet_rules": ["beam:x:strength_short"]}, {"unmet_rules": ["column:y:no_feasible_chain"]}]}
        result = gd.cycle_diagnosis(window, record)
        self.assertEqual(result["classification"], "alternation_only")
        self.assertFalse(result["alternation_hoops_only"])


if __name__ == "__main__":
    unittest.main()
