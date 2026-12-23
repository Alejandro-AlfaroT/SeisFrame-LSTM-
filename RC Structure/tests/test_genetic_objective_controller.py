"""The search controller and the runner under the staged design objective (2026-12-21), with a synthetic evaluator.

Two bands of the fixture building have a lighter cage, every smaller section fails a check, and the first design is
code-accepted but misses the corner strong-column target; so the whole sweep is small enough to finish. The measurements
of an accepted design are synthetic (the fixture records hold no member forces); Design.Genetic_Objective's own rules are
tested in test_genetic_objective.
"""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import genetic_fixture as gfx
import grouped_fixture as gf
from Design import Genetic_Generation as gen
from Design import Genetic_Objective as go
from Design import Group_Selection as selection
from Design import Grouped_Record as gr
from Design.Config import DesignConfig
from Model import Member_Groups as mg

DRIFT = ("drift", "demands.story_drift", "story:1/Qx/x")
CORNER, GRAVITY = "s01_03__corner_column", "s01_03__gravity_column"
MIDDLE = {family: [sum(band) / 2] for family, band in go.REINFORCEMENT_BANDS.items()}


def cage(design):
    return list(go.cage(design))


class Evaluator:
    """Accepts every design whose sections are the seed's or larger. ``install`` {tie: cage or None}: the final cage the
    evaluation ends on in place of the submitted one (None: the seed's)."""

    def __init__(self, seed, install=None, interrupt_at=None):
        self.seed, self.install, self.interrupt_at = seed, install or {}, interrupt_at
        self.calls, self.options = [], []

    def __call__(self, state, cfg, context=None, label="candidate", keep_actions=True):
        self.calls.append(state.identity())
        self.options.append(selection._CAGE_OPTIONS.get())
        if self.interrupt_at is not None and len(self.calls) == self.interrupt_at:
            raise KeyboardInterrupt
        submitted = state.identity()
        final = {t: cage(self.seed.tie_designs()[t]) if c is None else c for t, c in self.install.items()}
        state = gen.GenerationRun._with_cages(state, final)
        smaller = any(d.b_in * d.h_in < self.seed.designs[g].b_in * self.seed.designs[g].h_in for g, d in state.designs.items())
        rows = {DRIFT: gfx.row(*DRIFT, 0.03, 0.02, "<=", "in/in")} if smaller else {}
        return gfx.record(state, cfg, replace=rows, seed_identity=submitted)


class Objective(unittest.TestCase):
    CONFIG = gen.GenerationConfig(random_seed=11, population_size=2, offspring_per_generation=4, max_generations=40,
                                  max_evaluations=90, initialization_policy="seed_only_v1", initialization_evaluations=0,
                                  guided_probability=1.0, max_exploration_evaluations=2, max_stagnant_generations=1,
                                  design_objective=go.STAGED, objective_checkpoint=4)

    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        beam = gfx.seed_state().designs["s01_03__beam_x__edge"]
        self.seed = gr.seed_from_sections((26, 26, 6), (beam.b_in, beam.h_in, 5), policy_id=mg.SYSTEM_CORNER_BANDED_POLICY_ID)[0]
        self.installed = {t: cage(d) for t, d in self.seed.tie_designs().items()}
        self.lighter = {t: [self.installed[t][0] - 1, *self.installed[t][1:]] for t in (CORNER, GRAVITY)}
        self.cfg = DesignConfig()
        self.tmp = Path(tempfile.mkdtemp(prefix="objective_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        patch = mock.patch.object(gen.objective, "assess", side_effect=self.assess)
        patch.start()
        self.addCleanup(patch.stop)

    def assess(self, evaluation, cfg):
        """The corner ratio meets the cap once the corner columns hold their lighter cage; less steel is preferred."""
        designs = evaluation["state"].tie_designs()
        ties = {}
        for t, d in designs.items():
            no = {"status": "excluded", "reason": "no_admissible_cage"}
            offer = t in self.lighter and cage(d) == self.installed[t]
            ties[t] = {"family": mg.tie_kind(t), "installed": cage(d), "alternate": no,
                       "lighter": {"status": "proposed", "cages": {t: self.lighter[t]}, "linked": []} if offer else no}
        high = 1.9 if cage(designs[CORNER]) == self.lighter[CORNER] else 2.4
        joint, column = {"joint": 13, "axis": "x", "sign": "positive", "level": 1}, {"column": 1, "story": 1, "combination": "c"}
        return {"version": go.VERSION, "stories": gf.NZ, "known": True, "problems": [], "steel_ratios": MIDDLE,
                "measures": {"edge_min": 1.4, "edge_max": 1.6, "corner_min": 1.4, "corner_max": high, "edge_base_min": 0.12,
                             "frame_max": 0.2, "gravity_base_min": 0.35, "gravity_max": 0.45},
                "at": {**{k: joint for k in ("edge_min", "edge_max", "corner_min", "corner_max")},
                       **{k: column for k in ("edge_base_min", "frame_max", "gravity_base_min", "gravity_max")}},
                "concrete_in3": sum(d.gross_area_in2 for d in designs.values()),
                "steel_in3": sum(d.longitudinal_area_in2 for d in designs.values()),
                "forms": len({(d.b_in, d.h_in) for d in designs.values()}), "cages": {"ties": ties, "scwb_floor": {}}}

    def controller(self, out, evaluator, config=None, seed=None):
        seed = seed or self.seed
        return gen.GenerationRun(seed, self.cfg, config or self.CONFIG, self.tmp / out, case_id="fixture_case",
                                 basis={"fixture": "synthetic evaluator", "seed": seed.identity()}, evaluator=evaluator,
                                 verbose=False)

    def run_new(self, out, evaluator=None, config=None):
        return self.controller(out, evaluator or Evaluator(self.seed), config).start().run()

    def observations(self, out):
        lines = (self.tmp / out / "observations.jsonl").read_text(encoding="utf-8").splitlines()
        return [r for r in map(json.loads, lines) if r["type"] == "observation"]

    def test_the_search_goes_past_its_first_acceptance_to_the_targets_and_finishes_its_sweep(self):
        evaluator = Evaluator(self.seed)
        result = self.run_new("full", evaluator)
        self.assertEqual(result["stop"]["reason"], "local_sweep_complete")
        self.assertFalse(result["stop"]["optimality_established"])
        report = result["design_objective"]
        self.assertEqual(report["first_acceptance"]["observation"], "o0001")
        self.assertGreater(report["evaluations"], 3)
        self.assertEqual((report["phase"], report["sweep_complete"], report["moves"]["open"]), ("practicality", True, 0))
        # The first design is code-accepted off the targets; the corner cage meets them; the gravity cage then saves steel.
        records = {r["id"]: r for r in self.observations("full")}
        self.assertEqual(records["o0002"]["proposal"]["objective_move"]["aim"], "corner_scwb:high")
        best, = report["shortlist"]
        self.assertEqual(best["cage_request"], self.lighter)
        for tie, wanted in self.lighter.items():
            for gid in self.seed.ties()[tie]:
                got = records[best["id"]]["cages"][gid]
                self.assertEqual([got["bar_size"], got["top_bars"], got["bot_bars"], got["side_bars"]], wanted)
        # The selector was held to the requested cages while each such child was evaluated, and to nothing before or after.
        self.assertIsNone(evaluator.options[0])
        self.assertEqual(evaluator.options[1], {g: (tuple(self.lighter[CORNER]),) for g in self.seed.ties()[CORNER]})
        self.assertIsNone(selection._CAGE_OPTIONS.get())
        self.assertIsNone(mg.active())
        # A frame column smaller than the gravity column inside it breaks a declared size rule: recorded, not evaluated.
        ledger = {row["id"]: row for row in report["ledger"]}
        refused = [row for row in ledger.values() if row["detail"] == "profile_rules_change_the_request"]
        self.assertIn("corner_column", {row["family"] for row in refused})
        self.assertTrue(all(row["state"] == "inapplicable" for row in refused))
        moves = result["counts"]["objective_moves"]
        # The counter covers every parent the search worked on, the ledger only the final shortlist's plans.
        self.assertGreaterEqual(moves["not_evaluated"]["profile_rules_change_the_request"], len(refused))
        self.assertEqual(moves["proposed"], moves["evaluated"] + moves["cache_hit"] + sum(moves["not_evaluated"].values()))
        self.assertEqual(moves["evaluated"], sum("objective_move" in r["proposal"] for r in records.values()))

    def test_a_child_keeps_its_parents_cages_except_where_its_own_section_changes(self):
        self.run_new("full")
        records = {r["id"]: r for r in self.observations("full")}
        sections = [r for r in records.values() if (r["proposal"].get("objective_move") or {}).get("kind") == "section"]
        self.assertTrue(sections)
        genes = [g["name"] for g in self.controller("unused", Evaluator(self.seed)).genes]
        for r in sections:
            parent = records[r["parent"]]
            changed = {genes[i] for i, (a, b) in enumerate(zip(parent["genome"], r["genome"])) if a != b}
            self.assertEqual(r.get("cage_request") or {}, {t: c for t, c in (parent.get("cage_request") or {}).items()
                                                           if t not in changed})

    def test_the_state_at_the_checkpoint_count_is_saved_without_changing_the_run(self):
        self.run_new("a")
        self.run_new("b", config=replace(self.CONFIG, objective_checkpoint=9))
        first = json.loads((self.tmp / "a" / "objective_at_0004.json").read_text(encoding="utf-8"))
        self.assertEqual(first["evaluations"], 4)
        self.assertGreater(first["moves"]["open"], 0)
        self.assertTrue((self.tmp / "b" / "objective_at_0009.json").exists())
        self.assertEqual([r["genome"] for r in self.observations("a")], [r["genome"] for r in self.observations("b")])

    def test_a_budget_stops_the_sweep_with_its_moves_reported_open(self):
        result = self.run_new("short", config=replace(self.CONFIG, max_evaluations=6))
        self.assertEqual(result["stop"]["reason"], "evaluation_budget_exhausted")
        report = result["design_objective"]
        self.assertFalse(report["sweep_complete"])
        self.assertGreater(report["moves"]["open"], 0)
        self.assertEqual(len(report["ledger"]), report["moves"]["planned"])

    def test_a_resumed_search_repeats_the_uninterrupted_one(self):
        self.run_new("full")
        with self.assertRaises(KeyboardInterrupt):
            self.run_new("part", Evaluator(self.seed, interrupt_at=7))
        result = self.controller("part", Evaluator(self.seed)).resume().run()
        key = lambda r: (r["id"], r["input_identity"], r["genome"], r.get("cage_request"), r["realized_identity"])  # noqa: E731
        self.assertEqual([key(r) for r in self.observations("part")], [key(r) for r in self.observations("full")])
        self.assertEqual(result["stop"]["reason"], "local_sweep_complete")

    def test_an_evaluation_that_ends_on_another_cage_leaves_its_move_open(self):
        config = replace(self.CONFIG, max_evaluations=12)
        other = [self.installed[GRAVITY][0] + 1, *self.installed[GRAVITY][1:]]
        for name, install, expected in (("reverted", None, "reverted"), ("substituted", other, "substituted")):
            evaluator = Evaluator(self.seed)
            corner_first = {"n": 0}

            def evaluate(state, cfg, context=None, label="candidate", keep_actions=True, install=install):
                # The gravity request is not honoured; everything else is as submitted.
                asked = cage(state.tie_designs()[GRAVITY]) == self.lighter[GRAVITY]
                corner_first["n"] += asked
                evaluator.install = {GRAVITY: install} if asked else {}
                return evaluator(state, cfg, context, label, keep_actions)
            result = self.run_new(name, evaluate, config)
            self.assertGreater(corner_first["n"], 0)
            states = result["design_objective"]["moves"]["by_state"]
            self.assertGreater(states.get(expected, 0), 0, states)
            self.assertFalse(result["design_objective"]["sweep_complete"])

    def test_a_search_without_an_objective_has_none_of_it(self):
        config = replace(self.CONFIG, design_objective=go.NONE, target_accepted_designs=1)
        result = self.run_new("plain", config=config)
        self.assertEqual((result["stop"]["reason"], result["counts"]["evaluations"]), ("accepted_target_reached", 1))
        self.assertNotIn("design_objective", result)
        self.assertNotIn("objective_moves", result["counts"])
        self.assertNotIn("design_objective", gen.proposal_policy(config, self.cfg))
        self.assertIn("design_objective", gen.proposal_policy(self.CONFIG, self.cfg))
        record, = self.observations("plain")
        self.assertFalse({"design_objective", "cage_request"} & set(record))
        self.assertNotIn("objective_attempts", json.loads((self.tmp / "plain" / "checkpoint.json").read_text(encoding="utf-8")))

    def test_the_declared_rules_are_part_of_the_basis(self):
        policy = gen.proposal_policy(self.CONFIG, self.cfg)["design_objective"]
        for change in ({"objective_corner_cap": 2.5}, {"objective_reinforcement": "off"}):
            self.assertNotEqual(gen.proposal_policy(replace(self.CONFIG, **change), self.cfg)["design_objective"], policy)

    def test_a_grouping_without_the_corner_tie_and_unusable_settings_are_refused(self):
        with self.assertRaises(ValueError):
            self.controller("wrong", Evaluator(self.seed), seed=gfx.seed_state())
        for change in ({"target_accepted_designs": 1}, {"target_distinct_profiles": 1}, {"objective_corner_cap": 1.7},
                       {"objective_corner_cap": float("nan")}, {"objective_reinforcement": "lowest"},
                       {"objective_checkpoint": 0}, {"design_objective": "another"}):
            with self.assertRaises(ValueError, msg=str(change)):
                replace(self.CONFIG, **change).validate()


class Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_objective", path)
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def config(self, *extra):
        args = self.runner.parser().parse_args(["--case-file", "case.json", "--seed-column", "30", "30", "6",
                                                "--seed-beam", "16", "30", "5", *extra])
        self.runner.engine_options(args)
        return self.runner.generation_config(args)

    def test_the_agreed_limits_apply_only_under_the_objective(self):
        plain = self.config("--engine", "generation_v3")
        self.assertEqual((plain.design_objective, plain.max_evaluations, plain.max_generations, plain.max_wall_seconds),
                         ("none", 24, 6, None))
        staged = ("--engine", "generation_v3", "--design-objective", go.STAGED)
        config = self.config(*staged)
        self.assertEqual((config.max_evaluations, config.max_generations, config.max_wall_seconds), (128, 42, 86400.0))
        self.assertEqual((config.objective_corner_cap, config.objective_reinforcement, config.objective_checkpoint),
                         (2.0, "upper", 96))
        config = self.config(*staged, "--max-evaluations", "10", "--max-wall-seconds", "60", "--objective-corner-cap", "2.5")
        self.assertEqual((config.max_evaluations, config.max_generations, config.max_wall_seconds, config.objective_corner_cap),
                         (10, 42, 60.0, 2.5))

    def test_the_earlier_engine_refuses_the_objective(self):
        with self.assertRaises(ValueError):
            self.config("--design-objective", go.STAGED)

    def test_the_corner_grouping_can_be_requested(self):
        args = self.runner.parser().parse_args(["--case-file", "case.json", "--seed-column", "30", "30", "6", "--seed-beam", "16",
                                                "30", "5", "--grouping", mg.SYSTEM_CORNER_BANDED_POLICY_ID])
        self.assertEqual(args.grouping, mg.SYSTEM_CORNER_BANDED_POLICY_ID)


if __name__ == "__main__":
    unittest.main()
