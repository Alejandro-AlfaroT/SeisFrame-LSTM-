"""The declared concrete grade policies (Design.Concrete_Grades, owner decisions of 2026-11-14).

role_concrete_grades_v1 is the default and the definition of Section_Design's ladders; role_concrete_grades_v2 is the
policy of the final generation: special-frame columns 6-10 ksi, one grade per floor for the slab and every beam on
6-8 ksi, gravity columns 4-8 ksi from 4 ksi. Checked here: the default is the earlier policy in every function that
reads it; the second policy's ladders, starts and gravity-beam statement; that a seed off the new floor ladder is
refused by the design space; that a record naming either known policy is readable and an unknown one is not; the
limitation sentence of a non-default policy; and that the runner option sets the policy before the seed is built,
records it and returns to the default on the next run without it.
"""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grouped_fixture as gf
import Structure_Parameters as sp
from Design import Concrete_Grades as cg
from Design import Genetic_Search as ga
from Design import Grouped_Record as gr
from Design.Section_Design import (BEAM_CONCRETE_STRENGTHS_KSI, COLUMN_CONCRETE_STRENGTHS_KSI,
                                   GRAVITY_COLUMN_CONCRETE_STRENGTHS_KSI)
from Model import Member_Groups as mg

V1, V2 = "role_concrete_grades_v1", "role_concrete_grades_v2"
BANDED = mg.SYSTEM_BANDED_POLICY_ID
COLUMN = (30.0, 30.0, 6.0)


def grades(state):
    """{(system, column or beam): {grades}} of a grouped design."""
    out = {}
    for gid, group in state.groups.items():
        kind = "column" if group["member_type"] == "column" else "beam"
        out.setdefault((state.system_of(gid), kind), set()).add(state.designs[gid].fc_ksi)
    return out


class TheDefault(unittest.TestCase):
    def test_the_default_policy_is_the_earlier_one_everywhere(self):
        with gf.frame(NUM_BAY_X=4, NUM_BAY_Y=4, NUM_FLOOR=6):
            self.assertIsNone(sp.CONCRETE_GRADE_POLICY)
            self.assertEqual((cg.POLICY_ID, cg.DEFAULT_POLICY_ID, cg.active_policy_id()), (V1, V1, V1))
            families = cg.families(BANDED)
            self.assertEqual(families["sfrs_column"]["ladder"], tuple(COLUMN_CONCRETE_STRENGTHS_KSI))
            self.assertEqual(families["beam"]["ladder"], tuple(BEAM_CONCRETE_STRENGTHS_KSI))
            self.assertEqual(families["gravity_column"]["ladder"], tuple(GRAVITY_COLUMN_CONCRETE_STRENGTHS_KSI))
            self.assertEqual((families["gravity_column"]["start_ksi"], families["beam"]["basis"]), (5.0, cg.GRAVITY_BEAM_RULE))
            self.assertIn(cg.DECISION_ID, families["gravity_column"]["basis"])
            block = cg.identity_block()
            self.assertEqual((block["policy"], block["decision"], block["gravity_beam_rule"]),
                             (V1, cg.DECISION_ID, cg.GRAVITY_BEAM_RULE))
            self.assertEqual(block["special_frame_beam_ladder_ksi"], [5.0, 6.0, 8.0])
            self.assertEqual(block["gravity_column_ladder_ksi"], [5.0, 6.0, 7.0])
            self.assertEqual(cg.limitation_notes(), [])
            state, seed = gr.seed_from_sections(COLUMN, (16.0, 30.0, 5.0), policy_id=BANDED)
            self.assertEqual(seed["concrete_grades"]["policy"], V1)
            self.assertEqual(grades(state), {("sfrs", "column"): {6.0}, ("gravity", "column"): {5.0},
                                             ("sfrs", "beam"): {5.0}, ("gravity", "beam"): {5.0}})
            self.assertEqual(cg.describe(state)["policy"], V1)
            self.assertEqual(cg.problems(state), [])
            self.assertEqual(cg.problems(state, V1), [])
            self.assertEqual(cg.apply_policy(), V1)                      # naming the default changes nothing
            self.assertEqual(cg.families(BANDED), families)

    def test_a_policy_set_inside_a_frame_does_not_outlive_it(self):
        with gf.frame():
            cg.apply_policy(V2)
            self.assertEqual(cg.active_policy_id(), V2)
        self.assertEqual(cg.active_policy_id(), V1)

    def test_an_unknown_policy_is_refused(self):
        with gf.frame():
            for value in ("role_concrete_grades_v3", "", 2):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    cg.apply_policy(value)
            self.assertEqual(cg.active_policy_id(), V1)                  # a refused id leaves the policy as it was
            sp.CONCRETE_GRADE_POLICY = "role_concrete_grades_v3"
            with self.assertRaises(mg.GroupedStateError):
                cg.active_policy_id()


class TheSecondPolicy(unittest.TestCase):
    def setUp(self):
        self.frame = gf.frame(NUM_BAY_X=4, NUM_BAY_Y=4, NUM_FLOOR=6)
        self.frame.__enter__()
        self.addCleanup(self.frame.__exit__, None, None, None)
        self.assertEqual(cg.apply_policy(V2), V2)

    def test_the_definition(self):
        self.assertEqual(cg.KNOWN_POLICIES[V2], {"separate_gravity_beams": False,
                                                 "special_frame_column_ladder_ksi": (6.0, 7.0, 8.0, 9.0, 10.0),
                                                 "special_frame_beam_ladder_ksi": (6.0, 7.0, 8.0),
                                                 "gravity_column_ladder_ksi": (4.0, 5.0, 6.0, 7.0, 8.0),
                                                 "gravity_beam_ladder_ksi": (6.0, 7.0, 8.0)})
        self.assertEqual(cg.KNOWN_POLICIES[V1]["special_frame_beam_ladder_ksi"], (5.0, 6.0, 8.0))   # the first is untouched
        self.assertEqual((cg.active_policy_id(), cg.POLICY_ID), (V2, V1))

    def test_the_ladders_the_starts_and_one_grade_per_floor(self):
        families = cg.families(BANDED)
        self.assertEqual(set(families), {"sfrs_column", "gravity_column", "beam"})       # one beam family: one floor grade
        self.assertEqual(families["sfrs_column"]["ladder"], (6.0, 7.0, 8.0, 9.0, 10.0))
        self.assertEqual((families["gravity_column"]["ladder"], families["gravity_column"]["start_ksi"]),
                         ((4.0, 5.0, 6.0, 7.0, 8.0), 4.0))
        self.assertEqual((families["beam"]["ladder"], families["beam"]["systems"]),
                         ((6.0, 7.0, 8.0), (mg.SYSTEM_SFRS, mg.SYSTEM_GRAVITY)))
        self.assertIn("one concrete per floor", families["beam"]["basis"])
        self.assertEqual(cg.families(mg.POLICY_ID)["beam"]["ladder"], (6.0, 7.0, 8.0))   # the band policy follows it too
        state, seed = gr.seed_from_sections(COLUMN, (16.0, 30.0, 6.0), policy_id=BANDED, gravity_column=(24.0, 24.0),
                                            gravity_beam=(14.0, 28.0))
        self.assertEqual(grades(state), {("sfrs", "column"): {6.0}, ("gravity", "column"): {4.0},
                                         ("sfrs", "beam"): {6.0}, ("gravity", "beam"): {6.0}})
        self.assertEqual(seed["concrete_grades"]["policy"], V2)
        self.assertEqual(seed["concrete_grades"]["families"], {"sfrs_column": 6.0, "gravity_column": 4.0, "beam": 6.0})
        described = cg.describe(state)
        self.assertEqual(described["policy"], V2)
        self.assertEqual(described["gravity_beams"]["within_gravity_ladder"], True)
        self.assertEqual(described["gravity_beams"]["gravity_ladder"], [6.0, 7.0, 8.0])
        self.assertIn("one concrete per floor", described["gravity_beams"]["rule"])
        self.assertEqual(cg.problems(state), [])
        # one rung at a time, each family on its own ladder
        self.assertEqual((cg.next_grade(state, "gravity_column"), cg.next_grade(state, "beam"), cg.next_grade(state, "sfrs_column")),
                         (5.0, 7.0, 7.0))
        top = cg.regraded(state, "gravity_column", 8.0)
        self.assertEqual((cg.problems(top), cg.next_grade(top, "gravity_column")), ([], None))
        self.assertTrue(cg.problems(cg.regraded(state, "gravity_column", 9.0)))          # above the gravity ladder

    def test_the_design_space_and_a_seed_off_the_floor_ladder(self):
        state, _ = gr.seed_from_sections(COLUMN, (16.0, 30.0, 6.0), policy_id=BANDED)
        space = ga.DesignSpace(state)
        ladders = {gene.name: gene.options for gene in space.genes if gene.kind == "grade"}
        self.assertEqual(sorted(ladders.values()), sorted([(6.0, 7.0, 8.0, 9.0, 10.0), (4.0, 5.0, 6.0, 7.0, 8.0), (6.0, 7.0, 8.0)]))
        start = {gene.name: gene.options[index] for gene, index in zip(space.genes, space.initial) if gene.kind == "grade"}
        self.assertEqual(sorted(start.values()), [4.0, 6.0, 6.0])
        off, _ = gr.seed_from_sections(COLUMN, (16.0, 30.0, 5.0), policy_id=BANDED)
        with self.assertRaisesRegex(ValueError, "outside the declared ladder"):
            ga.DesignSpace(off)

    def test_the_identity_the_limitation_and_what_is_readable(self):
        block = cg.identity_block()
        self.assertEqual((block["policy"], block["decision"]), (V2, "owner decisions of 2026-11-14"))
        self.assertEqual((block["special_frame_beam_ladder_ksi"], block["gravity_column_ladder_ksi"],
                          block["gravity_beam_ladder_ksi"], block["separate_gravity_beams"]),
                         ([6.0, 7.0, 8.0], [4.0, 5.0, 6.0, 7.0, 8.0], [6.0, 7.0, 8.0], False))
        self.assertIn("one concrete per floor", block["gravity_beam_rule"])
        (note,) = cg.limitation_notes()
        self.assertIn(V2, note)
        self.assertIn("[4.0, 5.0, 6.0, 7.0, 8.0]", note)
        for policy in (V1, V2):                                          # either known policy, whichever is in force
            self.assertIsNone(cg.readable_policy_problem({"materials": {"concrete_grade_policy": policy}}))
        self.assertIsNone(cg.readable_policy_problem({"materials": {}}))                 # a record without a policy
        self.assertIn("role_concrete_grades_v9",
                      cg.readable_policy_problem({"materials": {"concrete_grade_policy": "role_concrete_grades_v9"}}))
        # a policy other than the one in force is not silently read
        state, _ = gr.seed_from_sections(COLUMN, (16.0, 30.0, 6.0), policy_id=BANDED)
        self.assertTrue(cg.problems(state, V1))
        self.assertIn("CONCRETE_GRADE_POLICY", gr._STATE_KEYS)


class TheRunner(unittest.TestCase):
    def test_the_option_sets_the_policy_before_the_seed_and_records_it(self):
        import test_risk_category_option as risk
        mg.clear()
        snapshot = dict(vars(sp))
        path = HERE.parent / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_grade_policy", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        action = next(a for a in runner.parser()._actions if "--concrete-grades" in a.option_strings)
        self.assertEqual((tuple(action.choices), action.default), ((V1, V2), None))
        tmp = Path(tempfile.mkdtemp(prefix="ga_grade_policy_"))
        try:
            (tmp / "case.json").write_text(json.dumps(risk.CASE), encoding="utf-8")
            common = ["--engine", "generation_v3", "--case-file", str(tmp / "case.json"), "--profile", risk.V2,
                      "--grouping", "system_three_story_v1", "--seed-column", "30", "30", "6"]
            earlier_beam, new_beam = ["--seed-beam", "16", "30", "5"], ["--seed-beam", "16", "30", "6"]
            _s, _cfg, _c, default = runner.prepare(runner.parser().parse_args(common + earlier_beam))
            self.assertEqual(default["seed"]["concrete_grades"]["policy"], V1)
            self.assertNotIn("design_config_overrides", default)
            self.assertNotIn("CONCRETE_GRADE_POLICY", default["evaluation_identity"]["inputs"])
            state, _cfg, _c, request = runner.prepare(runner.parser().parse_args(
                common + new_beam + ["--concrete-grades", V2]))
            self.assertEqual(cg.active_policy_id(), V2)
            self.assertEqual(grades(state), {("sfrs", "column"): {6.0}, ("gravity", "column"): {4.0},
                                             ("sfrs", "beam"): {6.0}, ("gravity", "beam"): {6.0}})
            self.assertEqual(request["seed"]["concrete_grades"]["policy"], V2)
            self.assertEqual(request["design_config_overrides"],
                             {"materials.concrete_grade_policy": {"value": V2, "default": V1}})
            self.assertEqual(request["evaluation_identity"]["inputs"]["CONCRETE_GRADE_POLICY"], V2)
            self.assertNotEqual(request["evaluation_identity"]["sha256"], default["evaluation_identity"]["sha256"])
            ladders = sorted(tuple(g["options"]) for g in request["genes"] if g["kind"] == "grade")
            self.assertEqual(ladders, sorted([(6.0, 7.0, 8.0, 9.0, 10.0), (4.0, 5.0, 6.0, 7.0, 8.0), (6.0, 7.0, 8.0)]))
            # the earlier beam seed is off the new floor ladder
            with self.assertRaises(ValueError):
                runner.prepare(runner.parser().parse_args(common + earlier_beam + ["--concrete-grades", V2]))
            # a run without the option is explicitly on the default again; naming the default is that run
            _s, _cfg, _c, again = runner.prepare(runner.parser().parse_args(common + earlier_beam))
            self.assertEqual(cg.active_policy_id(), V1)
            self.assertEqual(again["evaluation_identity"]["sha256"], default["evaluation_identity"]["sha256"])
            _s, _cfg, _c, named = runner.prepare(runner.parser().parse_args(common + earlier_beam + ["--concrete-grades", V1]))
            self.assertNotIn("design_config_overrides", named)
            self.assertEqual(named["evaluation_identity"]["sha256"], default["evaluation_identity"]["sha256"])
            with self.assertRaises(SystemExit):
                runner.parser().parse_args(common + earlier_beam + ["--concrete-grades", "v2"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            mg.clear()
            for key in set(vars(sp)) - set(snapshot):
                delattr(sp, key)
            vars(sp).update(snapshot)


if __name__ == "__main__":
    unittest.main()
