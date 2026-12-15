"""The gravity system's own starting sections (Design.Grouped_Record.seed_from_sections, 2026-11-14).

A search starts every group on one column and one beam section, and its guided moves only grow a member that fails, so
a gravity member whose start already passes keeps the frame's starting size. Under a two-system grouping policy the
gravity ties may start on their own, smaller sections. Checked here: a seed without a gravity start is the earlier one
(state identity and description, key for key); the gravity ties, and only they, take the gravity sections in every
band and under the core layouts; the gravity grade still starts on its own ladder; what is refused (no gravity system,
a column that is not square, a section larger than the frame's, values that are not two positive numbers); the design
space takes the seed and refuses a size outside the catalog; the rules of the search hold from it; the runner options
reach the request and change the seed identity.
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
from Design import Grouped_Search as gs
from Model import Member_Groups as mg

BANDED = mg.SYSTEM_BANDED_POLICY_ID
COLUMN, BEAM = (30.0, 30.0, 6.0), (16.0, 30.0, 5.0)
GRAVITY_COLUMN, GRAVITY_BEAM = (20.0, 20.0), (12.0, 24.0)


def sizes(state, system, column):
    """{(b, h)} of the column (or beam) groups of one system."""
    return {(state.designs[gid].b_in, state.designs[gid].h_in) for gid, group in state.groups.items()
            if state.system_of(gid) == system and (group["member_type"] == "column") == column}


class Seed(unittest.TestCase):
    def setUp(self):
        self.frame = gf.frame(NUM_BAY_X=4, NUM_BAY_Y=4, NUM_FLOOR=6)
        self.frame.__enter__()
        self.addCleanup(self.frame.__exit__, None, None, None)

    def test_without_a_gravity_start_the_seed_is_the_earlier_one(self):
        state, seed = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED)
        self.assertEqual(list(seed), ["kind", "column", "beam", "grouping_policy", "concrete_grades", "note"])
        self.assertEqual(seed["kind"], "explicit_uniform_sections")
        earlier = mg.GroupedDesign.uniform(sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR,
                                           mg.MemberDesign("column", *COLUMN, **gr.NOMINAL_COLUMN_CAGE),
                                           mg.MemberDesign("beam_x", *BEAM, **gr.NOMINAL_BEAM_CAGE), policy_id=BANDED)
        self.assertEqual(state.identity(), cg.seeded(earlier).identity())
        named, described = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_column=None, gravity_beam=None)
        self.assertEqual((named.identity(), described), (state.identity(), seed))
        # the band policy, which has no gravity system, is untouched too
        band, band_seed = gr.seed_from_sections(COLUMN, BEAM)
        self.assertEqual(band_seed["kind"], "explicit_uniform_sections")
        self.assertTrue(band.is_uniform())

    def test_the_gravity_ties_and_only_they_take_the_gravity_sections(self):
        state, seed = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_column=GRAVITY_COLUMN,
                                            gravity_beam=GRAVITY_BEAM)
        self.assertEqual(sizes(state, mg.SYSTEM_SFRS, True), {(30.0, 30.0)})
        self.assertEqual(sizes(state, mg.SYSTEM_GRAVITY, True), {(20.0, 20.0)})
        self.assertEqual(sizes(state, mg.SYSTEM_SFRS, False), {(16.0, 30.0)})
        self.assertEqual(sizes(state, mg.SYSTEM_GRAVITY, False), {(12.0, 24.0)})
        ties = state.tie_designs()
        self.assertEqual(sorted(ties), sorted(f"{band}__{kind}" for band in ("s01_03", "s04_06")
                                              for kind in ("sfrs_column", "gravity_column", "sfrs_beam", "gravity_beam")))
        for tie, design in ties.items():                                   # every band, not the first alone
            expected = {"sfrs_column": (30.0, 30.0), "gravity_column": (20.0, 20.0), "sfrs_beam": (16.0, 30.0),
                        "gravity_beam": (12.0, 24.0)}[mg.tie_kind(tie)]
            self.assertEqual((design.b_in, design.h_in), expected, tie)
        self.assertEqual(seed["kind"], "explicit_system_sections")
        self.assertEqual((seed["column"], seed["beam"]), (list(COLUMN), list(BEAM)))
        self.assertEqual((seed["gravity_column"], seed["gravity_beam"]), ([20.0, 20.0], [12.0, 24.0]))
        # a size only: the grades start where they started before
        self.assertEqual(seed["concrete_grades"]["families"], {"sfrs_column": 6.0, "gravity_column": 5.0, "beam": 5.0})
        earlier, _ = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED)
        self.assertNotEqual(state.identity(), earlier.identity())

    def test_one_of_the_two_alone_and_a_start_equal_to_the_frame(self):
        state, seed = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_column=GRAVITY_COLUMN)
        self.assertEqual(sizes(state, mg.SYSTEM_GRAVITY, True), {(20.0, 20.0)})
        self.assertEqual(sizes(state, mg.SYSTEM_GRAVITY, False), {(16.0, 30.0)})
        self.assertNotIn("gravity_beam", seed)
        state, seed = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_beam=GRAVITY_BEAM)
        self.assertEqual(sizes(state, mg.SYSTEM_GRAVITY, True), {(30.0, 30.0)})
        self.assertEqual(sizes(state, mg.SYSTEM_GRAVITY, False), {(12.0, 24.0)})
        self.assertNotIn("gravity_column", seed)
        same, seed = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_column=(30.0, 30.0),
                                           gravity_beam=(16.0, 30.0))
        self.assertEqual(same.identity(), gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED)[0].identity())
        self.assertEqual(seed["kind"], "explicit_system_sections")          # declared, though the sections are equal

    def test_what_is_refused(self):
        refused = (
            ({"policy_id": mg.POLICY_ID, "gravity_column": GRAVITY_COLUMN}, "two-system"),
            ({"policy_id": BANDED, "gravity_column": (20.0, 24.0)}, "square"),
            ({"policy_id": BANDED, "gravity_column": (32.0, 32.0)}, "never exceed"),
            ({"policy_id": BANDED, "gravity_beam": (20.0, 30.0)}, "never exceed"),      # wider than the frame beam
            ({"policy_id": BANDED, "gravity_beam": (16.0, 32.0)}, "never exceed"),      # deeper than the frame beam
            ({"policy_id": BANDED, "gravity_column": (20.0, 20.0, 5.0)}, "finite and positive"),
            ({"policy_id": BANDED, "gravity_beam": (12.0,)}, "finite and positive"),
            ({"policy_id": BANDED, "gravity_column": (0.0, 0.0)}, "finite and positive"),
            ({"policy_id": BANDED, "gravity_column": (float("nan"), 20.0)}, "finite and positive"),
            ({"policy_id": BANDED, "gravity_beam": (True, 24.0)}, "finite and positive"),
        )
        for arguments, text in refused:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, text):
                gr.seed_from_sections(COLUMN, BEAM, **arguments)

    def test_the_design_space_takes_it_and_refuses_a_size_outside_the_catalog(self):
        state, _ = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_column=GRAVITY_COLUMN,
                                         gravity_beam=GRAVITY_BEAM)
        space = ga.DesignSpace(state)
        start = {gene.name: gene.options[index] for gene, index in zip(space.genes, space.initial) if gene.kind == "size"}
        self.assertEqual(start, {"s01_03__gravity_beam": (12.0, 24.0), "s01_03__gravity_column": (20.0, 20.0),
                                 "s01_03__sfrs_beam": (16.0, 30.0), "s01_03__sfrs_column": (30.0, 30.0),
                                 "s04_06__gravity_beam": (12.0, 24.0), "s04_06__gravity_column": (20.0, 20.0),
                                 "s04_06__sfrs_beam": (16.0, 30.0), "s04_06__sfrs_column": (30.0, 30.0)})
        self.assertEqual(space.decode(space.initial).identity(), state.identity())
        outside, _ = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_column=(25.0, 25.0))
        with self.assertRaisesRegex(ValueError, "outside the declared ladder"):
            ga.DesignSpace(outside)

    def test_the_rules_of_the_search_hold_from_it(self):
        state, _ = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_column=GRAVITY_COLUMN,
                                         gravity_beam=GRAVITY_BEAM)
        ordered, changes = gs.enforce_banded_section_order(state)
        self.assertEqual((changes, ordered.identity()), ([], state.identity()))
        frame_column = next(gid for gid in state.groups if mg.tie_kind(state.tie_of(gid)) == "sfrs_column")
        self.assertIsNone(gs.system_coupling_problem(state, frame_column, (20.0, 20.0)))
        self.assertIn("gravity", gs.system_coupling_problem(state, frame_column, (18.0, 18.0)))


class Layouts(unittest.TestCase):
    def test_a_column_the_core_layout_brings_into_the_frame_keeps_the_frame_section(self):
        for policy in (mg.SYSTEM_CORE_BANDED_POLICY_ID, mg.SYSTEM_CORE_LINES_BANDED_POLICY_ID):
            with self.subTest(policy=policy), gf.frame(NUM_BAY_X=5, NUM_BAY_Y=5, NUM_FLOOR=3):
                perimeter, _ = gr.seed_from_sections(COLUMN, BEAM, policy_id=BANDED, gravity_column=GRAVITY_COLUMN,
                                                     gravity_beam=GRAVITY_BEAM)
                core, seed = gr.seed_from_sections(COLUMN, BEAM, policy_id=policy, gravity_column=GRAVITY_COLUMN,
                                                   gravity_beam=GRAVITY_BEAM)
                self.assertEqual(sizes(core, mg.SYSTEM_SFRS, True), {(30.0, 30.0)})
                self.assertEqual(sizes(core, mg.SYSTEM_GRAVITY, True), {(20.0, 20.0)})
                self.assertEqual(sizes(core, mg.SYSTEM_SFRS, False), {(16.0, 30.0)})
                self.assertEqual(sizes(core, mg.SYSTEM_GRAVITY, False), {(12.0, 24.0)})
                self.assertEqual(seed["kind"], "explicit_system_sections")

                def members(state, system):
                    return sum(1 for m in state.members("column") if state.system_of(m.group_id) == system)
                self.assertGreater(members(core, mg.SYSTEM_SFRS), members(perimeter, mg.SYSTEM_SFRS))

    def test_the_layout_ladder_reseeds_from_either_kind(self):
        self.assertEqual(gr.SEED_SECTION_KINDS, ("explicit_uniform_sections", "explicit_system_sections"))
        self.assertEqual((gr.SEED_KIND_UNIFORM, gr.SEED_KIND_SYSTEM), gr.SEED_SECTION_KINDS)


class TheRunner(unittest.TestCase):
    def test_the_options_reach_the_request_and_change_the_seed_identity(self):
        import test_risk_category_option as risk
        mg.clear()
        snapshot = dict(vars(sp))
        path = HERE.parent / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_gravity_start", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        for name in ("--seed-gravity-column", "--seed-gravity-beam"):
            action = next(a for a in runner.parser()._actions if name in a.option_strings)
            self.assertEqual((action.nargs, action.default, action.required), (2, None, False))
        tmp = Path(tempfile.mkdtemp(prefix="ga_gravity_start_"))
        try:
            (tmp / "case.json").write_text(json.dumps(risk.CASE), encoding="utf-8")
            common = ["--engine", "generation_v3", "--case-file", str(tmp / "case.json"), "--profile", risk.V2,
                      "--grouping", "system_three_story_v1", "--seed-column", "30", "30", "6", "--seed-beam", "16", "30", "5"]
            _s, _cfg, _c, default = runner.prepare(runner.parser().parse_args(common))
            self.assertEqual(default["seed"]["kind"], "explicit_uniform_sections")
            self.assertNotIn("gravity_column", default["seed"])
            state, _cfg, _c, request = runner.prepare(runner.parser().parse_args(
                common + ["--seed-gravity-column", "20", "20", "--seed-gravity-beam", "12", "24"]))
            self.assertEqual(sizes(state, mg.SYSTEM_GRAVITY, True), {(20.0, 20.0)})
            self.assertEqual(sizes(state, mg.SYSTEM_GRAVITY, False), {(12.0, 24.0)})
            self.assertEqual(sizes(state, mg.SYSTEM_SFRS, True), {(30.0, 30.0)})
            self.assertEqual(request["seed"]["kind"], "explicit_system_sections")
            self.assertEqual((request["seed"]["gravity_column"], request["seed"]["gravity_beam"]), ([20.0, 20.0], [12.0, 24.0]))
            self.assertEqual(request["seed_state"]["sha256"], state.identity())
            self.assertNotEqual(request["seed_state"]["sha256"], default["seed_state"]["sha256"])
            self.assertNotEqual(request["basis"]["seed_state_identity"], default["basis"]["seed_state_identity"])
            # nothing of the evaluation changes: the same checks on the same configuration
            self.assertEqual(request["evaluation_identity"]["sha256"], default["evaluation_identity"]["sha256"])
            for extra in (["--seed-gravity-column", "32", "32"],            # larger than the frame's
                          ["--seed-gravity-column", "25", "25"],            # not a size of the catalog
                          ["--seed-gravity-beam", "16", "32"]):             # deeper than the frame's
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    runner.prepare(runner.parser().parse_args(common + extra))
            with self.assertRaises(SystemExit):
                runner.parser().parse_args(common + ["--seed-gravity-column", "20"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            mg.clear()
            for key in set(vars(sp)) - set(snapshot):
                delattr(sp, key)
            vars(sp).update(snapshot)


if __name__ == "__main__":
    unittest.main()
