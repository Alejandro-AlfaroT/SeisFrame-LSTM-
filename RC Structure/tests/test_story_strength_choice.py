"""The strength of the story below the top as a preference of the choice of the top column bars (story_strength_v1, 2026-12-22).

Small frames with written-down member forces; no analysis is run. The tests establish that the estimate is the story mechanism of the
check, that the option only reorders admissible lines, and that a run without it is unchanged. They do not establish that a real
design keeps the ratio after its evaluation.
"""
import contextlib
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import genetic_fixture as gfx  # noqa: E402
import grouped_fixture as gf  # noqa: E402
import Structure_Parameters as sp  # noqa: E402
from Design import Design_Driver as driver  # noqa: E402
from Design import Group_Selection as selection  # noqa: E402
from Design import SMRF_Conventional_Story as story  # noqa: E402
from Design import Story_Strength_Choice as choice  # noqa: E402
from Design.Config import DesignConfig  # noqa: E402
from Model import Member_Bar_Layers as bar_layers  # noqa: E402
from Model import Member_Groups as mg  # noqa: E402

SITE_E = dict(ASCE_SDS=1.25, ASCE_SD1=.75, ASCE_S1=.75)
SITE_D = dict(ASCE_SDS=1.0, ASCE_SD1=.60, ASCE_S1=.60)
SITE_C = dict(ASCE_SDS=.45, ASCE_SD1=.18, ASCE_S1=.12)


def option(cfg=None):
    cfg = cfg or DesignConfig()
    return replace(cfg, rebar=replace(cfg.rebar, top_column_bars=choice.METHOD))


def signed_actions(state, axial=100.0, sway=10.0):
    """Four signed combinations of one gravity family: every column a gravity compression that grows downward and a sway part that
    cancels over the signs."""
    result = []
    for cid, ex, ey in (("e1", 1., .3), ("e2", -1., -.3), ("e3", .3, 1.), ("e4", -.3, -1.)):
        members = {}
        for m in state.members():
            if m.is_column:
                p = axial * (sp.NUM_FLOOR + 1 - m.story_or_floor) + sway * ex
                members[str(m.member_tag)] = {"axial_i_kip": p, "axial_j_kip": p,
                                              "local_force_kip_kipin": [p, 1., 1., 0., 50., 50., -p, -1., -1., 0., 50., 50.]}
            else:
                members[str(m.member_tag)] = {"local_force_kip_kipin": [0.0] * 12,
                                              "span_bending": {"full_span": {"mu_positive_kip_in": 100., "mu_negative_kip_in": 100.}}}
        result.append({"id": cid, "ex": ex, "ey": ey, "dead": 1.2, "live": .5, "members": members})
    return result


class Line:
    """The frame-column line of the fixture frame with its actions and strong-column sums."""

    def __init__(self):
        self.state = mg.install(gfx.seed_state())
        self.actions = signed_actions(self.state)
        self.unit = dict(selection._column_units(self.state))["sfrs_column"]
        self.chain = selection._column_chain(self.state, self.unit)
        self.requirements = selection._joint_requirements(self.state, True)

    def choose(self, cfg, **k):
        return selection.select_column_chain(self.state, k.pop("unit", self.unit), self.actions, cfg,
                                             requirements=k.pop("requirements", self.requirements), **k)

    def rule(self, limit=.8):
        return choice.StoryRule(self.state, self.chain, self.actions, self.requirements.beam_sums, limit)

    def ratio(self, chosen):
        return self.rule().ratio(chosen[self.chain[-2][0]] if len(self.chain) > 1 else None, chosen[self.chain[-1][0]])


@contextlib.contextmanager
def line(floors, site=SITE_E):
    with gf.frame(NUM_FLOOR=floors, **site):
        yield Line()


def limit(value):
    return mock.patch.object(choice, "limit_ratio", lambda risk: (value, "E"))


class Declaration(unittest.TestCase):
    def test_the_default_run_declares_nothing_and_keeps_its_request(self):
        self.assertIsNone(choice.declared(DesignConfig()))
        self.assertNotIn("top_column_bars", driver.design_request_identity(DesignConfig())["policy"]["rebar"])

    def test_a_declared_run_is_another_request(self):
        plain, declared = driver.design_request_identity(DesignConfig()), driver.design_request_identity(option())
        self.assertEqual(declared["policy"]["rebar"]["top_column_bars"], choice.METHOD)
        self.assertNotEqual(plain["sha256"], declared["sha256"])

    def test_an_unknown_name_is_refused(self):
        cfg = DesignConfig()
        with self.assertRaises(ValueError):
            choice.declared(replace(cfg, rebar=replace(cfg.rebar, top_column_bars="other")))

    def test_the_command_line_offers_it_and_leaves_it_off(self):
        from tools.genetic_design_search import run
        action, = [a for a in run.parser()._actions if "--top-column-bars" in a.option_strings]
        self.assertIsNone(action.default)
        self.assertEqual(tuple(action.choices), (choice.METHOD,))


class Limit(unittest.TestCase):
    def test_the_limit_is_that_of_the_check_in_each_category(self):
        for site, expected in ((SITE_E, (.80, "E")), (SITE_D, (.65, "D")), (SITE_C, (None, "C"))):
            with self.subTest(expected), gf.frame(**site):
                self.assertEqual(choice.limit_ratio("II"), expected)

    def test_without_a_limit_the_choice_is_the_ordinary_one_and_says_so(self):
        with line(4, SITE_C) as at:
            plain, _ = at.choose(DesignConfig())
            chosen, report = at.choose(option())
            self.assertEqual(chosen, plain)
            self.assertEqual(report["story_strength"]["status"], "not_applied")
            self.assertIn("Category C", report["story_strength"]["reason"])


class Estimate(unittest.TestCase):
    def test_the_gravity_force_is_the_mean_of_the_signed_combinations(self):
        with line(4) as at:
            tags = [m.member_tag for m in at.state.members("column")]
            found = choice.gravity_axials(at.actions, tags)
            for m in at.state.members("column"):
                self.assertAlmostEqual(found[m.member_tag]["i"], 100.0 * (5 - m.story_or_floor))
            self.assertIsNone(choice.gravity_axials(at.actions[:1], tags))                     # the signs do not cancel
            self.assertIsNone(choice.gravity_axials([{**a, "ex": 0., "ey": 0.} for a in at.actions], tags))
            other = [{**a, "id": a["id"] + "low", "dead": .7, "members": {t: {**v, "axial_i_kip": 0., "axial_j_kip": 0.}
                      for t, v in a["members"].items()}} for a in at.actions]
            self.assertEqual(choice.gravity_axials(at.actions + other, tags), found)           # one gravity family, the first

    def test_the_ratio_is_that_of_the_check_on_the_same_strengths(self):
        # The production check on joint records and gravity forces written from the selection's own quantities.
        from Model import Member_Properties as mp
        from Model.IMK_Calibration import column_moment_at_axial

        def nominal(design, axis, p):
            return column_moment_at_axial(p, mp.column_pm_diagram(design, "h" if axis == "x" else "b")), "positive", None
        for floors in (2, 3, 4, 5, 6):
            with self.subTest(floors), line(floors) as at:
                cages = selection.column_cage_candidates(at.state.designs[at.chain[-1][0]], DesignConfig())
                trial = at.state.with_designs({g: cages[0] for g in at.chain[-1]})
                joints = [{"floor": level, "grid_i": i, "grid_j": j, "directions": {
                    a: {s: {"beam_capacities": [{"tag": 0, "mn_kip_in": v}]} for s, v in both.items()} for a, both in axes.items()}}
                    for (level, i, j), axes in at.requirements.beam_sums.items()]
                axials = choice.gravity_axials(at.actions, [m.member_tag for m in at.state.members("column")])
                gravity = [{"id": "g", "represented_design_combination_ids": ["e1"], "members": {
                    str(t): {f"axial_{e}_kip": p for e, p in ends.items()} for t, ends in axials.items()}}]
                with mg.installed(trial), mock.patch("Design.Group_Capacity.column_nominal_moment", nominal):
                    rows = story.calculate(trial, at.actions, {"scwb": {"joints": joints}}, gravity)["stories"]
                expected = min(rows[-2]["by_direction"][a]["story_strength_kip"] / rows[-1]["by_direction"][a]["story_strength_kip"]
                               for a in ("x", "y"))
                below = at.state.designs[at.chain[-2][0]] if len(at.chain) > 1 else None
                self.assertAlmostEqual(at.rule().ratio(below, cages[0]), expected, places=9)

    def test_the_band_below_counts_only_where_its_columns_reach_the_two_top_stories_or_their_joints(self):
        for floors, reads in ((3, False), (4, True), (5, True), (6, False)):
            with self.subTest(floors), line(floors) as at:
                self.assertEqual(at.rule().reads_below, reads)

    def test_the_beam_sums_are_those_of_the_strong_column_rule(self):
        with line(4) as at:
            for key, axes in at.requirements.items():
                for axis, required in axes.items():
                    self.assertEqual(required, sp.SCWB_RATIO_MIN * max(at.requirements.beam_sums[key][axis].values()))


class CornerColumnsApart(unittest.TestCase):
    """The grouping with the corner columns as their own line: the story strength sums over both lines, chosen one after the other."""

    @contextlib.contextmanager
    def lines(self):
        with gf.frame(NUM_FLOOR=4, **SITE_E):
            state = gfx.seed_state()
            apart = mg.install(mg.GroupedDesign(mg.build_assignments(gf.NX, gf.NY, 4, mg.SYSTEM_CORNER_BANDED_POLICY_ID), dict(state.designs)))
            units = dict(selection._column_units(apart))
            yield apart, signed_actions(apart), selection._joint_requirements(apart, True), [units["sfrs_column"], units[mg.CORNER_COLUMN_TIE]]

    def test_the_other_line_counts_with_the_bars_it_has(self):
        """One building read from both sides: new bars as candidates of the frame line, or as the installed bars beside the corners."""
        with self.lines() as (state, actions, requirements, (frame, corner)):
            chains = [selection._column_chain(state, unit) for unit in (frame, corner)]
            ends = lambda chain, s=state: (s.designs[chain[-2][0]], s.designs[chain[-1][0]])                       # noqa: E731
            rules = [choice.StoryRule(state, chain, actions, requirements.beam_sums, .8) for chain in chains]
            self.assertEqual({m.group_id.split("__")[-1] for m in rules[1].columns.values()}, {"corner", "x_boundary_edge", "y_boundary_edge"})
            self.assertAlmostEqual(rules[0].ratio(*ends(chains[0])), rules[1].ratio(*ends(chains[1])), places=12)
            seen = set()
            for cage in selection.column_cage_candidates(state.designs[chains[0][-1][0]], DesignConfig())[::9]:
                changed = state.with_designs({g: cage for g in chains[0][-1]})
                beside = choice.StoryRule(changed, chains[1], actions, requirements.beam_sums, .8).ratio(*ends(chains[1], changed))
                self.assertAlmostEqual(rules[0].ratio(state.designs[chains[0][-2][0]], cage), beside, places=12)
                seen.add(round(beside, 4))
            self.assertGreater(len(seen), 2)

    def test_the_lines_settle_and_the_last_report_describes_the_building(self):
        with self.lines() as (state, actions, requirements, units):
            seen = []
            for _pass in range(6):
                before, reports = state.identity(), []
                for unit in units:
                    chosen, report = selection.select_column_chain(state, unit, actions, option(), requirements=requirements)
                    state = state.with_designs({g: d for g, d in chosen.items() if d != state.designs[g]})
                    reports.append(report["story_strength"])
                seen.append(state.identity())
                if state.identity() == before:
                    break
            self.assertEqual(seen[-1], seen[-2])
            self.assertEqual(reports[0]["status"], reports[1]["status"])
            self.assertAlmostEqual(reports[0]["estimated_ratio_to_story_above"], reports[1]["estimated_ratio_to_story_above"])


class Choice(unittest.TestCase):
    def test_it_takes_an_admissible_line_that_keeps_the_ratio(self):
        with line(4) as at:
            plain, before = at.choose(DesignConfig())
            chosen, report = at.choose(option())
            self.assertLess(at.ratio(plain), .80)
            self.assertNotIn("story_strength", before)
            self.assertGreaterEqual(at.ratio(chosen), .80)
            self.assertEqual(report["story_strength"]["status"], "kept")
            self.assertEqual(report["story_strength"]["story"], 3)
            self.assertGreater(report["links"][next(iter(report["links"]))]["story_strength"], 0)
            self.assertNotEqual(report["cage_pool"], "all_admissible_cages")                  # the beam bars pass
            # The chosen line meets every rule of the ordinary selection.
            installed = at.state.with_designs(chosen)
            _same, verified = selection.select_column_chain(installed, at.unit, at.actions, DesignConfig(),
                                                            requirements=at.requirements, installed_only=True)
            self.assertEqual(verified["status"], "selected")

    def test_where_no_line_keeps_it_the_choice_is_the_ordinary_one(self):
        for floors in (3, 5):
            with self.subTest(floors), line(floors) as at:
                plain, before = at.choose(DesignConfig())
                chosen, report = at.choose(option())
                self.assertEqual((chosen, report["cage_pool"]), (plain, before["cage_pool"]))
                self.assertEqual(report["story_strength"]["status"], "not_kept")

    def test_a_line_that_already_keeps_it_stays(self):
        for floors in (3, 4, 6):
            with self.subTest(floors), line(floors) as at, limit(.70):
                plain, _ = at.choose(DesignConfig())
                self.assertGreaterEqual(at.ratio(plain), .70)
                self.assertEqual(at.choose(option())[0], plain)

    def test_it_works_in_a_single_band_and_where_the_band_below_does_not_count(self):
        for floors in (3, 6):
            with self.subTest(floors), line(floors) as at:
                plain, _ = at.choose(DesignConfig())
                ratios = sorted(at.rule().ratio(None, c) for c in selection.column_cage_candidates(plain[at.chain[-1][0]], DesignConfig()))
                target = next(r for r in ratios if r > at.ratio(plain) + 1e-6)
                with limit(target):
                    chosen, report = at.choose(option())
                if report["story_strength"]["status"] == "kept":
                    self.assertGreaterEqual(at.ratio(chosen), target)
                else:
                    self.assertEqual(chosen, plain)

    def test_passing_beam_bars_are_not_given_up_for_it(self):
        with line(4) as at:
            beams = [pair for gid in at.chain[-1] for pair in selection._core_beams(at.state, gid)]

            def blocks(cage):
                lanes = [(max(b.top_bars, b.bot_bars), bar_layers.bars_per_layer(cage, b, axis)) for b, axis in beams]
                return any(not fit or math.ceil(bars / fit) > sp.BEAM_BAR_MAX_LAYERS for bars, fit in lanes)
            plain, before = at.choose(DesignConfig())
            self.assertFalse(blocks(plain[at.chain[-1][0]]))
            seen = []

            def holds(_rule, _below, top):
                seen.append(blocks(top))
                return blocks(top)                                                            # only blocking cages keep the ratio
            with mock.patch.object(choice.StoryRule, "holds", holds):
                chosen, report = at.choose(option())
            self.assertTrue(seen)
            self.assertEqual((chosen, report["cage_pool"]), (plain, before["cage_pool"]))

    def test_gravity_columns_and_a_verification_are_left_alone(self):
        with line(4) as at:
            gravity = dict(selection._column_units(at.state))["gravity_column"]
            plain, _ = at.choose(DesignConfig(), unit=gravity)
            chosen, report = at.choose(option(), unit=gravity)
            self.assertEqual(chosen, plain)
            self.assertNotIn("story_strength", report)
            ordinary, _ = at.choose(DesignConfig())
            installed = at.state.with_designs(ordinary)
            _same, verified = selection.select_column_chain(installed, at.unit, at.actions, option(), requirements=at.requirements,
                                                            installed_only=True)
            self.assertEqual(verified["status"], "selected")                                  # a preference never fails a design
            self.assertNotIn("story_strength", verified)

    def test_requirements_given_as_a_plain_dictionary_give_the_same_choice(self):
        with line(4) as at:
            self.assertEqual(at.choose(option(), requirements=dict(at.requirements))[0], at.choose(option())[0])

    def test_the_whole_selection_settles_with_it_and_reports_it(self):
        with line(4) as at:
            state, report = selection.select_reinforcement(at.state, at.actions, option())
            self.assertTrue(report["settled"])
            self.assertIn(report["passes"][-1]["columns"]["sfrs_column"]["story_strength"]["status"], ("kept", "not_kept"))
            self.assertIn("story_strength", report["columns_in_force"]["sfrs_column"])
            again, second = selection.select_reinforcement(state, at.actions, option())
            self.assertEqual(again.identity(), state.identity())
            self.assertEqual(second["passes"][0]["changed_groups"], [])


if __name__ == "__main__":
    unittest.main()
