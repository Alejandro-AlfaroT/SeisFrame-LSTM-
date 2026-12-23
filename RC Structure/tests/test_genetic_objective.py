"""The rules of the staged design objective (Design.Genetic_Objective, 2026-12-21) without a search and without a solver:
scoring and the shortlist, the measurements of an evaluated design, the planned moves and their coverage, the grouping with
the corner columns apart, and the cage options of the selector. Every number is synthetic.
"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import genetic_fixture as gfx
import grouped_fixture as gf
import Structure_Parameters as sp
from Design import Genetic_Generation as gen
from Design import Genetic_Objective as go
from Design import Genetic_Search as ga
from Design import Group_Selection as selection
from Design import Grouped_Record as gr
from Model import Member_Groups as mg

CORNER_POLICY = mg.SYSTEM_CORNER_BANDED_POLICY_ID
MEASURES = {"edge_min": 1.40, "edge_max": 1.60, "corner_min": 1.40, "corner_max": 1.90, "edge_base_min": 0.12,
            "frame_max": 0.20, "gravity_base_min": 0.35, "gravity_max": 0.45}
AT = {**{k: {"joint": 1, "axis": "x", "sign": "positive", "level": 1} for k in ("edge_min", "edge_max", "corner_min", "corner_max")},
      **{k: {"column": 1, "story": 1, "combination": "c1"} for k in ("edge_base_min", "frame_max", "gravity_base_min", "gravity_max")}}
MIDDLE = {family: [sum(band) / 2] for family, band in go.REINFORCEMENT_BANDS.items()}


def corner_state(column=(26, 26, 6), beam=None):
    beam = beam or gfx.seed_state().designs["s01_03__beam_x__edge"]
    section = beam if isinstance(beam, tuple) else (beam.b_in, beam.h_in, 5)
    return gr.seed_from_sections(column, section, policy_id=CORNER_POLICY)[0]


def block(stories=4, forms=4, concrete=1000.0, steel=100.0, ratios=None, cages=None, known=True, **measures):
    return {"version": go.VERSION, "stories": stories, "known": known, "problems": [], "measures": {**MEASURES, **measures},
            "at": AT, "steel_ratios": {**MIDDLE, **(ratios or {})}, "concrete_in3": concrete, "steel_in3": steel,
            "forms": forms, "cages": cages or {"ties": {}, "scwb_floor": {}}}


def observation(name, classification="accepted", identity=None, **kwargs):
    return {"id": name, "realized_identity": identity or f"design-{name}", "outcome": "evaluated", "valid": True,
            "numerical_complete": True, "classification": classification,
            "design_objective": block(**kwargs) if classification == "accepted" else None}


def scored(name, forms=4, steel_misses=(0,) * 5, concrete=1000.0, steel=100.0, gap=0.0, identity=None):
    return go.Scored(name, identity or f"design-{name}", "eligible" if gap == 0 else "off_target", (gap, 0, 0, 0), forms,
                     tuple(steel_misses), concrete, steel)


class Scoring(unittest.TestCase):
    def test_a_miss_is_relative_to_the_violated_bound(self):
        self.assertEqual(go.miss(1.5, 1.3, 1.8), 0.0)
        self.assertEqual((go.miss(1.3, 1.3, 1.8), go.miss(1.8, 1.3, 1.8)), (0.0, 0.0))
        self.assertAlmostEqual(go.miss(1.17, low=1.3), 0.1)
        self.assertAlmostEqual(go.miss(2.2, high=2.0), 0.1)
        for value in (None, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                go.miss(value, 1.0, 2.0)

    def test_the_first_story_axial_floor_of_the_frame_exempts_a_three_story_building_only(self):
        low = {**MEASURES, "edge_base_min": 0.08}
        self.assertEqual(go.screen_misses(low, 3, 2.0)["frame_axial"]["low"], 0.0)
        self.assertAlmostEqual(go.screen_misses(low, 4, 2.0)["frame_axial"]["low"], 0.2)
        # The gravity floor has no such exemption.
        self.assertGreater(go.screen_misses({**MEASURES, "gravity_base_min": 0.2}, 3, 2.0)["gravity_axial"]["low"], 0)

    def test_the_corner_cap_is_the_declared_one_and_the_noncorner_cap_is_fixed(self):
        measures = {**MEASURES, "corner_max": 2.3, "edge_max": 1.9}
        self.assertGreater(go.screen_misses(measures, 4, 2.0)["corner_scwb"]["high"], 0)
        self.assertEqual(go.screen_misses(measures, 4, 2.5)["corner_scwb"]["high"], 0.0)
        self.assertGreater(go.screen_misses(measures, 4, 2.5)["edge_scwb"]["high"], 0)

    def test_the_reinforcement_preference_takes_one_value_per_family(self):
        low, high = go.REINFORCEMENT_BANDS["sfrs_column"]
        ratios = {**MIDDLE, "sfrs_column": [1.1 * high, 1.2 * high, 0.5 * low]}
        upper = go.reinforcement_misses(ratios, "upper")
        self.assertAlmostEqual(upper["sfrs_column"], 0.2)
        self.assertEqual(sum(v > 0 for v in upper.values()), 1)
        self.assertAlmostEqual(go.reinforcement_misses(ratios, "central")["sfrs_column"], 0.5)
        self.assertEqual(set(go.reinforcement_misses(ratios, "off").values()), {0.0})
        with self.assertRaises(ValueError):
            go.reinforcement_misses({**MIDDLE, "gravity_beam": []}, "upper")

    def test_the_shortlist_ranks_forms_then_reinforcement_then_keeps_the_material_front(self):
        self.assertEqual([d.id for d in go.shortlist([scored("o2", forms=3, steel=900.0), scored("o1", forms=4)])], ["o2"])
        self.assertEqual([d.id for d in go.shortlist([scored("o1", steel_misses=(0.1, 0, 0, 0, 0)), scored("o2", steel=900.0)])],
                         ["o2"])
        front = [scored("o3", concrete=900.0, steel=110.0), scored("o1"), scored("o2", concrete=1000.0, steel=101.0)]
        self.assertEqual([d.id for d in go.shortlist(front)], ["o1", "o3"])            # o2 is dominated, the tradeoff stays
        self.assertEqual([d.id for d in go.shortlist([scored("o10"), scored("o9")])], ["o9", "o10"])       # a tie stays
        self.assertEqual([d.id for d in go.shortlist([scored("o1", identity="same"), scored("o2", identity="same")])], ["o1"])

    def test_designs_off_the_targets_are_never_on_the_shortlist_and_are_ordered_by_their_largest_miss(self):
        far, near = scored("o1", forms=1, gap=0.3), scored("o2", gap=0.1)
        self.assertEqual(go.shortlist([far, near]), ())
        self.assertEqual([d.id for d in go.repair_order([far, near])], ["o2", "o1"])

    def test_only_a_code_accepted_and_measured_record_is_compared_with_the_targets(self):
        self.assertEqual(go.score(observation("o1"), 2.0, "upper").stage, "eligible")
        self.assertEqual(go.score(observation("o1", corner_max=2.2), 2.0, "upper").stage, "off_target")
        self.assertEqual(go.score(observation("o1", "check_failed"), 2.0, "upper").stage, "failed")
        self.assertEqual(go.score(observation("o1", known=False), 2.0, "upper").stage, "unresolved")
        for change in ({"valid": False}, {"numerical_complete": False}, {"outcome": "error"}, {"outcome": "infeasible"},
                       {"realized_identity": None}, {"classification": "incomplete"}):
            self.assertEqual(go.score({**observation("o1"), **change}, 2.0, "upper").stage, "incomplete", change)

    def test_inconsistent_ranking_data_is_refused(self):
        with self.assertRaises(ValueError):
            go.Scored("o1", "i", "eligible", (0.1, 0, 0, 0), 4, (0,) * 5, 1.0, 1.0)
        with self.assertRaises(ValueError):
            go.Scored("o1", "i", "eligible", (0, 0, 0, 0), 4, (0,) * 5, 0.0, 1.0)
        with self.assertRaises(ValueError):
            go.Scored("o1", "i", "passed")


class Frame(unittest.TestCase):
    def setUp(self):
        self.fixture = gf.frame()
        self.fixture.__enter__()
        self.addCleanup(self.fixture.__exit__, None, None, None)
        self.state = corner_state()
        space = ga.DesignSpace(self.state)
        self.initial = list(space.initial)
        self.genes = [{"name": g.name, "kind": g.kind, "groups": list(g.groups),
                       "options": [list(o) if g.kind == "size" else o for o in g.options]} for g in space.genes]

    def gene(self, name):
        return next(i for i, g in enumerate(self.genes) if g["name"] == name)

    def record(self, name="o0001", genome=None, state=None, **kwargs):
        return {**observation(name, **kwargs), "genome": list(genome or self.initial), "cages": gen._cages(state or self.state)}


class Grouping(Frame):
    def test_the_corner_columns_are_a_tie_of_their_own_and_nothing_else_changes(self):
        plain = gfx.seed_state()
        self.assertEqual(sorted(self.state.groups), sorted(plain.groups))
        corner = {t for t in self.state.ties() if mg.tie_kind(t) == mg.CORNER_COLUMN_TIE}
        self.assertEqual(corner, {"s01_03__corner_column", "s04_04__corner_column"})
        for tie in corner:
            self.assertTrue(all("corner" in gid for gid in self.state.ties()[tie]))
            frame = tie.replace("corner_column", "sfrs_column")
            self.assertEqual(set(self.state.ties()[tie]) | set(self.state.ties()[frame]), set(plain.ties()[frame]))
        others = {t for t in plain.ties() if mg.tie_kind(t) != "sfrs_column"}
        self.assertEqual({t: self.state.ties()[t] for t in others}, {t: plain.ties()[t] for t in others})

    def test_the_grouping_is_part_of_the_design_identity(self):
        self.assertNotEqual(self.state.identity(), gfx.seed_state().identity())

    def test_the_other_system_policies_keep_their_four_ties(self):
        for policy in mg.POLICIES:
            if mg.is_system_policy(policy) and policy != CORNER_POLICY:
                self.assertIs(mg.design_ties(policy), mg.SYSTEM_DESIGN_TIES, policy)
                self.assertEqual(mg.tie_of_location("column", "corner", policy), "sfrs_column")
        self.assertEqual(mg.tie_of_location("column", "corner", CORNER_POLICY), mg.CORNER_COLUMN_TIE)
        self.assertIsNone(mg.layout_ladder_next(CORNER_POLICY))

    def test_the_objective_refuses_a_grouping_without_the_corner_tie(self):
        go.require_grouping(CORNER_POLICY)
        with self.assertRaises(ValueError):
            go.require_grouping(gfx.POLICY)


class Measurement(Frame):
    def evaluation(self, ratio=lambda level, corner, axis, sign: 1.9 if corner else 1.5, axial=None, exempt_roof=False):
        nx, ny, nz = gf.NX, gf.NY, gf.NZ
        rows = []
        for level in range(1, nz + 1):
            for j in range(ny + 1):
                for i in range(nx + 1):
                    axes = mg.column_sfrs_directions(i, j, nx, ny)
                    node = level * (nx + 1) * (ny + 1) + j * (nx + 1) + i + 1
                    for axis in sorted(axes):
                        for sign in go.SIGNS:
                            rows.append({"id": "scwb", "location": f"joint_{node}/{axis}/{sign}", "details": {
                                "ratio_provided": ratio(level, len(axes) == 2, axis, sign),
                                "roof_exemption_applied": exempt_roof and level == nz}})
        axial = axial or {"interior": 0.40}
        members = {}
        for m in self.state.members("column"):
            load = axial.get(m.location_class, 0.12) * m.design.gross_area_in2 * m.design.fc_ksi
            members[str(m.member_tag)] = {"axial_i_kip": load, "axial_j_kip": 0.5 * load}
        return {"state": self.state, "quantities": {"concrete_total_in3": 5.0, "total_steel_in3": 2.0, "distinct_form_size_count": 3},
                "evidence": {"joint_checks": rows, "expected_ids": ["c1"], "actions": [
                    {"id": "c1", "analysis_succeeded": True, "axial_reference": "joint_faces", "members": members}]}}

    def test_every_perimeter_plane_and_column_is_measured(self):
        result = go.measure(self.evaluation(lambda level, corner, axis, sign: (1.9 if corner else 1.5)
                                            + (0.05 if (level, axis, sign) == (2, "y", "negative") else 0.0)))
        self.assertTrue(result["known"], result["problems"])
        self.assertAlmostEqual(result["measures"]["edge_max"], 1.55)
        self.assertEqual((result["at"]["edge_max"]["level"], result["at"]["edge_max"]["axis"], result["at"]["edge_max"]["sign"]),
                         (2, "y", "negative"))
        self.assertAlmostEqual(result["measures"]["corner_max"], 1.95)
        self.assertAlmostEqual(result["measures"]["edge_base_min"], 0.12)
        self.assertAlmostEqual(result["measures"]["gravity_base_min"], 0.40)
        # Four corners in both directions and the noncorner perimeter joints in one, at four levels.
        self.assertEqual((result["coverage"]["corner_planes"], result["coverage"]["edge_planes"]), (32, 24))
        self.assertEqual(result["coverage"]["columns"], 12 * gf.NZ)
        self.assertEqual(set(result["steel_ratios"]), set(go.FAMILIES))

    def test_an_exempt_roof_row_is_left_out_of_the_extremes(self):
        roof_high = lambda level, corner, axis, sign: 5.0 if level == gf.NZ else (1.9 if corner else 1.5)  # noqa: E731
        self.assertAlmostEqual(go.measure(self.evaluation(roof_high))["measures"]["edge_max"], 5.0)
        result = go.measure(self.evaluation(roof_high, exempt_roof=True))
        self.assertTrue(result["known"])
        self.assertAlmostEqual(result["measures"]["edge_max"], 1.5)
        self.assertEqual(result["coverage"]["exempt_signed_checks"], 28)

    def test_missing_evidence_is_unknown_and_never_read_as_met(self):
        def broken(change):
            evaluation = self.evaluation()
            change(evaluation)
            return go.measure(evaluation)
        changes = {
            "a joint row": lambda e: e["evidence"]["joint_checks"].pop(5),
            "a ratio": lambda e: e["evidence"]["joint_checks"][5]["details"].update(ratio_provided=None),
            "a repeated row": lambda e: e["evidence"]["joint_checks"].append(e["evidence"]["joint_checks"][5]),
            "an action": lambda e: e["evidence"].update(expected_ids=["c1", "c2"]),
            "a solved action": lambda e: e["evidence"]["actions"][0].update(analysis_succeeded=False),
            "the face axial force": lambda e: e["evidence"]["actions"][0].update(axial_reference="nodes"),
            "a quantity": lambda e: e["quantities"].update(total_steel_in3=None),
            "a cage": lambda e: e["evidence"].update(selection={"exhausted_groups": ["s01_03__beam_x__edge"]})}
        for name, change in changes.items():
            result = broken(change)
            self.assertFalse(result["known"], name)
            self.assertTrue(result["problems"], name)

    def test_a_failed_measurement_or_enumeration_is_recorded_with_its_reason(self):
        evaluation = self.evaluation()
        del evaluation["evidence"]["actions"][0]["members"]
        result = go.assess(evaluation, None)
        self.assertFalse(result["known"])
        self.assertIn("KeyError", result["problems"][0])
        with mock.patch.object(go, "cage_alternatives", side_effect=RuntimeError("no slab")):
            result = go.assess(self.evaluation(), None)
        self.assertTrue(result["known"])
        self.assertEqual(result["cages"], {"error": "RuntimeError: no slab"})

    def test_the_cages_are_priced_with_the_evaluations_own_torsion_design(self):
        # The evaluation keeps its torsion design in the capacity evidence as beam_torsion (Group_Capacity).
        designs, before = {"s01_03__beam_x__edge": {"side_bars": 2}}, getattr(sp, "BEAM_TORSION_DESIGN", None)
        evaluation = {"state": self.state, "evidence": {
            "slab": {"slab": {}, "transfer": None, "evidence": None, "reinforcement": None},
            "capacity": {"beam_torsion": {"designs": designs}}}}
        with mock.patch("Design.Design_Driver._apply_slab"):
            with go._evaluated(evaluation):
                self.assertIs(sp.BEAM_TORSION_DESIGN, designs)
                self.assertEqual(mg.active().identity(), self.state.identity())
            self.assertIs(getattr(sp, "BEAM_TORSION_DESIGN", None), before)
            with self.assertRaises(KeyError):
                with go._evaluated(evaluation):
                    raise KeyError("inside")
        self.assertIs(getattr(sp, "BEAM_TORSION_DESIGN", None), before)


class CageOptions(Frame):
    def test_the_options_restrict_the_named_groups_only_and_end_with_the_block(self):
        gid = "s01_03__column__corner"
        design = self.state.designs[gid]
        cages = [design, replace(design, bar_size=design.bar_size + 1)]
        self.assertEqual(selection._offered(cages, (gid,)), cages)
        with selection.cage_options({gid: [go.cage(design)]}):
            self.assertEqual(selection._offered(cages, (gid,)), [design])
            self.assertEqual(selection._offered(cages, ("s01_03__column__interior",)), cages)
            with selection.cage_options(None):
                self.assertEqual(selection._offered(cages, (gid,)), cages)
            self.assertEqual(selection._offered(cages, (gid,)), [design])
        self.assertEqual(selection._offered(cages, (gid,)), cages)
        with self.assertRaises(KeyError):
            with selection.cage_options({gid: []}):
                self.assertEqual(selection._offered(cages, (gid,)), [])
                raise KeyError("inside")
        self.assertEqual(selection._offered(cages, (gid,)), cages)

    def test_the_two_domains_split_at_the_installed_area(self):
        current = (9, 4, 4, 2)
        domain = [current, (8, 4, 4, 2), (9, 4, 4, 0), (10, 4, 4, 2), (9, 4, 4, 3)]
        split = dict(go._domains(current, domain))
        self.assertEqual(set(split["lighter"]), {(8, 4, 4, 2), (9, 4, 4, 0)})
        self.assertEqual(set(split["alternate"]), {(10, 4, 4, 2), (9, 4, 4, 3)})


class Moves(Frame):
    def test_adjacent_sections_have_no_catalog_section_between(self):
        catalog = [(20, 20), (22, 22), (24, 24), (24, 22), (26, 26)]
        self.assertEqual(go.adjacent((26, 26), catalog), [(24, 24)])
        self.assertEqual(go.adjacent((24, 24), catalog), [(24, 22)])
        self.assertEqual(go.adjacent((22, 22), catalog, larger=True), [(24, 22)])
        self.assertEqual(go.adjacent((20, 20), catalog), [])

    def test_the_plan_covers_every_family_and_band_and_takes_the_families_in_turn(self):
        moves = go.plan(self.record(), self.genes)
        self.assertEqual(len({m["id"] for m in moves}), len(moves))
        self.assertEqual({m["family"] for m in moves}, set(go.FAMILIES))
        self.assertEqual({m["family"] for m in moves[:5]}, set(go.FAMILIES))
        for family in go.FAMILIES:
            own = [m for m in moves if m["family"] == family]
            for band in ("s01_03", "s04_04"):
                self.assertTrue(any(m["kind"] == "section" and m["action"].startswith(band) for m in own), (family, band))
                self.assertEqual(sum(m["kind"] == "cage" and m["action"].startswith(band) for m in own), 2, (family, band))

    def test_a_smaller_lower_band_takes_the_larger_band_above_with_it(self):
        moves = [m for m in go.plan(self.record(), self.genes) if m["family"] == "sfrs_column" and m["kind"] == "section"]
        low, high = self.gene("s01_03__sfrs_column"), self.gene("s04_04__sfrs_column")
        lower = next(m for m in moves if m["primary"] == "s01_03__sfrs_column")
        self.assertEqual([c["gene"] for c in lower["companions"]], ["s04_04__sfrs_column"])
        self.assertEqual(self.genes[low]["options"][lower["genome"][low]], self.genes[high]["options"][lower["genome"][high]])
        upper = next(m for m in moves if m["primary"] == "s04_04__sfrs_column")
        self.assertEqual((upper["companions"], upper["genome"][low]), ([], self.initial[low]))
        for move in moves:                                                  # nothing but the family's own sections moves
            changed = {self.genes[i]["name"] for i, (a, b) in enumerate(zip(self.initial, move["genome"])) if a != b}
            self.assertTrue(changed <= {"s01_03__sfrs_column", "s04_04__sfrs_column"})

    def test_a_cage_no_rule_admits_is_closed_and_a_cage_not_priced_stays_open(self):
        tie = "s01_03__gravity_beam"
        cages = {"ties": {tie: {"lighter": {"status": "excluded", "reason": "no_admissible_cage", "evidence": {"n": 3}},
                                "alternate": {"status": "proposed", "cages": {tie: [8, 4, 4, 0]}}}}, "scwb_floor": {}}
        rows = {m["action"]: m for m in go.plan(self.record(cages=cages), self.genes) if m["family"] == "gravity_beam"}
        parent = self.record()
        self.assertEqual(go.outcome(rows["s01_03 lighter cage"], None, parent, None, None, self.genes),
                         ("inapplicable", "no_admissible_cage"))
        self.assertEqual(rows["s01_03 lighter cage"]["exclusion"]["evidence"], {"n": 3})
        self.assertEqual(go.outcome(rows["s01_03 alternate cage"], None, parent, None, None, self.genes)[0], "pending")
        self.assertEqual(go.outcome(rows["s04_04 lighter cage"], None, parent, None, None, self.genes)[0], "not_enumerated")
        self.assertNotIn("not_enumerated", go.CLOSING)

    def test_corrections_start_with_the_largest_miss_and_move_the_governing_members(self):
        parent = self.record(corner_max=2.6, edge_min=1.25)                 # 30 % over the cap, 4 % under the floor
        moves = go.corrections(parent, self.genes, 2.0)
        self.assertEqual(moves[0]["aim"], "corner_scwb:high")
        self.assertEqual({m["family"] for m in moves if m["aim"] == "corner_scwb:high"}, {"corner_column"})
        order = [m["aim"] for m in moves]
        self.assertEqual(order, sorted(order, key=("corner_scwb:high", "edge_scwb:low").index))
        self.assertEqual(go.corrections(self.record(), self.genes, 2.0), [])
        self.assertEqual(go.corrections(self.record(known=False), self.genes, 2.0), [])

    def test_a_correction_reaches_the_lower_band_whose_cage_moves_with_the_governing_one(self):
        lower, upper = "s01_03__corner_column", "s04_04__corner_column"
        cages = {"ties": {upper: {"lighter": {"status": "excluded", "reason": "no_admissible_cage"}},
                          lower: {"lighter": {"status": "proposed", "cages": {lower: [8, 4, 4, 0], upper: [8, 4, 4, 0]},
                                              "linked": [upper]}}}, "scwb_floor": {}}
        roof = {**AT, "corner_max": {**AT["corner_max"], "level": 4}}
        parent = self.record(corner_max=2.6, cages=cages)
        parent["design_objective"]["at"] = roof
        actions = [m["action"] for m in go.corrections(parent, self.genes, 2.0)]
        self.assertEqual(actions[:2], ["s04_04 lighter cage", "s01_03 lighter cage"])
        cages["ties"][lower]["lighter"]["linked"] = []
        actions = [m["action"] for m in go.corrections(parent, self.genes, 2.0)]
        self.assertNotIn("s01_03 lighter cage", actions)

    def test_the_floor_cages_are_offered_as_chosen_and_with_the_least_steel(self):
        tie = "s01_03__sfrs_column"
        cages = {"ties": {}, "scwb_floor": {"sfrs_column": {"status": "proposed", "margin": 1.083, "offers": [
            {tie: [8, 5, 5, 3]}, {tie: [11, 3, 3, 1]}]}}}
        moves = [m for m in go.corrections(self.record(edge_min=1.2, cages=cages), self.genes, 2.0) if m["kind"] == "cage"]
        self.assertEqual([m["cages"] for m in moves[:2]], [{tie: [8, 5, 5, 3]}, {tie: [11, 3, 3, 1]}])
        self.assertEqual(len({m["id"] for m in moves}), len(moves))


class Coverage(Frame):
    """Which attempt closes a move: a complete evaluation of the design it asked for, or a recorded exclusion."""

    def setUp(self):
        super().setUp()
        self.parent = self.record()
        self.tie = "s01_03__gravity_column"
        installed = self.state.tie_designs()[self.tie]
        self.wanted = [installed.bar_size - 1, installed.top_bars, installed.bot_bars, installed.side_bars]
        self.move = go._cage_move(self.parent, "gravity_column", self.tie, "lighter",
                                  {"status": "proposed", "cages": {self.tie: self.wanted}})
        self.changed = gen.GenerationRun._with_cages(self.state, {self.tie: self.wanted})
        self.attempt = {"status": "evaluated", "observation": "o0002"}

    def child(self, state=None, **kwargs):
        return {**self.record("o0002", state=state or self.changed, **kwargs), "cage_request": {self.tie: self.wanted}}

    def state_of(self, attempt, child=None, stage=None, move=None):
        return go.outcome(move or self.move, attempt, self.parent, child, stage, self.genes)[0]

    def test_only_the_requested_design_closes_a_move(self):
        self.assertEqual(self.state_of(None), "pending")
        self.assertEqual(self.state_of(self.attempt, self.child(), "failed"), "verified")          # a code failure is an answer
        self.assertEqual(self.state_of({**self.attempt, "status": "cache_hit"}, self.child(), "eligible"), "verified_cache")
        self.assertEqual(self.state_of(self.attempt, self.child(state=self.state), "eligible"), "substituted")
        self.assertEqual(self.state_of(self.attempt, self.child(identity="design-o0001"), "eligible"), "reverted")
        for stage in ("incomplete", "unresolved"):
            self.assertEqual(self.state_of(self.attempt, self.child(), stage), "incomplete")
        self.assertEqual(self.state_of({"observation": None, "declared_rule": True, "reason": "r"}), "inapplicable")
        self.assertEqual(self.state_of({"observation": None, "reason": "r"}), "not_evaluated")
        self.assertEqual({s for s in ("verified", "verified_cache", "inapplicable")}, set(go.CLOSING))

    def test_the_cages_the_parent_held_must_survive_a_later_move(self):
        gene = self.gene("s04_04__gravity_beam")
        genome = list(self.initial)
        genome[gene] -= 1
        move = go._move(self.parent, "gravity_beam", "s04_04 section", "section", genome, primary="s04_04__gravity_beam")
        self.assertTrue(go.realized_as_asked(move, self.child(genome=genome), self.genes))
        self.assertFalse(go.realized_as_asked(move, self.child(genome=genome, state=self.state), self.genes))
        self.assertFalse(go.realized_as_asked(move, self.child(), self.genes))                     # another section

    def test_a_beam_move_that_upsets_a_joint_is_followed_by_the_same_move_with_its_column_cages(self):
        corner = "s01_03__corner_column"
        cages = {"ties": {corner: {"lighter": {"status": "proposed", "cages": {corner: [8, 4, 4, 0]}, "linked": []}}},
                 "scwb_floor": {}}
        child = self.record("o0002", corner_max=2.4, cages=cages)
        beam = go._cage_move(self.parent, "sfrs_beam", "s01_03__sfrs_beam", "lighter",
                             {"status": "proposed", "cages": {"s01_03__sfrs_beam": [8, 3, 3, 0]}})
        follow = go.coupled(beam, child, self.genes, 2.0)
        self.assertEqual((follow["parent"], follow["cages"]), ("o0002", {corner: [8, 4, 4, 0]}))
        self.assertTrue(follow["id"].startswith(beam["id"]))
        self.assertIsNone(go.coupled(follow, child, self.genes, 2.0))                              # once
        self.assertIsNone(go.coupled(self.move, child, self.genes, 2.0))                           # a column move
        self.assertIsNone(go.coupled(beam, self.record("o0002"), self.genes, 2.0))                 # nothing missed

    def test_the_survey_names_the_phase_and_the_next_move(self):
        failed = {**self.record("o0001"), "classification": "check_failed", "design_objective": None}
        standing = go.survey([failed], {}, self.genes, 2.0, "upper")
        self.assertEqual((standing["phase"], standing["next"], standing["complete"]), ("feasibility", None, False))
        off = self.record("o0002", corner_max=2.4)
        standing = go.survey([failed, off], {}, self.genes, 2.0, "upper")
        self.assertEqual((standing["phase"], standing["complete"]), ("targets", False))
        self.assertEqual(standing["next"]["aim"], "corner_scwb:high")
        good = self.record("o0003")
        standing = go.survey([failed, off, good], {}, self.genes, 2.0, "upper")
        self.assertEqual((standing["phase"], [d.id for d in standing["shortlist"]]), ("practicality", ["o0003"]))
        self.assertEqual(standing["next"]["parent"], "o0003")
        self.assertEqual(go.survey([failed, off, good], {}, self.genes, 2.0, "upper", quarantined=("o0003",))["phase"], "targets")

    def test_the_sweep_is_complete_only_when_every_move_is_closed(self):
        excluded = {"status": "excluded", "reason": "no_admissible_cage"}
        ties = {t: {"lighter": excluded, "alternate": excluded} for t in self.state.ties()}
        good = self.record("o0001", cages={"ties": ties, "scwb_floor": {}})
        rule = {"observation": None, "declared_rule": True, "reason": "profile_rules_change_the_request"}
        attempts = {m["id"]: rule for m in go.plan(good, self.genes) if m["kind"] == "section"}
        self.assertTrue(go.survey([good], attempts, self.genes, 2.0, "upper")["complete"])
        left = dict(list(attempts.items())[:-1])
        standing = go.survey([good], left, self.genes, 2.0, "upper")
        self.assertFalse(standing["complete"])
        self.assertEqual(len(standing["open"]), 1)


if __name__ == "__main__":
    unittest.main()
