"""Beam contact laps staggered along the span (Design.SMRF_Staggered_Laps), the opt-in method of 2026-12-21.

Real bar and hoop geometry, no structural solve. The section is beam 97 of the 0516 building: 16 x 30 in, 6 ksi, three
No. 9 bars per face in rows of two and one, two-leg No. 4 hoops at 3 in, 194 in clear span. The layout is checked again
here with its own loop over hoop positions, and the ranking against the full product of choices.
"""
import argparse
import itertools
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import Structure_Parameters as sp  # noqa: E402
from Design import ACI_Edition as aci  # noqa: E402
from Design import Design_Driver as driver  # noqa: E402
from Design import SMRF_Beam_Laps as production  # noqa: E402
from Design import SMRF_Capacity_Design as cd  # noqa: E402
from Design import SMRF_Conventional_Detail as detail  # noqa: E402
from Design import SMRF_Joint_Mat_Physical as physical  # noqa: E402
from Design import SMRF_Slab_Reinforcement as slab  # noqa: E402
from Design import SMRF_Splice_Physical as splice  # noqa: E402
from Design import SMRF_Staggered_Laps as sl  # noqa: E402
from Design.Config import DesignConfig  # noqa: E402
from Design.Grouped_Design import _placement_policy  # noqa: E402
from Design.SMRF_Lap_Clearance import check_lap_cage  # noqa: E402
from Model import Member_Bar_Layers as layers  # noqa: E402
from Model import Member_Groups as mg  # noqa: E402
from Model.Member_Groups import MemberDesign  # noqa: E402
from tests import grouped_fixture as gf  # noqa: E402
from tests.test_smrf_slab_reinforcement import inputs  # noqa: E402

ALL = tuple(sl.CHOICES)
SPAN, COVER, AGGREGATE = 194., 1.5, .75


# (row, x, y) of the installed bars, in from the member center, and the slab bars beside them.
BARS = {(2, 1): {"top": [(0, -3., 10.5), (0, 2.5, 10.5), (1, 2.5, 6.5)],
                 "bottom": [(0, -3., -12.), (0, 2.5, -12.), (1, 2.5, -9.)]},
        (2, 2): {"top": [(0, -3.5, 11.), (0, 2.5, 11.), (1, -3.5, 8.5), (1, 2.5, 8.5)],
                 "bottom": [(0, -3.5, -12.), (0, 2.5, -12.), (1, -3.5, -9.), (1, 2.5, -9.)]},
        (2,): {"top": [(0, -3., 10.5), (0, 2.5, 10.5)], "bottom": [(0, -3., -12.), (0, 2.5, -12.)]}}
SLAB = (("x_bottom", -2., 9., .5), ("x_top", -2., 14., .5), ("y_bottom", None, 9.5, .5), ("y_top", None, 13.5, .5))


def section(counts=(2, 1), size=9, legs=2, pitch=3.):
    """The beam, its bar rows and its lanes."""
    n = sum(counts)
    beam = MemberDesign("beam_x", 16., 30., 6., size, n, n, 0, 4, legs, pitch)
    rows, bars = {}, []
    for face, placed in BARS[counts].items():
        offsets = [15. - abs(next(y for i, _, y in placed if i == row)) for row in range(len(counts))]
        rows[face] = {"per_layer": list(counts), "offsets_in": offsets,
                      "centroid_in": sum(o * k for o, k in zip(offsets, counts)) / n}
        for row in range(len(counts)):
            bars += [dict(id=f"{face}_{row}_{j}", face="interior" if row else face, source_face=face, index=j, row=row, x_in=x, y_in=y)
                     for j, (x, y) in enumerate((x, y) for i, x, y in placed if i == row)]
    return beam, rows, {"status": "pass", "coordinates": bars, "rows": rows}


def table(size=9, fy=60.):
    return {f: 1.3 * cd.straight_development_length(size, 6., fy, top_bar=f == "top") for f in ("top", "bottom")}


def place(parts, chosen=ALL, clear=SPAN, mats=SLAB, fy=60., **changes):
    values = dict(table_lap_in=table(parts[0].bar_size, fy), top_bar=True, clear_span_in=clear, clear_cover_in=COVER,
                  aggregate_in=AGGREGATE, spacing_in=parts[0].stirrup_spacing_in, mats=mats, fy_ksi=fy, chosen=chosen,
                  enclosure_limit_in=4.)
    return sl.place_staggered_laps(*parts, **{**values, **changes})


def rule(result, name):
    return next(c for c in result["checks"] if c["rule"] == name)


class Declaration(unittest.TestCase):
    def declared(self, **fields):
        cfg = DesignConfig()
        return replace(cfg, capacity=replace(cfg.capacity, **fields))

    def test_the_default_run_declares_nothing_and_keeps_its_request(self):
        cfg = DesignConfig()
        self.assertIsNone(sl.declared_choices(cfg))
        policy = driver.design_request_identity(cfg)["policy"]["capacity"]
        self.assertEqual(set(policy), {"column_shear_method", "column_clear_height_convention", "uniform_column_shear_method",
                                       "gravity_joint_strength_basis"})

    def test_a_declared_run_is_another_request(self):
        plain = driver.design_request_identity(DesignConfig())
        seen = {plain["sha256"]}
        for chosen in ((), (sl.COUNT_HOOPS,), ALL):
            identity = driver.design_request_identity(self.declared(beam_lap_method=sl.METHOD, beam_lap_choices=chosen))
            self.assertEqual(identity["policy"]["capacity"]["beam_lap_method"], sl.METHOD)
            self.assertEqual(identity["policy"]["capacity"]["beam_lap_choices"], list(chosen))
            seen.add(identity["sha256"])
        self.assertEqual(len(seen), 4)

    def test_wrong_declarations_are_refused(self):
        with aci.use("318-25"):
            self.assertEqual(sl.declared_choices(self.declared(beam_lap_method=sl.METHOD, beam_lap_choices=ALL)), ALL)
            for fields in (dict(beam_lap_method="other"), dict(beam_lap_choices=(sl.COUNT_HOOPS,)),
                           dict(beam_lap_method=sl.METHOD, beam_lap_choices=("other",)),
                           dict(beam_lap_method=sl.METHOD, beam_lap_choices=(sl.COUNT_HOOPS,) * 2),
                           dict(beam_lap_method=sl.METHOD, beam_lap_choices=ALL[::-1])):
                with self.subTest(fields), self.assertRaises(ValueError):
                    sl.declared_choices(self.declared(**fields))
                with self.subTest(fields), self.assertRaises(ValueError):
                    aci.check_floor_path(self.declared(**fields))
        with self.assertRaises(ValueError):                                         # the default edition
            aci.check_floor_path(self.declared(beam_lap_method=sl.METHOD))
        aci.check_floor_path(DesignConfig())

    def test_the_command_line_offers_the_method_and_each_choice(self):
        from tools.genetic_design_search import run
        base = ["--case-file", "x.json", "--seed-column", "20", "20", "8", "--seed-beam", "16", "24", "6"]
        required = [a for a in run.parser()._actions if a.required and a.option_strings]
        for action in required:
            if action.option_strings[0] not in base:
                base += [action.option_strings[0], "unused"]
        plain = run.parser().parse_args(base)
        self.assertIsNone(plain.beam_laps)
        self.assertIsNone(plain.beam_lap_choice)
        chosen = run.parser().parse_args(base + ["--beam-laps", sl.METHOD] + [t for c in ALL for t in ("--beam-lap-choice", c)])
        self.assertEqual((chosen.beam_laps, tuple(chosen.beam_lap_choice)), (sl.METHOD, ALL))
        self.assertIsInstance(run.parser().format_help(), str)                     # a stray percent sign would raise here
        self.assertIsInstance(chosen, argparse.Namespace)


class LapLength(unittest.TestCase):
    def lengths(self, parts, pitch, top=True):
        side = {production._stack(p): 1 if p["x_in"] < 0 else -1 for p in parts[2]["coordinates"]}
        return {f: sl.confined_lap(parts[0], parts[2]["coordinates"], side, f, top_bar=top and f == "top", fy_ksi=60.,
                                   spacing_in=pitch) for f in ("top", "bottom")}

    def test_hand_calculation_with_the_hoops_counted(self):
        """Bottom bars, hoops at 4 in: half of 3 in between the rows gives cb 1.5 in; Ktr is the lesser of 40(0.40)/(4 x 2) =
        2.0 in across the row and 40(0.20)/(4 x 2) = 1.0 in down the stack; (1.5 + 1.0)/1.128 = 2.216."""
        got = self.lengths(section(), 4.)["bottom"]
        for key, value in (("cb_in", 1.5), ("ktr_level_plane_in", 2.), ("ktr_vertical_plane_in", 1.), ("ktr_in", 1.),
                           ("ratio_used", 2.5 / 1.128)):
            self.assertAlmostEqual(got[key], value, places=9)
        self.assertAlmostEqual(got["class_b_lap_in"], 1.3 * 3 / 40 * 60000 / math.sqrt(6000) / (2.5 / 1.128) * 1.128, places=9)

    def test_the_saved_study_lengths_and_the_cap(self):
        """Hoops at 3 in: both faces reach the 2.5 cap, 44.3 in at the top and 34.1 in at the bottom (No. 9)."""
        got = self.lengths(section(), 3.)
        self.assertEqual({e["ratio_used"] for e in got.values()}, {2.5})
        self.assertAlmostEqual(got["top"]["class_b_lap_in"], 44.299, places=3)
        self.assertAlmostEqual(got["bottom"]["class_b_lap_in"], 34.076, places=3)
        self.assertGreater(self.lengths(section(), 6.)["top"]["class_b_lap_in"], got["top"]["class_b_lap_in"])

    def test_grade_80_needs_the_minimum_ktr(self):
        """25.4.2.2 and 25.5.1.5: Ktr >= 0.5 db for bars closer than 6 in, whether or not the length counts it."""
        for pitch, passes in ((3., True), (9., False)):
            got = rule(place(section(pitch=pitch), clear=420., fy=80., enclosure_limit_in=None), "beam_lap_minimum_ktr")
            self.assertEqual((got["passes"], got["detail"]["required_in"]), (passes, .5 * 1.128))
        self.assertNotIn("beam_lap_minimum_ktr", [c["rule"] for c in place(section(), clear=320.)["checks"]])


class Layout(unittest.TestCase):
    def recheck(self, parts, result):
        """Every hoop at 1/8 in steps, its steel spread over the hoop set, against the partners at that section. A partner
        may touch the hoop no more than the installed bars do where they sit in its corners."""
        beam, _, lane = parts
        db, low, high = sp.rebar_diameter(beam.bar_size), 60., SPAN - 60.
        cages = {n: (sx, sy, c) for n, sx, sy, c in production._closures(beam, lane["coordinates"], COVER, beam.stirrup_spacing_in)
                 if c["passes"]}
        half = max(c["axial_extent_in"] for _, _, c in cages.values()) / 2
        fits = lambda run, bars: check_lap_cage(cages[run["closure"]][2], [production._orient(p, *cages[run["closure"]][:2]) for p in bars],
                                                db, beam.b_in, beam.h_in, COVER)
        seat = min(fits({"closure": n}, lane["coordinates"])["minimum_clearance_in"] for n in cages)
        self.assertGreater(seat, -.003)

        def partner(pair, z):
            (a, b), w = pair["z_interval_in"], pair["bend_length_in"]
            past = max(a - z, z - b, 0.)
            if past >= w or (z < a and pair["bend_end"] == "high") or (z > b and pair["bend_end"] == "low"):
                return None
            return {"id": pair["partner_id"], "face": pair["face"] if pair["row"] == 0 else "interior", "y_in": pair["y_in"],
                    "x_in": pair["main_x_in"] + (pair["partner_x_in"] - pair["main_x_in"]) * (1 - past / w)}

        for run in result["closure_schedule"]:
            for i in range(int((run["to_in"] - run["from_in"]) * 8) + 1):
                z = run["from_in"] + i / 8
                for at in (z - half, z, z + half):
                    here = [p for p in (partner(q, at) for q in result["pairs"]) if p]
                    if here:
                        fit = fits(run, here)
                        self.assertGreaterEqual(fit["minimum_clearance_in"], seat - 1e-6, (z, run, fit["collisions"]))
                        self.assertEqual((fit["outside_hoop"], fit["cover_violations"]), ([], []))
        runs = result["closure_schedule"]
        self.assertTrue(all(a["to_in"] == b["from_in"] for a, b in zip(runs, runs[1:])))
        self.assertLess(runs[0]["from_in"], min(p["z_interval_in"][0] - p["bend_length_in"] for p in result["pairs"]) + .5)
        self.assertGreater(runs[-1]["to_in"], max(p["z_interval_in"][1] + p["bend_length_in"] for p in result["pairs"]) - .5)
        for face in ("top", "bottom"):
            pairs = [p for p in result["pairs"] if p["face"] == face]
            for a, b in itertools.combinations(pairs, 2):
                if a["main_x_in"] == b["main_x_in"]:
                    self.assertEqual((a["z_interval_in"], a["partner_x_in"]), (b["z_interval_in"], b["partner_x_in"]))
                    continue
                for z in (low + i / 4 for i in range(int(4 * (high - low)) + 1)):
                    xs = [[p["main_x_in"]] + [q["x_in"] for q in [partner(p, z)] if q] for p in (a, b)]
                    clear = min(abs(u - v) for u in xs[0] for v in xs[1]) - db
                    self.assertGreaterEqual(clear, production.clear_spacing_25_2_1(db, AGGREGATE) - 1e-9)
        for p in result["pairs"]:
            self.assertTrue(low - 1e-9 <= p["z_interval_in"][0] < p["z_interval_in"][1] <= high + 1e-9)

    def test_a_short_span_passes_with_every_choice_and_recheck(self):
        parts = section()
        result = place(parts)
        self.assertEqual(result["status"], "pass", result["failure_rules"])
        self.assertEqual({p["main_id"] for p in result["pairs"]}, {p["id"] for p in parts[2]["coordinates"]})
        self.assertIn(sl.COUNT_HOOPS, result["choices_used"])
        self.recheck(parts, result)

    def test_no_choice_is_used_unless_declared(self):
        """Dropping one choice the layout leans on fails, and the result names what would be needed."""
        parts = section()
        full = place(parts)
        self.assertGreaterEqual(len(full["choices_used"]), 2)
        for name in full["choices_used"]:
            with self.subTest(name):
                less = place(parts, chosen=tuple(c for c in ALL if c != name))
                self.assertNotIn(name, less["choices_used"])
                self.assertEqual(less["status"], "fail")
                self.assertIn(name, less["passes_with_choices"])
                self.assertEqual(less["pairs"] == [], name != sl.MATCH_SHORTER_LAYER)

    def test_the_layer_reading_names_the_bar_with_nothing_below(self):
        got = rule(place(section(), chosen=()), "beam_lap_layer_alignment")
        self.assertEqual((got["passes"], got["detail"]["upper_bars_with_no_bar_below"]), (False, ["top_0_0"]))
        self.assertEqual(got["detail"]["shorter_layer_bars_out_of_line"], [])
        self.assertTrue(rule(place(section(counts=(2, 2)), chosen=()), "beam_lap_layer_alignment")["passes"])

    def test_bends_stay_outside_2h_unless_declared(self):
        parts = section()
        allowed = tuple(c for c in ALL if c != sl.BEND_INSIDE_2H)
        for clear in (194., 240., 300.):
            result = place(parts, chosen=allowed, clear=clear)
            for p in result["pairs"]:
                self.assertEqual(p["bend_inside_2h_in"], 0.)
                (a, b), w = p["z_interval_in"], p["bend_length_in"]
                self.assertGreaterEqual(a - (w if p["bend_end"] == "low" else 0.), 60. - 1e-9)
                self.assertLessEqual(b + (w if p["bend_end"] == "high" else 0.), clear - 60. + 1e-9)

    def test_a_long_span_needs_no_counted_hoops(self):
        result = place(section(), clear=296.)
        self.assertEqual((result["status"], result["lap_length_basis"]), ("pass", "Table 25.4.2.3"))
        self.assertNotIn(sl.COUNT_HOOPS, result["choices_used"])
        self.assertNotIn(sl.BEND_INSIDE_2H, result["choices_used"])
        for p in result["pairs"]:
            self.assertAlmostEqual(p["z_interval_in"][1] - p["z_interval_in"][0], table()[p["face"]])

    def test_the_ranking_equals_the_full_product(self):
        """Merging partial layouts must not lose the best one: compare with every combination of a four-stack beam."""
        beam, rows, lane = section(counts=(2,))
        points = [p for row in production._rows(beam, rows, lane).values() for p in row]
        search = sl._Beam(beam, points, clear_span_in=230., clear_cover_in=COVER, aggregate_in=AGGREGATE, spacing_in=3., mats=())
        lengths = {"top": 50., "bottom": 40.}
        for chosen in (ALL, (sl.TURN_CLOSURE,), ()):
            layout, why = search.layout(lengths, chosen)
            best = None
            options = [search.options(k, lengths[k[0]], sl.BEND_INSIDE_2H in chosen) for k in search.keys]
            for picks in itertools.product(*options):
                if any(a["key"][0] == b["key"][0] and search.clear(a, b) < search.limit - 1e-6 for a, b in zip(picks, picks[1:])):
                    continue
                free = picks[0]["free"].copy()
                for p in picks[1:]:
                    free &= p["free"]
                if not free.all():
                    continue
                runs = search.schedule(free)
                if len(runs) > 1 and sl.TURN_CLOSURE not in chosen:
                    continue
                rank = (sum(p["cost"][0] for p in picks), int(len(runs) > 1), sum(p["cost"][1] for p in picks), len(runs) - 1)
                best = rank if best is None or rank < best else best
            got = None if layout is None else (sum(p["cost"][0] for p in layout["picks"]), int(len(layout["closures"]) > 1),
                                               sum(p["cost"][1] for p in layout["picks"]), len(layout["closures"]) - 1)
            with self.subTest(chosen):
                self.assertEqual(got, best)
                self.assertEqual(layout is None, why is not None)

    def test_missing_evidence_is_never_a_pass(self):
        parts = section()
        self.assertEqual(place(parts, mats=None)["status"], "not_evaluated")
        self.assertEqual(place(parts, spacing_in=None)["status"], "not_evaluated")
        self.assertEqual(place((*parts[:2], {**parts[2], "status": "fail"}))["status"], "not_evaluated")
        self.assertIsNone(place(parts, clear=130.))                               # no length fits: the caller's splice device

    def test_wide_hoops_and_a_slab_bar_in_the_lane_are_refused(self):
        self.assertIn("beam_lap_hoop_spacing", place(section(pitch=5.), clear=320.)["failure_rules"])
        y = 10.5
        self.assertIn("beam_lap_slab_clearance", place(section(), clear=320., mats=(("x_top", 2.5, y, .5),))["failure_rules"])


class HoopLegs(unittest.TestCase):
    def test_a_leg_with_no_outer_bar_is_named(self):
        got = rule(place(section(counts=(2, 2), size=7, legs=3), clear=320.), "beam_lap_permanent_cage")
        self.assertEqual((got["passes"], got["detail"]["legs_beyond_outer_row"]), (False, 1))

    def test_the_selector_asks_for_two_legs_on_the_outer_row(self):
        """Four No. 7 bars as one row need a crosstie; the two bars closest to the face do not (18.6.4.2)."""
        select = lambda n: cd.select_beam_hoops(16., 26., 6., 60., 7, COVER, n, n, 90., 60.)["hoops"]
        self.assertEqual((select(4)["legs"], select(2)["legs"]), (3, 2))


class Room(unittest.TestCase):
    """The installed bars make room: one free hoop corner in every group, and slab bars out of the partners' lanes."""

    def rows(self, top=2., bottom=2.):
        return ([2, 2], [3., 3. + top]), ([2, 2], [4., 4. + bottom])

    def test_the_hook_meets_a_bar_two_inches_behind_the_corner(self):
        beam = section((2, 2), 7)[0]
        self.assertEqual([sl.hook_clears_second_row(beam, p) for p in (1.5, 2., 2.5, 3., 6.)], [False, False, True, True, True])

    def test_only_a_group_with_no_free_corner_moves_its_bottom_row(self):
        beam = section((2, 2), 7)[0]
        self.assertEqual(sl.row_for_hoop_corner(beam, *self.rows()), 6.5)
        self.assertIsNone(sl.row_for_hoop_corner(beam, *self.rows(top=2.5)))
        self.assertIsNone(sl.row_for_hoop_corner(beam, *self.rows(bottom=2.5)))
        self.assertIsNone(sl.row_for_hoop_corner(beam, ([2, 1], [3., 5.]), self.rows()[1]))      # one bar: the other side is free
        self.assertIsNone(sl.row_for_hoop_corner(beam, ([3], [3.]), self.rows()[1]))

    def test_the_raised_row_frees_the_two_bottom_corners_of_the_real_cage(self):
        beam, _, lane = section((2, 2), 7)
        level = {("top", 0): 12., ("top", 1): 10., ("bottom", 0): -11.}
        for second, free in ((-9., []), (-8.5, ["bottom_right", "bottom_left"])):
            bars = [{**p, "y_in": level.get((p["source_face"], p["row"]), second)} for p in lane["coordinates"]]
            self.assertEqual([n for n, _, _, cage in production._closures(beam, bars, COVER, 3.) if cage["passes"]], free)

    def test_reserved_lanes_by_hand(self):
        """No. 7 bars at x = 2.5, half an inch from a No. 4 slab bar's level: (0.875 + 0.5)/2 = 0.6875 in between centers when
        they touch, 0.472 in across; the partner is at 1.625, so 1.153 to 2.972 is reserved. The other bar is 6 in lower."""
        beam = section((2, 2), 7)[0]
        bars = [{"x_in": 2.5, "y_in": 10.}, {"x_in": -3.5, "y_in": 4.}]
        (low, high), = sl.reserved_slab_lanes(beam, bars, 5.5, .5, AGGREGATE)
        away = math.sqrt(.6875**2 - .5**2)
        self.assertAlmostEqual(low, 1.625 - away), self.assertAlmostEqual(high, 2.5 + away)
        self.assertTrue(low < 1.5 < high and not low < 1. < high)
        (low, high), = sl.reserved_slab_lanes(beam, bars, 5., .5, AGGREGATE)                      # one level: 25.2.1, 1 in clear
        self.assertAlmostEqual(low, 1.625 - 1.6875), self.assertAlmostEqual(high, 2.5 + 1.6875)

    def test_the_reserved_lanes_are_the_ones_the_lap_check_refuses(self):
        beam, _, lane = section((2, 2), 7)
        bars = lane["coordinates"]
        for depth in (3.5, 4., 5.5, 6., 6.5):
            reserved = sl.reserved_slab_lanes(beam, bars, depth, .5, AGGREGATE)
            for x in (k / 8 for k in range(-56, 57)):
                hit = any(production._slab_hits([{**p, "id": "", "x_in": p["x_in"] + share * (.875 if p["x_in"] < 0 else -.875)} for p in bars],
                                                [("y_top", x, 15. - depth, .5)], .875, AGGREGATE) for share in (k / 32 for k in range(33)))
                inside = any(low + .02 < x < high - .02 for low, high in reserved)                # away from the interval ends
                outside = not any(low - .02 < x < high + .02 for low, high in reserved)
                self.assertFalse(inside and not hit or outside and hit, (depth, x, reserved))

    def test_the_policy_carries_the_option_only_with_placed_slab_bars(self):
        cfg = DesignConfig()
        placed = replace(cfg, floor_analysis=replace(cfg.floor_analysis, slab_placement=aci.LOCAL_PLACEMENT))
        laps = replace(placed, capacity=replace(placed.capacity, beam_lap_method=sl.METHOD))
        self.assertEqual(_placement_policy(cfg), {})
        self.assertEqual(_placement_policy(placed), {"placement_policy": aci.LOCAL_PLACEMENT})
        self.assertEqual(_placement_policy(laps), {"placement_policy": aci.LOCAL_PLACEMENT, aci.LAP_ROOM: sl.METHOD})
        self.assertEqual(_placement_policy(replace(laps, floor_analysis=cfg.floor_analysis)), {})
        with aci.use("318-25"):
            self.assertEqual(slab._policy(_placement_policy(laps))[aci.LAP_ROOM], sl.METHOD)
            for wrong in ({aci.LAP_ROOM: sl.METHOD}, {"placement_policy": aci.LOCAL_PLACEMENT, aci.LAP_ROOM: "other"}):
                with self.assertRaises(ValueError):
                    slab._policy(wrong)

    def test_an_installed_frame_with_and_without_the_option(self):
        """A frame whose beams need two rows on both faces. Without the key nothing moves. With it, every group has a free
        corner, only second bottom rows rise, and the slab runs that stood in reserved lanes are gone."""
        beam = replace(gf.BEAM, b_in=16., bar_size=7, top_bars=4, bot_bars=4)
        blocked = lambda design, rows: all(len(r["per_layer"]) > 1 and r["per_layer"][1] > 1 and not sl.hook_clears_second_row(
            design, r["offsets_in"][1] - r["offsets_in"][0]) for r in (rows["top"], rows["bottom"]))

        def in_the_way(state):
            placed, lanes = physical.global_mat_placement(state), splice.group_beam_lanes(state)
            self.assertEqual(placed["status"], "pass")
            found = []
            for member in (state.member(tag) for group in state.groups.values() if group["member_type"] != "column" for tag in group["member_tags"]):
                height, bars = member.design.h_in, lanes[member.group_id]["coordinates"]
                found += [(member.group_id, name, x) for name, x, y, db in production.slab_obstacles(member, placed) if x is not None
                          and any(low + 1e-6 < x < high - 1e-6 for low, high in sl.reserved_slab_lanes(member.design, bars, height / 2 - y, db,
                                                                                                       sp.AGGREGATE_MAX_SIZE_IN))]
            return found

        with gf.frame(DETAIL_BASIS=detail.BASIS, BAR_POSITION_GRID_IN=.5, beam=beam), aci.use("318-25"), \
                mg.installed(gf.uniform_state(beam=beam)) as state:
            layout = slab.computed_layout(inputs(thickness_in=gf.SLAB), 4, dict.fromkeys(("x_top", "x_bottom", "y_top", "y_bottom"), 8.))
            layout["placement_policy"] = aci.LOCAL_PLACEMENT
            sp.SLAB_REINFORCEMENT = {"layout": layout}
            before = {g: r for g, r in layers.arrangement().items() if g != "_basis"}
            self.assertNotIn("lap_room", layers.arrangement()["_basis"])
            stuck = {g for g, r in before.items() if blocked(state.designs[g], r)}
            self.assertTrue(stuck and in_the_way(state))
            sp.SLAB_REINFORCEMENT = {"layout": {**layout, aci.LAP_ROOM: sl.METHOD}}
            after = layers.arrangement()
            self.assertEqual(set(after["_basis"]["lap_room"]["second_bottom_rows_raised"]), stuck)
            for g, r in before.items():
                self.assertFalse(blocked(state.designs[g], after[g]))
                self.assertEqual((after[g]["top"], after[g]["bottom"]["offsets_in"][0]), (r["top"], r["bottom"]["offsets_in"][0]))
                self.assertGreaterEqual(after[g]["bottom"]["offsets_in"][-1], r["bottom"]["offsets_in"][-1])
            self.assertEqual(in_the_way(state), [])
            controls = layers.row_controls()
            self.assertEqual({g for g, c in controls.items() if any(k and k["by"] == "hoop_closure_corner" for k in c["bottom"])}, stuck)


if __name__ == "__main__":
    unittest.main()
