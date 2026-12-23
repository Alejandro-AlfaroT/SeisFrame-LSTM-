"""ACI 318-25 beam contact laps staggered along the span, one length per face (opt-in, 2026-12-21).

Every bar keeps the lane and level that placed the slab, and its lap partner lies beside it as in
Design.SMRF_Beam_Laps. Three things differ: each face laps at its own Class B length, each vertical stack of
bars has its own interval between the 2h end zones, and the whole length is searched so that a hoop at any
position keeps a closure corner that clears the bars it holds. The partner's offset bend is part of the search.

The method runs only when ``CapacityPolicy.beam_lap_method`` names it. Five code readings it may need are open
engineering choices. Each is off unless ``CapacityPolicy.beam_lap_choices`` lists it, both fields are part of the
request identity, and every result says which of them its layout uses. None is an approved design basis.

With the locally placed slab bars (``slab_placement``) the installed bars also make room for the laps, under the slab
layout's ``beam_lap_room`` key: Model.Member_Bar_Layers raises a second bottom row where no hoop corner is free
(``row_for_hoop_corner``), and Design.SMRF_Local_Continuous_Mats keeps slab runs out of the lap partners' lanes
(``reserved_slab_lanes``). Both are placement rules on the bar grid, not code readings.

Inches, kips. Not covered: bar cut lengths and splice positions along the whole line, and hoop force at the bends.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design import SMRF_Beam_Laps as laps
from Design.ACI_Checks import DEVELOPMENT_LENGTH_MIN_IN, GRADE_FACTOR_PSI_G, SQRT_FC_CAP_PSI
from Design.SMRF_Conventional_Detail import TOL, _check, _finish, clear_spacing_25_2_1
from Design.SMRF_Lap_Clearance import check_lap_cage

METHOD = aci.STAGGERED_LAPS
COUNT_HOOPS = "count_hoops_in_lap_length"
MATCH_SHORTER_LAYER = "match_shorter_layer"
TURN_CLOSURE = "turn_hoop_closure"
BEND_INSIDE_2H = "bend_inside_2h"
OUTER_ROW_LEGS = "hoop_legs_from_outer_row"
CHOICES = {
    COUNT_HOOPS: "Class B length by Eq. (25.4.2.4a) with Ktr of the installed hoops, where the length of Table 25.4.2.3 "
                 "has no layout. Off: Table 25.4.2.3 only.",
    MATCH_SHORTER_LAYER: "25.2.2 read as: every bar of the layer with fewer bars lines up with a bar of the next layer. "
                         "Off: every upper bar stands above a lower bar of the same face.",
    TURN_CLOSURE: "The hoop closure corner may change along the beam. Off: one corner for every hoop.",
    BEND_INSIDE_2H: "The offset bend beside a lap may enter the 2h end zone; the lap itself never does. Off: bends stay "
                    "outside 2h too.",
    OUTER_ROW_LEGS: "Hoop legs are counted on the bars closest to each face (18.6.4.2), so no leg is asked for where the "
                    "outer row has no bar. Off: on all bars of the face as if in one row.",
}
BEND_SLOPE = 6.0          # 1 in 6, the column rule 10.7.4.1 adopted for the beam's offset bend
STEP_IN = 0.5             # hoop stations along the beam; each one answers for the half step to either side of it
BEND_SAMPLES = 56         # offsets of the partner tried from its lane (0) to beside its bar (one bar diameter)
MAX_STATES = 200000
LENGTH = "ACI 318-25 25.5.2.1; 18.6.3.3(b)"
CONFINED = "ACI 318-25 25.4.2.4, 25.4.2.7"


def declared_choices(cfg):
    """The open choices a run declares, in the order of CHOICES; None when the run keeps the method in force."""
    capacity = getattr(cfg, "capacity", None)
    method = getattr(capacity, "beam_lap_method", None)
    chosen = tuple(getattr(capacity, "beam_lap_choices", None) or ())
    if method is None and not chosen:
        return None
    if method != METHOD:
        raise ValueError(f"beam_lap_method {method!r} is not {METHOD!r}" + (" but beam_lap_choices are given" if chosen else ""))
    if chosen != tuple(name for name in CHOICES if name in chosen):
        raise ValueError(f"beam_lap_choices {list(chosen)} must be distinct names of {list(CHOICES)}, in that order")
    if not aci.is_2025():
        raise ValueError("The staggered beam laps need the grouped ACI 318-25 conventional route.")
    return chosen


# ---- room for the laps: beam bar rows and slab runs --------------------------------------------------------------
_CLEAR_PITCH = {}


def hook_clears_second_row(design, pitch_in):
    """Whether the 135-degree hook of a closed hoop, bent around a corner bar, clears the bar straight behind it at this row
    pitch, on the cage geometry the lap check uses."""
    from Design.SMRF_Splice_Physical import beam_cage_geometry
    cover = sp.BEAM_CLEAR_COVER_IN
    key = (design.b_in, design.h_in, design.bar_size, design.stirrup_bar_size, round(pitch_in, 6), cover,
           sp.BAR_POSITION_GRID_IN, sp.BAR_LAYOUT_HOOP_DB_IN)
    if key not in _CLEAR_PITCH:
        db, hoop = sp.rebar_diameter(design.bar_size), sp.rebar_diameter(design.stirrup_bar_size)
        x = design.b_in / 2 - sp.first_bar_offset_in(cover, hoop, db)
        y = design.h_in / 2 - sp.longitudinal_cover_in("beam", design.bar_size, design.stirrup_bar_size)
        points = [{"id": f"{face}_{index}", "face": face, "index": index, "x_in": side * x, "y_in": level}
                  for face, level in (("top", y), ("bottom", -y), ("interior", y - pitch_in))
                  for index, side in enumerate((-1, 1))]
        cage = beam_cage_geometry(replace(design, stirrup_legs=2), points, cover)
        _CLEAR_PITCH[key] = any(c["rule"] == "hooks_clear_other_longitudinal_bars" and c["passes"] for c in cage["checks"])
    return _CLEAR_PITCH[key]


def row_for_hoop_corner(design, top, bottom):
    """The offset the second bottom row needs so that the hoop can close at the bottom corners, or None when a corner is
    already free or no pitch short of mid-depth frees one. ``top`` and ``bottom`` are (bars per layer, offsets from the
    face). A second row of two or more bars has one behind each corner bar; a single bar leaves a corner free
    (Design.SMRF_Splice_Physical)."""
    if any(len(count) < 2 or count[1] < 2 or hook_clears_second_row(design, offset[1] - offset[0]) for count, offset in (top, bottom)):
        return None
    grid, (first, second) = sp.BAR_POSITION_GRID_IN or .5, bottom[1][:2]
    for step in range(1, math.ceil((design.h_in / 2 - second) / grid)):
        if hook_clears_second_row(design, second + step * grid - first):
            return second + step * grid
    return None


def reserved_slab_lanes(design, points, mat_depth_in, mat_db_in, aggregate_in):
    """Intervals, from the beam line, that a slab bar running along the beam stays out of: the two outer bars of each row and
    the path of their lap partners, one bar diameter toward the middle. The clearances are those the lap check applies to
    slab bars (25.2.1 at one level, contact otherwise)."""
    db, lanes = sp.rebar_diameter(design.bar_size), []
    reach = (db + mat_db_in) / 2
    ends = {min(p["x_in"] for p in points), max(p["x_in"] for p in points)}
    for p in points:
        rise = abs(p["y_in"] - design.h_in / 2 + mat_depth_in)
        if p["x_in"] not in ends or rise >= reach and rise > TOL:
            continue
        away = (reach + clear_spacing_25_2_1(max(db, mat_db_in), aggregate_in) if rise <= TOL else math.sqrt(reach**2 - rise**2))
        partner = p["x_in"] + (db if p["x_in"] < 0 else -db)
        lanes.append((min(p["x_in"], partner) - away, max(p["x_in"], partner) + away))
    return lanes


def group_summary(details):
    """Lap lengths and open choices over the member contexts of one beam group."""
    own = [d for d in details if d.get("method") == METHOD]
    if not own:
        return {}
    lengths = [d["lap_lengths_in"] for d in own if "lap_lengths_in" in d]
    named = {key: [name for name in CHOICES if any(name in d.get(key, ()) for d in own)]
             for key in ("choices_used", "passes_with_choices")}
    return {"lap_lengths_in": {face: max(n[face] for n in lengths) for face in ("top", "bottom")} if lengths else None, **named}


def policy_record(chosen, splices, beams):
    """What a saved capacity design says about its laps: the declared choices and the groups that lean on each."""
    used = {name: sorted(gid for gid, record in splices.items()
                         if name in (record.get("physical_detail") or {}).get("choices_used", ())) for name in chosen}
    if OUTER_ROW_LEGS in used:
        counts = {gid: data["hoop_leg_bars"] for gid, data in beams.items()}
        used[OUTER_ROW_LEGS] = sorted(gid for gid, n in counts.items() if n["outer_row"] != n["all_bars"])
    return {"method": METHOD, "declared_choices": {name: CHOICES[name] for name in chosen},
            "groups_using": used, "standing": "open readings declared for this run; not an approved design basis"}


def confined_lap(design, points, side, face, *, top_bar, fy_ksi, spacing_in):
    """Class B length of one face by Eq. (25.4.2.4a-b): least cb and least Ktr over the two splitting planes, all bars
    lapping at one section. ``side`` {stack: -1 or 1} is the side of each main bar its partner lies on."""
    db, leg = sp.rebar_diameter(design.bar_size), sp.rebar_area(design.stirrup_bar_size)
    bars = [p for p in points if p["source_face"] == face]
    pairs = [((p["x_in"], p["y_in"]), (p["x_in"] + side[laps._stack(p)] * db, p["y_in"])) for p in bars]
    edge = min(min(design.b_in / 2 - abs(x), design.h_in / 2 - abs(y)) for pair in pairs for x, y in pair)
    between = min((math.dist(a, b) for i, u in enumerate(pairs) for v in pairs[i + 1:] for a in u for b in v), default=math.inf)
    outer = sum(p["row"] == 0 for p in bars)
    tallest = max(sum(q["x_in"] == p["x_in"] for q in bars) for p in bars)
    level, vertical = 40 * design.stirrup_legs * leg / (spacing_in * outer), 40 * leg / (spacing_in * tallest)
    cb, ktr = min(edge, between / 2), min(level, vertical)
    ratio = min((cb + ktr) / db, 2.5)
    ld = max(DEVELOPMENT_LENGTH_MIN_IN, 3 / 40 * fy_ksi * 1000 / min(math.sqrt(design.fc_ksi * 1000), SQRT_FC_CAP_PSI)
             * (1.3 if top_bar else 1.) * (.8 if design.bar_size <= 6 else 1.) * GRADE_FACTOR_PSI_G[float(fy_ksi)] / ratio * db)
    return {"class_b_lap_in": max(DEVELOPMENT_LENGTH_MIN_IN, 1.3 * ld), "cb_in": cb, "ktr_in": ktr, "ktr_level_plane_in": level,
            "ktr_vertical_plane_in": vertical, "ratio_used": ratio, "least_lap_center_spacing_in": between}


def _layer_problems(rows, levels, matched):
    """Upper bars with no lower bar below them (``matched`` False), or bars of the shorter layer out of line (True)."""
    missing = []
    for face in ("top", "bottom"):
        for i in range(len(rows[face]["offsets_in"]) - 1):
            upper, lower = (levels[face, i], levels[face, i + 1]) if face == "top" else (levels[face, i + 1], levels[face, i])
            if matched and len(upper) > len(lower):
                upper, lower = lower, upper
            axes = {p["x_in"] for p in lower}
            missing += [p["id"] for p in upper if p["x_in"] not in axes]
    return missing


class _Beam:
    """One beam section with its supported hoops and slab bars; ``layout`` searches the laps along the span."""

    def __init__(self, design, points, *, clear_span_in, clear_cover_in, aggregate_in, spacing_in, mats):
        self.design, self.points, self.cover, self.mats, self.aggregate = design, points, clear_cover_in, mats, aggregate_in
        self.db = sp.rebar_diameter(design.bar_size)
        self.limit = clear_spacing_25_2_1(self.db, aggregate_in)
        self.bend = BEND_SLOPE * self.db
        self.low, self.high = 2 * design.h_in, clear_span_in - 2 * design.h_in
        self.closures = list(laps._closures(design, points, clear_cover_in, spacing_in))
        self.names = [name for name, _, _, cage in self.closures if cage["passes"]]
        self.cages = [(sx, sy, cage) for _, sx, sy, cage in self.closures if cage["passes"]]
        self.every = (1 << len(self.names)) - 1
        half = max((cage["axial_extent_in"] for _, _, cage in self.cages), default=0.) / 2
        self.reach = math.ceil(half / STEP_IN)              # a hoop set covers this many positions to each side
        self.grid = np.arange(int((self.low - self.bend) / STEP_IN), int((self.high + self.bend) / STEP_IN) + 2) * STEP_IN
        self.stacks = {}
        for p in points:
            self.stacks.setdefault(laps._stack(p), []).append(p)
        self.keys = sorted(self.stacks)
        self._corners, self._seat = {}, {}

    def inner(self, key):
        return 1 if key[1] < 0 else -1

    def _fit(self, bit, bars):
        sx, sy, cage = self.cages[bit]
        fit = check_lap_cage(cage, [laps._orient(b, sx, sy) for b in bars], self.db, self.design.b_in, self.design.h_in, self.cover)
        return fit, {(c["bar"], c["segment"], c["tie_parity"]): c["clearance_in"] for c in fit["collisions"]}

    def corners(self, key, side, sample):
        """Bit mask of the closure corners at which the partners of one stack, ``sample`` steps from their lane, clear
        hoop, cover and slab. A bar leaving its lane may touch the hoop no more than the installed bar seated there does
        (the hoop bend is modeled by chords, which overlap a seated bar by about 0.003 in)."""
        if (key, side, sample) not in self._corners:
            bars = [{**p, "x_in": p["x_in"] + side * self.db * sample / BEND_SAMPLES} for p in self.stacks[key]]
            mask = 0
            if not laps._slab_hits(bars, self.mats, self.db, self.aggregate):
                for bit in range(len(self.cages)):
                    if (key, bit) not in self._seat:
                        self._seat[key, bit] = self._fit(bit, self.stacks[key])[1]
                    fit, touching = self._fit(bit, bars)
                    seated = (fit["collisions"] and not fit["outside_hoop"] and not fit["cover_violations"]
                              and all(gap >= self._seat[key, bit].get(where, 0.) - TOL for where, gap in touching.items()))
                    mask |= bool(fit["passes"] or seated) << bit
            self._corners[key, side, sample] = mask
        return self._corners[key, side, sample]

    def station(self, key, side, start, end, turn, z):
        """Corners free over the half steps on both sides of one hoop station, for one placement of a stack's lap."""
        low, high = (start - self.bend, end) if turn == "low" else (start, end + self.bend)
        a, b = max(z - STEP_IN / 2, low), min(z + STEP_IN / 2, high)
        if a > b:
            return self.every
        inward = [1 - max(start - x, x - end, 0.) / self.bend for x in (a, b)]
        top = 1. if a <= end and b >= start else max(inward)
        mask = self.every
        for sample in range(math.floor(min(inward) * BEND_SAMPLES + TOL), math.ceil(top * BEND_SAMPLES - TOL) + 1):
            mask &= self.corners(key, side, sample)
        return mask

    def options(self, key, length, bend_inside):
        """Every side, end of the zone and bend end of one stack that leaves some corner free at each hoop position."""
        found = []
        for side in (self.inner(key), -self.inner(key)):
            for start in dict.fromkeys((self.low, self.high - length)):
                for turn in ("low", "high"):
                    end = start + length
                    span = (start - self.bend, end) if turn == "low" else (start, end + self.bend)
                    inside = max(0., self.low - span[0], span[1] - self.high)
                    if inside > TOL and not bend_inside:
                        continue
                    free = np.array([self.station(key, side, start, end, turn, z) for z in self.grid], dtype=np.uint8)
                    wide = free.copy()
                    for shift in range(1, self.reach + 1):
                        wide[shift:] &= free[:-shift]
                        wide[:-shift] &= free[shift:]
                    if wide.all():
                        found.append({"key": key, "side": side, "start_in": start, "end_in": end, "bend_end": turn,
                                      "reach_in": span, "inside_in": inside if inside > TOL else 0., "free": wide,
                                      "cost": (round(inside if inside > TOL else 0., 6) * len(self.stacks[key]),
                                               int(side != self.inner(key)))})
        return found

    def clear(self, left, right):
        """Least 25.2.1 clear distance between two neighboring stacks of one face over their laps and bends."""
        a, b = max(left["side"], 0) * self.db, max(-right["side"], 0) * self.db
        together = left["reach_in"][0] < right["reach_in"][1] and right["reach_in"][0] < left["reach_in"][1]
        return right["key"][1] - left["key"][1] - self.db - (a + b if together else max(a, b))

    def face(self, face, length, bend_inside):
        """The cheapest choice of every distinct free-corner profile of one face, or why there is none.

        Neighbors alone decide the spacing, so partial layouts that end in the same option with the same profile are
        interchangeable and only the cheapest is kept: the result is the exact optimum of the full product.
        """
        states = {None: ((0., 0), [], np.full(len(self.grid), self.every, dtype=np.uint8), math.inf)}
        for key in (k for k in self.keys if k[0] == face):
            options = self.options(key, length, bend_inside)
            if not options:
                return None, f"the {face} bars at {key[1]:+.2f} in have no clear partner at some hoop position"
            grown, blocked = {}, True
            for cost, picks, free, gap in states.values():
                for n, option in enumerate(options):
                    here = self.clear(picks[-1], option) if picks else math.inf
                    if here < self.limit - TOL:
                        continue
                    blocked, both = False, free & option["free"]
                    if not both.all():
                        continue
                    tag, total = (n, both.tobytes()), (cost[0] + option["cost"][0], cost[1] + option["cost"][1])
                    if tag not in grown or total < grown[tag][0]:
                        grown[tag] = (total, [*picks, option], both, min(gap, here))
            if not grown:
                return None, (f"25.2.1 clear spacing on the {face} face" if blocked else
                              f"the {face} laps leave some hoop position without a free closure corner")
            if len(grown) > MAX_STATES:
                raise OverflowError
            states = grown
        merged = {}
        for state in states.values():
            tag = state[2].tobytes()
            if tag not in merged or state[0] < merged[tag][0]:
                merged[tag] = state
        return sorted(merged.values(), key=lambda s: s[0]), None

    def schedule(self, free):
        """[from, to, corner] runs along the beam that keep one closure corner as long as possible."""
        runs, first, now = [], 0, int(free[0])
        for i, mask in enumerate(map(int, free[1:]), 1):
            if not now & mask:
                runs.append((first, i, now))
                first, now = i, mask
            now &= mask
        runs.append((first, len(free), now))
        return [{"from_in": float(self.grid[a] - STEP_IN / 2), "to_in": float(self.grid[b - 1] + STEP_IN / 2),
                 "closure": self.names[(mask & -mask).bit_length() - 1]} for a, b, mask in runs]

    def layout(self, lengths, chosen):
        """The layout that uses the fewest open readings: least bend inside 2h, then no turned closure, then partners on
        the inner side, then the fewest turns. (layout, None) or (None, reason)."""
        faces = []
        for face in ("top", "bottom"):
            found, why = self.face(face, lengths[face], BEND_INSIDE_2H in chosen)
            if found is None:
                return None, why
            faces.append(found)
        best = None
        for top in faces[0]:
            for bottom in faces[1]:
                cost = (top[0][0] + bottom[0][0], top[0][1] + bottom[0][1])
                if best is not None and (cost[0], 0, cost[1], 0) >= best[0]:
                    continue
                free = top[2] & bottom[2]
                if not free.all():
                    continue
                turned = not np.bitwise_and.reduce(free)
                if turned and TURN_CLOSURE not in chosen:
                    continue
                if best is not None and (cost[0], int(turned), cost[1], 0) >= best[0]:
                    continue
                runs = self.schedule(free)
                rank = (cost[0], int(turned), cost[1], len(runs) - 1)
                if best is None or rank < best[0]:
                    best = rank, [*top[1], *bottom[1]], runs, min(top[3], bottom[3])
        if best is None:
            return None, "no layout keeps " + ("a" if TURN_CLOSURE in chosen else "one") + " free closure corner along the beam"
        return {"picks": best[1], "closures": best[2], "clear_in": best[3], "bend_inside_in": max(p["inside_in"] for p in best[1])}, None


def _lengths(beam, table, confinement, chosen):
    """[(basis, layout, lengths, confinement, reason)] tried in order: Table 25.4.2.3 first, the hoops only if it fails."""
    zone, tried = beam.high - beam.low, []
    inner = confinement({k: beam.inner(k) for k in beam.keys})
    for basis in ("Table 25.4.2.3", "Eq. (25.4.2.4a) with Ktr")[:2 if COUNT_HOOPS in chosen else 1]:
        counted = basis != "Table 25.4.2.3"
        lengths = {f: inner[f]["class_b_lap_in"] for f in inner} if counted else dict(table)
        for _ in range(4):
            if max(lengths.values()) > zone + TOL:
                layout, why, evidence = None, "the lap is longer than the zone between the 2h ends", inner
                break
            layout, why = beam.layout(lengths, chosen)
            evidence = inner if layout is None else confinement({p["key"]: p["side"] for p in layout["picks"]})
            if layout is None or not counted or all(evidence[f]["class_b_lap_in"] <= lengths[f] + TOL for f in lengths):
                break
            # A partner on the outer side has less cover: lengthen that face and search again.
            lengths = {f: max(lengths[f], evidence[f]["class_b_lap_in"]) for f in lengths}
        else:
            layout, why = None, "the lap length and its layout do not settle"
        tried.append((basis, layout, lengths, evidence, why))
        if layout is not None:
            break
    return tried


def place_staggered_laps(design, rows, lane, *, table_lap_in, top_bar, clear_span_in, clear_cover_in, aggregate_in, spacing_in,
                         mats, fy_ksi, chosen, enclosure_limit_in=None, explain=True):
    """One member's laps in the record shape of place_beam_laps; None when no declared length fits between the 2h zones.

    ``table_lap_in`` {"top", "bottom"} are the Table 25.4.2.3 Class B lengths. ``chosen`` lists the open choices of the
    run. A failed result names, under ``passes_with_choices``, the choices a full set would lean on for this member.
    """
    out = {"method": METHOD, "splice": "class_b_lap", "stagger_laps": False, "additional_transverse_steel_volume_in3": 0.,
           "net_envelope_steel_volume_in3": 0., "bodies": [], "checks": [], "pairs": [], "choices_used": [],
           "scope": "Lap sections and offset bends on permanent lanes. Cut lengths, splice positions along the whole line "
                    "and hoop force at the bends are outside this check."}
    checks, db = out["checks"], sp.rebar_diameter(design.bar_size)
    try:
        levels = laps._rows(design, rows, lane)
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        _check(checks, "beam_lap_main_inventory", None, str(exc), laps.LAYER)
        return _finish(out)
    points, used = [p for row in levels.values() for p in row], set()
    # 25.2.2: clear distance between layers, then the vertical alignment under the declared reading.
    gap = min((b - a - db for face in ("top", "bottom") for a, b in zip(rows[face]["offsets_in"], rows[face]["offsets_in"][1:])),
              default=math.inf)
    if gap < math.inf:
        _check(checks, "beam_lap_interlayer_spacing", gap >= 1. - TOL, {"minimum_clear_in": gap, "required_in": 1.}, laps.LAYER)
        strict, loose = _layer_problems(rows, levels, False), _layer_problems(rows, levels, True)
        reading = MATCH_SHORTER_LAYER in chosen
        _check(checks, "beam_lap_layer_alignment", not (loose if reading else strict),
               {"upper_bars_with_no_bar_below": strict, "shorter_layer_bars_out_of_line": loose,
                "reading": CHOICES[MATCH_SHORTER_LAYER] if reading else "each upper bar directly above a lower bar"}, laps.LAYER)
        used |= {MATCH_SHORTER_LAYER} if strict and not loose and reading else set()
    pitch = spacing_in is not None and math.isfinite(spacing_in) and spacing_in > 0
    _check(checks, "beam_lap_hoop_spacing",
           None if not pitch else enclosure_limit_in is None or spacing_in <= enclosure_limit_in + TOL,
           {"installed_in": spacing_in, "maximum_in": enclosure_limit_in},
           "Installed hoop spacing over the lap; ACI 318-25 18.6.3.3 where applicable")
    web = min(p["y_in"] for p in points if p["source_face"] == "top") - max(
        p["y_in"] for p in points if p["source_face"] == "bottom") - db
    _check(checks, "beam_lap_opposing_faces_clear", web >= 1. - TOL, {"minimum_clear_in": web}, laps.LAYER)
    if mats is None:
        _check(checks, "beam_lap_slab_clearance", None, "No installed slab placement at this beam.", laps.CAGE)
    if not pitch or mats is None:
        return _finish(out)
    beam = _Beam(design, points, clear_span_in=clear_span_in, clear_cover_in=clear_cover_in, aggregate_in=aggregate_in,
                 spacing_in=spacing_in, mats=mats)
    zone = beam.high - beam.low

    def confinement(side):
        return {f: confined_lap(design, points, side, f, top_bar=top_bar and f == "top", fy_ksi=fy_ksi, spacing_in=spacing_in)
                for f in ("top", "bottom")}

    counted = confinement({k: beam.inner(k) for k in beam.keys})
    if max(table_lap_in.values()) > zone + TOL and (COUNT_HOOPS not in chosen or max(
            e["class_b_lap_in"] for e in counted.values()) > zone + TOL):
        return None
    hits = laps._slab_hits(points, mats, db, aggregate_in)
    _check(checks, "beam_lap_slab_clearance", not hits, {"collisions": hits, "basis": "main bars; the partners and their bends "
           "are part of the layout search"}, "Installed mat clearance and 25.2.1 for coplanar parallel runs")
    outer = [len(levels[f, 0]) for f in ("top", "bottom")]
    _check(checks, "beam_lap_permanent_cage", bool(beam.cages),
           {"legs": design.stirrup_legs, "outer_row_bars": outer,
            "legs_beyond_outer_row": max(0, design.stirrup_legs - min(outer)),
            "closures": {name: [c for c in cage["checks"] if not c["passes"]] for name, _, _, cage in beam.closures}}, laps.CAGE)
    if not beam.cages:
        return _finish(out)
    try:
        tried = _lengths(beam, table_lap_in, confinement, chosen)
        wider = None
        if explain and tried[-1][1] is None and tuple(chosen) != tuple(CHOICES):
            wider = _lengths(beam, table_lap_in, confinement, tuple(CHOICES))[-1]
    except OverflowError:
        _check(checks, "beam_lap_search_complete", None, {"states_limit": MAX_STATES}, laps.CAGE)
        return _finish(out)
    basis, layout, lengths, evidence, why = tried[-1]
    out.update(lap_length_basis=basis, lap_lengths_in=lengths, confinement=evidence)
    _check(checks, "beam_lap_length", max(lengths.values()) <= zone + TOL,
           {"lap_in": lengths, "zone_in": zone, "basis": basis}, LENGTH + ("; " + CONFINED if basis.startswith("Eq") else ""))
    close = min(e["least_lap_center_spacing_in"] for e in evidence.values()) < 6. - TOL
    if fy_ksi >= 80. and close:
        least = min(e["ktr_in"] for e in evidence.values())
        _check(checks, "beam_lap_minimum_ktr", least >= .5 * db - TOL, {"ktr_in": least, "required_in": .5 * db},
               "ACI 318-25 25.4.2.2; 25.5.1.5")
    _check(checks, "beam_lap_layout", layout is not None,
           {"tried": [{"basis": b, "lap_in": n, "result": r or "fits"} for b, _, n, _, r in tried]} if layout is None else
           {"minimum_clear_in": layout["clear_in"], "required_in": beam.limit, "hoop_positions": len(beam.grid),
            "position_step_in": STEP_IN, "hoop_set_length_in": max(c["axial_extent_in"] for _, _, c in beam.cages),
            "bend_inside_2h_in": layout["bend_inside_in"]},
           "ACI 318-25 25.5.1.2, 25.2.1; hoop, cover and slab clearance of every partner and bend at each hoop position")
    reading = {MATCH_SHORTER_LAYER} if gap < math.inf and strict and not loose else set()
    needed = layout and (basis, layout) or wider and wider[1] and wider[:2]
    if needed and (layout is None or reading - set(chosen)):
        out["passes_with_choices"] = [name for name in CHOICES if name in _used(*needed) | reading]
    if layout is None:
        return _finish(out)
    used |= _used(basis, layout)
    for pick in layout["picks"]:
        for p in beam.stacks[pick["key"]]:
            out["pairs"].append({"main_id": p["id"], "partner_id": p["id"] + "_lap", "face": pick["key"][0], "row": p["row"],
                                 "main_x_in": p["x_in"], "partner_x_in": p["x_in"] + pick["side"] * db, "y_in": p["y_in"],
                                 "z_interval_in": [pick["start_in"], pick["end_in"]], "bend_end": pick["bend_end"],
                                 "bend_length_in": beam.bend, "bend_inside_2h_in": pick["inside_in"]})
    starts = {(p["z_interval_in"][0], p["z_interval_in"][1]) for p in out["pairs"]}
    out.update(stagger_laps=len(starts) > 1, proposed_interval_in=[min(a for a, _ in starts), max(b for _, b in starts)],
               closure_schedule=layout["closures"], choices_used=[name for name in CHOICES if name in used])
    return _finish(out)


def _used(basis, layout):
    """The open choices one accepted layout leans on."""
    return {name for name, needed in ((COUNT_HOOPS, basis.startswith("Eq")), (TURN_CLOSURE, len(layout["closures"]) > 1),
                                      (BEND_INSIDE_2H, layout["bend_inside_in"] > 0.)) if needed}
