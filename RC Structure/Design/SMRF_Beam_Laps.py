"""ACI 318-25 conventional beam contact laps on the installed joint and slab lanes.

Local section check, in inches. The main bars keep the coordinates used to
place the slab. A stack of bars at one transverse coordinate on one face
shares a contact side and a station, so an aligned pair stays aligned at
every cut. Search all such side choices and one or two nonoverlapping
stations within a bounded budget. No change to sections, layers, steel or
hoop pitch. This does not produce an end-to-end fabrication bend schedule.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product
import math

import Structure_Parameters as sp
from Design.SMRF_Beam_Slab_Strength import validate_bar_rows
from Design.SMRF_Conventional_Detail import TOL, _check, _finish, clear_spacing_25_2_1
from Design.SMRF_Lap_Clearance import check_alternate_ties, check_lap_cage
from Design.SMRF_Splice_Physical import beam_cage_geometry

METHOD = "fixed_beam_contact_laps_v1"
LAYER = "ACI 318-25 25.5.1.2; 25.2.2"
HORIZONTAL = "ACI 318-25 25.5.1.2; 25.2.1"
CAGE = "Actual hoop support and collision screen on permanent beam bars"
MAX_TRIALS = 4096


def slab_obstacles(member, placement):
    """The installed slab at this beam line. Only return bars near the section."""
    if sp.SLAB_THICKNESS_IN is None:
        return ()
    if not placement or placement.get("status") != "pass":
        return None
    layers = placement.get("floors", {}).get(str(member.story_or_floor), {}).get("layers")
    if not layers:
        return None
    axis = member.member_type[-1]
    center = member.grid_j * sp.BAY_Y if axis == "x" else member.grid_i * sp.BAY_X
    result = []
    for name, mat in sorted(layers.items()):
        db = mat["db_in"]
        y = member.design.h_in / 2 - mat["centroid_from_top_in"]
        if mat["runs_along"] != axis:
            result.append((name, None, y, db))
        else:
            if not mat.get("global_transverse_coordinates_in"):
                return None
            for x in mat["global_transverse_coordinates_in"]:
                if abs(x - center) <= (member.design.b_in + db) / 2:
                    result.append((name, x - center, y, db))
    return tuple(result)


def _rows(design, rows, lane):
    """Reject incomplete or stale lane evidence, including wrong elevations."""
    if not lane or lane.get("status") != "pass" or lane.get("rows") != rows:
        raise ValueError("No matching, complete inventory of common beam lanes.")
    points = lane["coordinates"]
    if len({p["id"] for p in points}) != len(points) or len(points) != design.top_bars + design.bot_bars:
        raise ValueError("Incomplete or duplicate main bar inventory.")
    levels = {}
    for face, n in (("top", design.top_bars), ("bottom", design.bot_bars)):
        spec = validate_bar_rows(rows[face], n, face, design.h_in)
        for i, (count, depth) in enumerate(spec):
            bars = [p for p in points if p["source_face"] == face and p["row"] == i]
            y = (design.h_in / 2 - depth) * (1 if face == "top" else -1)
            if len(bars) != count or any(
                p["face"] != (face if i == 0 else "interior") or not math.isfinite(p["x_in"])
                or not math.isclose(p["y_in"], y, abs_tol=TOL) for p in bars
            ):
                raise ValueError("Main bar positions disagree with the installed layer schedule.")
            levels[face, i] = sorted(bars, key=lambda p: p["x_in"])
    return levels


def _stack(p):
    return p["source_face"], p["x_in"]


def _check_layers(checks, rows, levels, db):
    # A direct match uses the actual upper/lower order in the section. A
    # shorter top inner layer is BELOW its outer row; at the bottom it is ABOVE.
    for face in ("top", "bottom"):
        offsets = rows[face]["offsets_in"]
        if len(offsets) < 2:
            continue
        gap = min(b - a - db for a, b in zip(offsets, offsets[1:]))
        _check(checks, face + "_lap_interlayer_spacing", gap >= 1. - TOL,
               {"minimum_clear_in": gap, "required_in": 1.}, LAYER)
        missing = []
        for i in range(len(offsets) - 1):
            upper, lower = levels[face, i], levels[face, i+1]
            if face == "bottom":
                upper, lower = lower, upper
            below = {_stack(p) for p in lower}
            missing.extend(p["id"] for p in upper if _stack(p) not in below)
        _check(checks, face + "_lap_layer_alignment", not missing,
               {"unmatched_upper_bars": missing,
                "basis": "Each upper axis directly above a lower axis on this face. "
                         "Matching axes share contact side and interval."}, LAYER)


def _orient(p, sx, sy):
    """Move the whole section to the hoop builder's upper-right closure frame."""
    face = p.get("face")
    if sy < 0 and face in ("top", "bottom"):
        face = "top" if face == "bottom" else "bottom"
    return {**p, "x_in": sx * p["x_in"], "y_in": sy * p["y_in"], "face": face}


def _closures(design, points, cover, pitch):
    # Reflect in the member center, including off-center cages and all bars.
    # The same stock hoop can close at any corner. No temporary supports.
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        name = ("top" if sy == 1 else "bottom") + ("_right" if sx == 1 else "_left")
        oriented = [_orient(p, sx, sy) for p in points]
        cage = beam_cage_geometry(design, oriented, cover)
        if cage["passes"] and design.stirrup_legs > 2:
            alt = check_alternate_ties(cage, oriented, sp.rebar_diameter(design.bar_size))
            cage["checks"].append(alt)
            cage["passes"] = alt["passes"]
        if cage["passes"]:
            # Enclose the entire set axially, including the bend radii and tails.
            bounds = [(s[k][2] - s["diameter_in"]/2, s[k][2] + s["diameter_in"]/2)
                      for s in cage["segments"] for k in ("start_in", "end_in")]
            width = max(b for a, b in bounds) - min(a for a, b in bounds)
            cage["axial_extent_in"] = width
            if pitch is None or width > pitch + TOL:
                cage["passes"] = False
                cage["checks"].append({"rule": "hoop_set_axial_envelope", "passes": False,
                                       "width_in": width, "spacing_in": pitch})
        yield name, sx, sy, cage


def _schedules(keys, stagger):
    yield (0,) * len(keys)
    if stagger:
        # Equivalent phase labels are interchangeable. Try alternating lanes
        # and separate faces first, then the remaining distinct partitions.
        first = tuple(i % 2 for i in range(len(keys)))
        faces = tuple(int(face != keys[0][0]) for face, x in keys)
        for phases in dict.fromkeys((first, faces)):
            if any(phases):
                yield phases
        for tail in product((0, 1), repeat=len(keys)-1):
            if any(tail) and (0, *tail) not in (first, faces):
                yield (0, *tail)


def _gap(neighbors, side, phase, db):
    """At each cut, compare adjacent contact envelopes or single bars.

    For separated laps the first partner ends before the second starts.
    Include cuts containing only the main bars as well.
    """
    minimum = None
    for a, b in neighbors:
        x, z = _stack(a), _stack(b)
        left = max(0, side[x])
        right = max(0, -side[z])
        loss = left + right if phase[x] == phase[z] else max(left, right)
        gap = b["x_in"] - a["x_in"] - db * (1 + loss)
        minimum = gap if minimum is None else min(minimum, gap)
    return minimum


def _slab_hits(points, mats, db, aggregate):
    if mats is None:
        return None
    hits = []
    for p in points:
        for name, x, y, md in mats:
            dy = p["y_in"] - y
            gap = math.hypot(0. if x is None else p["x_in"] - x, dy) - (db + md)/2
            required = clear_spacing_25_2_1(max(db, md), aggregate) if x is not None and abs(dy) <= TOL else 0.
            if gap < required - TOL:
                hits.append({"bar": p["id"], "mat": name, "gap_in": gap, "required_in": required})
    return hits


def place_beam_laps(design, rows, lane, *, lap_in, clear_span_in, clear_cover_in, aggregate_in,
                    spacing_in, mats, enclosure_limit_in=None, max_trials=MAX_TRIALS):
    """Return a selected layout or a rejected trial, never a fabricated pass."""
    db = sp.rebar_diameter(design.bar_size)
    limit = clear_spacing_25_2_1(db, aggregate_in)
    out = {"method": METHOD, "splice": "class_b_lap", "stagger_laps": False,
           "additional_transverse_steel_volume_in3": 0., "net_envelope_steel_volume_in3": 0.,
           "bodies": [], "checks": [], "pairs": [], "scope": "Local lap sections on permanent lanes. "
           "End bends and transitions into contact are outside this section check."}
    checks = out["checks"]
    try:
        levels = _rows(design, rows, lane)
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        _check(checks, "beam_lap_main_inventory", None, str(exc), LAYER)
        return _finish(out)
    points = [p for row in levels.values() for p in row]
    _check_layers(checks, rows, levels, db)
    pitch_known = spacing_in is not None and math.isfinite(spacing_in) and spacing_in > 0
    _check(checks, "beam_lap_hoop_spacing",
           None if not pitch_known else enclosure_limit_in is None or spacing_in <= enclosure_limit_in + TOL,
           {"installed_in": spacing_in, "maximum_in": enclosure_limit_in},
           "Installed hoop spacing over the lap; ACI 318-25 18.6.3.3 where applicable")
    web_gap = min(p["y_in"] for p in points if p["source_face"] == "top") - max(
        p["y_in"] for p in points if p["source_face"] == "bottom") - db
    _check(checks, "beam_lap_opposing_faces_clear", web_gap >= 1.-TOL, {"minimum_clear_in": web_gap}, LAYER)
    zone = clear_span_in - 4 * design.h_in
    fits = math.isfinite(lap_in) and 0 < lap_in <= zone + TOL and design.bar_size <= 11
    _check(checks, "beam_lap_length", fits, {"lap_in": lap_in, "zone_in": zone},
           "Class B length and adopted 2h end exclusions")
    if not fits or not pitch_known:
        return _finish(out)
    cages = list(_closures(design, points, clear_cover_in, spacing_in))
    available = {name: (sx, sy, cage) for name, sx, sy, cage in cages if cage["passes"]}
    support = {"legs": design.stirrup_legs, "permanent_outer_bars": [len(levels[f, 0]) for f in ("top", "bottom")],
               "closures": {name: [c for c in cage["checks"] if not c["passes"]] for name, _, _, cage in cages}}
    _check(checks, "beam_lap_permanent_cage", bool(available), support, CAGE)
    # Reserve a full pitch between banks to keep a hoop from straddling
    # different closure orientations. Steel and individual lap lengths stay fixed.
    separate = 2*lap_in + spacing_in <= zone + TOL
    stacks = {}
    for p in points:
        stacks.setdefault(_stack(p), []).append(p)
    keys = sorted(stacks)
    neighbors = [(a, b) for row in levels.values() for a, b in zip(row, row[1:])]
    mates = {(key, sign): [{**p, "id": p["id"] + "_lap", "x_in": p["x_in"] + sign*db}
                           for p in bars] for key, bars in stacks.items() for sign in (-1, 1)}
    mid = (min(k[1] for k in keys) + max(k[1] for k in keys)) / 2
    choices = [(1, -1) if x <= mid else (-1, 1) for face, x in keys]

    @lru_cache(None)
    def conflicts(key, sign, name):
        sx, sy, cage = available[name]
        test = check_lap_cage(cage, [_orient(p, sx, sy) for p in mates[key, sign]],
                              db, design.b_in, design.h_in, clear_cover_in)
        return (int(test["passes"] is not True), len(test["outside_hoop"]) + len(test["cover_violations"]),
                len(test["collisions"]))

    @lru_cache(None)
    def cover_and_mat(key, sign):
        bars = mates[key, sign]
        bad = sum(min(design.b_in/2-abs(p["x_in"]), design.h_in/2-abs(p["y_in"]))
                  < clear_cover_in + db/2 - TOL for p in bars)
        return bad + len(_slab_hits(bars, mats, db, aggregate_in) or [])

    def trial(phase, side):
        gap = _gap(neighbors, side, phase, db)
        bad = sum(cover_and_mat(k, side[k]) for k in keys)
        corners = []
        issues = [0, 0, 0]
        for bank in range(max(phase.values()) + 1):
            group = [k for k in keys if phase[k] == bank]
            def cost(name):
                return tuple(map(sum, zip(*(conflicts(k, side[k], name) for k in group))))
            best = min(available, key=cost, default=None)
            corners.append(best)
            if best is not None:
                issues = [a+b for a, b in zip(issues, cost(best))]
        return (int(gap is not None and gap < limit-TOL), bad, *issues), corners, gap

    best = None
    n = 0
    truncated = False
    # A centered bank is preferable. Allow a stagger only for geometric benefit.
    for banks in _schedules(keys, separate):
        phase = dict(zip(keys, banks))
        for signs in product(*choices):
            if n >= max_trials:
                truncated = True
                break
            n += 1
            side = dict(zip(keys, signs))
            score, corners, gap = trial(phase, side)
            if best is None or score < best[0]:
                best = score, corners, gap, phase, side
            if not any(score):
                break
        if truncated or not any(best[0]):
            break
    out["search"] = {"trials": n, "truncated": truncated, "stagger_allowed": separate,
                     "stagger_reserve_in": spacing_in, "station_basis": "Clear span from first joint face"}
    if truncated or best is None:
        _check(checks, "beam_lap_search_complete", None, out["search"], CAGE)
        return _finish(out)

    score, corners, gap, phase, side = best
    span = lap_in if len(corners) == 1 else 2*lap_in + spacing_in
    start = (clear_span_in - span)/2
    out.update(stagger_laps=len(corners) == 2, proposed_interval_in=[start, start + span])
    _check(checks, "lap_group_clear_spacing", gap is None or gap >= limit-TOL,
           {"minimum_clear_in": gap, "required_in": limit, "lap_in": lap_in, "zone_in": zone}, HORIZONTAL)
    bars = list(points)
    for i, name in enumerate(corners):
        z = start + i*(lap_in + (spacing_in or 0.))
        partners = []
        for key in keys:
            if phase[key] != i:
                continue
            for p, q in zip(stacks[key], mates[key, side[key]]):
                out["pairs"].append({"main_id": p["id"], "partner_id": q["id"], "face": key[0],
                                     "row": p["row"], "main_x_in": key[1], "partner_x_in": q["x_in"],
                                     "y_in": p["y_in"], "z_interval_in": [z, z + lap_in], "closure": name})
                partners.append(q)
        bars.extend(partners)
        if name is None:
            _check(checks, f"lap_bank_{i}_hoop_clearance", None, "No verified supporting hoop.", CAGE)
        else:
            sx, sy, cage = available[name]
            fit = check_lap_cage(cage, [_orient(q, sx, sy) for q in partners],
                                 db, design.b_in, design.h_in, clear_cover_in)
            _check(checks, f"lap_bank_{i}_hoop_clearance", fit["passes"], dict(fit, closure=name), CAGE)
    cover = min(min(design.b_in/2-abs(p["x_in"]), design.h_in/2-abs(p["y_in"])) for p in bars) - db/2
    _check(checks, "beam_lap_bar_cover", cover >= clear_cover_in - TOL,
           {"provided_in": cover, "required_in": clear_cover_in}, "Installed beam cover")
    hits = _slab_hits(bars, mats, db, aggregate_in)
    _check(checks, "beam_lap_slab_clearance", None if hits is None else not hits,
           {"collisions": hits}, "Installed mat clearance and 25.2.1 for coplanar parallel runs")
    return _finish(out)
