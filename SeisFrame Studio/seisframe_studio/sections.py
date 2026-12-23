"""Cross sections of a building's members, laid out for drawing.

The layout is the structural code's own; nothing is placed by a rule of this module:

  columns   Design/SMRF_Cage_Layout.column_cage: the bars of each face on the bar grid, the hoop, and the crossties the
            hoop legs of the design stand for.
  beams     the bars of a row lie as Design/Design_Figures draws them (face_bar_positions_in between the hoop corners).
            How many bars a row takes and how deep it lies is settled at the joints, where the crossing beams, the column
            bars and the slab bars meet (Model/Member_Bar_Layers), so it is read, not worked out again: from the saved
            record of an accepted design, or from ``sections.json``, which a build writes from the installed design.
  no rows   a section being typed, and an edited or typed building built before sections.json existed, has no settled
            rows: it takes the bars per row that its column cages let through and the least depth the rule allows, and
            its layout says so (``rows_from`` = "rule").

Hoop legs of a beam in two rows: the crossties hold bars of the outer row where that row has enough of them. Where the
design counts more legs than that (its hoop table lists all bars of a face side by side), they are drawn at the
positions of that table; ``holds`` says what each one meets ("outer", "inner" row bars, or None) and ``notes`` says it in
words.

Inches throughout, from the lower left corner of the section. For a column h lies along X and b along Y
(Design/SMRF_Cage_Geometry.column_bars_plan). Only read by the page; no value here reaches a model or a prediction.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

from . import paths

FILE = "sections.json"
SCHEMA = "seisframe_studio_sections_v1"
TOL = 1e-6
KINDS = {"sfrs_column": "column", "gravity_column": "column", "sfrs_beam": "beam", "gravity_beam": "beam"}


def _rules():
    """The structural code's geometry modules (they load no model and hold no building)."""
    paths.use_structure()
    import Structure_Parameters as sp
    from Design import SMRF_Cage_Geometry as geometry
    from Design import SMRF_Cage_Layout as layout
    return sp, layout, geometry


def _legs(design):
    legs = design.get("stirrup_legs_by_direction") or design["stirrup_legs"]
    if isinstance(legs, (list, tuple)):
        legs = {"across_b_face": legs[0], "across_h_face": legs[1]}
    return {k: int(v) for k, v in legs.items()} if isinstance(legs, dict) else int(legs)


def _inner(face):
    """Positions of the supported bars between the corners of a face: where its crossties are."""
    return [x for x, held in list(zip(face["positions_in"], face["supported"]))[1:-1] if held]


def _plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def _hoop(sp, geometry, design, x0, y0, x1, y1):
    hook = geometry.hook_geometry(design["stirrup_bar_size"], "seismic_135")
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "d": hook["db_in"], "bend_in": hook["inside_bend_diameter_in"] / 2.0,
            "tail_in": hook["extension_in"]}


def _tie(geometry, design, along, a, b, index):
    """A crosstie from bar ``a`` to bar ``b`` (x, y), its 90-degree end alternated as in SMRF_Cage_Geometry.tie_set."""
    ends = ("seismic_135", "crosstie_90") if index % 2 == 0 else ("crosstie_90", "seismic_135")
    return {"along": along, "from": list(a), "to": list(b), "holds": "outer", "d": geometry.bar_diameter(design["stirrup_bar_size"]),
            "hooks": [{"turn": 135 if kind == "seismic_135" else 90,
                       "tail_in": geometry.hook_geometry(design["stirrup_bar_size"], kind)["extension_in"]} for kind in ends]}


def column(design):
    """The layout of a column section from its design fields (b_in, h_in, bar_size, top_bars, ...)."""
    sp, layout, geometry = _rules()
    b, h = float(design["b_in"]), float(design["h_in"])
    d, t = sp.rebar_diameter(int(design["bar_size"])), sp.rebar_diameter(int(design["stirrup_bar_size"]))
    top, bottom, side = (int(design[k]) for k in ("top_bars", "bot_bars", "side_bars"))
    cover = sp.COL_CLEAR_COVER_IN
    cage = layout.column_cage(b, h, cover, t, d, top, side, legs=_legs(design))
    xs, ys = cage["faces"]["b_face"], cage["faces"]["h_face"]
    below = xs if bottom == top else layout.face_bar_positions(b, cover, t, d, bottom)
    bars = [[x, ys[-1]] for x in xs] + [[x, ys[0]] for x in below] + [[x, y] for y in ys[1:-1] for x in (xs[0], xs[-1])]
    inset = sp.hoop_clear_cover_from_centroid_in(xs[0], t, d)
    ties, notes = [], []
    if cage["arrangement"]:
        for x in _inner(cage["arrangement"]["b_face"]):
            ties.append(_tie(geometry, design, "h", (x, ys[-1]), (x, ys[0]), len(ties)))
        for y in _inner(cage["arrangement"]["h_face"]):
            ties.append(_tie(geometry, design, "b", (xs[-1], y), (xs[0], y), len(ties)))
    else:
        for name, face in (("across_b_face", "b"), ("across_h_face", "h")):
            legs, low, high = cage["legs"][name], cage["legs_min"][name], cage["legs_max"][name]
            if legs > high:
                notes.append(f"{legs} hoop legs across the {face} face need {legs} bars on that face; it has {high}. Crossties are not drawn.")
            elif legs < low:
                notes.append(f"The bars of the {face} face need at least {low} hoop legs; {legs} given. Crossties are not drawn.")
    if bottom != top:
        notes.append("Top and bottom bar counts differ; the crossties follow the top bars.")
    return {"kind": "column", "b": b, "h": h, "slab": None, "hoop": _hoop(sp, geometry, design, inset, inset, b - inset, h - inset),
            "bars": bars, "bar_d": d, "ties": ties, "cover_in": inset, "rows": None, "rows_from": None, "notes": notes}


def rows_by_rule(design, columns):
    """Bars per row and least row depths of a beam that passes ``columns`` (their design fields): the lanes the column
    cages leave (SMRF_Cage_Geometry.column_cage_admits_beam_bars, the smaller of the two directions) and one layer pitch
    between rows. The joints can only push a row deeper."""
    sp, _layout, geometry = _rules()
    d, t = sp.rebar_diameter(int(design["bar_size"])), sp.rebar_diameter(int(design["stirrup_bar_size"]))
    counts = {"top": int(design["top_bars"]), "bottom": int(design["bot_bars"])}
    lanes = None
    for c in columns:
        fit = geometry.column_cage_admits_beam_bars(
            float(c["b_in"]), float(c["h_in"]), sp.COL_CLEAR_COVER_IN, sp.rebar_diameter(int(c["stirrup_bar_size"])),
            sp.rebar_diameter(int(c["bar_size"])), int(c["top_bars"]), int(c["side_bars"]), float(design["b_in"]),
            sp.BEAM_CLEAR_COVER_IN, t, d, max(counts.values()), sp.AGGREGATE_MAX_SIZE_IN)["bars_per_layer"]
        lanes = min([v for v in (lanes, fit["x"], fit["y"]) if v is not None])
    first = sp.first_bar_offset_in(sp.BEAM_CLEAR_COVER_IN, t, d)
    pitch = sp.snap_up_to_grid(d + max(sp.BEAM_BAR_STACKING_INTERLAYER_CLEAR_MIN_IN, d))
    rows = {}
    for face, count in counts.items():
        per = sp._split_into_layers(count, lanes, sp.BEAM_BAR_MAX_LAYERS)
        rows[face] = {"per_layer": per, "offsets_in": [first + k * pitch for k in range(len(per))]}
    return rows


def beam(design, rows, rows_from, slab_in=None, sides=("left", "right")):
    """The layout of a beam section with its bars in ``rows`` ({"top" | "bottom": {"per_layer", "offsets_in"}})."""
    sp, layout, geometry = _rules()
    b, h = float(design["b_in"]), float(design["h_in"])
    d, t = sp.rebar_diameter(int(design["bar_size"])), sp.rebar_diameter(int(design["stirrup_bar_size"]))
    cover, legs = sp.BEAM_CLEAR_COVER_IN, _legs(design)
    first = sp.first_bar_offset_in(cover, t, d)
    if b <= 2.0 * first:
        raise ValueError(f"a width of {b:g} in is too narrow for the cover, the hoop and two bars")
    bars, level = [], {"top": [], "bottom": []}
    for face in ("top", "bottom"):
        for count, offset in zip(rows[face]["per_layer"], rows[face]["offsets_in"]):
            y = h - offset if face == "top" else offset
            level[face].append(y)
            bars += [[x, y] for x in sp.face_bar_positions_in(b, first, int(count))]
    if min(level["top"]) - max(level["bottom"]) < d:
        raise ValueError(f"a depth of {h:g} in is too small for these rows of bars")
    inset = first - sp.hoop_clear_cover_from_centroid_in(first, t, d)
    y_top, y_bottom = level["top"][0], level["bottom"][0]
    hoop = _hoop(sp, geometry, design, first - inset, y_bottom - inset, b - first + inset, y_top + inset)
    outer = [int(rows[face]["per_layer"][0]) for face in ("top", "bottom")]
    everything = [int(design["top_bars"]), int(design["bot_bars"])]
    notes, cage, by_table = [], None, False
    if min(outer) >= 2:
        cage = layout.beam_cage(b, cover, t, d, *outer, legs=legs)["arrangement"]
    if cage is None and outer != everything:
        cage, by_table = layout.beam_cage(b, cover, t, d, *everything, legs=legs)["arrangement"], True
    ties = []

    def meets(x_tie, rows_y):
        return any(abs(x - x_tie) < d / 2.0 and y in rows_y for x, y in bars)

    if cage:
        for x_top, x_bottom in zip(_inner(cage["top"]), _inner(cage["bottom"])):
            tie = _tie(geometry, design, "h", (x_top, y_top), (x_bottom, y_bottom), len(ties))
            if not (meets(x_top, [y_top]) and meets(x_bottom, [y_bottom])):
                tie["holds"] = "inner" if meets(x_top, level["top"]) and meets(x_bottom, level["bottom"]) else None
            ties.append(tie)
    else:
        limits = layout.beam_cage(b, cover, t, d, *everything, legs=legs)
        if legs > limits["legs_max"]:
            notes.append(f"{legs} hoop legs need {legs} bars on each face; this section has {limits['legs_max']}. Crossties are not drawn.")
        else:
            notes.append(f"These bars need at least {limits['legs_min']} hoop legs; {legs} given. Crossties are not drawn.")
    loose, inner = (sum(t["holds"] == state for t in ties) for state in (None, "inner"))
    if loose:
        notes.append(f"{_plural(loose, 'crosstie')} (dashed) {'meets' if loose == 1 else 'meet'} no bar: the design counted its hoop legs with "
                     f"all {max(everything)} bars of a face side by side, and the bars run in {_plural(len(level['top']), 'row')}.")
    if inner:
        notes.append(f"{_plural(inner, 'crosstie')} {'meets' if inner == 1 else 'meet'} only bars of the second row: the outer row has none in "
                     f"{'its' if inner == 1 else 'their'} place.")
    if int(design.get("side_bars") or 0):
        notes.append("Side bars of a beam are not drawn: the design code does not say where they lie.")
    if min(outer) < 2:
        notes.append("One bar per row: the hoop corners hold no bar.")
    return {"kind": "beam", "b": b, "h": h, "slab": None if not slab_in else {"t": float(slab_in), "sides": list(sides)},
            "hoop": hoop, "bars": bars, "bar_d": d, "ties": ties, "cover_in": first - inset,
            "rows": {face: {"per_layer": [int(n) for n in rows[face]["per_layer"]],
                            "offsets_in": [float(v) for v in rows[face]["offsets_in"]]} for face in ("top", "bottom")},
            "rows_from": rows_from, "legs_by_table": by_table, "notes": notes}


def typed(body):
    """The layout of one section being typed: {"kind", "design", "columns", "slab_in", "sides"}. A section that cannot be
    laid out gives {"error": why}."""
    try:
        design = body["design"]
        for field in ("b_in", "h_in"):
            if not (math.isfinite(float(design[field])) and 4.0 <= float(design[field]) <= 120.0):
                raise ValueError(f"{field[0]} must be between 4 and 120 in to be drawn")
        if max(int(design[k]) for k in ("top_bars", "bot_bars", "side_bars")) > 40:
            raise ValueError("more than 40 bars on a face are not drawn")
        if body["kind"] == "column":
            return column(design)
        return beam(design, rows_by_rule(design, body.get("columns") or []), "rule", body.get("slab_in"),
                    body.get("sides") or ("left", "right"))
    except (ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError) as error:
        return {"error": str(error) if isinstance(error, ValueError) else f"incomplete section ({error})"}


# ---- the bar rows of a building ------------------------------------------------------------------------------------
def write(folder):
    """Writes ``sections.json``: the slab thickness and the settled bar rows of the design installed in THIS process. Call
    it from the worker that built the design, before the process ends. It is for drawing only, so a failure is written
    down and does not lose the build."""
    value = {"schema": SCHEMA, "slab_in": None, "rows": None, "reason": None}
    try:
        import Structure_Parameters as sp
        from Model import Member_Bar_Layers as bar_layers
        value["slab_in"] = None if sp.SLAB_THICKNESS_IN is None else float(sp.SLAB_THICKNESS_IN)
        value["rows"] = {gid: {face: {k: rows[face][k] for k in ("per_layer", "offsets_in")} for face in ("top", "bottom")}
                         for gid, rows in bar_layers.arrangement().items() if gid != "_basis"}
    except Exception as error:
        value["reason"] = f"{type(error).__name__}: {error}"
    (Path(folder) / FILE).write_text(json.dumps(value, indent=1), encoding="utf-8")


def read_record(record):
    """Slab thickness and bar rows of an accepted design's saved record (about 2 s: the record is read whole)."""
    with gzip.open(record, "rt", encoding="utf-8") as stream:
        saved = json.load(stream)
    groups = (saved.get("bar_layers") or {}).get("groups") or {}
    return {"slab_in": (saved.get("slab") or {}).get("thickness_in"),
            "rows": {gid: {face: {k: rows[face][k] for k in ("per_layer", "offsets_in")} for face in ("top", "bottom")}
                     for gid, rows in groups.items()}}


def member_keys(design, ties):
    """For every member of a built design (in its own order) the key of its section: the design tie for a column, the
    design group for a beam (band, direction, edge or interior line)."""
    a, geometry = design.arrays, design.meta["geometry"]
    last = {"x": int(geometry["NUM_BAY_Y"]), "y": int(geometry["NUM_BAY_X"])}
    band_of = {story: row["band"] for row in ties for story in row["stories"]}
    keys = []
    for kind, system, level, i, j in zip(a["member_type"], a["member_system"], a["member_level"], a["member_grid_i"], a["member_grid_j"]):
        band = band_of[int(level)]
        if int(kind) == 0:
            keys.append(f"{band}__{'sfrs' if int(system) == 0 else 'gravity'}_column")
            continue
        axis = "x" if int(kind) == 1 else "y"
        line = int(j) if axis == "x" else int(i)
        keys.append(f"{band}__beam_{axis}__{'edge' if line in (0, last[axis]) else 'interior'}")
    return keys


def of_building(design, ties, rows, slab_in, reason=None):
    """Every section of a built design: {"slab_in", "sections": [...], "member_section": [index per member]}."""
    keys = member_keys(design, ties)
    by_tie = {row["tie"]: row for row in ties}
    system_of, count = {}, {}
    for key, system in zip(keys, design.arrays["member_system"]):
        system_of.setdefault(key, "frame" if int(system) == 0 else "gravity")
        count[key] = count.get(key, 0) + 1
    out = []
    for key in sorted(count):
        band, rest = key.split("__", 1)
        frame = system_of[key] == "frame"
        kind = "column" if rest.endswith("_column") else "beam"
        tie = by_tie[f"{band}__{'sfrs' if frame else 'gravity'}_{kind}"]
        entry = {"key": key, "tie": tie["tie"], "band": band, "stories": tie["stories"], "system": system_of[key], "kind": kind,
                 "axis": None if kind == "column" else rest.split("_")[1], "members": count[key], "design": tie["design"]}
        try:
            if kind == "column":
                entry["layout"] = column(tie["design"])
            else:
                saved = (rows or {}).get(key)
                columns = [by_tie[f"{band}__{s}_column"]["design"] for s in (("sfrs",) if frame else ("sfrs", "gravity")) if f"{band}__{s}_column" in by_tie]
                entry["layout"] = beam(tie["design"], saved or rows_by_rule(tie["design"], columns), "saved" if saved else "rule", slab_in,
                                       ("right",) if key.endswith("__edge") else ("left", "right"))
        except ValueError as error:
            entry["layout"] = {"error": str(error)}
        out.append(entry)
    index = {entry["key"]: n for n, entry in enumerate(out)}
    return {"slab_in": slab_in, "sections": out, "member_section": [index[k] for k in keys], "rows_reason": reason}
