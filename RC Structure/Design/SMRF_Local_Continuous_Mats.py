"""Bounded straight-run placement for the opt-in conventional 2025 slab.

All runs span the full building and use the existing perimeter hooks. Lines
are common to all stories. First try a nominal grid, adding continuous bars
only at underfilled column lines. If the grid cannot clear all cages and
hook lanes, redistribute whole parallel runs with pitch no greater than the
strip design's pitch. No jogs, short cut bars, or assumed splices.

A layout that names the staggered beam laps (ACI_Edition.LAP_ROOM, 2026-12-21)
also keeps runs out of the lanes of the lap partners in every parallel beam.

This is a placement screen. Hook development, installed integrity, strength,
and any required independent detailing checks remain separate gates.
"""
from __future__ import annotations

import math
from itertools import combinations

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design.SMRF_Roof_Anchorage import head_product
from Design.SMRF_Slab_Integrity import _cage_interval

TOL = 1.e-8


def _corridors(mat, floors, inventories, beam_lanes, lap_room=False):
    """Project swept column bars, roof heads and intersecting beam lanes.

    A bottom pair common to the narrowest cage on a line also passes through
    each wider cage. The floor check still counts and develops individual bars.
    """
    axis, db = mat["runs_along"], mat["db_in"]
    blocked, through = set(), {}
    for joint, core, bars in inventories:
        center = joint["grid_j"] * sp.BAY_Y if axis == "x" else joint["grid_i"] * sp.BAY_X
        if mat["mat"].endswith("bottom"):
            left, right = _cage_interval(joint, axis, db)
            lo, hi = through.get(center, (-math.inf, math.inf))
            through[center] = max(lo, center + left), min(hi, center + right)
        half = (core.b_in if axis == "x" else core.h_in) / 2
        head = (head_product(core.bar_size, sp.FY_KSI, sp.REINFORCEMENT_SPECIFICATION)
                if joint["above"] is None and not sp.ROOF_COLUMN_EXTENSION else {})
        for item in bars:
            *plan, col_db = item
            if head.get("status") == "pass":
                col_db = max(col_db, head["diameter_in"])
            x0, y0, x1, y1 = plan if len(plan) == 4 else (*plan, *plan)
            a, b = (y0, y1) if axis == "x" else (x0, x1)
            radius = (db + col_db) / 2
            blocked.add((center + min(a, b) - half - radius, center + max(a, b) - half + radius))
        members = joint["beams"][axis]
        for member in members if lap_room else ():
            from Design.SMRF_Staggered_Laps import reserved_slab_lanes
            lane = beam_lanes[member.group_id]
            if lane.get("status") != "pass" or not lane.get("coordinates"):
                raise ValueError("A parallel beam has no verified lane inventory.")
            blocked.update((center + a, center + b) for a, b in reserved_slab_lanes(
                member.design, lane["coordinates"], mat["centroid_from_top_in"], db, sp.AGGREGATE_MAX_SIZE_IN))
        if len(members) == 2 and not (joint.get("mixed") or {}).get(axis, False):
            continue
        layer = floors[str(joint["level"])]["layers"][mat["mat"]]
        high = -mat["centroid_from_top_in"]
        low = high - layer["hook_radius_in"] - layer["hook_extension_in"]
        for member in members:
            lane = beam_lanes[member.group_id]
            if lane.get("status") != "pass" or not lane.get("coordinates"):
                raise ValueError("An intersecting parallel beam has no verified lane inventory.")
            radius = (db + sp.rebar_diameter(member.design.bar_size)) / 2
            for pt in lane["coordinates"]:
                if low - radius + TOL < pt["y_in"] - member.design.h_in / 2 < high + radius - TOL:
                    x = center + pt["x_in"]
                    blocked.add((x - radius, x + radius))
    return blocked, [through[x] for x in sorted(through)]


def _redistribute(allowed, first, last, min_gap, pitch):
    """Shortest path along the transverse grid, in integer grid steps.

    Keep as many nominal gaps as possible for equal quantities. No step can
    exceed the original pitch or move a bar off the placement grid.
    """
    paths = {}
    for x in sorted(allowed):
        if x <= first:
            paths[x] = (1, 0, 0, None)
            continue
        best = None
        for y in range(x - pitch, x - min_gap + 1):
            if y not in paths:
                continue
            count, changes, penalty, _ = paths[y]
            reduction = pitch - (x - y)
            score = (count + 1, changes + int(reduction > 0), penalty + reduction**2, y)
            if best is None or score < best:
                best = score
        if best is not None:
            paths[x] = best
    end = min((x for x in paths if x >= last), key=paths.get, default=None)
    series = []
    while end is not None:
        series.append(end)
        end = paths[end][-1]
    return series[::-1]


def _supplement(base, allowed, corridors, min_gap):
    """Add the missing one or two runs at each column line.

    Retain the existing grid. Prefer the largest separation from adjacent
    bars, then a well-centered pair. This is a bounded search at each line.
    """
    runs = list(base)
    extras = []
    for lo, hi in corridors:
        inside = [v for v in runs if lo <= v <= hi]
        need = 2 - len(inside)
        if need <= 0:
            continue
        nearby = [v for v in runs if lo - 2*min_gap <= v <= hi + 2*min_gap]
        candidates = [v for v in range(lo, hi + 1)
                      if v in allowed and all(abs(v - b) >= min_gap for b in nearby)]
        best = None
        for pair in combinations(candidates, need):
            gap = min([abs(v - b) for v in pair for b in nearby] +
                      ([pair[1] - pair[0]] if need == 2 else []), default=2*min_gap)
            if gap >= min_gap:
                key = (-gap, abs(sum(pair) + sum(inside) - (lo + hi)), pair)
                if best is None or key < best:
                    best = key
        if best is None:
            return None
        extras.extend(best[-1])
        runs.extend(best[-1])
    return sorted(runs), set(extras)


def _arrange(mat, layer, floors, inventories, beam_lanes, lap_room=False):
    grid = sp.BAR_POSITION_GRID_IN or .5
    db, nominal = mat["db_in"], layer["spacing_in"]
    required = max(db + layer["minimum_clear_spacing_in"], min(6*db, nominal))
    pitch = math.floor(nominal/grid + TOL)
    min_gap = math.ceil(required/grid - TOL)
    if pitch < min_gap or min_gap <= 0:
        raise ValueError("Grid cannot maintain minimum bar and hook spacing.")
    limits = [f["layers"][mat["mat"]]["transverse_interval_in"] for f in floors.values()]
    left = math.ceil(max(a for a, _ in limits)/grid - TOL)
    right = math.floor(min(b for _, b in limits)/grid + TOL)
    # No uncapped gaps near the two outside edges of the usable mat strip.
    first = math.floor((min(a for a, _ in limits) + nominal/2)/grid + TOL)
    last = math.ceil((max(b for _, b in limits) - nominal/2)/grid - TOL)
    allowed = set(range(left, right + 1))
    blocked, through = _corridors(mat, floors, inventories, beam_lanes, lap_room)
    for lo, hi in blocked:
        allowed.difference_update(range(math.floor(lo/grid + TOL) + 1, math.ceil(hi/grid - TOL)))
    apertures = [(math.ceil(a/grid - TOL), math.floor(b/grid + TOL)) for a, b in through]
    # Check every global phase before selecting the lightest supplemented grid.
    best = None
    for phase in range(pitch):
        start = left + (phase - left) % pitch
        base = list(range(start, right + 1, pitch))
        if not base or not allowed.issuperset(base):
            continue
        placed = _supplement(base, allowed, apertures, min_gap)
        if placed is None:
            continue
        runs, extras = placed
        if runs[0] > first or runs[-1] < last:
            continue
        key = (len(runs), len(extras), abs(runs[0] + runs[-1] - left - right), phase)
        if best is None or key < best[0]:
            best = key, runs, extras
    if best is not None:
        (_, _, _, phase), runs, extras = best
        mode = "uniform_base"
    else:
        base = _redistribute(allowed, first, last, min_gap, pitch)
        placed = _supplement(base, allowed, apertures, min_gap) if base else None
        if not placed:
            raise ValueError("No screened grid and supplemental pair fit the available lanes.")
        runs, extras = placed
        phase, mode = base[0] % pitch, "redistributed_base"
    gaps = [(b-a)*grid for a, b in zip(runs, runs[1:])]
    if not gaps or min(gaps) < required - TOL or max(gaps) > nominal + TOL:
        raise ValueError("Combined runs exceed the permitted spacing envelope.")
    return [v*grid for v in runs], dict(
        phase_in=phase*grid, phase_rule="columns_and_swept_parallel_lanes",
        base_pattern=mode, supplemental_indices=[i for i, v in enumerate(runs) if v in extras],
        minimum_spacing_in=min(gaps), maximum_spacing_in=max(gaps),
        required_minimum_spacing_in=required, phase_trials=pitch)


def place_layers(result, layout, inventories, beam_lanes, mats):
    """Populate a deterministic integer bar inventory for the full building."""
    result.update(method="local_continuous_v1", phase_basis=(
        "Straight full-length lines common to all floors. Phase is the reference "
        "of the base grid. Actual combined coordinates govern each bar."))
    for mat in mats:
        name = mat["mat"]
        layer = layout["layers"][name]
        data = dict(placement_policy=layout["placement_policy"], bar_size=layer["bar_size"],
                    spacing_in=layer["spacing_in"], status="pass")
        try:
            positions, evidence = _arrange(mat, layer, result["floors"], inventories, beam_lanes, bool(layout.get(aci.LAP_ROOM)))
            data.update(evidence)
        except ValueError as exc:
            positions = []
            data.update(status="fail", reason=str(exc), phase_in=None, phase_rule=None,
                        supplemental_indices=[], minimum_spacing_in=None, maximum_spacing_in=None)
        result["layers"][name] = {**mat, **data}
        for floor in result["floors"].values():
            floor["layers"][name].update(global_transverse_coordinates_in=list(positions), **data)
    result["status"] = "pass" if (all(v["status"] == "pass" for v in result["layers"].values()) and
                                  all(mat["hook_tail_fits"] for f in result["floors"].values()
                                      for mat in f["layers"].values())) else "fail"
