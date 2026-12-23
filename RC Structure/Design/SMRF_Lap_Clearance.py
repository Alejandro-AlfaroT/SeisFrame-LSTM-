"""Transverse clearance of straight contact-lap partners in an actual beam cage."""
from __future__ import annotations

import math

from Design import SMRF_Transition_Physical as ph

_ALTERNATING = ("crosstie_", "supplemental_face_")


def _projected_gap(x, y, radius, tube):
    """Signed clearance to a longitudinal cylinder spanning the whole tie set."""
    ax, ay, _ = tube["start_in"]
    bx, by, _ = tube["end_in"]
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    t = min(1., max(0., ((x - ax) * dx + (y - ay) * dy) / length_sq)) if length_sq else 0.
    # The chord envelope already includes the radial allowance for bends.
    # Winding pitch uncertainty is axial only, as in segment_cylinder_clearance.
    tube_radius = tube["diameter_in"] / 2 - tube.get("vertical_chord_enclosure_in", 0.)
    return math.hypot(x - ax - t * dx, y - ay - t * dy) - radius - tube_radius


def check_alternate_ties(cage, points, db):
    """Check permanent bars against the opposite 135/90 tie orientation.

    The nominal set was checked in rectangular_cage_geometry. Reflection
    moves a hook's owner to the bar at the opposite end of the same tie.
    Both coordinates and the mirror center are in the oriented member frame.
    """
    result = {"rule": "alternate_crossties_clear_main_bars", "passes": False, "collisions": []}
    if not cage or not cage.get("segments") or not points or not math.isfinite(db) or db <= 0.:
        return {**result, "reason": "Missing main bar or cage geometry."}
    if not any(s["id"].startswith(_ALTERNATING) for s in cage["segments"]):
        return {**result, "passes": True}
    center = cage["alternation_center_in"]
    bars = {p["id"]: (p["x_in"], p["y_in"]) for p in points}
    if len(bars) != len(points) or not all(math.isfinite(v) for xy in bars.values() for v in xy):
        return {**result, "reason": "Invalid permanent bar inventory."}
    reflected = {}
    hits = {}
    for tube in ph._positioned_cage_segments(cage, 0., 1):
        if not tube["id"].startswith(_ALTERNATING):
            continue
        axis = 1 if "_y" in tube["id"] else 0
        owners = set()
        for owner in tube["owners"]:
            if owner not in bars:
                return {**result, "reason": "Missing tie owner.", "owner": owner}
            if (axis, owner) not in reflected:
                target = list(bars[owner])
                target[axis] = 2 * center[axis] - target[axis]
                matches = [key for key, xy in bars.items() if math.dist(xy, target) <= ph.TOL]
                if len(matches) != 1:
                    return {**result, "reason": "No unique reflected tie owner.", "owner": owner}
                reflected[axis, owner] = matches[0]
            owners.add(reflected[axis, owner])
        for name, (x, y) in bars.items():
            if name in owners:
                continue
            gap = _projected_gap(x, y, db / 2, tube)
            key = (name, tube["id"])
            if gap < -ph.TOL and gap < hits.get(key, 0.):
                hits[key] = gap
    result["collisions"] = [{"bar": bar, "segment": segment, "tie_parity": 1, "clearance_in": gap}
                            for (bar, segment), gap in hits.items()]
    result["passes"] = not hits
    return result


def check_lap_cage(cage, partners, db, b_in, h_in, clear_cover_in):
    """Check additional bars in member-centered inches, without changing the cage.

    The incoming beam_cage_geometry verifies the main bars and owns the
    stirrup legs. No temporary lap partner is credited as a leg support.
    Each partner must fit both crosstie orientations at any lap station.
    Longitudinal bar-to-bar spacing and lap lengths are checked separately.
    """
    result = {"passes": None, "reason": None, "collisions": [], "outside_hoop": [],
              "cover_violations": [], "minimum_cover_in": None, "minimum_clearance_in": None}
    if not isinstance(cage, dict) or cage.get("passes") is not True:
        if isinstance(cage, dict) and cage.get("passes") is False:
            result.update(passes=False, reason="Main bar cage failed.",
                          cage_failures=[c["rule"] for c in cage.get("checks", []) if c.get("passes") is False])
        else:
            result["reason"] = "Missing main bar cage verification."
        return result
    try:
        partners = list(partners)
        if not partners or not all(math.isfinite(v) and v > 0 for v in (b_in, h_in, db)):
            raise ValueError
        if not math.isfinite(clear_cover_in) or clear_cover_in < 0:
            raise ValueError
        cx, cy = cage["alternation_center_in"]
        width, depth = cage["core_outside_dimensions_in"]
        ri = cage["inside_bend_radius_in"]
        segments = cage["segments"]
        # Do not certify a filtered export that dropped closure or tie pieces.
        if not math.isclose(sum(s["cut_length_upper_in"] for s in segments),
                            cage["total_length_in"], rel_tol=0., abs_tol=ph.TOL):
            raise ValueError
        ring = next(s for s in segments if s["id"] == "perimeter_wound_body")
        dt = ring["diameter_in"] - 2 * ring["chord_enclosure_allowance_in"]
        # Quarter-circle centers relative to the actual (possibly offset) hoop.
        rx, ry = width / 2 - dt - ri, depth / 2 - dt - ri
        if not all(math.isfinite(v) and v > 0 for v in (dt, ri, rx, ry)) or not all(map(math.isfinite, (cx, cy))):
            raise ValueError
        if any(not isinstance(p["id"], (str, int)) or not math.isfinite(p["x_in"])
               or not math.isfinite(p["y_in"]) for p in partners):
            raise ValueError
        for tube in segments:
            if not isinstance(tube["id"], str) or len(tube["start_in"]) != 3 or len(tube["end_in"]) != 3:
                raise ValueError
            if not all(map(math.isfinite, (*tube["start_in"], *tube["end_in"], tube["diameter_in"]))):
                raise ValueError
            if not 0 <= tube.get("vertical_chord_enclosure_in", 0.) < tube["diameter_in"] / 2:
                raise ValueError
        # _positioned_cage_segments reflects the alternating ties only.
        # Keep the winding and closure at their declared position.
        tubes = [(0, s) for s in segments]
        if any(s["id"].startswith(_ALTERNATING) for s in segments):
            tubes.extend((1, s) for s in ph._positioned_cage_segments(cage, 0., 1)
                         if s["id"].startswith(_ALTERNATING))
    except (KeyError, TypeError, ValueError, StopIteration, IndexError):
        result["reason"] = "Incomplete or invalid beam cage or lap geometry."
        return result

    minimum_cover = minimum_gap = math.inf
    hits = {}
    for p in partners:
        x, y = p["x_in"], p["y_in"]
        cover = min(b_in / 2 - abs(x), h_in / 2 - abs(y)) - db / 2
        minimum_cover = min(minimum_cover, cover)
        if cover < clear_cover_in - ph.TOL:
            result["cover_violations"].append({"bar": p["id"], "provided_in": cover, "required_in": clear_cover_in})
        qx, qy = abs(x - cx) - rx, abs(y - cy) - ry
        signed = math.hypot(max(qx, 0.), max(qy, 0.)) + min(max(qx, qy), 0.) - ri
        if signed + db / 2 > ph.TOL:
            result["outside_hoop"].append(p["id"])
        for parity, tube in tubes:
            gap = _projected_gap(x, y, db / 2, tube)
            minimum_gap = min(minimum_gap, gap)
            key = (p["id"], tube["id"], parity)
            if gap < -ph.TOL and gap < hits.get(key, 0.):
                hits[key] = gap
    result["minimum_cover_in"] = minimum_cover
    result["minimum_clearance_in"] = minimum_gap
    result["collisions"] = [{"bar": bar, "segment": name, "tie_parity": parity, "clearance_in": gap}
                            for (bar, name, parity), gap in hits.items()]
    result["passes"] = not (hits or result["outside_hoop"] or result["cover_violations"])
    if not result["passes"]:
        result["reason"] = "Lap bars violate cover, hoop containment or transverse steel clearance."
    return result
