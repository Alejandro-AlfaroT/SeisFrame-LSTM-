"""Staged design objective of the genetic search (seisframe_design_objective_v1, 2026-12-21; opt-in).

User decision 2026-12-15: a search does not end at its first code-accepted design. That design is kept as the
benchmark; the search then works through all member families, the corner columns apart, and compares the practical
alternatives that meet every research target. The rules below are those of the offline pilot specification
(research/structure_redesign_20261215/search_objective); GenerationConfig.design_objective declares them and the
default (none) leaves the search as it was.

  1 feasibility    the ordinary search until a design is code-accepted. Acceptance stays the code-check contract's:
                   a missed research target is never a code violation, and a target met is never a code pass.
  2 targets        four screens on the evaluated design (``measure``): the nominal strong-column ratio at the
                   noncorner perimeter joints (1.30-1.80) and at the corners (1.30 to the trial cap), both sway signs,
                   the exemption of each row as the evaluator decided it; the factored axial ratio of the frame
                   columns (at least 0.10 at the first-story noncorner columns except in a three-story building, at
                   most 0.30 at every frame column) and of the gravity columns (at least 0.30 at the first story, at
                   most 0.55). A miss is relative to the violated bound; designs are ordered by their largest miss,
                   then the next. While no accepted design meets all four, the moves aim at the misses.
  3 practicality   among the designs that meet all four: fewest distinct section forms, then the reinforcement
                   preference (the largest excess over the family's P90 steel ratio, family maxima in descending
                   order), then concrete and steel without a tradeoff. Ties and tradeoffs stay on the shortlist.

A plan of moves is made around each shortlisted design (``plan``): for each family and band a lighter cage and another
arrangement at the installed section, every immediately smaller catalog section, linked upward where the band above
would otherwise be larger, and the removal of a size step. A cage move names the exact cage: it is chosen by the
selector's own rules on the parent's solved actions (``cage_alternatives``), so a cage no rule admits costs no
evaluation; the refusal is kept as the move's exclusion with the counts of each rule. Every other move is evaluated on
the whole building. A move is closed by a complete evaluation of the design it asked for, or by a recorded exclusion.
An incomplete evaluation, a realized design other than the one asked for, or the parent again leaves it open. The sweep
is complete when every shortlisted design's plan is closed. It proves neither optimality nor infeasibility.

Provisional, declared with the run and not code limits: the corner cap, the scope of the axial floors, the P10 and P90
steel ratios (511 training designs of the 2026-11 population) and the preference built on them.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, replace

import Structure_Parameters as sp
from Design import Group_Selection as selection
from Model import Member_Groups as mg

VERSION = "seisframe_design_objective_v1"
NONE = "none"
STAGED = "staged_design_objective_v1"
POLICIES = (NONE, STAGED)
FAMILIES = ("sfrs_column", mg.CORNER_COLUMN_TIE, "gravity_column", "sfrs_beam", "gravity_beam")
COLUMN_FAMILIES = FAMILIES[:3]
SCREENS = ("edge_scwb", "corner_scwb", "frame_axial", "gravity_axial")
SCWB_FLOOR = 1.30
EDGE_SCWB_CAP = 1.80
FRAME_AXIAL = (0.10, 0.30)
GRAVITY_AXIAL = (0.30, 0.55)
AXIAL_FLOOR_EXEMPT_STORIES = 3
REINFORCEMENT_PREFERENCES = ("upper", "central", "off")
# (P10, P90) of the gross longitudinal steel ratio per member family over the 511 training designs of the 2026-11
# population (search_objective/reinforcement/distribution.csv). A preference among eligible designs, not a limit.
REINFORCEMENT_BANDS = {
    "sfrs_column": (0.010533333333333334, 0.022222222222222223),
    "corner_column": (0.010533333333333334, 0.022222222222222223),
    "gravity_column": (0.010884353741496598, 0.018140589569160998),
    "sfrs_beam": (0.008333333333333333, 0.021166666666666667),
    "gravity_beam": (0.007045454545454545, 0.013333333333333334)}
STAGES = ("incomplete", "failed", "unresolved", "off_target", "eligible")
CLOSING = ("verified", "verified_cache", "inapplicable")
SIGNS = ("positive", "negative")


def require_grouping(policy_id):
    """The objective designs the corner columns apart, so it needs the grouping that holds them as their own tie."""
    if policy_id != mg.SYSTEM_CORNER_BANDED_POLICY_ID:
        raise ValueError(f"{STAGED} needs the grouping {mg.SYSTEM_CORNER_BANDED_POLICY_ID} (the corner columns as their own "
                         f"family), not {policy_id!r}")


# ---- scoring ----------------------------------------------------------------------------------------------------
def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def miss(value, low=None, high=None):
    """Relative distance to the violated bound; zero anywhere inside it."""
    if not finite(value) or (low is not None and not low > 0) or (high is not None and not high > 0):
        raise ValueError("a miss needs a finite measurement and positive bounds")
    if low is not None and value < low:
        return (low - value) / low
    if high is not None and value > high:
        return (value - high) / high
    return 0.0


def screen_misses(measures, stories, corner_cap):
    """{screen: {"low": miss, "high": miss}} of one design's measured extremes."""
    m = measures
    floor = None if stories <= AXIAL_FLOOR_EXEMPT_STORIES else FRAME_AXIAL[0]
    return {"edge_scwb": {"low": miss(m["edge_min"], low=SCWB_FLOOR), "high": miss(m["edge_max"], high=EDGE_SCWB_CAP)},
            "corner_scwb": {"low": miss(m["corner_min"], low=SCWB_FLOOR), "high": miss(m["corner_max"], high=corner_cap)},
            "frame_axial": {"low": miss(m["edge_base_min"], low=floor), "high": miss(m["frame_max"], high=FRAME_AXIAL[1])},
            "gravity_axial": {"low": miss(m["gravity_base_min"], low=GRAVITY_AXIAL[0]),
                              "high": miss(m["gravity_max"], high=GRAVITY_AXIAL[1])}}


def ordered(values):
    return tuple(sorted(values, reverse=True))


def reinforcement_misses(ratios, preference):
    """One largest value per family: more bands or a tied X and Y group give a family no extra weight."""
    if preference not in REINFORCEMENT_PREFERENCES:
        raise ValueError(f"the reinforcement preference must be one of {REINFORCEMENT_PREFERENCES}")
    result = {}
    for family in FAMILIES:
        low, high = REINFORCEMENT_BANDS[family]
        if not ratios.get(family):
            raise ValueError(f"no longitudinal ratio for {family}")
        result[family] = max(miss(r, low if preference == "central" else None, high if preference != "off" else None)
                             for r in ratios[family])
    return result


@dataclass(frozen=True)
class Scored:
    """What orders one observed design. ``gaps`` and ``steel_misses`` are in descending order."""
    id: str
    identity: str
    stage: str
    gaps: tuple = ()
    forms: int = 0
    steel_misses: tuple = ()
    concrete: float = 0.0
    steel: float = 0.0

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(self.stage)
        if self.stage in ("off_target", "eligible"):
            if (not self.identity or self.forms < 1 or len(self.gaps) != len(SCREENS)
                    or len(self.steel_misses) != len(FAMILIES) or self.gaps != ordered(self.gaps)
                    or self.steel_misses != ordered(self.steel_misses)
                    or any(not finite(v) or v < 0 for v in self.gaps + self.steel_misses)
                    or not all(finite(v) and v > 0 for v in (self.concrete, self.steel))):
                raise ValueError("incomplete ranking data")
            if (self.stage == "eligible") != (max(self.gaps) == 0):
                raise ValueError("the target status disagrees with the measured misses")


def material_dominates(a, b):
    return a.concrete <= b.concrete and a.steel <= b.steel and (a.concrete < b.concrete or a.steel < b.steel)


def shortlist(designs):
    """The eligible designs no other beats: fewest forms, then the reinforcement misses, then the material front.
    Equal designs and concrete-steel tradeoffs all stay."""
    by_identity = {}
    for d in designs:
        by_identity.setdefault(d.identity, d)
    good = [d for d in by_identity.values() if d.stage == "eligible"]
    if not good:
        return ()
    key = min((d.forms, d.steel_misses) for d in good)
    best = [d for d in good if (d.forms, d.steel_misses) == key]
    return tuple(sorted((d for d in best if not any(material_dominates(a, d) for a in best)), key=_order))


def repair_order(designs):
    """Accepted designs that miss a target, smallest largest miss first: parents of target corrections, never results."""
    return sorted((d for d in designs if d.stage == "off_target"), key=lambda d: (d.gaps, _order(d)))


def _order(d):
    text = str(d.id)
    return (0, int(text[1:]), text) if text[1:].isdigit() else (1, 0, text)


# ---- measurement of one evaluated design ------------------------------------------------------------------------
def family_of(member_type, location):
    if member_type == "column":
        return {"corner": mg.CORNER_COLUMN_TIE, "interior": "gravity_column"}.get(location, "sfrs_column")
    return "gravity_beam" if location == "interior" else "sfrs_beam"


def measure(evaluation):
    """The research measurements of one evaluated design, from its own final evidence. ``known`` is False, with the
    reasons, unless every required joint plane, sign and column is covered: nothing missing is read as met."""
    state, evidence = evaluation["state"], evaluation["evidence"]
    if mg.layout_of(state.policy_id) != mg.SFRS_LAYOUT_PERIMETER:
        raise ValueError("the design objective is defined for the perimeter-frame layout only")
    counts = state.counts
    nx, ny, nz = counts["num_bay_x"], counts["num_bay_y"], counts["num_floor"]
    per_level, problems = (nx + 1) * (ny + 1), []
    rows = {}
    for row in evidence.get("joint_checks") or []:
        if row.get("id") != "scwb":
            continue
        parts = str(row.get("location", "")).split("/")
        if len(parts) != 3 or not parts[0].rsplit("_", 1)[-1].isdigit():
            problems.append(f"unreadable strong-column location {row.get('location')!r}")
            continue
        key = (int(parts[0].rsplit("_", 1)[-1]), parts[1], parts[2])
        if key in rows:
            problems.append(f"two strong-column rows at {row['location']}")
        rows[key] = row
    ratios, planes = {"corner": [], "edge": []}, {"corner": set(), "edge": set()}
    exempt = 0
    for level in range(1, nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                axes = mg.column_sfrs_directions(i, j, nx, ny)
                kind, node = "corner" if len(axes) == 2 else "edge", level * per_level + j * (nx + 1) + i + 1
                for axis in sorted(axes):
                    for sign in SIGNS:
                        row = rows.get((node, axis, sign))
                        details = (row or {}).get("details") or {}
                        if row is None:
                            problems.append(f"no strong-column row at joint {node}/{axis}/{sign}")
                        elif details.get("roof_exemption_applied") is True and level == nz:
                            exempt += 1
                        elif not finite(details.get("ratio_provided")) or details["ratio_provided"] <= 0:
                            problems.append(f"the strong-column ratio at joint {node}/{axis}/{sign} is not established")
                        else:
                            ratios[kind].append((details["ratio_provided"], node, axis, sign, level))
                            planes[kind].add((node, axis))
    actions = evidence.get("actions") or []
    expected = evidence.get("expected_ids")
    if not actions or (expected is not None and {a.get("id") for a in actions} != set(expected)):
        problems.append("the factored action inventory is incomplete")
    if any(a.get("analysis_succeeded") is not True or a.get("axial_reference") != "joint_faces" for a in actions):
        problems.append("an action did not solve, or its axial force is not at the joint faces")
    axial = {"corner": [], "edge": [], "gravity": []}
    for member in state.members("column"):
        kind = {"corner": "corner", "interior": "gravity"}.get(member.location_class, "edge")
        values = [(max(0.0, float(a["members"][str(member.member_tag)][f"axial_{end}_kip"])), a.get("id"))
                  for a in actions for end in ("i", "j")]
        if not values or not all(finite(v) for v, _ in values):
            problems.append(f"column {member.member_tag} has no factored axial force")
            continue
        load, combination = max(values, key=lambda v: v[0])
        axial[kind].append((load / (member.design.gross_area_in2 * member.design.fc_ksi), member.member_tag,
                            member.story_or_floor, combination))
    steel = {family: [] for family in FAMILIES}
    for gid, group in sorted(state.groups.items()):
        design = state.designs[gid]
        steel[family_of(group["member_type"], group["location_class"])].append(
            design.longitudinal_area_in2 / design.gross_area_in2)
    quantities = evaluation.get("quantities") or {}
    exhausted = (evidence.get("selection") or {}).get("exhausted_groups") or []
    if exhausted:
        problems.append(f"the cage selection exhausted {sorted(exhausted)[:4]}")
    base = {kind: [v for v in axial[kind] if v[2] == 1] for kind in axial}
    material = {"concrete_in3": quantities.get("concrete_total_in3"), "steel_in3": quantities.get("total_steel_in3"),
                "forms": quantities.get("distinct_form_size_count")}
    if not all(finite(v) and v > 0 for v in material.values()):
        problems.append("a material quantity or the form count is unavailable")
    result = {"version": VERSION, "stories": nz, "known": not problems, "problems": problems[:12],
              "problem_count": len(problems), "steel_ratios": steel, **material}
    if not (ratios["edge"] and ratios["corner"] and base["edge"] and base["gravity"] and axial["corner"]):
        return {**result, "known": False, "measures": None, "at": None}
    frame = axial["edge"] + axial["corner"]
    picks = {"edge_min": min(ratios["edge"]), "edge_max": max(ratios["edge"]), "corner_min": min(ratios["corner"]),
             "corner_max": max(ratios["corner"]), "edge_base_min": min(base["edge"]), "frame_max": max(frame),
             "gravity_base_min": min(base["gravity"]), "gravity_max": max(axial["gravity"])}
    at = {}
    for name, item in picks.items():
        at[name] = ({"joint": item[1], "axis": item[2], "sign": item[3], "level": item[4]} if name.startswith(
            ("edge_m", "corner_m")) else {"column": item[1], "story": item[2], "combination": item[3]})
    return {**result, "measures": {name: item[0] for name, item in picks.items()}, "at": at,
            "coverage": {"edge_planes": len(planes["edge"]), "corner_planes": len(planes["corner"]),
                         "exempt_signed_checks": exempt, "columns": sum(len(v) for v in axial.values()),
                         "actions": len(actions)}}


def score(record, corner_cap, preference):
    """The ``Scored`` of one observation. Only an accepted record's measurements are compared with the targets."""
    block = record.get("design_objective") or {}
    identity = record.get("realized_identity") or ""
    classification = record.get("classification")
    if (record.get("outcome") in ("infeasible", "error") or record.get("valid") is not True or not identity
            or record.get("numerical_complete") is not True or classification not in ("accepted", "check_failed")):
        return Scored(record["id"], identity, "incomplete")
    if classification == "check_failed":
        return Scored(record["id"], identity, "failed")
    if block.get("known") is not True:
        return Scored(record["id"], identity, "unresolved")
    gaps = ordered(max(side.values()) for side in screen_misses(block["measures"], block["stories"], corner_cap).values())
    return Scored(record["id"], identity, "eligible" if gaps[0] == 0 else "off_target", gaps, int(block["forms"]),
                  ordered(reinforcement_misses(block["steel_ratios"], preference).values()),
                  float(block["concrete_in3"]), float(block["steel_in3"]))


# ---- cages the selector admits at the installed sections ----------------------------------------------------------
def cage(design):
    return (design.bar_size, design.top_bars, design.bot_bars, design.side_bars)


def _area(key):
    bar, top, bottom, side = key
    return (top + bottom + 2 * side) * sp.rebar_area(bar)


@contextlib.contextmanager
def _evaluated(evaluation):
    """The environment the evaluation ended in, its torsion design included (its side bars enter the strong-column
    sums the column selection reads)."""
    from Design.Genetic_Jumps import evaluated_environment
    saved = getattr(sp, "BEAM_TORSION_DESIGN", None)
    try:
        with evaluated_environment(evaluation):
            torsion = ((evaluation["evidence"].get("capacity") or {}).get("beam_torsion") or {}).get("designs")
            if torsion is not None:
                sp.BEAM_TORSION_DESIGN = torsion
            yield
    finally:
        sp.BEAM_TORSION_DESIGN = saved


def _column_report(report):
    return {"status": report.get("status"), "blocked_at": report.get("blocked_at"), "blocked_by": report.get("blocked_by"),
            "bands": {key: {k: band.get(k) for k in ("candidates_admissible", "rejected")}
                      for key, band in (report.get("bands") or {}).items()},
            "links": {key: {k: v for k, v in counts.items() if k != "examples"}
                      for key, counts in (report.get("links") or {}).items()}}


def _beam_report(report):
    return {"status": report.get("status"), "candidates_admissible": report.get("candidates_admissible"),
            "refusals": (report.get("threading") or {}).get("first_refusals"), "dcr": report.get("dcr"),
            "threads": report.get("threads")}


def cage_alternatives(evaluation, cfg):
    """{"ties": {tie: {"installed", "lighter", "alternate"}}, "scwb_floor": {family: ...}} at the final sections.

    Each entry is {"status": "proposed", "cages": {tie: cage}} or {"status": "excluded", "reason", "evidence"}. The
    selector decides, on this design's solved actions with every other cage of the line as installed: the frame actions
    do not depend on the bars, so the parent's actions are the child's while no section changes. ``lighter`` is the
    least-steel admissible cage below the installed area, ``alternate`` the least-steel other admissible cage at or
    above it. A column band whose new cage would leave more bars in the band above than the transition supports takes the
    bands above with it, at or below their installed area (``linked``). The frame columns are asked for the strong-column
    floor of the objective where the installed line meets it, for the code minimum otherwise. ``scwb_floor``: for a
    frame-column line that does not meet the floor, the cages of the whole line that do, as the selector chooses them
    under the design's own objective and with the least steel. The selector's strong-column sum is an estimate; the
    evaluation decides."""
    state, actions = evaluation["state"], evaluation["evidence"]["actions"]
    lean = replace(cfg, dcr=replace(cfg.dcr, objective="min_volume"))
    ties, units = state.ties(), dict(selection._column_units(state))
    target = max(1.0, SCWB_FLOOR / sp.SCWB_RATIO_MIN)
    result, floors, screens = {}, {}, {}
    with _evaluated(evaluation):
        requirements = selection._joint_requirements(state, sp.SLAB_THICKNESS_IN is not None)

        def line(family, options, margin, installed_only=False, policy=lean):
            with selection.cage_options(options):
                return selection.select_column_chain(state, units[family], actions, policy, margin, requirements=requirements,
                                                     installed_only=installed_only, screens=screens)

        for family in COLUMN_FAMILIES:
            names = sorted(t for t in ties if mg.tie_kind(t) == family)          # from the base
            if not names:
                continue
            installed = {gid: (cage(state.designs[gid]),) for t in names for gid in ties[t]}
            margin = 1.0
            if family != "gravity_column":
                if line(family, None, target, installed_only=True)[1].get("status") == "selected":
                    margin = target
                else:
                    offers, report = [], None
                    for policy in (cfg, lean):
                        chosen, report = line(family, None, target, policy=policy)
                        cages = {t: list(cage(chosen[ties[t][0]])) for t in names}
                        if report.get("status") == "selected" and cages not in offers:
                            offers.append(cages)
                    floors[family] = ({"status": "proposed", "margin": target, "offers": offers} if offers else
                                      {"status": "excluded", "reason": "no_line_meets_the_strong_column_floor",
                                       "margin": target, "evidence": _column_report(report)})
            for t in names:
                current = cage(state.designs[ties[t][0]])
                domain = [cage(c) for c in selection.column_cage_candidates(state.designs[ties[t][0]], cfg,
                                                                            layout=mg.layout_of(state.policy_id))]
                entry = result[t] = {"family": family, "installed": list(current), "margin": margin}
                for action, allowed in _domains(current, domain):
                    if not allowed:
                        entry[action] = {"status": "excluded", "reason": "no_such_cage_in_the_declared_domain"}
                        continue
                    options = {**installed, **{gid: allowed for gid in ties[t]}}
                    chosen, report = line(family, options, margin)
                    if report.get("status") != "selected" and names.index(t) + 1 < len(names):
                        linked = {gid: installed[gid] + dict(_domains(cage(state.designs[gid]), [
                                      cage(c) for c in selection.column_cage_candidates(
                                          state.designs[gid], cfg, layout=mg.layout_of(state.policy_id))]))["lighter"]
                                  for above in names[names.index(t) + 1:] for gid in ties[above]}
                        chosen, report = line(family, {**options, **linked}, margin)
                    if report.get("status") != "selected":
                        entry[action] = {"status": "excluded", "reason": "no_admissible_cage", "evidence": _column_report(report)}
                        continue
                    moved = {n: list(cage(chosen[ties[n][0]])) for n in names
                             if n == t or cage(chosen[ties[n][0]]) != cage(state.designs[ties[n][0]])}
                    entry[action] = {"status": "proposed", "cages": moved, "linked": sorted(set(moved) - {t})}
        for t in sorted(ties):
            family = mg.tie_kind(t)
            if family not in ("sfrs_beam", "gravity_beam"):
                continue
            gids, design = tuple(ties[t]), state.designs[ties[t][0]]
            current = cage(design)
            domain = [cage(c) for c in selection.beam_cage_candidates(design, cfg)]
            entry = result[t] = {"family": family, "installed": list(current)}
            for action, allowed in _domains(current, domain):
                if not allowed:
                    entry[action] = {"status": "excluded", "reason": "no_such_cage_in_the_declared_domain"}
                    continue
                with selection.cage_options({gid: allowed for gid in gids}):
                    chosen, report = selection.select_beam_groups(state, gids, actions, lean)
                entry[action] = ({"status": "proposed", "cages": {t: list(cage(chosen))}}
                                 if report.get("status") == "selected" and report.get("threads") is True else
                                 {"status": "excluded", "reason": "no_admissible_cage", "evidence": _beam_report(report)})
    return {"ties": result, "scwb_floor": floors}


def _domains(current, domain):
    area = _area(current)
    lighter = tuple(sorted({c for c in domain if _area(c) < area - 1e-9}))
    other = tuple(sorted({c for c in domain if c != current and _area(c) >= area - 1e-9}))
    return (("lighter", lighter), ("alternate", other))


def assess(evaluation, cfg):
    """The ``design_objective`` block of an accepted observation: the measurements and the cage alternatives. A failed
    measurement leaves the design unresolved for the objective and a failed enumeration leaves its moves open, each with
    its reason; neither changes the observation's classification."""
    try:
        block = measure(evaluation)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:                              # noqa: BLE001 -- recorded; the design is not scored
        return {"version": VERSION, "known": False, "problems": [f"{type(exc).__name__}: {exc}"[:400]], "measures": None,
                "at": None}
    try:
        block["cages"] = cage_alternatives(evaluation, cfg)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:                              # noqa: BLE001 -- recorded; the moves stay open
        block["cages"] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
    return block


# ---- moves --------------------------------------------------------------------------------------------------------
def _smaller(a, b):
    return tuple(a) != tuple(b) and a[0] <= b[0] and a[1] <= b[1]


def adjacent(section, catalog, larger=False):
    """The catalog sections with none between them and ``section``, componentwise below it (above it with ``larger``)."""
    side = [tuple(c) for c in catalog if (_smaller(section, c) if larger else _smaller(c, section))]
    return sorted(c for c in side if not any((_smaller(o, c) if larger else _smaller(c, o)) for o in side))


def _size_genes(genes):
    """{family: [(band, gene index)]} from the base."""
    table = {family: [] for family in FAMILIES}
    for index, gene in enumerate(genes):
        if gene["kind"] == "size" and "__" in gene["name"]:
            band, family = gene["name"].rsplit("__", 1)
            if family in table:
                table[family].append((band, index))
    return {family: sorted(rows) for family, rows in table.items()}


def _options(gene):
    return [tuple(o) for o in gene["options"]] if gene["kind"] == "size" else list(gene["options"])


def _move(parent, family, action, kind, genome=None, cages=None, primary=None, companions=(), lever=None, exclusion=None,
          aim=None):
    return {"id": f"{parent['id']}|{family}|{action}", "parent": parent["id"], "family": family, "action": action,
            "kind": kind, "genome": list(parent["genome"] if genome is None else genome), "cages": cages or {},
            "primary": primary, "companions": list(companions), "lever": lever, "exclusion": exclusion, "aim": aim}


def _section_move(parent, genes, family, rows, position, target, larger=False, aim=None):
    """One section step of ``family`` at band ``position``. Downward, every band above that would then be larger comes
    along: at the target, or at the largest catalog section inside both where neither contains the other. Upward, the
    bands below that would then be smaller come along the same way."""
    band, index = rows[position]
    genome, companions = list(parent["genome"]), []
    label = f"{band} section {target[0]:g}x{target[1]:g}"
    genome[index] = _options(genes[index]).index(tuple(target))
    follow = rows[position + 1:] if not larger else list(reversed(rows[:position]))
    limit = tuple(target)
    for other, k in follow:
        options = _options(genes[k])
        now = options[parent["genome"][k]]
        fits = (now[0] <= limit[0] and now[1] <= limit[1]) if not larger else (now[0] >= limit[0] and now[1] >= limit[1])
        if fits:
            break
        inside = [o for o in options if (all(x <= min(a, b) for x, a, b in zip(o, now, limit)) if not larger
                                         else all(x >= max(a, b) for x, a, b in zip(o, now, limit)))]
        best = [o for o in inside if not any((_smaller(o, p) if not larger else _smaller(p, o)) for p in inside)]
        if not best:
            return _move(parent, family, label, "section", aim=aim, exclusion={
                "reason": "no_catalog_section_for_the_linked_band", "band": other})
        limit = max(best, key=lambda o: (o[0] * o[1], o)) if not larger else min(best, key=lambda o: (o[0] * o[1], o))
        genome[k] = options.index(limit)
        companions.append({"gene": genes[k]["name"], "from": list(now), "to": list(limit)})
        label += f" + {other} {limit[0]:g}x{limit[1]:g}"
    return _move(parent, family, label, "section", genome, primary=genes[index]["name"], companions=companions,
                 lever="section_up" if larger else "section_down", aim=aim)


def _cage_move(parent, family, tie, action, entry, aim=None):
    label = f"{tie.rsplit('__', 1)[0]} {action} cage"
    if entry is None:
        return _move(parent, family, label, "cage", aim=aim)          # not enumerated: open, and it cannot be proposed
    if entry["status"] == "excluded":
        return _move(parent, family, label, "cage", aim=aim, exclusion={
            "reason": entry["reason"], **({"evidence": entry["evidence"]} if "evidence" in entry else {})})
    return _move(parent, family, label, "cage", cages=entry["cages"], aim=aim)


def plan(parent, genes):
    """The complete move list around one shortlisted design, the families taken in turn so that a search stopped by its
    budget has looked at all of them."""
    sizes, cages = _size_genes(genes), ((parent.get("design_objective") or {}).get("cages") or {}).get("ties") or {}
    lists = []
    for family in FAMILIES:
        rows, moves = sizes[family], []
        for position in reversed(range(len(rows))):
            band, index = rows[position]
            tie, options = f"{band}__{family}", _options(genes[index])
            now = options[parent["genome"][index]]
            for action in ("lighter", "alternate"):
                moves.append(_cage_move(parent, family, tie, action, (cages.get(tie) or {}).get(action)))
            targets = set(adjacent(now, options))
            if position + 1 < len(rows):
                above = _options(genes[rows[position + 1][1]])[parent["genome"][rows[position + 1][1]]]
                if _smaller(above, now) and above in options:
                    targets.add(above)                                 # remove the size step
            if targets:
                moves += [_section_move(parent, genes, family, rows, position, t) for t in sorted(targets, reverse=True)]
            else:
                moves.append(_move(parent, family, f"{band} smaller section", "section",
                                   exclusion={"reason": "no_smaller_catalog_section"}))
        lists.append(moves)
    result, seen = [], set()
    for turn in range(max(map(len, lists))):
        for moves in lists:
            if turn < len(moves) and moves[turn]["id"] not in seen:
                seen.add(moves[turn]["id"])
                result.append(moves[turn])
    return result


def corrections(parent, genes, corner_cap):
    """Moves aimed at the targets one accepted design misses, the largest miss first: the cages or sections of the
    members that set the governing ratio, in both directions where a family can move either way."""
    block = parent.get("design_objective") or {}
    if block.get("known") is not True:
        return []
    sizes = _size_genes(genes)
    table = block.get("cages") or {}
    cages, floors, at = table.get("ties") or {}, table.get("scwb_floor") or {}, block["at"]

    def positions(family, levels):
        found = []
        for p, (band, _index) in enumerate(sizes[family]):
            low, high = (int(v) for v in band[1:].split("_"))
            if any(low <= level <= high for level in levels):
                found.append(p)
        return found

    def sections(family, levels, larger, aim):
        moves = []
        for p in positions(family, levels):
            index = sizes[family][p][1]
            options = _options(genes[index])
            for target in adjacent(options[parent["genome"][index]], options, larger):
                moves.append(_section_move(parent, genes, family, sizes[family], p, target, larger, aim))
        return moves

    def lighter(family, levels, aim):
        named = [f"{band}__{family}" for band, _index in sizes[family]]
        governing = [named[p] for p in positions(family, levels)]
        # A lower band whose lighter cage takes a governing band with it moves that joint too.
        below = [t for t in reversed(named) if t not in governing
                 and set((cages.get(t) or {}).get("lighter", {}).get("linked") or ()) & set(governing)]
        return [_cage_move(parent, family, t, "lighter", (cages.get(t) or {}).get("lighter"), aim)
                for t in list(reversed(governing)) + below]

    def grade(family, larger, aim):
        groups = {gid for _band, index in sizes[family] for gid in genes[index]["groups"]}
        for index, gene in enumerate(genes):
            if gene["kind"] == "grade" and groups & set(gene["groups"]):
                step = parent["genome"][index] + (1 if larger else -1)
                if 0 <= step < len(gene["options"]):
                    genome = list(parent["genome"])
                    genome[index] = step
                    return [_move(parent, family, f"{gene['name']} {gene['options'][step]:g} ksi", "grade", genome,
                                  primary=gene["name"], lever="grade_up" if larger else "grade_down", aim=aim)]
        return []

    def floor(family, aim):
        entry = floors.get(family)
        if entry is None:
            return []
        if entry["status"] == "excluded":
            return [_move(parent, family, "strong-column floor cages", "cage", aim=aim, exclusion={
                "reason": entry["reason"], "evidence": entry.get("evidence")})]
        return [_move(parent, family, "strong-column floor cages" + (", least steel" if k else ""), "cage", cages=offer, aim=aim)
                for k, offer in enumerate(entry["offers"])]

    joint = {name: (at[name]["level"], at[name]["level"] + 1) for name in ("edge_min", "edge_max", "corner_min", "corner_max")}
    corner = mg.CORNER_COLUMN_TIE
    menu = {
        ("edge_scwb", "low"): lambda a: (floor("sfrs_column", a) + lighter("sfrs_beam", joint["edge_min"][:1], a)
                                         + sections("sfrs_beam", joint["edge_min"][:1], False, a)
                                         + sections("sfrs_column", joint["edge_min"], True, a)),
        ("edge_scwb", "high"): lambda a: (lighter("sfrs_column", joint["edge_max"], a)
                                          + sections("sfrs_column", joint["edge_max"], False, a)),
        ("corner_scwb", "low"): lambda a: floor(corner, a) + sections(corner, joint["corner_min"], True, a),
        ("corner_scwb", "high"): lambda a: (lighter(corner, joint["corner_max"], a)
                                            + sections(corner, joint["corner_max"], False, a)),
        ("frame_axial", "low"): lambda a: sections("sfrs_column", (1,), False, a) + grade("sfrs_column", False, a),
        ("frame_axial", "high"): lambda a: (grade("sfrs_column", True, a)
                                            + sections("sfrs_column", (at["frame_max"]["story"],), True, a)
                                            + sections(corner, (at["frame_max"]["story"],), True, a)),
        ("gravity_axial", "low"): lambda a: sections("gravity_column", (1,), False, a) + grade("gravity_column", False, a),
        ("gravity_axial", "high"): lambda a: (grade("gravity_column", True, a)
                                              + sections("gravity_column", (at["gravity_max"]["story"],), True, a))}
    misses = screen_misses(block["measures"], block["stories"], corner_cap)
    wanted = sorted(((value, screen, side) for screen, sides in misses.items() for side, value in sides.items() if value > 0),
                    key=lambda item: (-item[0], SCREENS.index(item[1]), item[2]))
    result, seen = [], set()
    for _value, screen, side in wanted:
        for move in menu[(screen, side)](f"{screen}:{side}"):
            if move["id"] not in seen:
                seen.add(move["id"])
                result.append(move)
    return result


# ---- coverage -----------------------------------------------------------------------------------------------------
def outcome(move, attempt, parent, child, stage, genes):
    """(state, detail) of one planned move. ``child`` and its ``stage`` are the observation the attempt reached."""
    if move["exclusion"] is not None:
        return "inapplicable", move["exclusion"]["reason"]
    if attempt is None:
        return ("not_enumerated" if move["kind"] == "cage" and not move["cages"] else "pending"), None
    if attempt.get("observation") is None:
        return "inapplicable" if attempt.get("declared_rule") else "not_evaluated", attempt.get("reason")
    if child is None or stage in ("incomplete", "unresolved"):
        return "incomplete", attempt["observation"]
    if child.get("realized_identity") == parent.get("realized_identity"):
        return "reverted", attempt["observation"]
    if not realized_as_asked(move, child, genes):
        return "substituted", attempt["observation"]
    return ("verified_cache" if attempt["status"] == "cache_hit" else "verified"), attempt["observation"]


def realized_as_asked(move, child, genes):
    """Whether the evaluated design holds the sections and grades the move named and every cage it was asked to hold,
    the parent's kept ones included."""
    installed, groups = child.get("cages") or {}, {g["name"]: g["groups"] for g in genes if g["kind"] == "size"}
    for tie, wanted in {**(child.get("cage_request") or {}), **move["cages"]}.items():
        rows = [installed.get(gid) for gid in groups.get(tie, ())]
        if not rows or any(r is None or [r["bar_size"], r["top_bars"], r["bot_bars"], r["side_bars"]] != list(wanted)
                           for r in rows):
            return False
    return list(child.get("genome") or []) == list(move["genome"])


def coupled(move, child, genes, corner_cap):
    """The companion of a beam move whose design is accepted but misses a strong-column target: the same change with
    the column cages the child's own evaluation offers for that joint. None when the child offers none."""
    if move["family"] not in ("sfrs_beam", "gravity_beam") or move["action"].endswith(" + joint correction"):
        return None
    for fix in corrections(child, genes, corner_cap):
        if (fix["aim"] or "").split(":")[0] in ("edge_scwb", "corner_scwb") and fix["kind"] == "cage" and fix["cages"]:
            return {**fix, "id": move["id"] + " + joint correction", "action": move["action"] + " + joint correction",
                    "family": move["family"], "base": child["id"], "plan_parent": move["parent"]}
    return None


def survey(records, attempts, genes, corner_cap, preference, quarantined=()):
    """Where the objective stands over the whole history: the scored designs, the shortlist (or the parents of target
    corrections), every planned move with its state, and the next move to try. A pure function of the history and the
    recorded attempts, so a resumed run derives the same plan."""
    by_id = {r["id"]: r for r in records}
    first = {}
    for r in records:
        if r.get("realized_identity"):
            first.setdefault(r["realized_identity"], r["id"])
    designs = [score(r, corner_cap, preference) for r in records if r["id"] not in quarantined]
    stage_of = {d.id: d.stage for d in designs}
    unique = [d for d in designs if d.identity and first[d.identity] == d.id]
    selected = shortlist(unique)
    accepted = [d for d in unique if d.stage in ("unresolved", "off_target", "eligible")]

    def coverage(parents, moves_of):
        rows = []
        for d in parents:
            parent = by_id[d.id]
            moves = list(moves_of(parent))
            for move in moves:
                attempt = attempts.get(move["id"])
                child = by_id.get((attempt or {}).get("observation"))
                state, detail = outcome(move, attempt, by_id[move.get("base", move["parent"])], child,
                                        stage_of.get(child["id"]) if child else None, genes)
                rows.append({"move": move, "state": state, "detail": detail, "closed": state in CLOSING})
                if state in ("verified", "verified_cache") and stage_of.get(child["id"]) == "off_target":
                    extra = coupled(move, child, genes, corner_cap)
                    if extra is not None:
                        moves.append(extra)
        return rows

    if selected:
        phase, rows = "practicality", coverage(selected, lambda p: plan(p, genes))
    elif accepted:
        phase = "targets"
        rows = coverage(repair_order(unique), lambda p: corrections(p, genes, corner_cap))
    else:
        phase, rows = "feasibility", []
    ready = next((r["move"] for r in rows if r["state"] == "pending"), None)
    open_rows = [r for r in rows if not r["closed"]]
    return {"phase": phase, "designs": designs, "accepted": accepted, "shortlist": selected, "rows": rows, "next": ready,
            "open": open_rows, "complete": phase == "practicality" and bool(rows) and not open_rows}


def parameters(corner_cap, preference, checkpoint):
    """The declared rules of the objective, for the run's evaluation basis and its report."""
    return {"policy": STAGED, "version": VERSION, "families": list(FAMILIES),
            "edge_scwb": [SCWB_FLOOR, EDGE_SCWB_CAP], "corner_scwb": [SCWB_FLOOR, corner_cap],
            "strong_column_basis": "nominal joint-face strengths with credited slab, both sway signs, exempt roof rows left out",
            "frame_axial": list(FRAME_AXIAL), "gravity_axial": list(GRAVITY_AXIAL),
            "axial_basis": "largest factored compression at either end / (Ag f'c); floors at the first story",
            "frame_axial_floor_exempt_stories": AXIAL_FLOOR_EXEMPT_STORIES,
            "reinforcement_preference": preference,
            "reinforcement_bands": {k: list(v) for k, v in REINFORCEMENT_BANDS.items()},
            "checkpoint_evaluations": checkpoint,
            "provisional": ["corner_scwb cap", "axial floor scope", "reinforcement bands and preference"]}
