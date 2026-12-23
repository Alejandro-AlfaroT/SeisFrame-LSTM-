"""Design groups and the canonical per-member resolver (grouped iterative design, 2026-10-02).

User decision (grouped design, 2026-10-02): member design may vary by
story band and by framing location while mirrored positions keep one design. This module is the one
place that says which physical member belongs to which design group and what that group selected. Design,
both analysis models, the gravity and mass ledgers, the floor models, the joint and section checks, the
diagnostics and the exports all resolve a member through it.

Membership is bookkeeping from integer grid indices only: no coordinate, no tolerance.

  story bands        pairs of stories from the base; a last single story is merged into the band below
                     (four stories: 1-2, 3-4; five: 1-2, 3-5; nine: 1-2, 3-4, 5-6, 7-9). A research
                     search policy, not a code rule.
  column story k     the segment between level k-1 and level k; it belongs to the band containing k.
  beam at floor k    belongs to the band containing k.
  column locations   corner (i on an X boundary and j on a Y boundary), x_boundary_edge (i = 0 or nx,
                     j strictly interior), y_boundary_edge (j = 0 or ny, i strictly interior), interior.
  beam locations     edge or interior line, separately for beam_x and beam_y (X and Y spans can differ).

A group is (band, member type, location): four column groups and four beam groups per band. The reference case (2 x 6 bays, six stories) has
24 groups over 318 members. Groups carry no dimensions or reinforcement by themselves: those are
selected by the iterative design and stored as ``designs`` of a ``GroupedDesign``.

Two modes, never mixed:
  * uniform (legacy): no grouped design is installed; ``resolve`` reads the single column and beam
    design held in Structure_Parameters. This is the explicit uniform adapter the existing uniform
    search, its records and the historical diagnostics use.
  * grouped: ``install`` puts a ``GroupedDesign`` in force and replaces the uniform section and cage
    values of Structure_Parameters by a sentinel that raises on any use. A consumer that has not been
    made member-aware therefore fails loudly instead of installing one stale section everywhere, and
    a grouped record can never fall back to a global property.

Physical element tags and nodes are those of Model.Build_Model / Design.SMRF_Elastic (columns by story,
then X beams, then Y beams); spring tags and local axes are identified separately (Model.IMK_Hinges).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace

import Structure_Parameters as sp

SCHEMA = "seisframe_member_groups_v1"
POLICY_ID = "story_pairs_from_base_orphan_merged__location_class_v1"
STORIES_PER_BAND = 2
MEMBER_TYPES = ("column", "beam_x", "beam_y")
COLUMN_LOCATIONS = ("corner", "x_boundary_edge", "y_boundary_edge", "interior")
BEAM_LOCATIONS = ("edge", "interior")
# The two structural systems of the perimeter-frame basis (user decision 2026-10-16): the seismic-force-
# resisting system is the perimeter (the two x-frames on the y-boundary lines and the two y-frames on the
# x-boundary lines, ACI 318-19 Chapter 18 special moment frames); every interior beam and column is a
# member not designated as part of the SFRS (ACI 318-19 18.14), designed for gravity and for compatibility
# with the design displacement. Membership follows from the integer grid position alone.
SYSTEM_SFRS = "sfrs"
SYSTEM_GRAVITY = "gravity"
SYSTEMS = (SYSTEM_SFRS, SYSTEM_GRAVITY)
# The second grouping policy (user decision 2026-10-16, "uniform designs per system"): one story band over the
# whole height, the same eight location groups, and four design ties. Every group of a tie holds the same
# design (the member type aside), so a frame has one perimeter column, one interior column, one perimeter
# beam and one interior beam, each the same at every story.
SYSTEM_POLICY_ID = "system_uniform_v1"
SYSTEM_BANDED_POLICY_ID = "system_three_story_v1"
# The three-story policy with the four corner columns as their own design tie (user decision 2026-12-07, "corner
# columns need their own set of rules"; added 2026-12-21). Bands, layout and size rules are system_three_story_v1's.
SYSTEM_CORNER_BANDED_POLICY_ID = "system_three_story_corner_v1"
CORNER_COLUMN_TIE = "corner_column"
# The seismic force-resisting layout of a system policy (user proposal 2026-10-18): the four perimeter frames alone, or
# the perimeter frames plus a centered core ring, the frames around the middle bay (odd bay count) or the two middle
# bays (even bay count) in each direction. The core ring's beams and the columns at its nodes join the SFRS; a column
# on a core side resists the direction of that side, a core corner both. The lines inside the ring stay gravity.
SFRS_LAYOUT_PERIMETER = "perimeter"
SFRS_LAYOUT_PERIMETER_CORE = "perimeter_core"
SYSTEM_CORE_POLICY_ID = "system_perimeter_core_v1"
SYSTEM_CORE_BANDED_POLICY_ID = "system_perimeter_core_three_story_v1"
# The third layout (user direction 2026-10-18, "more walls if needed, around the core"): the frames on the core's
# bounding grid lines run the full width of the building, so two more frames per direction join the perimeter and
# no beam of one group meets a beam of another in line.
SFRS_LAYOUT_PERIMETER_CORE_LINES = "perimeter_core_lines"
SYSTEM_CORE_LINES_POLICY_ID = "system_perimeter_core_lines_v1"
SYSTEM_CORE_LINES_BANDED_POLICY_ID = "system_perimeter_core_lines_three_story_v1"
SFRS_LAYOUT_LADDER = (SFRS_LAYOUT_PERIMETER, SFRS_LAYOUT_PERIMETER_CORE, SFRS_LAYOUT_PERIMETER_CORE_LINES)
_LAYOUT_POLICIES = {False: {SFRS_LAYOUT_PERIMETER: SYSTEM_POLICY_ID, SFRS_LAYOUT_PERIMETER_CORE: SYSTEM_CORE_POLICY_ID,
                            SFRS_LAYOUT_PERIMETER_CORE_LINES: SYSTEM_CORE_LINES_POLICY_ID},
                    True: {SFRS_LAYOUT_PERIMETER: SYSTEM_BANDED_POLICY_ID, SFRS_LAYOUT_PERIMETER_CORE: SYSTEM_CORE_BANDED_POLICY_ID,
                           SFRS_LAYOUT_PERIMETER_CORE_LINES: SYSTEM_CORE_LINES_BANDED_POLICY_ID}}
SYSTEM_DESIGN_TIES = {
    "sfrs_column": {"member_type": "column", "locations": ("corner", "x_boundary_edge", "y_boundary_edge", "core_corner", "core_edge"),
                    "system": SYSTEM_SFRS},
    "gravity_column": {"member_type": "column", "locations": ("interior",), "system": SYSTEM_GRAVITY},
    "sfrs_beam": {"member_type": "beam", "locations": ("edge", "core"), "system": SYSTEM_SFRS},
    "gravity_beam": {"member_type": "beam", "locations": ("interior",), "system": SYSTEM_GRAVITY},
}


def design_ties(policy_id=None):
    """{family: {member_type, locations, system}} of a system policy's design ties: the four of SYSTEM_DESIGN_TIES, and
    under the corner policy the corner columns as a fifth, apart from the other perimeter columns."""
    if policy_id != SYSTEM_CORNER_BANDED_POLICY_ID:
        return SYSTEM_DESIGN_TIES
    frame = SYSTEM_DESIGN_TIES["sfrs_column"]
    return {"sfrs_column": {**frame, "locations": tuple(v for v in frame["locations"] if v != "corner")},
            CORNER_COLUMN_TIE: {**frame, "locations": ("corner",)},
            **{name: tie for name, tie in SYSTEM_DESIGN_TIES.items() if name != "sfrs_column"}}


def core_lines(bays):
    """The two grid lines bounding the centered core in one direction: the middle bay for an odd bay count, the two
    middle bays for an even count (the figure of 2026-10-18). Needs at least 3 bays, else the ring would lie on the
    perimeter."""
    if type(bays) is not int or bays < 3:
        raise ValueError(f"The perimeter-core layout needs at least 3 bays in each direction, got {bays!r}.")
    return ((bays - 1) // 2, (bays + 1) // 2) if bays % 2 else (bays // 2 - 1, bays // 2 + 1)


def layout_of(policy_id):
    """The SFRS layout of a grouping policy: the core ring, the core lines, or (every other policy) the perimeter."""
    if policy_id in (SYSTEM_CORE_POLICY_ID, SYSTEM_CORE_BANDED_POLICY_ID):
        return SFRS_LAYOUT_PERIMETER_CORE
    if policy_id in (SYSTEM_CORE_LINES_POLICY_ID, SYSTEM_CORE_LINES_BANDED_POLICY_ID):
        return SFRS_LAYOUT_PERIMETER_CORE_LINES
    return SFRS_LAYOUT_PERIMETER


def is_banded_policy(policy_id):
    """A system policy with three-story bands (user decision 2026-10-17) and the no-upward-growth rule."""
    return policy_id in (SYSTEM_BANDED_POLICY_ID, SYSTEM_CORNER_BANDED_POLICY_ID, SYSTEM_CORE_BANDED_POLICY_ID,
                         SYSTEM_CORE_LINES_BANDED_POLICY_ID)


def layout_policy(layout, banded):
    """The system policy id of a layout, with or without three-story bands."""
    return _LAYOUT_POLICIES[bool(banded)][layout]


def layout_ladder_next(policy_id):
    """The next system policy of the layout ladder (perimeter, core ring, core lines) with the same banding, or None
    at the top of the ladder or for a policy outside it."""
    if not is_system_policy(policy_id) or policy_id == SYSTEM_CORNER_BANDED_POLICY_ID:
        return None                                          # the corner tie is declared for the perimeter layout only
    layout = layout_of(policy_id)
    index = SFRS_LAYOUT_LADDER.index(layout)
    if index + 1 >= len(SFRS_LAYOUT_LADDER):
        return None
    return layout_policy(SFRS_LAYOUT_LADDER[index + 1], is_banded_policy(policy_id))


def default_system_policy(site_label=None):
    """The grouping a batch starts from (user decision 2026-10-18): the perimeter three-story policy for every site; the
    core ring and then the core lines come in through the layout ladder of the search only when the perimeter frames
    find no design. The site label is accepted for the call sites and no longer changes the answer."""
    return SYSTEM_BANDED_POLICY_ID
SYSTEM_POLICY = {
    "id": SYSTEM_POLICY_ID,
    "stories_per_band": "all",
    "story_bands": "one band from the base to the roof: every member of a group is the same at every story",
    "column_story": "segment from level k-1 to level k belongs to story k",
    "beam_floor": "a beam at floor k belongs to the one band",
    "column_locations": {"corner": "i on an X boundary and j on a Y boundary (a perimeter frame in x and in y)",
                         "x_boundary_edge": "i = 0 or i = nx, with j strictly interior (a perimeter frame in y)",
                         "y_boundary_edge": "j = 0 or j = ny, with i strictly interior (a perimeter frame in x)",
                         "interior": "i and j strictly interior (the gravity system)"},
    "beam_locations": {"edge": "beam_x on j = 0 or j = ny; beam_y on i = 0 or i = nx (the perimeter frames)",
                       "interior": "every other line (the gravity system)"},
    "systems": {SYSTEM_SFRS: "the four perimeter special moment frames (ACI 318-19 18.6-18.8)",
                SYSTEM_GRAVITY: "every interior beam and column: members not designated as part of the SFRS (ACI 318-19 18.14)"},
    "sfrs_layout": SFRS_LAYOUT_PERIMETER,
    "design_ties": {name: {"member_type": tie["member_type"], "locations": list(tie["locations"]), "system": tie["system"]}
                    for name, tie in SYSTEM_DESIGN_TIES.items()},
    "symmetry": "mirrored positions share a group; earthquake signs and load patterns are still enveloped over its members",
    "basis": "research design basis (user decision 2026-10-16): a perimeter SMRF with an interior gravity system, one design per system",
    "selection": "iterative design; a group prescribes no dimension and no reinforcement",
}
POLICIES = {}            # filled once both policies are defined (below the band policy)


def policy_of(policy_id):
    if policy_id not in POLICIES:
        raise ValueError(f"Unknown grouping policy {policy_id!r}; known: {sorted(POLICIES)}.")
    return POLICIES[policy_id]


def stories_per_band_of(policy_id, num_floor):
    """How many stories one band holds under a policy: pairs under the band policy, three under the three-story system
    policies, the whole height under the uniform system policies."""
    if is_banded_policy(policy_id):
        return 3
    return num_floor if policy_id in (SYSTEM_POLICY_ID, SYSTEM_CORE_POLICY_ID, SYSTEM_CORE_LINES_POLICY_ID) else STORIES_PER_BAND


def is_system_policy(policy_id):
    return policy_id in (SYSTEM_POLICY_ID, SYSTEM_BANDED_POLICY_ID, SYSTEM_CORNER_BANDED_POLICY_ID, SYSTEM_CORE_POLICY_ID,
                         SYSTEM_CORE_BANDED_POLICY_ID, SYSTEM_CORE_LINES_POLICY_ID, SYSTEM_CORE_LINES_BANDED_POLICY_ID)


def active_layout():
    """The SFRS layout of the installed grouped design, the perimeter when none is installed."""
    state = active()
    return layout_of(state.policy_id) if state is not None else SFRS_LAYOUT_PERIMETER


def tie_kind(tie):
    """System/design family, without the optional three-story band prefix."""
    return tie.rsplit("__", 1)[-1]


def tie_spec(tie):
    kind = tie_kind(tie)
    return SYSTEM_DESIGN_TIES[kind] if kind in SYSTEM_DESIGN_TIES else design_ties(SYSTEM_CORNER_BANDED_POLICY_ID)[kind]


def bands_of(policy_id, num_floor):
    if is_banded_policy(policy_id):
        return [list(range(k, min(k + 3, num_floor + 1))) for k in range(1, num_floor + 1, 3)]
    return story_bands(num_floor, stories_per_band_of(policy_id, num_floor))


def tie_of_location(member_type, location, policy_id=None):
    """The design tie of a group under a system policy, from its member type and location class."""
    kind = "column" if member_type == "column" else "beam"
    for name, tie in design_ties(policy_id).items():
        if tie["member_type"] == kind and location in tie["locations"]:
            return name
    raise ValueError(f"No design tie for {member_type!r} at {location!r}.")
POLICY = {
    "id": POLICY_ID,
    "stories_per_band": STORIES_PER_BAND,
    "story_bands": "pairs of stories from the base; a last single story is merged into the band below",
    "column_story": "segment from level k-1 to level k belongs to story k",
    "beam_floor": "a beam at floor k belongs to the band containing k",
    "column_locations": {"corner": "i on an X boundary and j on a Y boundary",
                         "x_boundary_edge": "i = 0 or i = nx, with j strictly interior",
                         "y_boundary_edge": "j = 0 or j = ny, with i strictly interior",
                         "interior": "i and j strictly interior"},
    "beam_locations": {"edge": "beam_x on j = 0 or j = ny; beam_y on i = 0 or i = nx", "interior": "every other line"},
    "symmetry": "mirrored positions share a group; earthquake signs and load patterns are still enveloped over its members",
    "basis": "research search policy (user decision 2026-10-02); not a code rule; membership from integer grid indices only",
    "selection": "iterative design; a group prescribes no dimension and no reinforcement",
}

SYSTEM_BANDED_POLICY = {**SYSTEM_POLICY, "id": SYSTEM_BANDED_POLICY_ID, "stories_per_band": 3,
    "story_bands": "three stories from the base; a shorter final band is retained",
    "beam_floor": "beam at floor k belongs to its three-story band",
    "column_story": "column segment from level k-1 to k belongs to its three-story band",
    "basis": "user decision 2026-10-17: perimeter SMRF and gravity systems, one design per system per three-story band",
    "vertical_size_rule": "both section dimensions must be nonincreasing upward on every corresponding column/beam line",
    "vertical_size_rule_enforcement": "installation, evaluation, search proposals and saved-record loading; no acceptance override"}
SYSTEM_CORNER_BANDED_POLICY = {**SYSTEM_BANDED_POLICY, "id": SYSTEM_CORNER_BANDED_POLICY_ID,
    "design_ties": {name: {"member_type": tie["member_type"], "locations": list(tie["locations"]), "system": tie["system"]}
                    for name, tie in design_ties(SYSTEM_CORNER_BANDED_POLICY_ID).items()},
    "basis": "user decision 2026-12-07: system_three_story_v1 with the corner columns designed apart from the rest of the "
             "perimeter frame lines"}
_CORE_POLICY_TEXT = {
    "sfrs_layout": SFRS_LAYOUT_PERIMETER_CORE,
    "core_rule": ("centered core: the frames around the middle bay (odd bay count) or the two middle bays (even bay count) in "
                  "each direction; at least 3 bays per direction"),
    "column_locations": {"corner": "i on an X boundary and j on a Y boundary (a perimeter frame in x and in y)",
                         "x_boundary_edge": "i = 0 or i = nx, with j strictly interior (a perimeter frame in y)",
                         "y_boundary_edge": "j = 0 or j = ny, with i strictly interior (a perimeter frame in x)",
                         "core_corner": "a corner of the core ring (a core frame in x and in y)",
                         "core_edge": "on one side of the core ring between its corners (a core frame in that side's direction)",
                         "interior": "every other column (the gravity system)"},
    "beam_locations": {"edge": "beam_x on j = 0 or j = ny; beam_y on i = 0 or i = nx (the perimeter frames)",
                       "core": "a beam on the core ring: beam_x on a core y-line between the core x-lines, beam_y likewise",
                       "interior": "every other line (the gravity system)"},
    "systems": {SYSTEM_SFRS: "the four perimeter special moment frames and the core ring frames (ACI 318-19 18.6-18.8)",
                SYSTEM_GRAVITY: "every other beam and column: members not designated as part of the SFRS (ACI 318-19 18.14)"},
}
SYSTEM_CORE_POLICY = {**SYSTEM_POLICY, **_CORE_POLICY_TEXT, "id": SYSTEM_CORE_POLICY_ID,
    "basis": "user proposal 2026-10-18: perimeter SMRF plus a centered core ring of SMRF for the high-hazard sites, one design per system"}
SYSTEM_CORE_BANDED_POLICY = {**SYSTEM_BANDED_POLICY, **_CORE_POLICY_TEXT, "id": SYSTEM_CORE_BANDED_POLICY_ID,
    "basis": "user proposal 2026-10-18: perimeter SMRF plus a centered core ring of SMRF, one design per system per three-story band"}
_CORE_LINES_POLICY_TEXT = {
    **_CORE_POLICY_TEXT,
    "sfrs_layout": SFRS_LAYOUT_PERIMETER_CORE_LINES,
    "core_rule": ("core lines: the grid lines bounding the centered core (the middle bay for an odd bay count, the two middle "
                  "bays for an even count) carry full-length special moment frames; at least 3 bays per direction"),
    "column_locations": {**_CORE_POLICY_TEXT["column_locations"],
                         "core_corner": "an interior column at the crossing of a core x-line and a core y-line (a core frame in x and in y)",
                         "core_edge": "an interior column on one core line (a core frame in that line's direction)"},
    "beam_locations": {"edge": "beam_x on j = 0 or j = ny; beam_y on i = 0 or i = nx (the perimeter frames)",
                       "core": "every beam_x on a core y-line and every beam_y on a core x-line (the core frames, full length)",
                       "interior": "every other line (the gravity system)"},
    "systems": {SYSTEM_SFRS: "the four perimeter frames and the full-length frames on the core lines (ACI 318-19 18.6-18.8)",
                SYSTEM_GRAVITY: "every other beam and column: members not designated as part of the SFRS (ACI 318-19 18.14)"},
}
SYSTEM_CORE_LINES_POLICY = {**SYSTEM_POLICY, **_CORE_LINES_POLICY_TEXT, "id": SYSTEM_CORE_LINES_POLICY_ID,
    "basis": "user direction 2026-10-18: more frames around the core when the ring is not enough; one design per system"}
SYSTEM_CORE_LINES_BANDED_POLICY = {**SYSTEM_BANDED_POLICY, **_CORE_LINES_POLICY_TEXT, "id": SYSTEM_CORE_LINES_BANDED_POLICY_ID,
    "basis": "user direction 2026-10-18: more frames around the core when the ring is not enough; one design per system per three-story band"}
POLICIES.update({POLICY_ID: POLICY, SYSTEM_POLICY_ID: SYSTEM_POLICY, SYSTEM_BANDED_POLICY_ID: SYSTEM_BANDED_POLICY,
                 SYSTEM_CORNER_BANDED_POLICY_ID: SYSTEM_CORNER_BANDED_POLICY,
                 SYSTEM_CORE_POLICY_ID: SYSTEM_CORE_POLICY, SYSTEM_CORE_BANDED_POLICY_ID: SYSTEM_CORE_BANDED_POLICY,
                 SYSTEM_CORE_LINES_POLICY_ID: SYSTEM_CORE_LINES_POLICY, SYSTEM_CORE_LINES_BANDED_POLICY_ID: SYSTEM_CORE_LINES_BANDED_POLICY})

# The Structure_Parameters names that hold ONE section or cage for every column or every beam.
UNIFORM_SECTION_KEYS = (
    "B_COL", "H_COL", "FC_COL_KSI", "B_BEAM", "H_BEAM", "FC_BEAM_KSI",
    "COL_BAR_SIZE", "COL_TOP_BARS", "COL_BOT_BARS", "COL_SIDE_BARS", "COL_BAR_AREA",
    "BEAM_BAR_SIZE", "BEAM_TOP_BARS", "BEAM_BOT_BARS", "BEAM_SIDE_BARS", "BEAM_BAR_AREA",
    "COL_STIRRUP_SPACING", "BEAM_STIRRUP_SPACING", "COL_STIRRUP_BAR_SIZE", "COL_STIRRUP_LEGS",
    "COL_STIRRUP_LEGS_BY_DIRECTION", "BEAM_STIRRUP_BAR_SIZE", "BEAM_STIRRUP_LEGS",
)


class GroupedStateError(RuntimeError):
    """A uniform (one-section-for-all) value was used, or a member could not be resolved, under a grouped design."""


class _UniformValueWithdrawn:
    """Stands in for a uniform section value while a grouped design is installed: any use raises."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def _refuse(self, *args, **kwargs):
        raise GroupedStateError(
            f"Structure_Parameters.{self.name} is not defined under a grouped design: every member has its own section and "
            "cage. Resolve the member (Model.Member_Groups.resolve) instead of reading one value for all members.")

    __float__ = __int__ = __index__ = __bool__ = __round__ = __abs__ = __neg__ = __pos__ = _refuse
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _refuse
    __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = __pow__ = __rpow__ = __divmod__ = _refuse
    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = __hash__ = _refuse
    __format__ = __str__ = __iter__ = __len__ = __getitem__ = __contains__ = _refuse

    def __repr__(self):
        return f"<uniform {self.name} withdrawn: grouped design installed>"


# ---- membership ---------------------------------------------------------------------------------------
def story_bands(num_floor, stories_per_band=STORIES_PER_BAND):
    """Story bands from the base; a last band shorter than the others is merged into the one below."""
    if type(num_floor) is not int or num_floor < 1:
        raise ValueError(f"num_floor must be a positive integer, got {num_floor!r}.")
    bands = [list(range(start, min(start + stories_per_band, num_floor + 1)))
             for start in range(1, num_floor + 1, stories_per_band)]
    if len(bands) > 1 and len(bands[-1]) < stories_per_band:
        bands[-2].extend(bands.pop())
    return bands


def band_label(band):
    return f"s{band[0]:02d}_{band[-1]:02d}"


def _on_core_ring(i, j, nx, ny):
    """(on an x-running side, on a y-running side) of the core ring for a node at (i, j)."""
    (xlo, xhi), (ylo, yhi) = core_lines(nx), core_lines(ny)
    on_x_side = j in (ylo, yhi) and xlo <= i <= xhi
    on_y_side = i in (xlo, xhi) and ylo <= j <= yhi
    return on_x_side, on_y_side


def _on_core_lines(i, j, nx, ny):
    """(on an x-running core line, on a y-running core line) for a node at (i, j) under the core-lines layout."""
    return j in core_lines(ny), i in core_lines(nx)


def _core_sides(i, j, nx, ny, layout):
    if layout == SFRS_LAYOUT_PERIMETER_CORE:
        return _on_core_ring(i, j, nx, ny)
    if layout == SFRS_LAYOUT_PERIMETER_CORE_LINES:
        return _on_core_lines(i, j, nx, ny)
    return False, False


def column_location(i, j, nx, ny, layout=SFRS_LAYOUT_PERIMETER):
    on_x, on_y = i in (0, nx), j in (0, ny)
    if on_x or on_y:
        return "corner" if on_x and on_y else "x_boundary_edge" if on_x else "y_boundary_edge"
    side_x, side_y = _core_sides(i, j, nx, ny, layout)
    if side_x and side_y:
        return "core_corner"
    if side_x or side_y:
        return "core_edge"
    return "interior"


def beam_location(member_type, i, j, nx, ny, layout=SFRS_LAYOUT_PERIMETER):
    if member_type not in ("beam_x", "beam_y"):
        raise ValueError(f"{member_type!r} is not a beam type.")
    if member_type == "beam_x" and j in (0, ny):
        return "edge"
    if member_type == "beam_y" and i in (0, nx):
        return "edge"
    if layout == SFRS_LAYOUT_PERIMETER_CORE:
        (xlo, xhi), (ylo, yhi) = core_lines(nx), core_lines(ny)
        if member_type == "beam_x" and j in (ylo, yhi) and xlo <= i < xhi:          # the span i -> i + 1 inside the ring
            return "core"
        if member_type == "beam_y" and i in (xlo, xhi) and ylo <= j < yhi:
            return "core"
    elif layout == SFRS_LAYOUT_PERIMETER_CORE_LINES:
        if member_type == "beam_x" and j in core_lines(ny):
            return "core"
        if member_type == "beam_y" and i in core_lines(nx):
            return "core"
    return "interior"


def group_id(band, member_type, location):
    return f"{band_label(band)}__{member_type}__{location}"


def column_sfrs_directions(i, j, nx, ny, layout=SFRS_LAYOUT_PERIMETER):
    """The directions in which a column at grid (i, j) is part of a seismic force-resisting frame: a column on an
    x-boundary line (i = 0 or nx) sits in a frame running along y and resists the y direction; one on a y-boundary
    line resists x; a corner resists both; under the perimeter-core layout a column on a core side resists that
    side's direction and a core corner both; any other column none."""
    directions = set()
    if i in (0, nx):
        directions.add("y")
    if j in (0, ny):
        directions.add("x")
    side_x, side_y = _core_sides(i, j, nx, ny, layout)
    if side_x:
        directions.add("x")
    if side_y:
        directions.add("y")
    return frozenset(directions)


def member_system(member_type, i, j, nx, ny, layout=SFRS_LAYOUT_PERIMETER):
    """Which system a member belongs to: SYSTEM_SFRS for every column and beam of a seismic force-resisting frame
    (the perimeter frames; the core ring too under the perimeter-core layout), SYSTEM_GRAVITY for the rest."""
    if member_type == "column":
        return SYSTEM_SFRS if column_sfrs_directions(i, j, nx, ny, layout) else SYSTEM_GRAVITY
    return SYSTEM_SFRS if beam_location(member_type, i, j, nx, ny, layout) in ("edge", "core") else SYSTEM_GRAVITY


def system_inventory(nx, ny, layout=SFRS_LAYOUT_PERIMETER):
    """Member counts per system for one story: how many columns and beams the SFRS and the gravity system hold."""
    counts = {SYSTEM_SFRS: {"column": 0, "beam_x": 0, "beam_y": 0}, SYSTEM_GRAVITY: {"column": 0, "beam_x": 0, "beam_y": 0}}
    for j in range(ny + 1):
        for i in range(nx + 1):
            counts[member_system("column", i, j, nx, ny, layout)]["column"] += 1
    for j in range(ny + 1):
        for i in range(nx):
            counts[member_system("beam_x", i, j, nx, ny, layout)]["beam_x"] += 1
    for j in range(ny):
        for i in range(nx + 1):
            counts[member_system("beam_y", i, j, nx, ny, layout)]["beam_y"] += 1
    return counts


def member_inventory(nx, ny, nz, policy_id=POLICY_ID):
    """Every physical member in tag order with its integer grid position, end nodes, group and system.

    ``story_or_floor`` is the story of a column (segment k-1 to k) or the floor of a beam. Node tags
    are Model.Build_Model.node_tag for these counts; element tags are the builders' own order.
    """
    for name, value in (("num_bay_x", nx), ("num_bay_y", ny), ("num_floor", nz)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    policy_of(policy_id)
    layout = layout_of(policy_id)
    if layout in (SFRS_LAYOUT_PERIMETER_CORE, SFRS_LAYOUT_PERIMETER_CORE_LINES):
        core_lines(nx), core_lines(ny)                       # at least 3 bays per direction, else refused
    per_level = (nx + 1) * (ny + 1)
    bands = bands_of(policy_id, nz)
    band_of = {k: band for band in bands for k in band}

    def node(k, i, j):
        return k * per_level + j * (nx + 1) + i + 1

    rows = []

    def add(k, i, j, member_type, node_i, node_j, location):
        rows.append({"member_tag": len(rows) + 1, "member_type": member_type, "story_or_floor": k, "grid_i": i, "grid_j": j,
                     "node_i": node_i, "node_j": node_j, "group_id": group_id(band_of[k], member_type, location),
                     "location_class": location, "band": band_label(band_of[k]),
                     "system": member_system(member_type, i, j, nx, ny, layout)})

    for k in range(1, nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                add(k, i, j, "column", node(k - 1, i, j), node(k, i, j), column_location(i, j, nx, ny, layout))
    for k in range(1, nz + 1):
        for j in range(ny + 1):
            for i in range(nx):
                add(k, i, j, "beam_x", node(k, i, j), node(k, i + 1, j), beam_location("beam_x", i, j, nx, ny, layout))
    for k in range(1, nz + 1):
        for j in range(ny):
            for i in range(nx + 1):
                add(k, i, j, "beam_y", node(k, i, j), node(k, i, j + 1), beam_location("beam_y", i, j, nx, ny, layout))
    return rows


def _canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_assignments(nx, ny, nz, policy_id=POLICY_ID):
    """The complete, deterministic membership map for these counts under a policy, with its identity."""
    policy = policy_of(policy_id)
    members = member_inventory(nx, ny, nz, policy_id)
    groups = {}
    for row in members:
        entry = groups.setdefault(row["group_id"], {"group_id": row["group_id"], "member_type": row["member_type"],
                                                    "band": row["band"], "stories_or_floors": set(),
                                                    "location_class": row["location_class"], "system": row["system"],
                                                    "member_tags": []})
        entry["stories_or_floors"].add(row["story_or_floor"])
        entry["member_tags"].append(row["member_tag"])
        if is_system_policy(policy_id):
            family = tie_of_location(row["member_type"], row["location_class"], policy_id)
            entry["design_tie"] = f"{row['band']}__{family}" if is_banded_policy(policy_id) else family
    group_rows = []
    for gid in sorted(groups):
        entry = groups[gid]
        group_rows.append({**entry, "stories_or_floors": sorted(entry["stories_or_floors"]), "member_count": len(entry["member_tags"])})
    payload = {"schema": SCHEMA, "policy": policy, "counts": {"num_bay_x": nx, "num_bay_y": ny, "num_floor": nz},
               "story_bands": bands_of(policy_id, nz), "groups": group_rows, "members": members}
    return {**payload, "sha256": hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()}


def assignment_problems(assignments, nx, ny, nz):
    """Why a membership map is not THE map of these counts; empty when it is.

    Every physical member has exactly one assignment, of its own type, at its own grid position, to
    the group its position defines. A missing, duplicate, wrong-type or geometrically inconsistent
    assignment is a problem; nothing is repaired.
    """
    problems = []
    if not isinstance(assignments, dict):
        return ["assignments is not an object"]
    if assignments.get("schema") != SCHEMA:
        problems.append(f"schema is {assignments.get('schema')!r}, expected {SCHEMA!r}")
    declared = (assignments.get("policy") or {}).get("id")
    if declared not in POLICIES:
        return problems + [f"grouping policy is {declared!r}, expected one of {sorted(POLICIES)}"]
    expected = build_assignments(nx, ny, nz, declared)
    if assignments.get("counts") != expected["counts"]:
        problems.append(f"counts are {assignments.get('counts')}, the model has {expected['counts']}")
    rows = assignments.get("members")
    if not isinstance(rows, list):
        return problems + ["members is missing"]
    by_tag, duplicates = {}, set()
    for row in rows:
        tag = row.get("member_tag") if isinstance(row, dict) else None
        if type(tag) is not int:
            problems.append(f"a member row has no integer member_tag: {row!r}"[:200])
            continue
        if tag in by_tag:
            duplicates.add(tag)
        by_tag[tag] = row
    if duplicates:
        problems.append(f"duplicate assignments for member tags {sorted(duplicates)[:12]}")
    wanted = {row["member_tag"]: row for row in expected["members"]}
    missing = sorted(set(wanted) - set(by_tag))
    extra = sorted(set(by_tag) - set(wanted))
    if missing:
        problems.append(f"{len(missing)} members have no assignment, e.g. {missing[:12]}")
    if extra:
        problems.append(f"{len(extra)} assignments name members the model does not have, e.g. {extra[:12]}")
    wrong = []
    for tag in sorted(set(wanted) & set(by_tag)):
        for key in ("member_type", "story_or_floor", "grid_i", "grid_j", "node_i", "node_j", "group_id", "location_class", "system"):
            if by_tag[tag].get(key) != wanted[tag][key]:
                wrong.append(f"member {tag}: {key} is {by_tag[tag].get(key)!r}, its position gives {wanted[tag][key]!r}")
                break
    if wrong:
        problems.append(f"{len(wrong)} assignments disagree with the member's type or position, e.g. " + "; ".join(wrong[:4]))
    listed = {g.get("group_id"): g for g in assignments.get("groups") or [] if isinstance(g, dict)}
    for group in expected["groups"]:
        got = listed.get(group["group_id"])
        if got is None:
            problems.append(f"group {group['group_id']} is missing")
        elif sorted(got.get("member_tags") or []) != group["member_tags"] or got.get("member_type") != group["member_type"]:
            problems.append(f"group {group['group_id']} lists other members or another member type")
    for gid in sorted(set(listed) - {g["group_id"] for g in expected["groups"]}):
        problems.append(f"group {gid!r} is not a group of these counts")
    if not problems and assignments.get("sha256") != expected["sha256"]:
        problems.append("the assignment digest does not match its content")
    return problems


# ---- what a group selected ----------------------------------------------------------------------------
@dataclass(frozen=True)
class MemberDesign:
    """The section, concrete strength and cage one design group selected (kip, inch, ksi)."""
    member_type: str                 # "column", "beam_x" or "beam_y"
    b_in: float
    h_in: float
    fc_ksi: float
    bar_size: int
    top_bars: int
    bot_bars: int
    side_bars: int
    stirrup_bar_size: int
    stirrup_legs: int
    stirrup_spacing_in: float
    stirrup_legs_by_direction: tuple | None = None       # columns: hoop legs (across_b_face, across_h_face)

    @property
    def is_column(self):
        return self.member_type == "column"

    @property
    def bar_area_in2(self):
        return sp.rebar_area(self.bar_size)

    @property
    def gross_area_in2(self):
        return self.b_in * self.h_in

    @property
    def legs_by_direction(self):
        """Column hoop legs as the design record writes them, or None when no per-direction count was selected."""
        if self.stirrup_legs_by_direction is None:
            return None
        return dict(zip(LEG_DIRECTIONS, self.stirrup_legs_by_direction))

    @property
    def longitudinal_bars(self):
        """Total longitudinal bars: columns count each side face once per face pair."""
        return self.top_bars + self.bot_bars + 2 * self.side_bars

    @property
    def longitudinal_area_in2(self):
        return self.longitudinal_bars * self.bar_area_in2

    def section_key(self):
        """What makes two members share one section and material definition in a model."""
        return (self.member_type if self.is_column else "beam", self.b_in, self.h_in, self.fc_ksi, self.bar_size, self.top_bars,
                self.bot_bars, self.side_bars, self.stirrup_bar_size, self.stirrup_legs, self.stirrup_spacing_in,
                self.stirrup_legs_by_direction)

    def form_key(self):
        """Formwork size: the concrete outline only."""
        return ("column" if self.is_column else "beam", self.b_in, self.h_in)


LEG_DIRECTIONS = ("across_b_face", "across_h_face")
_DESIGN_FIELDS = ("b_in", "h_in", "fc_ksi", "bar_size", "top_bars", "bot_bars", "side_bars", "stirrup_bar_size", "stirrup_legs",
                  "stirrup_spacing_in")


def design_problems(design, member_type):
    problems = []
    if not isinstance(design, MemberDesign):
        return [f"not a MemberDesign: {design!r}"]
    if design.member_type != member_type:
        problems.append(f"design is for {design.member_type!r}, the group holds {member_type!r} members")
    for name in ("b_in", "h_in", "fc_ksi", "stirrup_spacing_in"):
        value = getattr(design, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            problems.append(f"{name} = {value!r} is not a finite positive number")
    for name, lower in (("bar_size", 3), ("top_bars", 2), ("bot_bars", 2), ("side_bars", 0), ("stirrup_bar_size", 3), ("stirrup_legs", 2)):
        value = getattr(design, name)
        if type(value) is not int or value < lower:
            problems.append(f"{name} = {value!r} must be an integer of at least {lower}")
    if design.is_column:
        legs = design.stirrup_legs_by_direction
        if legs is not None and (len(legs) != 2 or any(type(v) is not int or v < 2 for v in legs)):
            problems.append(f"stirrup_legs_by_direction = {legs!r} must be two integers of at least 2")
    elif design.stirrup_legs_by_direction is not None:
        problems.append("stirrup_legs_by_direction applies to columns only")
    return problems


def uniform_member_design(member_type):
    """The explicit uniform adapter: the one column or beam design held in Structure_Parameters."""
    if member_type == "column":
        legs = sp.COL_STIRRUP_LEGS_BY_DIRECTION
        return MemberDesign("column", sp.B_COL, sp.H_COL, sp.FC_COL_KSI, sp.COL_BAR_SIZE, sp.COL_TOP_BARS, sp.COL_BOT_BARS,
                            sp.COL_SIDE_BARS, sp.COL_STIRRUP_BAR_SIZE, sp.COL_STIRRUP_LEGS, sp.COL_STIRRUP_SPACING,
                            None if legs is None else _legs_tuple(legs))
    if member_type in ("beam_x", "beam_y"):
        return MemberDesign(member_type, sp.B_BEAM, sp.H_BEAM, sp.FC_BEAM_KSI, sp.BEAM_BAR_SIZE, sp.BEAM_TOP_BARS, sp.BEAM_BOT_BARS,
                            sp.BEAM_SIDE_BARS, sp.BEAM_STIRRUP_BAR_SIZE, sp.BEAM_STIRRUP_LEGS, sp.BEAM_STIRRUP_SPACING)
    raise ValueError(f"Unknown member type {member_type!r}.")


@dataclass(frozen=True)
class ResolvedMember:
    """One physical member with its position, its group and the design that group selected."""
    member_tag: int
    member_type: str
    story_or_floor: int
    grid_i: int
    grid_j: int
    node_i: int
    node_j: int
    group_id: str
    location_class: str
    band: str
    design: MemberDesign

    @property
    def is_column(self):
        return self.member_type == "column"


class GroupedDesign:
    """A membership map with the design each group selected. Immutable in use: ``with_designs`` returns a new one."""

    def __init__(self, assignments, designs, _parent=None):
        # A state derived from a validated parent holds the parent's own assignment object (with_designs): validated once.
        if _parent is None or _parent.assignments is not assignments:
            counts = (assignments or {}).get("counts") or {}
            problems = assignment_problems(assignments, counts.get("num_bay_x"), counts.get("num_bay_y"), counts.get("num_floor")) \
                if all(type(counts.get(k)) is int for k in ("num_bay_x", "num_bay_y", "num_floor")) else ["counts are missing"]
            if problems:
                raise GroupedStateError("Member assignments are not valid: " + "; ".join(problems[:6]))
        self.assignments = assignments
        self.groups = _parent.groups if _parent is not None and _parent.assignments is assignments else {g["group_id"]: g for g in assignments["groups"]}
        self._identity, self._resolved = None, {}
        missing = sorted(set(self.groups) - set(designs))
        extra = sorted(set(designs) - set(self.groups))
        if missing or extra:
            raise GroupedStateError(f"Group designs do not cover the groups exactly: missing {missing[:6]}, unknown {extra[:6]}")
        bad = []
        for gid, group in self.groups.items():
            bad += [f"{gid}: {p}" for p in design_problems(designs[gid], group["member_type"])]
        if bad:
            raise GroupedStateError("Group designs are not valid: " + "; ".join(bad[:6]))
        self.designs = dict(designs)
        self._members = _parent._members if _parent is not None and _parent.assignments is assignments else {row["member_tag"]: row for row in assignments["members"]}
        # Under the system policy the groups of one design tie hold one design (the member type aside).
        for tie, groups in self.ties().items():
            keys = {replace(self.designs[gid], member_type="x").section_key() for gid in groups}
            if len(keys) > 1:
                raise GroupedStateError(f"The groups of design tie {tie!r} hold different designs: {sorted(groups)}; "
                                        "the system policy keeps one design per tie.")

    @property
    def policy_id(self):
        return self.assignments["policy"]["id"]

    def ties(self):
        """{tie name: [group ids]} under the system policy; empty under the band policy."""
        result = {}
        for gid, group in sorted(self.groups.items()):
            tie = group.get("design_tie")
            if tie is not None:
                result.setdefault(tie, []).append(gid)
        return result

    def tie_of(self, group_id):
        return self.groups[group_id].get("design_tie")

    def related_tie(self, tie, family):
        """Another system tie in the same height band (or the uniform policy's global tie)."""
        return tie[:-len(tie_kind(tie))] + family

    def system_of(self, group_id):
        return self.groups[group_id].get("system")

    def tie_designs(self):
        """{tie name: the design of its first group} under the system policy (one design per tie by construction)."""
        return {tie: self.designs[groups[0]] for tie, groups in self.ties().items()}

    def with_tied_designs(self, updates):
        """A new grouped design with whole ties changed: {tie name: design}; each group of the tie takes the design
        with its own member type. The receiver is untouched."""
        ties = self.ties()
        unknown = sorted(set(updates) - set(ties))
        if unknown:
            raise GroupedStateError(f"Unknown design ties {unknown[:6]}")
        changes = {}
        for tie, design in updates.items():
            for gid in ties[tie]:
                changes[gid] = replace(design, member_type=self.groups[gid]["member_type"])
        return self.with_designs(changes)

    @property
    def counts(self):
        return self.assignments["counts"]

    def member(self, member_tag):
        tag = int(member_tag)
        resolved = self._resolved.get(tag)
        if resolved is not None:
            return resolved
        row = self._members.get(tag)
        if row is None:
            raise GroupedStateError(f"Member {member_tag!r} has no assignment in the installed grouped design.")
        resolved = ResolvedMember(design=self.designs[row["group_id"]], **{k: row[k] for k in (
            "member_tag", "member_type", "story_or_floor", "grid_i", "grid_j", "node_i", "node_j", "group_id", "location_class", "band")})
        self._resolved[tag] = resolved                    # a frozen record of an immutable state
        return resolved

    def members(self, member_type=None):
        return [self.member(tag) for tag, row in self._members.items() if member_type is None or row["member_type"] == member_type]

    def with_designs(self, updates):
        """A new grouped design with some groups changed; the receiver is untouched (trial and rollback)."""
        unknown = sorted(set(updates) - set(self.groups))
        if unknown:
            raise GroupedStateError(f"Unknown groups {unknown[:6]}")
        return GroupedDesign(self.assignments, {**self.designs, **updates}, _parent=self)

    def is_uniform(self):
        """True when every column group and every beam group selected the same design (the equivalence fixture)."""
        keys = {}
        for gid, group in self.groups.items():
            keys.setdefault("column" if group["member_type"] == "column" else "beam", set()).add(
                replace(self.designs[gid], member_type="x").section_key())
        return all(len(v) == 1 for v in keys.values())

    def identity(self):
        if self._identity is None:
            payload = {"assignments_sha256": self.assignments["sha256"], "policy": self.policy_id,
                       "designs": {gid: _design_dict(self.designs[gid]) for gid in sorted(self.designs)}}
            self._identity = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
        return self._identity

    def to_record(self):
        """The grouped block of a design record: policy, explicit assignments, group designs, per-member geometry."""
        return {"schema": SCHEMA, "policy": self.assignments["policy"], "assignments": self.assignments,
                "designs": {gid: _design_dict(self.designs[gid]) for gid in sorted(self.designs)},
                "members": [{"member_tag": m.member_tag, "member_type": m.member_type, "story_or_floor": m.story_or_floor,
                             "grid_i": m.grid_i, "grid_j": m.grid_j, "node_i": m.node_i, "node_j": m.node_j,
                             "group_id": m.group_id, **_design_dict(m.design)} for m in self.members()],
                "distinct_form_sizes": self.distinct_form_sizes(), "uniform": self.is_uniform(), "sha256": self.identity()}

    def distinct_form_sizes(self):
        forms = {"column": set(), "beam": set()}
        for design in self.designs.values():
            forms[design.form_key()[0]].add(design.form_key()[1:])
        return {kind: sorted(list(v) for v in values) for kind, values in forms.items()}

    @classmethod
    def from_record(cls, block):
        if not isinstance(block, dict) or block.get("schema") != SCHEMA:
            raise GroupedStateError(f"Not a grouped design block (schema {None if not isinstance(block, dict) else block.get('schema')!r}).")
        designs = {gid: _design_from_dict(values) for gid, values in (block.get("designs") or {}).items()}
        state = cls(block.get("assignments"), designs)
        if block.get("sha256") != state.identity():
            raise GroupedStateError("The grouped design block does not match its digest; it was edited after it was written.")
        saved = {row.get("member_tag"): row for row in block.get("members") or []}
        for member in state.members():
            row = saved.get(member.member_tag)
            if row is None or any(row.get(k) != v for k, v in {"group_id": member.group_id, **_design_dict(member.design)}.items()):
                raise GroupedStateError(f"The saved per-member row of member {member.member_tag} disagrees with its group's design.")
        require_section_order(state)
        return state

    @classmethod
    def uniform(cls, nx=None, ny=None, nz=None, column=None, beam=None, policy_id=POLICY_ID):
        """Every group with the same column and beam design: the uniform record expanded into groups.

        An equivalence fixture and the seed of a grouped search; it prescribes nothing for that search.
        Defaults are the counts and the single designs of Structure_Parameters (read before any install).
        """
        nx = sp.NUM_BAY_X if nx is None else nx
        ny = sp.NUM_BAY_Y if ny is None else ny
        nz = sp.NUM_FLOOR if nz is None else nz
        column = column or uniform_member_design("column")
        beam = beam or uniform_member_design("beam_x")
        assignments = build_assignments(nx, ny, nz, policy_id)
        designs = {g["group_id"]: (column if g["member_type"] == "column" else replace(beam, member_type=g["member_type"]))
                   for g in assignments["groups"]}
        return cls(assignments, designs)


def _legs_tuple(legs):
    """(across_b_face, across_h_face) from the record's dict form."""
    if not isinstance(legs, dict) or set(legs) != set(LEG_DIRECTIONS):
        raise GroupedStateError(f"Column hoop legs by direction must name {LEG_DIRECTIONS}, got {legs!r}.")
    return tuple(legs[direction] for direction in LEG_DIRECTIONS)


def _design_dict(design):
    values = asdict(design)
    values["stirrup_legs_by_direction"] = design.legs_by_direction
    return values


def design_record(design):
    """A MemberDesign as the plain mapping records, registries and exports carry."""
    return _design_dict(design)


def _design_from_dict(values):
    values = dict(values)
    legs = values.get("stirrup_legs_by_direction")
    values["stirrup_legs_by_direction"] = None if legs is None else _legs_tuple(legs)
    return MemberDesign(**values)


# ---- the installed state and the canonical resolver ---------------------------------------------------
_ACTIVE = {"state": None, "withdrawn": None}


def active():
    """The installed grouped design, or None in the uniform mode."""
    return _ACTIVE["state"]


def is_grouped():
    return _ACTIVE["state"] is not None


def section_order_problems(state):
    """Hard size envelope for every system layout, independent of the sizing search.

    Apply the layout's column cap, and compare BOTH dimensions, not area, along corresponding physical
    member lines in the banded policies. A uniform system policy has only one band and no vertical pairs.
    The grouping policy gives one section to each type/location in a band, so adjacent groups represent all those lines.
    Trial states may be assembled before normalization; installing or importing an invalid state is refused.
    """
    if not is_system_policy(state.policy_id):
        return []
    from Design.Section_Design import column_size_cap_in
    cap = column_size_cap_in(layout_of(state.policy_id))
    problems, lines = [], {}
    for gid, group in state.groups.items():
        d = state.designs[gid]
        if d.is_column and max(d.b_in, d.h_in) > cap + 1e-9:
            problems.append(f"{gid}: column {d.b_in:g} x {d.h_in:g} exceeds {cap:g}-in cap")
        lines.setdefault((group['member_type'], group['location_class']), []).append(gid)
    for gids in lines.values():
        gids.sort(key=lambda g: min(state.groups[g]['stories_or_floors']))
        for lower, upper in zip(gids, gids[1:]):
            a,b = state.designs[lower],state.designs[upper]
            for dim in ('b_in','h_in'):
                if getattr(b,dim) > getattr(a,dim) + 1e-9:
                    problems.append(f"{upper}: {dim} {getattr(b,dim):g} in exceeds the section below "
                                    f"{lower} ({getattr(a,dim):g} in); upward section growth is forbidden")
    return problems


def require_section_order(state):
    problems = section_order_problems(state)
    if problems:
        raise GroupedStateError("Hard section-size rule: " + "; ".join(problems[:8]))


def install(state):
    """Put a grouped design in force. The uniform section and cage values of Structure_Parameters are
    withdrawn (any use raises) until ``clear``; the model counts must be the assignments' counts."""
    if not isinstance(state, GroupedDesign):
        raise GroupedStateError("install() takes a GroupedDesign.")
    counts = {"num_bay_x": sp.NUM_BAY_X, "num_bay_y": sp.NUM_BAY_Y, "num_floor": sp.NUM_FLOOR}
    if state.counts != counts:
        raise GroupedStateError(f"The grouped design is for counts {state.counts}; the model has {counts}.")
    require_section_order(state)
    if _ACTIVE["state"] is None:
        _ACTIVE["withdrawn"] = {key: getattr(sp, key) for key in UNIFORM_SECTION_KEYS}
        for key in UNIFORM_SECTION_KEYS:
            setattr(sp, key, _UniformValueWithdrawn(key))
    sp.UNIFORM_SECTIONS_WITHDRAWN = True
    _ACTIVE["state"] = state
    return state


def clear():
    """Leave the grouped mode and give the uniform values back as they were before ``install``."""
    if _ACTIVE["state"] is not None:
        for key, value in (_ACTIVE["withdrawn"] or {}).items():
            setattr(sp, key, value)
    sp.UNIFORM_SECTIONS_WITHDRAWN = False
    _ACTIVE["state"], _ACTIVE["withdrawn"] = None, None


@contextlib.contextmanager
def installed(state):
    """Put ``state`` in force for a block and restore what was installed before (a trial design, or none)."""
    previous = _ACTIVE["state"]
    install(state)
    try:
        yield state
    finally:
        if previous is None:
            clear()
        else:
            install(previous)


def member_position(member_tag):
    """Type and integer grid position of a physical member from the model counts (both modes)."""
    nx, ny, nz = sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR
    tag = int(member_tag)
    n_col, n_bx, n_by = nz * (nx + 1) * (ny + 1), nz * nx * (ny + 1), nz * (nx + 1) * ny
    if not 1 <= tag <= n_col + n_bx + n_by:
        raise GroupedStateError(f"Member tag {member_tag!r} is not a physical member of a {nx} x {ny} x {nz} frame.")
    if tag <= n_col:
        k, rest = divmod(tag - 1, (nx + 1) * (ny + 1))
        j, i = divmod(rest, nx + 1)
        return "column", k + 1, i, j
    if tag <= n_col + n_bx:
        k, rest = divmod(tag - n_col - 1, nx * (ny + 1))
        j, i = divmod(rest, nx)
        return "beam_x", k + 1, i, j
    k, rest = divmod(tag - n_col - n_bx - 1, (nx + 1) * ny)
    j, i = divmod(rest, nx + 1)
    return "beam_y", k + 1, i, j


def resolve(member_tag):
    """THE resolver: physical member -> group -> selected section, material and reinforcement.

    Grouped mode: from the installed design; an unassigned member raises. Uniform mode: the member's
    position and group are those the policy defines, and its design is the single column or beam
    design of Structure_Parameters (the explicit uniform adapter).
    """
    state = _ACTIVE["state"]
    if state is not None:
        return state.member(member_tag)
    member_type, k, i, j = member_position(member_tag)
    nx, ny, nz = sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR
    per_level = (nx + 1) * (ny + 1)
    node = lambda level, a, b: level * per_level + b * (nx + 1) + a + 1          # noqa: E731
    band = next(b for b in story_bands(nz) if k in b)
    if member_type == "column":
        location, node_i, node_j = column_location(i, j, nx, ny), node(k - 1, i, j), node(k, i, j)
    elif member_type == "beam_x":
        location, node_i, node_j = beam_location("beam_x", i, j, nx, ny), node(k, i, j), node(k, i + 1, j)
    else:
        location, node_i, node_j = beam_location("beam_y", i, j, nx, ny), node(k, i, j), node(k, i, j + 1)
    return ResolvedMember(int(member_tag), member_type, k, i, j, node_i, node_j, group_id(band, member_type, location), location,
                          band_label(band), uniform_member_design(member_type))


def design_of(member_tag):
    return resolve(member_tag).design


def all_members(member_type=None):
    """Every physical member resolved, in tag order (both modes)."""
    nx, ny, nz = sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR
    total = nz * ((nx + 1) * (ny + 1) + nx * (ny + 1) + (nx + 1) * ny)
    members = [resolve(tag) for tag in range(1, total + 1)]
    return members if member_type is None else [m for m in members if m.member_type == member_type]


def column_at(story, i, j):
    """The column of story ``story`` (segment story-1 to story) at grid (i, j)."""
    nx, ny, nz = sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR
    if not (1 <= story <= nz and 0 <= i <= nx and 0 <= j <= ny):
        raise GroupedStateError(f"No column at story {story}, grid ({i}, {j}).")
    return resolve((story - 1) * (nx + 1) * (ny + 1) + j * (nx + 1) + i + 1)


def beam_at(member_type, floor, i, j):
    """The beam of ``member_type`` at floor ``floor`` starting at grid (i, j)."""
    nx, ny, nz = sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR
    n_col = nz * (nx + 1) * (ny + 1)
    if member_type == "beam_x":
        if not (1 <= floor <= nz and 0 <= i < nx and 0 <= j <= ny):
            raise GroupedStateError(f"No X beam at floor {floor}, grid ({i}, {j}).")
        return resolve(n_col + (floor - 1) * nx * (ny + 1) + j * nx + i + 1)
    if member_type == "beam_y":
        if not (1 <= floor <= nz and 0 <= i <= nx and 0 <= j < ny):
            raise GroupedStateError(f"No Y beam at floor {floor}, grid ({i}, {j}).")
        return resolve(n_col + nz * nx * (ny + 1) + (floor - 1) * (nx + 1) * ny + j * (nx + 1) + i + 1)
    raise ValueError(f"{member_type!r} is not a beam type.")


def joint_members(level, i, j):
    """The members that actually frame into the joint at ``level`` (0 is the base), grid (i, j).

    Returns columns below and above and the X and Y beams on each side, each a ResolvedMember or None.
    At a band boundary the column below and the column above belong to different groups; at the roof
    there is no column above; at the base there are no beams.
    """
    nx, ny, nz = sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR
    if not (0 <= level <= nz and 0 <= i <= nx and 0 <= j <= ny):
        raise GroupedStateError(f"No joint at level {level}, grid ({i}, {j}).")
    joint = {"level": level, "grid_i": i, "grid_j": j,
             "column_below": column_at(level, i, j) if level >= 1 else None,
             "column_above": column_at(level + 1, i, j) if level < nz else None,
             "beam_x_minus": None, "beam_x_plus": None, "beam_y_minus": None, "beam_y_plus": None}
    if level >= 1:
        if i > 0:
            joint["beam_x_minus"] = beam_at("beam_x", level, i - 1, j)
        if i < nx:
            joint["beam_x_plus"] = beam_at("beam_x", level, i, j)
        if j > 0:
            joint["beam_y_minus"] = beam_at("beam_y", level, i, j - 1)
        if j < ny:
            joint["beam_y_plus"] = beam_at("beam_y", level, i, j)
    return joint
