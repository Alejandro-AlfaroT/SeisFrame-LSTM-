"""The strength of the story below the top, looked at while the bars of the top frame columns are chosen (opt-in, 2026-12-22).

ASCE 7-22 12.3.3.1 does not permit, in Seismic Design Categories E and F, a story below 80 percent of the strength of the story
above; 12.3.3.2 does not permit one below 65 percent in Category D. The story at risk is the one just below the top: at the roof one
column end takes the whole strength of the beams, at a floor the columns above and below share it. The choice of column bars
(Group_Selection.select_column_chain) ranks the admissible cages by the use of their strength and by steel and does not read that
ratio, so it can pass over lighter top bars that would meet it (study of 2026-12-22).

``RebarConfig.top_column_bars = "story_strength_v1"`` makes the ratio a preference of that choice. The column lines that keep it are
tried first, in the usual order of the cage pools. A line whose beam bars pass between the column bars is never given up for one
that keeps the ratio and blocks them. Where no line keeps it the choice is the ordinary one. Every rule of the selection (strength,
18.7.3.2, transitions, bar bond, hoops, lanes) holds as without the option, and a line that already keeps the ratio stays chosen.

The ratio is an estimate by the story mechanism of the check itself (SMRF_Conventional_Story.story_shear) on what the selection
knows: the column strengths of its P-M diagrams, the beam sums of its strong-column screen, and the gravity axial forces as the mean
of the signed seismic combinations of one gravity family. The evaluation decides (demands.vertical_strength_regularity).
"""
from __future__ import annotations

import Structure_Parameters as sp
from Model import Member_Groups as mg
from Model import Member_Properties as mp
from Model.IMK_Calibration import column_moment_at_axial

METHOD = "story_strength_v1"
METHODS = (METHOD,)


def declared(cfg):
    """The method the configuration names, or None. An unknown name is refused."""
    method = getattr(getattr(cfg, "rebar", None), "top_column_bars", None)
    if method is not None and method not in METHODS:
        raise ValueError(f"top_column_bars must be None or one of {METHODS}, got {method!r}")
    return method


def limit_ratio(risk_category):
    """(the least ratio of a story's strength to that of the story above, or None, the Seismic Design Category)."""
    from Design.Grouped_Design import VERTICAL_THRESHOLDS as limits
    from Design.SMRF_Demands import seismic_design_category
    category = seismic_design_category(sp.ASCE_SDS, sp.ASCE_SD1, sp.ASCE_S1, risk_category)
    if category in ("E", "F"):
        return limits["weak_story_4a"]["sdc_e_f_permitted_at_or_above"], category
    return (limits["extreme_weak_story_4b"]["ratio_to_story_above"] if category == "D" else None), category


def gravity_axials(actions, tags):
    """{tag: {end: kip}}: the mean over the signed combinations of the first gravity family with earthquake load, or None when
    their signs do not cancel."""
    def family(action):
        return action.get("dead"), action.get("live"), action.get("live_pattern", "all")
    seismic = [a for a in actions if a.get("ex") or a.get("ey")]
    signed = [a for a in seismic if family(a) == family(seismic[0])]
    if not signed or any(abs(sum(float(a.get(e) or 0.0) for a in signed)) > 1e-9 for e in ("ex", "ey")):
        return None
    return {tag: {end: sum(float(a["members"][str(tag)][f"axial_{end}_kip"]) for a in signed) / len(signed) for end in ("i", "j")}
            for tag in tags}


class StoryRule:
    """The estimated ratio of the story below the top to the top story for a cage of the top band and one of the band below.
    Frame columns of another design family keep the cages installed in the state."""

    def __init__(self, state, chain, actions, beam_sums, limit):
        from Design.Group_Capacity import column_clear_heights
        layout, nx, ny, self.top_story = mg.layout_of(state.policy_id), sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR
        self.limit, self.beam_sums = limit, beam_sums
        self.columns = {(m.story_or_floor, m.grid_i, m.grid_j): m for m in state.members("column")
                        if m.story_or_floor >= self.top_story - 2 and mg.column_sfrs_directions(m.grid_i, m.grid_j, nx, ny, layout)}
        self.directions = {(i, j): mg.column_sfrs_directions(i, j, nx, ny, layout) for _story, i, j in self.columns}
        self.axials = gravity_axials(actions, [m.member_tag for m in self.columns.values()])
        with mg.installed(state):
            self.heights = {m.member_tag: column_clear_heights(m)["physical"] for m in self.columns.values()}
        self.top, self.below = set(chain[-1]), set(chain[-2]) if len(chain) > 1 else set()
        self.reads_below = any(m.group_id in self.below for m in self.columns.values())
        self._diagrams, self._moments, self._ratios = {}, {}, {}

    def _nominal(self, member, axis, end, design):
        key = (design, axis, member.member_tag, end)
        if key not in self._moments:
            if (design, axis) not in self._diagrams:
                self._diagrams[design, axis] = mp.column_pm_diagram(design, "h" if axis == "x" else "b")
            self._moments[key] = column_moment_at_axial(self.axials[member.member_tag][end], self._diagrams[design, axis])
        return self._moments[key]

    def ratio(self, below, top):
        """The lesser ratio of the two directions with ``top`` in the top band and ``below`` in the band under it."""
        key = (below if self.reads_below else None, top)
        if key not in self._ratios:
            from Design.SMRF_Conventional_Story import story_shear

            def nominal(member, axis, end):
                design = top if member.group_id in self.top else below if member.group_id in self.below else member.design
                return self._nominal(member, axis, end, design)

            def strength(story, axis):
                return min(story_shear(story, axis, sign, self.columns, lambda i, j, a: a in self.directions[i, j], nominal,
                                       lambda level, member, a, s: self.beam_sums[level, member.grid_i, member.grid_j][a][s],
                                       lambda member: self.heights[member.member_tag])[0] for sign in ("positive", "negative"))
            self._ratios[key] = min(strength(self.top_story - 1, axis) / strength(self.top_story, axis) for axis in ("x", "y"))
        return self._ratios[key]

    def holds(self, below, top):
        return self.ratio(below, top) >= self.limit

    def report(self, below, top):
        ratio = self.ratio(below, top)
        return {"method": METHOD, "status": "kept" if ratio >= self.limit else "not_kept", "story": self.top_story - 1,
                "estimated_ratio_to_story_above": round(ratio, 4), "limit": self.limit}


def rule_for(state, chain, actions, cfg, beam_sums):
    """(StoryRule or None, report block or None) for one column line. ``beam_sums`` is called only when a rule is built and gives
    {(level, i, j): {axis: {sign: kip-in}}}. A line without frame columns, or a run without the option, gets (None, None); a line the
    ratio cannot be formed or has no limit for gets no rule and the reason."""
    if declared(cfg) is None:
        return None, None
    layout = mg.layout_of(state.policy_id)
    if not any(mg.column_sfrs_directions(state.member(tag).grid_i, state.member(tag).grid_j, sp.NUM_BAY_X, sp.NUM_BAY_Y, layout)
               for gid in chain[-1] for tag in state.groups[gid]["member_tags"]):
        return None, None

    def without(reason):
        return None, {"method": METHOD, "status": "not_applied", "reason": reason}
    limit, category = limit_ratio(cfg.demands.risk_category)
    if limit is None:
        return without(f"no limit on the ratio of story strengths in Seismic Design Category {category}")
    if sp.NUM_FLOOR < 2:
        return without("one story")
    if sp.SLAB_THICKNESS_IN is None:
        return without("no slab: the beam strengths at the joints are not summed")
    if sp.NUM_FLOOR not in state.groups[chain[-1][0]]["stories_or_floors"]:
        return without("the line does not reach the top story")
    rule = StoryRule(state, chain, actions, beam_sums(), limit)
    if rule.axials is None:
        return without("the signed seismic combinations do not give the gravity axial forces")
    return rule, None
