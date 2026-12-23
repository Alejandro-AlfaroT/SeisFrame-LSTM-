"""The grouped design record: built from a search result, applied to the model, and qualified (2026-10-02).

A grouped record (schema ``rc_smrf_grouped_candidate_v1``) is the grouped counterpart of the uniform
design record of Design_Driver. It has no ``sections`` and no ``reinforcement`` block: the frame is its
``member_groups`` block (explicit assignments, each group's selected design, one resolved row per
physical member), and nothing in it can be installed into the uniform section values of
Structure_Parameters. A uniform consumer that is handed one fails on the missing keys instead of
reading a summary.

  build_record              the final candidate of Design.Grouped_Search with its evidence, the candidate
                            log, the retained tradeoffs and the stop reason;
  apply_grouped_design      validates a saved record against the running model and installs it (the grouped
                            design, the slab, the by-floor transfer, the slab layout); all or nothing;
  qualify_grouped_design    recomputes the capacity design, the member strengths, the quantities, the weight
                            ledger and the story-by-story regularity evidence from the record and consumes
                            only the recomputed objects; items that rest on reviews not made stay
                            ``not_evaluated``;
  load_or_create_grouped_design
                            the cached entry point: a record made under other inputs, source, grouping,
                            seed or search policy is refused, never relabelled.

Nothing here asserts a verification or lifts Design.SMRF_Qualification.GENERATION_RELEASE_READY.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import math
import os
import types
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import openseespy.opensees as ops

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design import Concrete_Grades as cg
from Design import Design_Driver as driver
from Design import Group_Capacity as capacity_design
from Design import Group_Checks as group_checks
from Design import Group_Selection as selection
from Design import Grouped_Design as gd
from Design import Grouped_Search as gs
from Design import SMRF_Floor_Sections as floor_sections
from Design import SMRF_Transitions as transition_rules
from Design.Section_Design import beam_geometry_clause
from Design.SMRF_Common import awaiting_review, make_check, not_evaluated, summarize_checks
from Model import Member_Bar_Layers as bar_layers
from Model import Member_Groups as mg
from Model import Member_Properties as mp

SCHEMA = gd.SCHEMA
ARTIFACT_NAME = "grouped_design.json"
CANDIDATE_LOG_NAME = "grouped_candidates.jsonl"
QUALIFICATION_VERSION = "grouped_qualification_v4_computed_common_actions_replay"
# The search log's decision for a candidate that passes the preliminary screen: "screen_passed" since 2026-10-30
# ("feasible" in records written before; it meant the same screen, never the complete code check).
SCREEN_PASSED_DECISIONS = ("screen_passed", "feasible")
# Placeholder cages of an explicit-section seed. Every group's reinforcement is selected by the first
# evaluation; these only make the seed a complete MemberDesign.
NOMINAL_COLUMN_CAGE = {"bar_size": 8, "top_bars": 3, "bot_bars": 3, "side_bars": 1, "stirrup_bar_size": 4, "stirrup_legs": 3,
                       "stirrup_spacing_in": 4.0, "stirrup_legs_by_direction": (3, 3)}
NOMINAL_BEAM_CAGE = {"bar_size": 8, "top_bars": 3, "bot_bars": 3, "side_bars": 0, "stirrup_bar_size": 4, "stirrup_legs": 2,
                     "stirrup_spacing_in": 4.0}
# Model state a grouped record installs besides the grouped design itself.
_STATE_KEYS = ("SLAB_THICKNESS_IN", "FLOOR_SUPERIMPOSED_DEAD_LOAD_KSF", "SEISMIC_LIVE_LOAD_FRACTION", "AGGREGATE_MAX_SIZE_IN",
               "REINFORCEMENT_SPECIFICATION", "MATERIAL_EXPOSURE", "FLOOR_TRANSFER", "SLAB_REINFORCEMENT", "SLAB_ACTIONS",
               "BEAM_BAR_STACKING", "BEAM_BAR_MAX_LAYERS", "BEAM_BAR_LAYER_ORDER", "JOINT_SHEAR_CATEGORIES",
               "BEAM_CLEAR_COVER_IN", "COL_CLEAR_COVER_IN", "FY_KSI", "DETAIL_BASIS", "BEAM_TORSION_DESIGN",
               "CONCRETE_GRADE_POLICY")
LIMITATIONS = (
    "Column transitions follow the declared rules of Design.SMRF_Transitions (" + transition_rules.RULES_ID + "): a limited "
    "supported scope, not a statement that no other detail can be built. Actual offset bends, hoop/crosstie engagement, "
    "lap/device envelopes, roof development and reduced-column restraint are checked per physical context. A computed "
    "failure rejects that detail; missing product qualification or development evidence remains unknown. Nominal "
    "geometry checks do not replace fabrication tolerances, inspection or construction qualification.",
    "Concrete grades step up before any section grows (strength, then reinforcement, then size; Design.Grouped_Search) "
    "and are not stepped back down after a size grows: no size is shown to be a minimum, and no geometry infeasible, "
    "over the full material domain.",
    "Under the system policy the gravity beams carry closed stirrups throughout the length at not more than d/2 "
    "(ACI 318-19 18.14.3.2(a), Table 9.7.6.2.2) sized for the 18.6.5 shear, and the gravity columns keep 18.7.5 in full "
    "(18.14.3.3(c)); the 18.6.4 hinge-zone and 18.6.3.2 strength-balance rules are not applied to gravity beams; the "
    "Chapter 15 joint strength of a joint direction outside the SFRS uses the Table 18.8.4.3 row of the same joint (at or "
    "below the Table 15.4.2.3 value) unless the run declares the Chapter 15 table itself, which the capacity design then "
    "states (gravity_joint_strength_basis).",
    "Concrete grades are one per grade family over the full height (Design.Concrete_Grades, " + cg.POLICY_ID + "): under "
    "the two-system policies the special-frame columns (6-10 ksi), the gravity columns (5-7 ksi from 5 ksi, "
    + cg.DECISION_ID + ") and the beams; gravity beams share the special-frame beam grade until a slab, pour-boundary and "
    "flange-concrete rule for two beam grades on one floor is decided (materials.concrete_grades.gravity_beams states "
    "whether that grade lies on the gravity ladder). Group-specific grades within a family are not available.",
    "Square columns; opposite sides of the plan share a group; the recorded story-band rule is a research policy, not a code rule.",
    "Connected full-frame nominal story strength is available only where the saved equilibrium and dual verification "
    "certificates reproduce on the actual member capacities and gravity actions. Missing or failed proof leaves "
    "strength regularity unresolved; a saved status or a separate human review cannot supply that calculation.",
    "Nonlinear model scope: IMK member hinges with rigid centerline joints. Fiber members, scissors joint springs and the "
    "floor compatibility, cut-region, nodal-cut and composite-section diagnostics refuse a grouped design.",
    "Quantities include the explicit physical longitudinal runs, owned hooks, lap steel, selected coupler envelopes, "
    "transverse fabrication paths and roof extensions without duplicate ownership. They exclude waste and "
    "unmodeled construction allowances; product volume is not an asserted purchase price.",
)


def _limitations():
    notes = list(LIMITATIONS)
    if aci.is_2025():
        notes[2] = ("Gravity members follow the 18.14 branch with Chapter 15 gravity joint strengths. "
                    "Member shear uses the lower strength factor. High axial compression requires separate "
                    "hoop evidence. Mechanical splice classes need product and location evidence.")
        notes.append("The conventional slab support check considers the plate gravity transfers only. "
                     "Lateral slab moment transfer, mesh convergence of local stresses and developed local "
                     "steel above the 8.6.1.2 trigger need separate evidence.")
    return notes + cg.limitation_notes()


class GroupedDesignNotFound(RuntimeError):
    """The bounded search ended without a feasible design. ``search`` carries the log and the stop reason."""

    def __init__(self, message, search):
        super().__init__(message)
        self.search = search


def _canonical(value):
    """The JSON form a saved record has (string keys, lists), so in-memory and reloaded evidence compare alike."""
    return json.loads(json.dumps(gd._json_safe(value), allow_nan=False))


def _sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def differences(saved, recomputed, path="", tolerance=1e-9, limit=12, found=None):
    """Paths at which two JSON-like values differ (numbers within a relative and absolute tolerance)."""
    found = [] if found is None else found
    if len(found) >= limit:
        return found
    if isinstance(saved, dict) and isinstance(recomputed, dict):
        for key in sorted(set(saved) | set(recomputed), key=str):
            if key not in saved or key not in recomputed:
                found.append(f"{path}/{key}: only in the {'recomputed' if key not in saved else 'saved'} evidence")
            else:
                differences(saved[key], recomputed[key], f"{path}/{key}", tolerance, limit, found)
            if len(found) >= limit:
                break
    elif isinstance(saved, list) and isinstance(recomputed, list):
        if len(saved) != len(recomputed):
            found.append(f"{path}: {len(saved)} saved entries, {len(recomputed)} recomputed")
        else:
            for index, (a, b) in enumerate(zip(saved, recomputed)):
                differences(a, b, f"{path}[{index}]", tolerance, limit, found)
                if len(found) >= limit:
                    break
    elif (isinstance(saved, (int, float)) and isinstance(recomputed, (int, float))
          and not isinstance(saved, bool) and not isinstance(recomputed, bool)):
        if not math.isclose(saved, recomputed, rel_tol=tolerance, abs_tol=tolerance):
            found.append(f"{path}: {saved!r} saved, {recomputed!r} recomputed")
    elif saved != recomputed:
        found.append(f"{path}: {saved!r} saved, {recomputed!r} recomputed")
    return found


# ---- seeds -----------------------------------------------------------------------------------------------------
def _require_seed_sections(column, beam):
    for name, values in (("column", column), ("beam", beam)):
        if len(values) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                                   for v in values):
            raise ValueError(f"The seed {name} section is (b_in, h_in, fc_ksi), finite and positive; got {values!r}.")
    if column[0] != column[1]:
        raise ValueError(f"The grouped search keeps square columns; the seed column is {column[0]:g} x {column[1]:g}.")


def _seed_grades(state):
    """The grade families of a seed at their starting grades (Design.Concrete_Grades.seeded) and their description."""
    state = cg.seeded(state)
    return state, {"policy": cg.active_policy_id(),
                   "families": {family: cg.grade(state, family) for family in cg.families(state.policy_id)},
                   "rule": ("a family with a declared start (the gravity ladder, 5 ksi) starts there whatever grade the "
                            "seed sections carry; the other families start at the seed's grade")}


# The seeds made of explicit sections; the layout ladder re-seeds from either. A system seed (2026-11-14) is one whose
# gravity system starts on its own sections.
SEED_KIND_UNIFORM = "explicit_uniform_sections"
SEED_KIND_SYSTEM = "explicit_system_sections"
SEED_SECTION_KINDS = (SEED_KIND_UNIFORM, SEED_KIND_SYSTEM)


def _gravity_seed_sections(column, beam, gravity_column, gravity_beam, policy_id):
    """{tie kind: (b_in, h_in)} of the gravity system's own starting sections; empty when none is given.

    A gravity start exists only under a two-system policy and is a size only (the gravity grades start on their own
    ladder, Design.Concrete_Grades). It never exceeds the frame's starting section, the rule every later state keeps
    (Design.Grouped_Search.system_coupling_problem: the gravity sections never exceed the perimeter-frame sections)."""
    given = {kind: values for kind, values in (("gravity_column", gravity_column), ("gravity_beam", gravity_beam))
             if values is not None}
    if not given:
        return {}
    if not mg.is_system_policy(policy_id):
        raise ValueError(f"A gravity starting section needs a two-system grouping policy; {policy_id!r} has no gravity "
                         "system.")
    result = {}
    for kind, values in given.items():
        values = tuple(values)
        if len(values) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                                   for v in values):
            raise ValueError(f"The seed {kind} section is (b_in, h_in), finite and positive; got {values!r}.")
        b, h = float(values[0]), float(values[1])
        if kind == "gravity_column" and b != h:
            raise ValueError(f"The grouped search keeps square columns; the seed gravity column is {b:g} x {h:g}.")
        frame = column if kind == "gravity_column" else beam
        if b > frame[0] + 1e-9 or h > frame[1] + 1e-9:
            raise ValueError(f"The seed {kind} section {b:g} x {h:g} in exceeds the frame's {frame[0]:g} x {frame[1]:g} in; "
                             "the gravity sections never exceed the perimeter-frame sections.")
        result[kind] = (b, h)
    return result


def seed_from_sections(column, beam, policy_id=mg.POLICY_ID, gravity_column=None, gravity_beam=None):
    """(GroupedDesign, description): every group starts on one column and one beam section (b, h, fc), under the
    grouping policy ``policy_id`` (the band policy, or the two-system policy of 2026-10-16). The seed's grades are the
    special-frame grades; the gravity columns of a two-system policy start at the gravity ladder's 5 ksi
    (Design.Concrete_Grades), so a column the policy's layout brings into the SFRS takes the special-frame grade.

    ``gravity_column`` / ``gravity_beam`` (b, h), 2026-11-14: under a two-system policy the gravity ties start on these
    sections instead of the frame's (``_gravity_seed_sections``). Without them the seed and its description are the
    earlier ones."""
    column, beam = tuple(float(v) for v in column), tuple(float(v) for v in beam)
    _require_seed_sections(column, beam)
    gravity = _gravity_seed_sections(column, beam, gravity_column, gravity_beam, policy_id)
    state = mg.GroupedDesign.uniform(sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR,
                                     mg.MemberDesign("column", *column, **NOMINAL_COLUMN_CAGE),
                                     mg.MemberDesign("beam_x", *beam, **NOMINAL_BEAM_CAGE), policy_id=policy_id)
    if gravity:
        state = state.with_tied_designs({
            tie: replace(design, b_in=gravity[mg.tie_kind(tie)][0], h_in=gravity[mg.tie_kind(tie)][1])
            for tie, design in state.tie_designs().items() if mg.tie_kind(tie) in gravity})
    state, grades = _seed_grades(state)
    description = {"kind": SEED_KIND_UNIFORM, "column": list(column), "beam": list(beam), "grouping_policy": policy_id,
                   "concrete_grades": grades,
                   "note": ("where the search starts, not a lower or upper bound on any group; the cages are placeholders "
                            "and every group's reinforcement is selected by the first evaluation")}
    if gravity:
        description["kind"] = SEED_KIND_SYSTEM
        for kind, size in sorted(gravity.items()):
            description[kind] = list(size)
    return state, description


def seed_from_uniform_record(record, policy_id=mg.POLICY_ID):
    """(GroupedDesign, description): a saved uniform design expanded into its groups (the equivalence fixture)."""
    sections, rebar = record["sections"], record["reinforcement"]
    column = (sections["b_col_in"], sections["h_col_in"], sections["fc_col_ksi"])
    beam = (sections["b_beam_in"], sections["h_beam_in"], sections["fc_beam_ksi"])
    _require_seed_sections(column, beam)
    legs = rebar.get("col_stirrup_legs_by_direction")
    state = mg.GroupedDesign.uniform(
        sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR,
        mg.MemberDesign("column", *column, rebar["col_bar_size"], rebar["col_top_bars"], rebar["col_bot_bars"],
                        rebar["col_side_bars"], rebar["col_stirrup_bar_size"], rebar["col_stirrup_legs"],
                        rebar["col_stirrup_spacing_in"], None if legs is None else mg._legs_tuple(legs)),
        mg.MemberDesign("beam_x", *beam, rebar["beam_bar_size"], rebar["beam_top_bars"], rebar["beam_bot_bars"],
                        rebar["beam_side_bars"], rebar["beam_stirrup_bar_size"], rebar["beam_stirrup_legs"],
                        rebar["beam_stirrup_spacing_in"]), policy_id=policy_id)
    # A new gravity search starts at the gravity ladder's 5 ksi whatever grade the uniform design used.
    state, grades = _seed_grades(state)
    return state, {"kind": "uniform_design_record", "column": list(column), "beam": list(beam), "grouping_policy": policy_id,
                   "concrete_grades": grades,
                   "source_schema": record.get("schema_version"),
                   "source_request_sha256": (record.get("request_identity") or {}).get("sha256"),
                   "note": "the saved uniform design expanded into its groups; the search may change any group"}


# ---- identity --------------------------------------------------------------------------------------------------
def grouped_request_identity(cfg=None, seed=None, policy=None, grouping_policy_id=None):
    """Portable identity of a grouped design request: the uniform request's inputs, policy and source, plus the
    grouping policy and assignments, the seed, the search policy and budget, and the declared rule versions.
    The grouping policy is ``grouping_policy_id``, else the seed's ``grouping_policy``, else the band policy."""
    if mg.is_grouped():
        raise mg.GroupedStateError("A grouped request identity is built before a grouped design is installed.")
    policy = policy or gs.SearchPolicy()
    base = driver.design_request_identity(cfg)
    policy_id = grouping_policy_id or (seed or {}).get("grouping_policy") or mg.POLICY_ID
    assignments = mg.build_assignments(sp.NUM_BAY_X, sp.NUM_BAY_Y, sp.NUM_FLOOR, policy_id)
    payload = {"schema": SCHEMA, "inputs": base["inputs"], "policy": base["policy"], "source_sha256": base["source_sha256"],
               "uniform_request_sha256": base["sha256"],
               "grouping": {"policy_id": policy_id, "policy": mg.policy_of(policy_id), "assignments_sha256": assignments["sha256"],
                            "group_count": len(assignments["groups"])},
               "seed": seed,
               "search": {"version": gs.SEARCH_VERSION, **asdict(policy),
                          "steel_grade_retry_rule": gs.STEEL_GRADE_RETRY_RULE,
                          "max_column_size_step_in": gs.MAX_COLUMN_SIZE_STEP_IN,
                          "max_beam_reduction_options": gs.MAX_BEAM_REDUCTION_OPTIONS},
               "rules": {"evaluation": gd.EVALUATION_VERSION, "reinforcement_selection": selection.RULES_ID,
                         "column_strength": "rotated_whitney_finite_bar_displacement_biaxial_v1",
                         "column_actions": "centerline_component_envelope_at_both_axial_ends_v2",
                         "torsional_strength_distribution": "reflected_frame_pair_strength_fraction_v1",
                         "system_reinforcement_selection": selection.SYSTEM_RULES_ID, "lever_order": gs.LEVER_ORDER_ID,
                         "column_transitions": transition_rules.RULES_ID, "bar_layers": bar_layers.RULE_ID,
                         "joint_inventory_lanes": bar_layers.JOINT_INVENTORY_RULE_ID,
                         "capacity_design": capacity_design.method_version(), "qualification": QUALIFICATION_VERSION,
                         "concrete_grades": cg.identity_block()}}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(), **json.loads(canonical)}


# ---- the record ------------------------------------------------------------------------------------------------
def _floor_loads():
    """The load inventory of the installed grouped design; member weights come from the member ledger."""
    return mp.floor_load_metadata()


def _materials(cfg, state):
    # Member-type scalars only when every group of that type truly shares one grade; the grades by family (and whether
    # the gravity beams' shared grade lies on the gravity ladder) are in concrete_grades. Nothing picks a first grade.
    grades = {kind: sorted({state.designs[g["group_id"]].fc_ksi for g in state.groups.values()
                            if (g["member_type"] == "column") == (kind == "column")}) for kind in ("column", "beam")}
    return {"concrete_grade_policy": cg.active_policy_id(), "concrete_grades": cg.describe(state),
            "fy_ksi": sp.FY_KSI, "fyt_ksi": sp.FYT_KSI, "es_ksi": sp.ES_KSI,
            "transverse_specification": sp.TRANSVERSE_SPECIFICATION,
            "slab_fy_ksi": sp.SLAB_FY_KSI, "slab_reinforcement_specification": sp.SLAB_REINFORCEMENT_SPECIFICATION,
            "longitudinal_grade_rule": {"story_height_ft_for_grade_80": sp.LONGITUDINAL_GRADE_STORY_HEIGHT_FT,
                                        "story_height_in": sp.STORY_H,
                                        **({"ground_story": f"{sp.GROUND_STORY_H:g} in; the rule reads the typical story "
                                                            "(open item of 2026-12-01)"} if sp.has_ground_story() else {}),
                                        "initial_grade_ksi": sp.longitudinal_grade_for_story(sp.STORY_H),
                                        "selected_grade_ksi": sp.FY_KSI,
                                        "basis": "ASTM A706 Grade 80 initially at story heights >=16 ft, Grade 60 below; "
                                                 "a failed Grade 60 strength/congestion search may retry at Grade 80 "
                                                 "(2026-10-18). See search.steel_grade_trial for the actual decision."},
            "normalweight": sp.CONCRETE_UNIT_WEIGHT_KCF == 0.150, "aggregate_size_in": sp.AGGREGATE_MAX_SIZE_IN,
            "reinforcement_specification": cfg.materials.reinforcement_specification, "exposure": cfg.materials.exposure,
            "fc_col_ksi": grades["column"][0] if len(grades["column"]) == 1 else None,
            "fc_beam_ksi": grades["beam"][0] if len(grades["beam"]) == 1 else None,
            "beam_clear_cover_in": sp.BEAM_CLEAR_COVER_IN, "col_clear_cover_in": sp.COL_CLEAR_COVER_IN,
            "cover_basis": "clear_cover_outside_hoops",
            "beam_bar_stacking": {"mode": sp.BEAM_BAR_STACKING, "convention": sp.beam_bar_stacking_convention(),
                                  "max_layers": sp.BEAM_BAR_MAX_LAYERS, "layer_order": sp.BEAM_BAR_LAYER_ORDER,
                                  "rule": bar_layers.RULE_ID}}


def group_detailing(state, capacity):
    """The end-zone geometry declared with each group's hoops (the spacing itself is the capacity design's)."""
    groups = {}
    for gid, group in sorted(state.groups.items()):
        design = state.designs[gid]
        if design.is_column:
            heights = [capacity_design.column_clear_heights(state.member(tag)) for tag in group["member_tags"]]
            clear = max(max(h.values()) for h in heights)
            confinement = (capacity["columns"].get(gid) or {}).get("confinement") or {}
            groups[gid] = {"hoop_spacing_in": design.stirrup_spacing_in, "clear_height_in": clear,
                           "end_zone_length_in": max(design.b_in, design.h_in, clear / 6.0, 18.0),
                           "hx_in": confinement.get("hx_in"), "zone_origin": "joint_face"}
        elif capacity_design.is_gravity_beam_group(state, gid):
            groups[gid] = {"hoop_spacing_in": design.stirrup_spacing_in, "end_zone_length_in": 2.0 * design.h_in,
                           "first_hoop_distance_in": 2.0, "zone_origin": "joint_face",
                           "transverse_basis": "closed stirrups throughout the length at <= d/2 (18.14.3.2(a)); "
                                               "the end-zone geometry is recorded, not a hinge-zone rule"}
        else:
            groups[gid] = {"hoop_spacing_in": design.stirrup_spacing_in, "end_zone_length_in": 2.0 * design.h_in,
                           "first_hoop_distance_in": 2.0, "zone_origin": "joint_face"}
    return {"groups": groups,
            "analysis_application": ("each group's selected hoop spacing is uniform over the whole member; end-zone lengths "
                                     "are recorded geometry (18.6.4.1, 18.7.5.1), the largest clear height of the group's "
                                     "columns governing lo"),
            "joint_continuity": {
                "beam_reinforcement_continuous_through_interior_joints": True,
                "column_reinforcement_continuous_through_floor_joints": "per transition (capacity_design.transitions)",
                "basis": ("each beam group's top and bottom bars are the same in every span of the group and run through "
                          "interior joints; where two beam groups meet at a joint the bars of each are developed per the "
                          "joint anchorage evidence; a column cage changes only at a band boundary by a declared "
                          f"transition ({transition_rules.RULES_ID})")}}


def beam_end_strengths(state):
    """{member tag: nominal hogging and sagging strength at each end}: what each beam's hinges yield at."""
    result = {}
    for member in state.members():
        if member.is_column:
            continue
        basis = mp.beam_strengths(member)["basis"]
        result[str(member.member_tag)] = {"group_id": member.group_id, "family": basis["family"],
                                          **{f"{sign}_{end}_kip_in": basis[f"{sign}_{end}_kip_in"]
                                             for sign in ("hogging", "sagging") for end in ("i", "j")}}
    return result


def systems_block(state, evidence, capacity):
    """The two-system description of a record under the system policy (None under the band policy): the ties and
    their designs, the lateral design model, the compatibility run's outcome and the gravity groups' 18.14 branches,
    the joint rules by joint type and the joint directions where the strong-column rule is not required."""
    from Design import Perimeter_Systems as systems
    if not systems.two_system(state):
        return None
    designs = state.tie_designs()
    induced = evidence.get("gravity_induced") or {}
    fields = ("b_in", "h_in", "fc_ksi", "bar_size", "top_bars", "bot_bars", "side_bars", "stirrup_bar_size", "stirrup_legs",
              "stirrup_spacing_in")
    return {
        "policy_id": state.policy_id,
        "lateral_design_model": systems.design_model_for(state),
        "ties": {tie: {"system": mg.tie_spec(tie)["system"], "member_type": mg.tie_spec(tie)["member_type"],
                       "groups": list(gids), "members": sum(len(state.groups[g]["member_tags"]) for g in gids),
                       "design": {key: getattr(designs[tie], key) for key in fields}}
                 for tie, gids in state.ties().items()},
        "compatibility": systems.compatibility_stage(evidence.get("compatibility"), induced),
        "gravity_frame": {gid: {key: row.get(key) for key in ("tie", "member_type", "branch", "moment_ratio", "shear_ratio", "reason")}
                          for gid, row in induced.items()},
        "joint_rules": capacity.get("joint_rules"),
        "scwb_not_required": gd.joint_check_inputs(capacity, state)["scwb_not_required"],
        "drift_model": ((evidence.get("drift_screen") or {}).get("assumptions") or {}).get("model"),
        "basis": ("perimeter special moment frames as the seismic force-resisting system and an interior gravity system "
                  "(user decision 2026-10-16): one design per tie; the torsion, strength and drift solves on the lateral "
                  "design model (lateral_design_model: perimeter_sfrs releases the interior beams; perimeter_leaning, "
                  "2026-11-14, releases the interior columns too), the period on the entire structure "
                  "(Design_Driver.PERIOD_MODEL, user decision 2026-10-24), the "
                  "gravity members read from the continuous frame and checked for deformation compatibility (ACI 318-19 "
                  "18.14.2.1, ASCE 7-22 12.12.5); Design.Perimeter_Systems"),
        "period_model": driver.PERIOD_MODEL,
    }


def _legacy_summary(state):
    """A labelled digest for readers of the old one-section tables. Not a design input; nothing installs it."""
    columns = [d for d in state.designs.values() if d.is_column]
    beams = [d for d in state.designs.values() if not d.is_column]
    return {"label": "summary only: a grouped design has no one section or cage; read member_groups",
            "column_size_range_in": [min(d.b_in for d in columns), max(d.b_in for d in columns)],
            "beam_depth_range_in": [min(d.h_in for d in beams), max(d.h_in for d in beams)],
            "beam_width_range_in": [min(d.b_in for d in beams), max(d.b_in for d in beams)],
            "distinct_form_sizes": state.distinct_form_sizes()}


def build_record(search, cfg, seed, identity=None, verbose=True):
    """The grouped design record of a finished search (its final feasible candidate). Raises GroupedDesignNotFound."""
    final = search.get("final")
    if final is None:
        raise GroupedDesignNotFound(f"The grouped search found no design passing the preliminary screen: {search['stop']}",
                                    search)
    evidence, state = final["evidence"], final["state"]
    mg.install(state)
    slab = evidence["slab"]
    coupled = None
    if sp.FLOOR_TRANSFER is not None and evidence.get("common_actions") is None:
        from Design.SMRF_Coupled_Comparison import compare_transfer_to_coupled
        if verbose:
            print("[grouped] coupled load-path comparison of the selected design", flush=True)
        coupled = compare_transfer_to_coupled(slab["slab"], combination_actions=evidence["actions"])
    slab_inputs = driver._slab_strength_inputs_from_state(slab["slab"], cfg)
    slab_reinforcement = slab["reinforcement"]
    if slab_reinforcement is None:
        from Design.SMRF_Slab_Reinforcement import design_slab_reinforcement
        slab_reinforcement = design_slab_reinforcement(slab_inputs, None)   # no verified strip actions: stays open
    elf = evidence["elf"] or {}
    capacity = evidence["capacity"]
    arrangement = bar_layers.arrangement()
    record = {
        "schema_version": SCHEMA,
        "design_mode": "grouped",
        "detail_basis": sp.DETAIL_BASIS,
        "elf": evidence["elf"],
        "geometry": driver._frame_geometry(),
        "materials": _materials(cfg, state),
        "member_groups": state.to_record(),
        "bar_layers": {"groups": {gid: rows for gid, rows in arrangement.items() if gid != "_basis"},
                       "basis": arrangement["_basis"]},
        "slab": slab["slab"],
        "floor_loads": _floor_loads(),
        "gravity_load_model": sp.effective_gravity_load_model(),
        "floor_sections": slab["description"],
        "floor_transfer": sp.FLOOR_TRANSFER,
        "slab_reinforcement": slab_reinforcement,
        "slab_reinforcement_inputs": slab_inputs,
        "slab_actions": sp.SLAB_ACTIONS,
        "seismic": {"sds": sp.ASCE_SDS, "sd1": sp.ASCE_SD1, "s1": sp.ASCE_S1, "r": sp.ASCE_R,
                    "site_label": getattr(sp, "SEISMIC_SITE_LABEL", None),
                    "risk_category": sp.ASCE_RISK_CATEGORY, "importance_factor": sp.ASCE_IE,
                    "design_basis": sp.seismic_design_basis(risk_category=cfg.demands.risk_category)},
        "demand": {"basis": "Signed gravity/seismic combinations, Ev and 100/30 effects; scope limitations in qualification",
                   "model_period_sec": evidence["period"], "base_shear_kip": elf.get("base_shear_kip"),
                   "story_forces_kip": elf.get("story_forces_kip"), "cs_basic": elf.get("cs_basic")},
        "design_actions": {
            "basis": ("Signed simultaneous centerline elastic member actions of every physical member on its own group's "
                      "section, compression-positive axial forces; joint-face moment transport is separate"),
            "expected_combination_ids": evidence["expected_ids"], "combinations": evidence["actions"]},
        "story_strength_gravity_actions": evidence.get("story_strength_gravity_actions"),
        "member_strength": evidence["strengths"],
        "beam_end_strengths": beam_end_strengths(state),
        "capacity_design": capacity,
        "common_actions": evidence.get("common_actions"),
        "common_torsion": capacity.get('common_torsion_input'),
        "compatibility": evidence.get("compatibility"),
        "systems": systems_block(state, evidence, capacity),
        "joint_checks": evidence["joint_checks"],
        "drift_screen": evidence["drift_screen"],
        "demand_basis": evidence["demand_basis"],
        "coupled_comparison": coupled,
        "dcr": {"column": final["dcr"]["column"], "beam": final["dcr"]["beam"],
                "governing": max(final["dcr"].values()),
                "candidate_screen_passed": bool(final["candidate_screen_passed"]),
                "basis": "the largest member-strength DCR of any column group and of any beam group, each on its own cage"},
        # The authoritative code check of the final candidate (Design.Code_Check_Contract) beside the preliminary screen;
        # the qualification below stays the gate before any analysis.
        "code_check": final["code_check"],
        "code_check_rows": final["code_checks"],
        "constraints": final["constraints"],
        "quantities": final["quantities"],
        "margins": final["margins"],
        "stages": final["stages"],
        "detailing": group_detailing(state, capacity),
        "search": {"version": search["version"], "policy": search["policy"], "seed": seed,
                   "stop_reason": (search["stop"] or {}).get("reason"), "stop_detail": (search["stop"] or {}).get("detail"),
                   "counts": search["counts"], "elapsed_seconds": search["elapsed_seconds"],
                   "steel_grade_trial": search.get("steel_grade_trial"),
                   "sfrs_layout_trial": search.get("sfrs_layout_trial"),
                   "candidates": search["log"], "tradeoffs": search["tradeoffs"],
                   "interpretation": search["interpretation"]},
        "legacy_uniform_summary": _legacy_summary(state),
        "limitations": _limitations(),
    }
    if identity is not None:
        record["request_identity"] = identity
    ops.wipe()
    record = _canonical(record)
    from Design.SMRF_Design_Evidence import analysis_input_signature
    signature = analysis_input_signature(record)
    record["design_actions"]["analysis_input_sha256"] = signature
    if record.get("common_actions") is not None:
        from Design.SMRF_Common_Action_Contract import saved_binding
        record["common_actions_input_binding"] = saved_binding(record, record["common_actions"])
    if record.get('common_torsion') is not None:
        record['common_torsion_input_binding']={'analysis_input_sha256':signature,
            'common_torsion_sha256':_sha256(record['common_torsion']),
            'source_id':record['common_torsion'].get('source_id'),
            'state_identity':state.identity()}
    record["story_strength_input_binding"] = {
        "analysis_input_sha256": signature,
        "gravity_actions_sha256": _sha256(record["story_strength_gravity_actions"]),
        "signed_actions_sha256": _sha256(record["design_actions"]["combinations"])}
    record["drift_screen"]["analysis_input_sha256"] = signature
    if record.get("coupled_comparison"):
        record["coupled_comparison"]["analysis_input_sha256"] = signature
    record["qualification"] = _canonical(qualify_grouped_design(record))
    record["dcr"]["accepted"] = record["qualification"]["accepted"]
    apply_grouped_design(record)                     # qualification restores the previous state; leave the design in force
    return record


# ---- applying a record -----------------------------------------------------------------------------------------
@contextlib.contextmanager
def scratch_state():
    """Run a block that installs a grouped record and put back whatever was in force before it."""
    previous = mg.active()
    saved = {key: getattr(sp, key, None) for key in _STATE_KEYS}
    try:
        yield
    finally:
        if previous is None:
            mg.clear()
        else:
            mg.install(previous)
        for key, value in saved.items():
            setattr(sp, key, value)


def _validated_slab(record):
    from Design.SMRF_Slab import evaluate_slab
    slab = record.get("slab")
    passed = {c["id"] for c in evaluate_slab(slab) if c["status"] == "pass"}
    if passed != {"slab_thickness_evidence", "slab_thickness_screen"}:
        raise ValueError("The grouped record lacks reproducible slab thickness evidence.")
    if (slab["concrete_unit_weight_kcf"] != sp.CONCRETE_UNIT_WEIGHT_KCF or slab["inputs"]["policy"]["fy_ksi"] != sp.SLAB_FY_KSI):
        raise ValueError("The grouped record's slab material assumptions disagree with the current model.")
    for key, value in slab["inputs"]["geometry"].items():
        if record["geometry"].get(key) != value:
            raise ValueError(f"The grouped record's slab geometry.{key} disagrees with its frame.")
    return slab


def _validated_record_grade(record):
    """A saved retry may restore Grade 80 after case geometry initially selects Grade 60.

    A material edit alone is insufficient: the declared policy, trigger and
    selected attempt must agree with the recorded Grade 60 failure evidence.
    Remaining record signatures and capacities are checked by qualification.
    """
    material, search = record.get("materials") or {}, record.get("search") or {}
    grade = material.get("fy_ksi")
    trial = search.get("steel_grade_trial")
    if trial:
        if (trial.get("rule") != gs.STEEL_GRADE_RETRY_RULE or trial.get("selected_grade_ksi") != grade
                or trial.get("initial_grade_ksi") != sp.longitudinal_grade_for_story(sp.STORY_H)):
            raise ValueError("The recorded longitudinal steel grade decision is inconsistent.")
        if trial.get("attempted"):
            entries = search.get("candidates") or []
            trigger = next((e for e in entries if e.get("index") == trial.get("trigger_candidate_index")), None)
            if (grade != 80.0 or trial.get("initial_grade_ksi") != 60.0
                    or (search.get("policy") or {}).get("grade80_retry_on_limits") is not True
                    or not trigger or trigger.get("longitudinal_grade_ksi") != 60.0
                    or not trial.get("triggers")
                    or trial["triggers"] != gs.grade80_retry_reasons(trigger.get("evaluation") or {})
                    or not any(e.get("longitudinal_grade_ksi") == 80.0 and e.get("decision") in SCREEN_PASSED_DECISIONS
                               for e in entries)):
                raise ValueError("Grade 80 retry lacks reproducible Grade 60 limit and feasible Grade 80 evidence.")
        elif grade != trial.get("initial_grade_ksi"):
            raise ValueError("An unattempted steel grade retry cannot change the selected grade.")
    if grade != sp.FY_KSI:
        if not (trial and trial.get("attempted") and sp.FY_KSI == trial.get("initial_grade_ksi") and grade == 80.):
            raise ValueError("The grouped record's steel properties disagree with the current model; configure the case "
                             "or supply its recorded Grade 80 retry evidence.")
    return grade


def _check_record_grades(record, state):
    """The member grades of a saved record under the grade policy it names (Design.Concrete_Grades): a clear version
    error for a policy this code does not read, the policy's rule (one grade per family, the gravity ladder), and, for
    the current policy, its saved grades by family equal to those of its member groups (explanatory text aside)."""
    problem = cg.readable_policy_problem(record)
    if problem:
        raise ValueError(f"The grouped record's concrete grades cannot be read: {problem}.")
    policy = cg.policy_of_record(record)
    gd._require_family_grades(state, policy)
    if policy in cg.KNOWN_POLICIES:
        saved = cg.structural((record.get("materials") or {}).get("concrete_grades") or {})
        found = differences(saved, cg.structural(_canonical(cg.describe(state))), path="materials.concrete_grades")
        if found:
            raise ValueError("The grouped record's concrete grades by family are not those of its member groups: "
                             + "; ".join(found[:4]))


def _matching_concrete_basis(record):
    """Check the saved request, method and evidence before installing any members."""
    from Design import Code_Check_Contract as contract
    from Design.SMRF_Conventional_Detail import BASIS
    from Design.SMRF_Capacity_Design import GRAVITY_JOINT_CHAPTER_15_TABLE
    request = record.get("request_identity") or {}
    policy = request.get("policy") if isinstance(request, dict) else None
    block = record.get("code_check_rows")
    block = block if isinstance(block, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    rows = block.get("rows")
    if not aci.is_2025():
        return (policy.get("design_basis") is None and block.get("design_basis") is None
                and not (isinstance(rows, list) and any(isinstance(r, dict) and r.get("basis_id") for r in rows)))
    floor = policy.get("floor_analysis")
    if not isinstance(floor, dict) or not isinstance(floor.get("transfer_to_frame"), bool):
        return False
    placement = floor.get("slab_placement")
    slab = record.get("slab_reinforcement") or {}
    if not isinstance(slab, dict):
        return False
    selector = (slab.get("inputs") or {}).get("policy") or {}
    layout = slab.get("layout")
    if (placement not in (None, aci.LOCAL_PLACEMENT)
            or placement != selector.get("placement_policy")
            or (layout and placement != layout.get("placement_policy"))
            or (placement and not floor["transfer_to_frame"])):
        return False
    room = (policy.get("capacity") or {}).get("beam_lap_method") if placement else None
    if any(block.get(aci.LAP_ROOM) != room for block in (selector, layout) if block is not None):
        return False                                    # the slab made room for other beam laps than the request names
    group = (((record.get("member_groups") or {}).get("policy") or {}).get("id")) or mg.POLICY_ID
    if mg.is_system_policy(group) and (policy.get("capacity") or {}).get(
            "gravity_joint_strength_basis") != GRAVITY_JOINT_CHAPTER_15_TABLE:
        return False
    return (record.get("detail_basis") == floor.get("detail_basis") == BASIS
            and (request.get("rules") or {}).get("capacity_design") == capacity_design.method_version()
            and (record.get("capacity_design") or {}).get("method_version") == capacity_design.method_version()
            and floor.get("common_action_procedure") is None and floor.get("slab_procedure") is None
            and policy.get("design_basis") == block.get("design_basis") == aci.basis()
            and block.get("contract_version") == contract.contract_version()
            and block.get("scope") == contract.scope_for_common_actions(floor["transfer_to_frame"])["id"]
            and isinstance(rows, list) and bool(rows)
            and all(aci.matches_row(r) for r in rows))


def apply_grouped_design(record):
    """Install a saved grouped design: the member groups, the slab, the by-floor transfer and the slab layout.

    Everything is validated against the running model; a failure leaves the model as it was. The uniform
    section values of Structure_Parameters are withdrawn while the design is in force
    (Model.Member_Groups.install); nothing of a grouped record is written into them.
    """
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA or record.get("design_mode") != "grouped":
        raise ValueError(f"Not a grouped design record (schema {None if not isinstance(record, dict) else record.get('schema_version')!r}).")
    if not _matching_concrete_basis(record):
        raise ValueError("Grouped design uses a different or incomplete ACI edition, revision or detailing basis")
    if any(key in record for key in ("sections", "reinforcement")):
        raise ValueError("A grouped record carries no uniform sections or reinforcement block; this one does and is refused.")
    if driver.geometry_disagrees(record.get("geometry", {})):
        raise ValueError("The grouped record's geometry disagrees with the current model.")
    material = record.get("materials") or {}
    selected_grade = _validated_record_grade(record)
    if material.get("es_ksi") != sp.ES_KSI:
        raise ValueError("The grouped record's steel elastic modulus disagrees with the current model.")
    if material.get("fyt_ksi", sp.FYT_KSI) != sp.FYT_KSI:
        raise ValueError("The grouped record's transverse steel grade disagrees with the current model.")
    sp.require_a706(material.get("reinforcement_specification"), material.get("fy_ksi"))
    aggregate = material.get("aggregate_size_in")
    if isinstance(aggregate, bool) or not isinstance(aggregate, (int, float)) or not math.isfinite(aggregate) or aggregate <= 0:
        raise ValueError("The grouped record lacks a valid aggregate size.")
    for key in ("beam_clear_cover_in", "col_clear_cover_in"):
        value = material.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 1.5:
            raise ValueError(f"The grouped record's {key} must be at least 1.5 in.")
    stacking = material.get("beam_bar_stacking") or {}
    state = mg.GroupedDesign.from_record(record.get("member_groups"))          # digest and per-member rows
    previous = mg.active()
    saved = {key: getattr(sp, key, None) for key in _STATE_KEYS}
    try:
        from Design import SMRF_Conventional_Detail as conventional
        sp.DETAIL_BASIS = record.get("detail_basis", conventional.PHYSICAL_BASIS)
        sp.BEAM_TORSION_DESIGN = None
        sp.apply_reinforcement_grade(fy_ksi=selected_grade)
        slab = _validated_slab(record)
        mg.install(state)
        if cg.policy_of_record(record) in cg.KNOWN_POLICIES:
            # A saved record is read under the grade policy it names, which becomes the one in force (2026-11-14).
            cg.apply_policy(cg.policy_of_record(record))
        _check_record_grades(record, state)
        driver._apply_slab(slab)
        sp.AGGREGATE_MAX_SIZE_IN = aggregate
        sp.REINFORCEMENT_SPECIFICATION = material["reinforcement_specification"]
        sp.MATERIAL_EXPOSURE = material["exposure"]
        sp.BEAM_CLEAR_COVER_IN, sp.COL_CLEAR_COVER_IN = material["beam_clear_cover_in"], material["col_clear_cover_in"]
        sp.BEAM_BAR_STACKING = stacking.get("mode", "none")
        sp.BEAM_BAR_MAX_LAYERS = int(stacking.get("max_layers", 1))
        sp.BEAM_BAR_LAYER_ORDER = stacking.get("layer_order", "blocked")
        if stacking.get("convention") != sp.beam_bar_stacking_convention():
            raise ValueError("The grouped record's beam bar stacking convention does not reproduce.")
        description = floor_sections.by_floor()
        if record.get("floor_sections") != description:
            raise ValueError("The grouped record's floor descriptions are not those of its member groups.")
        transfer = record.get("floor_transfer")
        if record.get("gravity_load_model") == "slab_transfer":
            if _computed_action_route(record):
                _physical_gravity_transfer(record)
            else:
                from Design.SMRF_Floor_Transfer import validate_floor_transfers_by_floor
                from Loads.Perimeter_Strip import plate_loads_kip
                # The centreline plate the transfers were solved for; plate + perimeter strip = the footprint (2026-11-05).
                validate_floor_transfers_by_floor(transfer, record["geometry"], description, sp.SLAB_THICKNESS_IN,
                                                  *plate_loads_kip(sp.floor_dead_load_ksf(), sp.FLOOR_LIVE_LOAD_KSF))
            sp.FLOOR_TRANSFER = transfer
        else:
            if transfer is not None:
                raise ValueError("The grouped record carries a floor transfer but does not declare the slab_transfer load model.")
            sp.FLOOR_TRANSFER = None
        strength = record.get("slab_reinforcement")
        # Physical replay reads the actual globally phased installed mat.  The
        # enclosing transaction restores this assignment if any check fails.
        if _computed_action_route(record):
            sp.SLAB_REINFORCEMENT = strength
        if strength is not None and strength.get("inputs"):
            from Design.SMRF_Slab_Reinforcement import evaluate_slab_reinforcement
            if evaluate_slab_reinforcement(strength)[0]["status"] != "pass":
                raise ValueError("The grouped record's slab reinforcement does not reproduce.")
            if strength["inputs"]["slab"]["thickness_in"] != sp.SLAB_THICKNESS_IN:
                raise ValueError("The grouped record's slab reinforcement belongs to a different slab thickness.")
        sp.SLAB_REINFORCEMENT = strength
        sp.SLAB_ACTIONS = record.get("slab_actions")
        sp.JOINT_SHEAR_CATEGORIES = None                 # the scissors joint springs are not wired for groups
        recorded_rule = (((record.get("bar_layers") or {}).get("basis") or {}).get("joint_inventory") or {}).get("rule")
        if recorded_rule not in (None, bar_layers.JOINT_INVENTORY_RULE_ID):
            raise ValueError(f"The grouped record's beam lanes at column transitions were set by {recorded_rule}; this code "
                             f"applies {bar_layers.JOINT_INVENTORY_RULE_ID} and does not reproduce the earlier rule.")
        rows = bar_layers.arrangement()
        live = _canonical({"groups": {gid: value for gid, value in rows.items() if gid != "_basis"}, "basis": rows["_basis"]})
        if differences(record.get("bar_layers"), live):
            raise ValueError("The grouped record's beam bar rows do not reproduce: "
                             + "; ".join(differences(record.get("bar_layers"), live)[:3]))
    except Exception:
        if previous is None:
            mg.clear()
        else:
            mg.install(previous)
        for key, value in saved.items():
            setattr(sp, key, value)
        raise
    return record


def is_grouped_record(record):
    return isinstance(record, dict) and record.get("design_mode") == "grouped"


def apply_record(record):
    """Install a saved design of either kind: a grouped record through ``apply_grouped_design``, a uniform one
    through Design_Driver.apply_design (after leaving any grouped design that was in force)."""
    if is_grouped_record(record):
        return apply_grouped_design(record)
    mg.clear()
    return driver.apply_design(record)


def _bound_common_torsion(record):
    """Missing legacy evidence stays missing; changed saved inputs are refused."""
    package=record.get('common_torsion')
    if package is None:return None
    from Design.SMRF_Design_Evidence import analysis_input_signature
    binding=record.get('common_torsion_input_binding') or {}
    identity=(record.get('member_groups') or {}).get('sha256')
    if (not isinstance(package,dict) or not package.get('source_id') or
        binding.get('analysis_input_sha256')!=analysis_input_signature(record) or
        binding.get('common_torsion_sha256')!=_sha256(package) or
        binding.get('source_id')!=package.get('source_id') or
        not identity or binding.get('state_identity')!=identity or package.get('state_identity')!=identity):
        raise ValueError('Saved concurrent torsion is not bound to the exact analysis input, grouped state and recovery source')
    return package


def _bound_common_actions(record):
    from Design.SMRF_Common_Action_Contract import bound_saved_package
    return bound_saved_package(record)


def _computed_action_route(record):
    procedure = (((record.get("request_identity") or {}).get("policy") or {}).get("floor_analysis") or {}).get("common_action_procedure") or {}
    return procedure.get("kind") == "computed_common_actions_v1"


def _physical_gravity_transfer(record):
    """Bind the physical member fields without invoking the legacy slab solver.

    This is input integrity only. Signed load-path equilibrium and every
    original case remain independent mandatory common-action proof rows.
    """
    if not _computed_action_route(record):
        raise ValueError("Physical gravity transfer requires the explicit computed procedure")
    common = _bound_common_actions(record)
    if not isinstance(common, dict):
        raise ValueError("Physical gravity transfer has no bound common-action package")
    transfer = record.get("floor_transfer")
    expected = common.get("capacity_gravity_transfer")
    if not isinstance(transfer, dict) or transfer != expected:
        raise ValueError("Saved physical gravity transfer differs from its bound common package")
    actions = common.get("story_strength_gravity_actions")
    if not isinstance(actions, list) or not actions or transfer.get("physical_gravity_member_actions") != actions:
        raise ValueError("Physical gravity member action inventory is absent or changed")
    ids = [item.get("id") for item in actions if isinstance(item, dict)]
    if (len(ids) != len(actions) or any(not isinstance(v, str) or not v for v in ids)
            or len(ids) != len(set(ids)) or transfer.get("expected_physical_gravity_case_ids") != ids):
        raise ValueError("Physical gravity case inventory is incomplete or duplicated")
    if (transfer.get("state_identity") != (record.get("member_groups") or {}).get("sha256")
            or transfer.get("source_identity") != _sha256(common.get("source_identity"))
            or transfer.get("physical_definition_sha256") != common.get("definition_sha256")):
        raise ValueError("Physical gravity transfer belongs to different state, source or definition")
    return transfer


def _common_action_checks(record, state):
    """Replay the actual package; an old saved pass/approval cannot supply these rows."""
    from Design import SMRF_Conventional_Detail as conventional
    if record.get("detail_basis") == conventional.BASIS:
        return []                                       # the production route has its floor rows (_floor_checks)
    from Design.SMRF_Common_Action_Contract import assess_common_actions, unknown_checks
    try:
        package = _bound_common_actions(record)
    except Exception as exc:
        return [make_check("qualification.common_action_input_binding", "Evidence integrity", 0, 1, "==",
                           details={"reason": f"{type(exc).__name__}: {exc}"})] + unknown_checks(str(exc))
    result = assess_common_actions(state, package)
    if package is None:
        binding = not_evaluated("qualification.common_action_input_binding", "Evidence integrity",
                                "The saved record has no actual common-action package.")
    else:
        binding = make_check("qualification.common_action_input_binding", "Evidence integrity", 1, 1, "==",
                             details={"payload_sha256": package["payload_sha256"],
                                      "replay_completed": result["replay_completed"]})
    return [binding] + result["checks"]


# ---- qualification ---------------------------------------------------------------------------------------------
def _cfg_view(record):
    """The two policy blocks the recomputation reads, from the record's own request identity."""
    policy = (record.get("request_identity") or {}).get("policy") or {}
    # The lateral design basis decides which gravity-rule strings the capacity design carries (2026-11-14,
    # Design.Perimeter_Systems.reconciled_gravity_rules); a record saved before the basis existed has none.
    demands = types.SimpleNamespace(lateral_design_basis=(policy.get("demands") or {}).get("lateral_design_basis"))
    return types.SimpleNamespace(capacity=types.SimpleNamespace(**(policy.get("capacity") or {})),
                                 dcr=types.SimpleNamespace(**(policy.get("dcr") or {})), demands=demands)


def group_detailing_checks(record, state, capacity):
    """18.6 / 18.7 dimensional and bar rules, one group at a time, and the pairs each beam actually meets.

    Design.SMRF_Detailing.evaluate_detailing prices one beam against one column. Here each beam group and
    each column group is priced on its own section, cage, hoops and declared end zones; the two rules
    that involve a beam and the column it frames into (clear span 18.6.2.1(a), projection 18.6.2.1(c))
    are evaluated on every physical beam at its own two joints and reported per beam group at its worst.
    """
    from Design.SMRF_Detailing import evaluate_detailing
    material = record["materials"]
    declared = (record.get("detailing") or {}).get("groups") or {}
    arrangement = bar_layers.arrangement()
    checks, scope_done = [], False
    PAIR_IDS = {"beam.clear_span", "beam.column_projection"}
    OPEN_IDS = {"column.confinement_area_and_support", "beam.hoop_layout_and_axial_applicability",
                "detailing.anchorage_splices_and_cover"}
    # A beam outside the seismic force-resisting system (ACI 318-19 18.14.3.2(a), 2026-10-18) answers to 18.6.3.1 and
    # the bar-fit rules, not to the 18.6.4 hinge-zone hoops or the 18.6.3.2 strength balance; its transverse steel is
    # checked by Gravity_Frame_Members (gravity.beam_transverse_spacing).
    SFRS_ONLY_BEAM_IDS = {"beam.end_hoop_spacing", "beam.end_zone_length", "beam.first_hoop", "beam.reversal_balance",
                          "beam.span_strength", "beam.continuity_and_strength_balance"}

    def inputs_of(design, gid):
        values = {"b_in": design.b_in, "h_in": design.h_in, "fc_ksi": design.fc_ksi,
                  "bar_db_in": sp.rebar_diameter(design.bar_size), "bar_area_in2": sp.rebar_area(design.bar_size),
                  "stirrup_db_in": sp.rebar_diameter(design.stirrup_bar_size),
                  "n_top": design.top_bars, "n_bottom": design.bot_bars, "n_side_per_face": design.side_bars,
                  "hoop_spacing_in": design.stirrup_spacing_in, "aggregate_size_in": material.get("aggregate_size_in"),
                  "clear_cover_in": material["col_clear_cover_in" if design.is_column else "beam_clear_cover_in"]}
        for key, value in (declared.get(gid) or {}).items():
            if key not in values and value is not None:
                values[key] = value
        return values

    geometry = {"span_x_in": record["geometry"]["bay_x_in"], "span_y_in": record["geometry"]["bay_y_in"]}
    scope = {"fy_ksi": material.get("fy_ksi"), "normalweight": material.get("normalweight")}
    for gid, group in sorted(state.groups.items()):
        design = state.designs[gid]
        member = state.member(group["member_tags"][0])
        if design.is_column:
            joint = mg.joint_members(member.story_or_floor, member.grid_i, member.grid_j)
            partner = next(joint[key] for key in ("beam_x_minus", "beam_x_plus", "beam_y_minus", "beam_y_plus")
                           if joint[key] is not None)
            own = inputs_of(design, gid)
            result = evaluate_detailing({"material": scope, "geometry": geometry, "column": own,
                                         "beam": inputs_of(partner.design, partner.group_id)})
            prefix = "column."
        else:
            core = mp.joint_core_column(member.story_or_floor, member.grid_i, member.grid_j)
            own = inputs_of(design, gid)
            rows = arrangement[gid]
            # Keep total face counts for steel area; individual rows govern width fit and effective depth.
            own["bar_rows"] = {face: rows[face] for face in ("top", "bottom")}
            own.update(group_checks.beam_detailing_strengths(member, rows))
            own.update({"continuous_top_bars": design.top_bars, "continuous_bottom_bars": design.bot_bars})
            result = evaluate_detailing({"material": scope, "geometry": geometry, "beam": own,
                                         "column": inputs_of(core.design, core.group_id)})
            prefix = "beam."
        gravity_beam = capacity_design.is_gravity_beam_group(state, gid)
        for check in result:
            name = check["id"]
            if gravity_beam and name in SFRS_ONLY_BEAM_IDS:
                continue
            if gravity_beam and aci.is_2025() and name == "beam.minimum_width":
                check = {**check, "clause": beam_geometry_clause("b", gravity=True)}
            if name == "detailing.material_scope":
                if not scope_done:
                    checks.append(check)
                    scope_done = True
                continue
            if name in PAIR_IDS or name in OPEN_IDS or not (name.startswith(prefix) or name == "detailing.geometry_complete"):
                continue
            location = check.get("location") or ""
            checks.append({**check, "location": f"{gid}/{location}" if location else gid})
        if not design.is_column and not gravity_beam:
            # A group may include interior spans and exterior ends with different mat anchorage.
            # Price every distinct context; the first member's section cannot certify all of them.
            for tag in group_checks.beam_group_representatives(state, gid)[1:]:
                other = state.member(tag)
                other_inputs = {**own, **group_checks.beam_detailing_strengths(other, rows)}
                for check in evaluate_detailing({"material": scope, "geometry": geometry, "beam": other_inputs,
                                                "column": inputs_of(core.design, core.group_id)}):
                    if check["id"] in ("beam.reversal_balance", "beam.span_strength"):
                        checks.append({**check, "location": f"{gid}/member:{tag}/{check.get('location', '')}"})
            # The members of the group at their own joints.
            d = design.h_in - mp.longitudinal_cover_in(design)
            worst_span, worst_projection = None, None
            for tag in group["member_tags"]:
                beam = state.member(tag)
                clear = mp.beam_clear_span_in(beam)
                if worst_span is None or clear < worst_span[0]:
                    worst_span = (clear, tag)
                for projection, limit in gs.beam_end_projections(beam):
                    if worst_projection is None or projection - limit > worst_projection[0] - worst_projection[1]:
                        worst_projection = (projection, limit, tag)
            checks.append(make_check("beam.clear_span", beam_geometry_clause("a"), worst_span[0], 4.0 * d, ">=", "in", gid,
                                     details={"member_tag": worst_span[1],
                                              "basis": "the shortest clear span of the group between the faces of its own end joints"}))
            checks.append(make_check("beam.column_projection", beam_geometry_clause("c"), worst_projection[0],
                                     worst_projection[1], "<=", "in", gid, details={"member_tag": worst_projection[2]}))
    return checks


def hoop_identity_checks(recomputed, state):
    """The cage identity of a grouped record against its recomputed capacity design, per group (2026-10-30).

    As the uniform qualifier does per member: a group with no selection is an incomplete design and an unknown cage
    identity, never a match with the seed hoops it carries; a selected cage that differs is an identity failure; all
    selected and matching is a pass. The recomputed capacity evidence stays usable when no selected cage differs, so
    the known failures it carries (another group's shear, say) are still read when one selection is missing.
    Returns {"checks", "states", "capacity_usable"}.
    """
    states = {} if recomputed is None else capacity_design.hoop_selection_status(recomputed, state)
    missing = sorted(gid for gid, status in states.items() if status == "not_selected")
    mismatched = sorted(gid for gid, status in states.items() if status == "installed_mismatch")
    details = {"basis": "the hoops every group's members carry (model, IMK calibration, exports) must be the hoops the "
                        "recomputed capacity design selects for that group; seed hoops of an unselected group are not a "
                        "designed cage", "groups": states, "missing_selections": missing, "groups_that_differ": mismatched}
    checks = []
    if recomputed is not None:
        checks.append(make_check("qualification.hoop_selection_complete", "Capacity-design completion",
                                 int(not missing), 1, "==", details={"missing_selections": missing}))
    if recomputed is None or (missing and not mismatched):
        identity = not_evaluated("qualification.hoops_match_design", "Evidence integrity",
                                 "Capacity design could not be recomputed." if recomputed is None else
                                 "No capacity-design hoop selection for: " + ", ".join(missing)
                                 + ". Installed seed values cannot establish a complete designed-cage identity.")
        identity["details"].update(details)
        checks.append(identity)
    else:
        checks.append(make_check("qualification.hoops_match_design", "Evidence integrity", int(not mismatched), 1, "==",
                                 details=details))
    return {"checks": checks, "states": states, "capacity_usable": recomputed is not None and not mismatched}


def _capacity_completion_checks(capacity, state):
    """The cage-level items the detailing evaluator leaves open, settled per group from the recomputed capacity design."""
    checks = []
    for gid, data in sorted((capacity.get("columns") or {}).items()):
        confinement, hoops = data.get("confinement") or {}, data.get("hoops")
        if not hoops or not confinement:
            checks.append(not_evaluated("column.confinement_area_and_support", "ACI 318-19 18.7.5.2--18.7.5.4",
                                        "no hoops are selected for this group", gid))
            continue
        by_direction = hoops.get("by_direction") or {}
        if by_direction:
            tightest = min(by_direction.values(), key=lambda v: v["ash_provided_per_in"] - v["ash_required_per_in"])
            demand, provided = tightest["ash_required_per_in"], tightest["ash_provided_per_in"]
        else:
            demand, provided = confinement["ash_ratio_required"] * confinement["bc_in"], hoops["ash_provided_per_in"]
        checks.append(make_check("column.confinement_area_and_support", "ACI 318-19 18.7.5.2--18.7.5.4", demand, provided,
                                 "<=", "in2/in", gid,
                                 details={"legs": hoops["legs"], "bar_size": hoops["bar_size"], "spacing_in": hoops["spacing_in"],
                                          "high_axial": confinement["high_axial"]}))
    axial_checks = {c.get("location"): c for c in capacity.get("checks", []) if c.get("id") == "beam.axial_force_applicability"}
    for gid, data in sorted((capacity.get("beams") or {}).items()):
        clause = "ACI 318-19 18.6.2.1 / 18.6.4 / 18.6.4.7 / 18.6.5"
        if not data.get("hoops"):
            checks.append(not_evaluated("beam.hoop_layout_and_axial_applicability", "ACI 318-19 18.6.4",
                                        "no hoops are selected for this group", gid))
            continue
        if capacity_design.is_gravity_beam_group(state, gid):
            # A gravity beam's axial branch is 18.14.3.2(a) (gravity.beam_hoops_for_axial_force); here only its shear section.
            checks.append(make_check("beam.hoop_layout_and_axial_applicability", clause,
                                     int(bool(data.get("section_adequate"))), 1, "==", location=gid,
                                     details={"hoops": data["hoops"], "axial_basis": "gravity beam: the axial branch is "
                                              "gravity.beam_hoops_for_axial_force (18.14.3.2(a))"}))
            continue
        # A frame beam: its shear section and the evaluated 18.6.4.7 axial applicability (Group_Capacity.beam_axial_check),
        # never a statement that the axial load is small.
        axial = axial_checks.get(gid)
        if axial is None or axial.get("status") == "not_evaluated":
            check = not_evaluated("beam.hoop_layout_and_axial_applicability", clause,
                                  "the frame beam's axial applicability (18.6.4.7) is not evaluated: "
                                  + str(((axial or {}).get("details") or {}).get("reason", "no axial check")), gid)
            check["details"]["reason_code"] = "beam_axial_actions_missing"
            checks.append(check)
            continue
        checks.append(make_check("beam.hoop_layout_and_axial_applicability", clause,
                                 int(bool(data.get("section_adequate")) and axial["status"] == "pass"), 1, "==", location=gid,
                                 details={"hoops": data["hoops"], "section_adequate": bool(data.get("section_adequate")),
                                          "axial_check": {k: axial.get(k) for k in ("status", "demand", "capacity", "units")},
                                          "axial_basis": (axial.get("details") or {}).get("branch")}))
    anchorage = [c for c in capacity.get("checks", []) if c["id"] in ("joint.through_bar_depth", "joint.terminating_bar_hook")]
    splices = capacity.get("splices") or {}
    couplers = capacity.get("transition_splices") or {}
    illegal = sorted([gid for gid, splice in splices.items() if not (splice.get("placement") or {}).get("legal_placement")]
                     + [key for key, splice in couplers.items() if not (splice.get("placement") or {}).get("legal_placement")])
    from Design.SMRF_Coupler_Catalog import lookup_coupler, qualification_evidence
    products={}
    for gid,splice in splices.items():
        for context in splice.get("member_contexts",[]):
            if context.get("owner")!="ordinary_member_splice" or str(context.get("splice_type")).startswith("class_B"):
                continue
            design=state.designs[gid]
            product = ((context.get("physical_detail") or {}).get("product") or
                       lookup_coupler(design.bar_size,design.bar_size,sp.FY_KSI,sp.REINFORCEMENT_SPECIFICATION))
            products[f"{gid}/member:{context['member_tag']}"] = qualification_evidence(product)
    for key,splice in couplers.items():
        for name,context in splice.get("contexts",{}).items():
            product = (context.get("physical_detail") or {}).get("product") or {"status":"not_evaluated"}
            products[f"transition/{key}/{name}"] = qualification_evidence(product)
        if aci.is_2025() and not splice.get("contexts"):
            products[f"transition/{key}"] = {"status":"not_evaluated", "reason":"Missing transition device evidence."}
    clause = ("ACI 318-25" if aci.is_2025() else "ACI 318-19") + " 18.6.3.3 / 18.7.4.4 / 18.8.5 / 18.2.7 / 20.5 / 25.4--25.5"
    location_ok = bool(anchorage) and all(c["status"] == "pass" for c in anchorage) and bool(splices) and not illegal
    if aci.is_2025() and location_ok and any(p.get("status") == "not_evaluated" for p in products.values()):
        location_check = not_evaluated("detailing.anchorage_splices_and_cover", clause,
                                       "The proposed device interval alone cannot establish placement without a splice class.")
    else:
        location_check = make_check("detailing.anchorage_splices_and_cover", clause, int(location_ok), 1, "==")
    location_check["details"].update(
        anchorage_items=len(anchorage), splices=splices, groups_without_legal_splice_placement=illegal,
        scope="hooked anchorage, through-bar depth, splice type and its permitted interval and "
              "proposed location per group (detailing.splice_location) and cover; actual "
              "device and transverse geometry are separate required physical-detail rows")
    checks.append(location_check)
    for name,kind in capacity.get("joint_types",{}).items():
        if kind.get("column_above_group") is None:
            roof=kind.get("physical_roof_anchorage") or {}
            if roof.get("termination_type") not in ("straight_bar_at_declared_extension_top","standard_hook_at_declared_extension_top"):
                products[f"roof/{name}"]=roof.get("product",{"status":"not_evaluated"})
    if products:
        states=[p.get("status") for p in products.values()]
        clause = "ACI 318-25 25.5.7;18.2.7" if aci.is_2025() else "ACI 318-19 25.5.7;18.2.7;IAPMO ER-0129"
        if "fail" in states:
            check=make_check("detailing.mechanical_splice_product_qualification",clause,0,1,"==")
        elif all(s=="pass" for s in states):
            check=make_check("detailing.mechanical_splice_product_qualification",clause,1,1,"==")
        else:
            reason = ("At least one product lacks evidence for the selected use. A Type 2 report alone does not "
                      "establish a 318-25 splice class." if aci.is_2025() else
                      "At least one exact bar-size/grade/specification combination has no pinned published product.")
            check=not_evaluated("detailing.mechanical_splice_product_qualification",
                                clause if aci.is_2025() else "ACI 318-19 25.5.7;18.2.7", reason)
        check["details"].update(products=products,scope="Published product applicability only; actual fit, placement and local hoops are independently required. No shop fabrication or inspection approval is asserted.")
        checks.append(check)
    open_items = [c for c in capacity.get("checks", []) if c.get("status") == "not_evaluated"]
    failed = [c for c in capacity.get("checks", []) if c.get("status") == "fail"]
    if open_items and not failed:
        checks.append(not_evaluated("qualification.joint_capacity_completion", "ACI 318-19 18.7.3; 18.8",
                                    "capacity-design items without supporting evidence: " + ", ".join(
                                        f"{c.get('id')}@{c.get('location', '')}" for c in open_items[:8])))
    else:
        checks.append(make_check("qualification.joint_capacity_completion", "ACI 318-19 18.7.3; 18.8",
                                 int(bool(capacity.get("accepted"))), 1, "==",
                                 details={"method_version": capacity.get("method_version"),
                                          "failed": [f"{c['id']}@{c.get('location', '')}" for c in failed[:12]]}))
    columns = capacity.get("columns") or {}
    checks.append(make_check("qualification.column_capacity_shear", "ACI 318-19 18.7.6",
                             int(bool(columns) and all(c.get("hoops") and c.get("section_adequate") for c in columns.values())),
                             1, "==", details={"groups": len(columns)}))
    return checks


def _open_checks(record, capacity):
    """What a grouped design leaves open whatever its numbers: reviews that have not been made."""
    checks = [
        not_evaluated("qualification.strength_model_verification", "ACI 318-19 Chapters 6, 18, 21, 22",
                      "Verify biaxial P-M capacity, force signs and joint-face actions, beam axial effects, strength "
                      "reduction factors and cracked-stiffness assumptions independently."),
        {**not_evaluated("qualification.detailing_model_consistency", "Research model-to-design consistency",
                         "Independent validation of the nonlinear model: confirm that each group's confinement zones, bar "
                         "positions, cover and hoops propagate consistently to the IMK calibration and exports. The "
                         "physical bar, hoop and strength consistency of the design is checked separately "
                         "(grouped.record_installs, qualification.hoops_match_design, "
                         "qualification.capacity_evidence_recomputed, grouped.beam_end_strengths_recomputed)."),
         "details": {"reason": "awaiting independent validation",
                     "category": "nonlinear model review: required before time-history generation, not part of the "
                                 "candidate code check (Design.Code_Check_Contract)"}},
    ]
    physical=[c for c in (capacity or {}).get("checks",[]) if c.get("id") in
              ("column.transition_physical_detail","column.roof_anchorage_physical_detail","beam.joint_physical_detail",
               "beam.slab_physical_inventory","detailing.splice_physical_detail")]
    states=[c.get("status") for c in physical]
    if "fail" in states:
        check=make_check("detailing.congestion_and_placement","ACI 318-19 25.2;25.3;26.6; physical geometry",0,1,"==")
    elif states and all(s=="pass" for s in states):
        check=make_check("detailing.congestion_and_placement","ACI 318-19 25.2;25.3;26.6; physical geometry",1,1,"==")
    else:
        check=not_evaluated("detailing.congestion_and_placement","ACI 318-19 25.2;25.3;26.6","Actual physical placement evidence is incomplete.")
    check["details"].update(required_rows=len(physical),failed=[f"{c['id']}@{c.get('location')}" for c in physical if c.get("status")=="fail"],
        unknown=[f"{c['id']}@{c.get('location')}" for c in physical if c.get("status") not in ("pass","fail")],
        scope="Computed nominal bar/product envelopes, owned hooks, finite bends and explicit transverse steel; construction tolerances and fabrication inspection remain construction obligations.")
    checks.append(check)
    # A selected layout is not by itself a developed slab contribution (2026-10-30): the slab record's own development
    # check must pass on the current floor context (the eligibility the recomputed capacity design read).
    from Design.SMRF_Slab_Reinforcement import slab_strength_eligibility
    eligibility = (((capacity or {}).get("scwb") or {}).get("slab_eligibility")
                   or slab_strength_eligibility(record.get("slab_reinforcement")))
    if eligibility.get("credit") == "developed":
        checks.append(make_check("qualification.slab_contribution", "ACI 318-19 18.7.3.2 / 6.3.2", 1, 1, "==",
                                 details={"basis": "slab mats within each beam's own effective flange, developed as continuous "
                                                   "mats at interior ends (slab_bar_development passes) and by the perimeter "
                                                   "hook at exterior ends: the strong-column rule credits a hook developed at "
                                                   "either datum (support face or joint face), beam flexure only one developed "
                                                   "at both, the beam hinges and saved end strengths the support face; joint "
                                                   "shear and capacity shear read the probable composite strength (an upper "
                                                   "bound); where the hook is not developed, the exterior end carries no slab "
                                                   "bars",
                                          "eligibility": eligibility}))
    else:
        check = not_evaluated("qualification.slab_contribution", "ACI 318-19 18.7.3.2 / 6.3.2",
                              "The developed slab contribution is not established ("
                              + str(eligibility.get("reason")) + "); beam strengths are not the developed composite ones. "
                              "Do not read this as zero slab strength.")
        check["details"].update(reason_code=eligibility.get("reason_code"), eligibility=eligibility)
        checks.append(check)
    changing = sorted(key for key, t in (capacity.get("transitions") or {}).items() if t.get("kind") != "same_cage")
    if changing:
        statuses=[(item.get("physical_detail") or {}).get("status") for key in changing
                  for item in (capacity["transitions"][key].get("contexts") or {key:capacity["transitions"][key]}).values()]
        clause="ACI 318-19 10.7.4;10.7.6.4;15.2.6;18.7.4.4;25.4--25.5"
        if "fail" in statuses:
            check=make_check("detailing.column_transition_rules_reviewed",clause,0,1,"==")
        elif statuses and all(s=="pass" for s in statuses):
            check=make_check("detailing.column_transition_rules_reviewed",clause,1,1,"==")
        else:
            check=not_evaluated("detailing.column_transition_rules_reviewed",clause,"At least one actual transition lacks physical evidence.")
        open_items = sorted({item for key in changing for item in (capacity["transitions"][key].get("not_established") or [])})
        check["details"].update({"category": "computed physical verification of the declared transition rules; no human approval asserted", "transitions": changing,
                                 "kinds": {key: capacity["transitions"][key].get("kind") for key in changing},
                                 "not_established": open_items})
        checks.append(check)
    return checks


def grouped_scope(record):
    """The qualification scope of a grouped record, from the system its grouping policy actually designs.

    The uniform scope text (every grid line a moment frame, no collectors) cannot be borrowed: under a system
    policy only the perimeter frames (and a core ring or core lines) are the SFRS and the interior lines are gravity
    frames, so the floor diaphragm has to deliver the story forces to them through collectors and chords. The
    Legacy grouped qualification leaves the diaphragm unresolved. A record carrying the complete required
    common-action inventory includes it in its scope; only replay of the raw calculations can establish a pass.
    """
    from Design.SMRF_Qualification import qualification_scope
    policy_id = (((record.get("member_groups") or {}).get("policy") or {}).get("id")) or mg.POLICY_ID
    if mg.is_system_policy(policy_id):
        layout = mg.layout_of(policy_id)
        system = ("RC special moment frames on the perimeter"
                  + {mg.SFRS_LAYOUT_PERIMETER_CORE: " and the core ring", mg.SFRS_LAYOUT_PERIMETER_CORE_LINES: " and the core lines"}
                  .get(layout, "") + "; the other frame lines are gravity frames (ACI 318-19 18.14)")
    else:
        system = "RC special moment frame archetype; every grid line in X and Y (band grouping policy)"
    scope = qualification_scope(system=system, diaphragm_evaluated=False)
    from Design.SMRF_Common_Action_Contract import required_inventory
    saved_rows = record.get("code_check_rows") or []
    if isinstance(saved_rows, dict):
        saved_rows = saved_rows.get("rows", [])
    if not isinstance(saved_rows, list):
        saved_rows = []
    present = {(row.get("family"), row.get("id"), row.get("location", ""))
               for row in saved_rows if isinstance(row, dict)}
    if required_inventory() <= present:
        scope["diaphragm"] = ("Required computed common-action, diaphragm/collector/chord and method-proof checks; "
                              "their presence does not establish that they pass. Saved raw evidence is replayed.")
    from Design.Code_Check_Contract import contract_version
    from Design import ACI_Edition as aci
    if aci.is_2025():
        scope["basis"] = [aci.basis()["concrete"], aci.basis()["loads"]]
        scope["system"] = system.replace("ACI 318-19", "ACI 318-25")
        scope["design_basis"] = aci.basis()
        scope["excluded"]["fire_resistance"] = "Fire resistance is outside the seismic research scope"
        if any(family == "floor" for family, _, _ in present):
            scope["diaphragm"] = ("Rigid frame idealization with conventional diaphragm, collector and "
                                   "gravity support checks. Acceptance requires matching recalculated rows.")
    saved_contract = (record.get("code_check_rows") or {}).get("contract_version") if isinstance(record.get("code_check_rows"), dict) else None
    return {**scope,
            "saved_limitations_status": ("current_contract_scope; each result still requires replay"
                                          if saved_contract == contract_version() else
                                          "legacy_saved_text; retained without upgrade, current replay governs qualification"),
            "geometry": "regular rectangular grid; sections and reinforcement by story band and plan location",
            "grouping_policy": policy_id}


def slab_context_check(record, state):
    """Was the saved slab reinforcement priced on the floor context of the installed design? The context is rebuilt
    (Grouped_Design.slab_completion_context with the record's own slab-action assertions) and compared."""
    from Design.Config import SlabActionAssertions
    name, clause = "slab.completion_context_current", "Evidence integrity: slab completion context of the final design"
    strength=record.get('slab_reinforcement') or {}
    from Design import SMRF_Computed_Slab as computed
    if strength.get('method_version')==computed.METHOD:
        try:
            matches=computed.replay(strength)==strength and strength.get('state_identity')==state.identity()
            return make_check(name,clause,int(matches),1,'==',details={'basis':'Actual physical mat/nominal-development replay; no legacy zero-N assertion'})
        except Exception as exc:
            return not_evaluated(name,clause,f'{type(exc).__name__}: {exc}')
    saved = (record.get("slab_reinforcement") or {}).get("inputs") or {}
    if saved.get("context") is None:
        return not_evaluated(name, clause, "the saved slab reinforcement carries no floor context")
    try:
        policy = ((record.get("request_identity") or {}).get("policy") or {})
        assertions = SlabActionAssertions(**(policy.get("slab_actions") or {}))
        # The floor sections the record's assertions were reviewed for (absent in records that predate the field).
        analysis = policy.get("floor_analysis") or {}
        covered = analysis.get("slab_assertion_floor_sections")
        view = types.SimpleNamespace(slab_actions=assertions, floor_analysis=types.SimpleNamespace(
            slab_assertion_floor_sections=None if covered is None else tuple(covered),
            slab_assertion_thickness_in=analysis.get("slab_assertion_thickness_in"),
            slab_procedure=analysis.get("slab_procedure"),
            # The record's slab evidence basis (2026-11-07): on the computed basis the shear-path and local-steel
            # premises are computed, not asserted (SMRF_Conventional_Floor.computed_slab_basis).
            slab_evidence_basis=analysis.get("slab_evidence_basis"),
            common_action_procedure=analysis.get("common_action_procedure")))
        current = gd.slab_completion_context(record["slab"], view, state)
        from Design.SMRF_Slab_Reinforcement import _context
        matches = _context(current) == saved["context"]
    except (KeyError, TypeError, ValueError) as exc:
        return not_evaluated(name, clause, f"the floor context cannot be rebuilt: {type(exc).__name__}: {exc}")
    return make_check(name, clause, int(matches), 1, "==",
                      details={"basis": "perimeter beam width and hoop, column cores, clear spans and stiffness ratios of the "
                                        "installed design against those the slab completion checks used"})


def _diaphragm_check(record, common_checks=None):
    """Use the raw common-action replay, or retain the historical unresolved requirement."""
    rows = [row for row in (common_checks or []) if row.get("id") == "common.diaphragm_collectors_chords"]
    if len(rows) == 1:
        row = {**rows[0], "id": "diaphragm.design_and_collectors"}
        row["details"] = {**row.get("details", {}), "basis": "Recomputed common-action evidence; no profile approval inferred"}
        return row
    policy_id = (((record.get("member_groups") or {}).get("policy") or {}).get("id")) or mg.POLICY_ID
    reason = ("the slab diaphragm, its collectors and chords (ACI 318-19 18.12 on the ASCE 7-22 12.10 forces) are not "
              "designed for a grouped record"
              + ("; under this system policy the story forces reach the perimeter frames through collectors that the "
                 "uniform module's no-collector premise (frames on every grid line) does not cover"
                 if mg.is_system_policy(policy_id) else ""))
    check = not_evaluated("diaphragm.design_and_collectors", "ACI 318-19 18.12; ASCE 7-22 12.10", reason)
    check["details"]["category"] = "requirement outside the implemented grouped checks"
    return check


def _floor_checks(record, state, transfers, common_checks):
    """The floor and diaphragm rows at qualification: recomputed on the production route and compared with the saved
    code-check rows; the earlier single row on any other record."""
    from Design import SMRF_Conventional_Detail as conventional
    if record.get("detail_basis") != conventional.BASIS:
        return [_diaphragm_check(record, common_checks)]
    from Design.SMRF_Conventional_Floor import floor_rows
    view = types.SimpleNamespace(demands=types.SimpleNamespace(risk_category=(record.get("seismic") or {}).get("risk_category")))
    rows = floor_rows(state, {"slab": record["slab"], "reinforcement": record.get("slab_reinforcement")}, record.get("elf"), view, transfers)
    rebuilt = {(row["id"], row.get("location", "")): (row["status"], row.get("demand"), row.get("capacity")) for row in rows}
    saved = {(row["id"], row.get("location", "")): (row["status"], row.get("demand"), row.get("capacity"))
             for row in ((record.get("code_check_rows") or {}).get("rows") or []) if row.get("family") == "floor"}
    found = differences(_canonical({str(k): v for k, v in saved.items()}), _canonical({str(k): v for k, v in rebuilt.items()}))
    passed = all(row["status"] == "pass" for row in rows)
    summary = make_check("diaphragm.design_and_collectors", "ACI 318-19 18.12; ASCE 7-22 12.10", int(passed), 1, "==",
                         details={"rows": len(rows), "basis": "recomputed floor and diaphragm rows of the production route"})
    integrity = make_check("grouped.floor_rows_recomputed", "Evidence integrity", int(not found), 1, "==", details={"differences": found})
    return [integrity, summary, *rows]


def replay_story_premise_refusal(saved_strength, state, actions, expected_ids, capacity, gravity_actions):
    """Differences between a saved refused story strength and the rebuilt design's own answer (2026-11-06).

    The adapter must refuse the same premise with the same reason and evidence. A rebuilt design that the adapter no
    longer refuses, or refuses for another reason, does not reproduce the saved record. Nothing is verified here: the
    record stays an incomplete story strength and its regularity row stays not evaluated."""
    from Design.SMRF_Story_Adapter import calculate, StoryStrengthPremiseUnavailable, ADAPTER_METHOD, METHOD
    labels = ("method", "adapter_method")
    try:
        calculate(state, actions, expected_ids, capacity, gravity_actions=gravity_actions)
    except StoryStrengthPremiseUnavailable as again:
        # The refusal and the method that made it: a record of another adapter or story method does not reproduce.
        return differences(_canonical({"premise_refusal": saved_strength.get("premise_refusal"),
                                       **{k: saved_strength.get(k) for k in labels}}),
                           _canonical({"premise_refusal": {"reason": str(again), **again.evidence},
                                       "method": METHOD, "adapter_method": ADAPTER_METHOD}))
    return ["the saved story strength records a refused premise that the rebuilt design does not refuse"]


def qualify_grouped_design(record):
    """The fail-closed checklist of a grouped record. The record is installed for the recomputation and the
    model is put back as it was. A record that cannot be installed is not accepted, with the reason."""
    from Design.SMRF_Common import split_scope_exclusions
    from Design.SMRF_Qualification import _apply_verification_assertions
    base = {"schema_version": QUALIFICATION_VERSION, "implementation_stage": "partial_not_release_ready",
            "scope": grouped_scope(record)}
    if not _matching_concrete_basis(record):
        checks = [not_evaluated("grouped.concrete_basis", "Concrete code basis and errata",
                                "Record, checker and verification rows must use the same ACI edition and revision")]
        return {**base, "checks": checks, **summarize_checks(checks)}
    # The beam minimum steel margin the record was designed with (2026-11-11; absent in earlier records = 0.0) must be
    # the one in force: the minimum-steel rows are recomputed, and another margin would qualify another rule.
    recorded_margin = float((((record.get("request_identity") or {}).get("policy") or {}).get("rebar") or {})
                            .get("rho_beam_min_margin") or 0.0)
    if abs(recorded_margin - float(sp.BEAM_MIN_RHO_MARGIN)) > 1e-12:
        checks = [make_check("grouped.beam_minimum_steel_basis", "Evidence integrity", float(sp.BEAM_MIN_RHO_MARGIN),
                             recorded_margin, "==", details={"error": "the record was designed with another beam minimum "
                                                              "steel margin than the one in force; configure the run "
                                                              "as the record was (the runner's --beam-min-rho-margin)"})]
        return {**base, "checks": checks, **summarize_checks(checks)}
    with scratch_state():
        try:
            apply_grouped_design(record)
        except Exception as exc:                          # noqa: BLE001 -- a record that does not install is a finding
            checks = [make_check("grouped.record_installs", "Evidence integrity", 0, 1, "==",
                                 details={"error": f"{type(exc).__name__}: {exc}"})]
            return {**base, "checks": checks, **summarize_checks(checks)}
        checks = _qualification_checks(record, mg.active())
        ops.wipe()
    checks, excluded = split_scope_exclusions(_apply_verification_assertions(record, checks))
    return {**base, "checks": checks, "scope_exclusions": excluded, **summarize_checks(checks)}


def _qualification_checks(record, state):
    from Design.SMRF_Design_Evidence import analysis_input_signature, slab_strength_inputs, validated_combinations
    from Design.SMRF_Joints import evaluate_joints
    from Design.SMRF_Qualification import reinforcement_consistency_checks
    common_checks = _common_action_checks(record, state)
    checks = [make_check("grouped.record_installs", "Evidence integrity", 1, 1, "==",
                         details={"groups": len(state.groups), "members": len(state.members()),
                                  "member_groups_sha256": state.identity(),
                                  "basis": "assignments, group designs and per-member rows match the block's digest; slab, "
                                           "floor descriptions, transfer, slab layout and bar rows reproduce"})]
    cfg = _cfg_view(record)
    geometry, loads = record["geometry"], record["floor_loads"]
    # Declared material scope (the member-by-member bar database is the group designs themselves).
    checks.append(next(c for c in reinforcement_consistency_checks({"materials": record["materials"]})
                       if c["id"] == "reinforcement.declared_material_scope"))

    if mg.is_banded_policy(state.policy_id):
        size_problems = mg.section_order_problems(state)
        checks.append(make_check("grouped.vertical_section_size_order", "User design basis 2026-10-17: no upward section growth",
                                 int(not size_problems), 1, "==", details={"problems":size_problems,
                                 "dimensions_checked":["b_in","h_in"],"grouping_policy":state.policy_id}))
    # 1. Solved actions: bound to this frame, canonical in id and factors.
    actions, expected_ids, transfers = None, None, None
    try:
        actions, expected_ids = validated_combinations(record)
        saved_ids = (record.get("design_actions") or {}).get("expected_combination_ids")
        if [a["id"] for a in actions] != expected_ids or saved_ids != expected_ids:
            raise ValueError("the solved combinations are not exactly the canonical set, in order")
        if record.get("gravity_load_model") == "slab_transfer":
            if _computed_action_route(record):
                transfers = _physical_gravity_transfer(record)
            else:
                from Design.SMRF_Floor_Transfer import validate_floor_transfers_by_floor
                from Loads.Perimeter_Strip import plate_loads_kip
                # The centreline plate the transfers were solved for; plate + perimeter strip = the footprint (2026-11-05).
                transfers = validate_floor_transfers_by_floor(record["floor_transfer"], geometry, floor_sections.by_floor(),
                                                              record["slab"]["thickness_in"],
                                                              *plate_loads_kip(loads["floor_dead_load_ksf"], loads["floor_live_load_ksf"]))
        checks.append(make_check("joint.reproducible_actions", "ACI 318-19 18.7--18.8", 1, 1, "==",
                                 details={"combinations": len(actions)}))
    except (KeyError, ValueError, TypeError) as exc:
        actions = None
        checks.append(not_evaluated("joint.reproducible_actions", "ACI 318-19 18.7--18.8", str(exc)))

    # 2. Capacity design, member strengths and joints: recomputed from the record; only the recomputed objects are read.
    capacity = None
    if actions is not None:
        try:
            recomputed = capacity_design.build_group_capacity_design(actions, expected_ids, cfg, transfers, state,
                                                                     compatibility=record.get("compatibility"),
                                                                     common_torsion=_bound_common_torsion(record),
                                                                     common_actions=_bound_common_actions(record) if record.get('common_actions') is not None else None)
            found = differences(record.get("capacity_design"), _canonical(recomputed))
        except Exception as exc:                      # noqa: BLE001 -- any failure is a finding, not a pass
            recomputed, found = None, [f"recomputation failed: {type(exc).__name__}: {exc}"]
        checks.append(make_check("qualification.capacity_evidence_recomputed", "Evidence integrity", int(not found), 1, "==",
                                 details={"basis": "group capacity design rebuilt from the record's member groups, slab layout, "
                                                   "transfers and saved combination actions and compared with the saved evidence",
                                          "differences": found}))
        identity = hoop_identity_checks(recomputed, state)
        checks.extend(identity["checks"])
        if recomputed is not None and not found and identity["capacity_usable"]:
            capacity = recomputed
        try:
            strengths = group_checks.strength_checks(actions, cfg, state, capacity=capacity)
            saved_strength = record.get("member_strength") or {}
            if aci.is_2025():
                # A changed phi in a non-governing group can leave both extrema unchanged.
                found = differences(saved_strength, _canonical(strengths))
            else:
                found = differences({"worst": saved_strength.get("worst")},
                                    _canonical({"worst": strengths["worst"]}))
            checks.append(make_check("qualification.member_strength_recomputed", "Evidence integrity", int(not found), 1, "==",
                                     details={"differences": found}))
            for gid, result in sorted(strengths["groups"].items()):
                if result["member_type"] == "column":
                    checks.append(make_check("candidate.column_strength_screen", "Preliminary current member-strength implementation",
                                             max(result["pm"]["dcr"], result["shear"]["dcr"]), 1.0, units="DCR", location=gid,
                                             details={"pm": result["pm"], "shear": result["shear"]}))
                else:
                    checks.append(make_check("candidate.beam_strength_screen", "Preliminary current member-strength implementation",
                                             max(result["flexure_positive"]["dcr"], result["flexure_negative"]["dcr"],
                                                 result["shear"]["dcr"]), 1.0, units="DCR", location=gid,
                                             details={k: result[k] for k in ("flexure_positive", "flexure_negative", "shear")}))
        except Exception as exc:                      # noqa: BLE001
            checks.append(not_evaluated("qualification.member_strength_recomputed", "Evidence integrity",
                                        f"{type(exc).__name__}: {exc}"))
    if capacity is not None:
        checks.extend(evaluate_joints(gd.joint_check_inputs(capacity, state)))
        checks.extend(capacity["checks"])
        checks.extend(_capacity_completion_checks(capacity, state))
        checks.extend(group_detailing_checks(record, state, capacity))
    else:
        for name, clause in (("qualification.joint_capacity_completion", "ACI 318-19 18.7.3; 18.8"),
                             ("qualification.column_capacity_shear", "ACI 318-19 18.7.6"),
                             ("detailing.group_checks", "ACI 318-19 18.6; 18.7")):
            checks.append(not_evaluated(name, clause, "No usable capacity design: the saved evidence does not reproduce."))

    # 3. Weights, story strengths and the vertical evidence: recomputed and compared, then evaluated.
    ledger = mp.weight_ledger()
    found = differences(loads.get("ledger"), _canonical(ledger))
    checks.append(make_check("grouped.weight_ledger_recomputed", "Evidence integrity", int(not found), 1, "==",
                             details={"differences": found, "total_seismic_weight_kip": ledger["total_seismic_weight_kip"]}))
    regularity = (record.get("demand_basis") or {}).get("regularity") or {}
    saved_strength = regularity.get("lateral_strength_distribution") or {}
    strength_verified = False
    try:
        from Design.SMRF_Story_Adapter import verify_saved_result, computed_verification_valid
        gravity_actions=record.get("story_strength_gravity_actions")
        binding=record.get("story_strength_input_binding") or {}
        if (binding.get("analysis_input_sha256")!=analysis_input_signature(record)
                or binding.get("gravity_actions_sha256")!=_sha256(gravity_actions)
                or binding.get("signed_actions_sha256")!=_sha256(actions)):
            raise ValueError("Exact story-strength gravity actions are not bound to this analysis input")
        from Design import SMRF_Conventional_Story as conventional_story
        if saved_strength.get("method")==conventional_story.METHOD:
            # A deterministic function of the saved actions and the recomputed capacity design: rebuilt and compared.
            rebuilt=conventional_story.calculate(state,actions,capacity,gravity_actions)
            keys=("method","gravity_state","stories")
            found=differences(_canonical({k:saved_strength.get(k) for k in keys}),_canonical({k:rebuilt.get(k) for k in keys}))
        elif saved_strength.get("premise_refusal"):
            # A saved refusal of a story-model premise has no certificates to replay: the adapter is asked again.
            found=replay_story_premise_refusal(saved_strength,state,actions,expected_ids,capacity,gravity_actions)
        else:
            verification=verify_saved_result(state,actions,expected_ids,capacity,gravity_actions=gravity_actions,result=saved_strength)
            found=differences(saved_strength.get("verification"),verification)
        symmetry=_canonical(gd.story_strength_distribution(None,state=state))
        keys=("one_side_fraction","independent_distribution_bound")
        found+=differences({k:saved_strength.get(k) for k in keys},{k:symmetry[k] for k in keys})
        strength_verified=not found and (computed_verification_valid(saved_strength) or conventional_story.model_valid(saved_strength))
        stories=saved_strength
        vertical = _canonical(gd.vertical_regularity(
            record["drift_screen"], {key: (record.get("demand") or {}).get(key) for key in ("story_forces_kip", "base_shear_kip", "cs_basic")},
            stories, ledger))
        found += differences(regularity.get("vertical_evidence"), vertical)
    except Exception as exc:                          # noqa: BLE001
        vertical, found = None, [f"recomputation failed: {type(exc).__name__}: {exc}"]
    checks.append(make_check("demands.story_evidence_recomputed", "Evidence integrity", int(not found), 1, "==",
                             details={"basis": "saved full-frame nominal equilibrium/dual certificates rebuilt from final sections and exact gravity actions; story stiffness from the "
                                               "saved drift runs and ELF story shears, story mass from the member ledger",
                                      "differences": found}))
    from Design.SMRF_Demands import evaluate_demand_basis
    checks.extend(evaluate_demand_basis(record))
    if vertical is not None and not found:
        from Design.SMRF_Demands import seismic_design_category
        seismic, policy = record.get("seismic") or {}, ((record.get("request_identity") or {}).get("policy") or {}).get("demands") or {}
        try:
            sdc = seismic_design_category(seismic["sds"], seismic["sd1"], seismic["s1"],
                                          policy.get("risk_category") or seismic.get("risk_category") or "II")
        except (KeyError, ValueError, TypeError):
            sdc = None
        checks.extend(gd.regularity_checks(vertical, sdc, strength_model_verified=strength_verified))
    else:
        for name in ("demands.vertical_stiffness_regularity", "demands.vertical_strength_regularity"):
            checks.append(not_evaluated(name, "ASCE 7-22 Table 12.3-2", "the saved story evidence does not reproduce"))

    found = differences(record.get("beam_end_strengths"), _canonical(beam_end_strengths(state)))
    checks.append(make_check("grouped.beam_end_strengths_recomputed", "Evidence integrity", int(not found), 1, "==",
                             details={"basis": "nominal hogging and sagging strength of every physical beam at each end, on its "
                                               "own section, bar rows, flange and the common slab layout: what its hinges yield at",
                                      "differences": found}))

    # 4. Slab, floor load path, beam envelopes.
    from Design.SMRF_Slab import evaluate_slab
    checks.extend(evaluate_slab(record.get("slab")))
    if record.get("gravity_load_model") == "slab_transfer" or record.get("floor_transfer") is not None:
        checks.append(make_check("floor.transfer_load_integrity",
                                 "Recomputed frame load inventory and force/moment balance, floor by floor",
                                 int(transfers is not None), 1, "==",
                                 details={"distinct_floors": len((record.get("floor_sections") or {}).get("distinct") or {})}))
        if not _computed_action_route(record):
            from Design.SMRF_Coupled_Comparison import evaluate_coupled_comparison
            checks.extend(evaluate_coupled_comparison(record))
    from Design.SMRF_Beam_Actions import evaluate_saved_beam_bending
    checks.append(evaluate_saved_beam_bending(record))
    strength = record.get("slab_reinforcement") or {}
    strength_inputs = strength.get("inputs", {}).get("slab")
    if strength_inputs is not None or record.get("slab_reinforcement_inputs") is not None:
        try:
            from Design.SMRF_Slab_Reinforcement import slab_input_signature
            expected = slab_input_signature(slab_strength_inputs(record))
            saved = [value for value in (strength_inputs, record.get("slab_reinforcement_inputs")) if value is not None]
            matches = all(slab_input_signature(value) == expected for value in saved)
        except (KeyError, ValueError, TypeError, OverflowError):
            matches = False
        checks.append(make_check("slab_strip.frame_input_consistency", "Slab strength / current frame inputs", int(matches), 1, "=="))
        if not matches:
            strength = None
    from Design.SMRF_Slab_Reinforcement import evaluate_slab_reinforcement
    checks.extend(evaluate_slab_reinforcement(strength))
    from Design.SMRF_Slab_Actions import evaluate_slab_actions
    from Design.SMRF_Computed_Slab import METHOD as computed_slab_method
    if (strength or {}).get('method_version')!=computed_slab_method:
        checks.extend(evaluate_slab_actions((strength or {}).get("inputs", {}).get("demand_evidence") or record.get("slab_actions")))

    # The slab was priced on the floor context of the installed design (its cages, hoops and column cores).
    checks.append(slab_context_check(record, state))

    # 5. Drift and stability results bound to this frame, rebuilt from their saved numbers (2026-10-30): the input
    # digest binds the model inputs, not the check rows, so the rows are reconstructed and compared, never consumed.
    drift = record.get("drift_screen")
    try:
        drift_matches = isinstance(drift, dict) and drift.get("analysis_input_sha256") == analysis_input_signature(record)
    except (KeyError, ValueError, TypeError):
        drift_matches = False
    if drift_matches:
        from Design.SMRF_Demands import reconstruct_drift_checks
        try:
            # The limit basis comes from the digest-covered declaration (demand_basis.drift) and the seismic block.
            rebuilt = reconstruct_drift_checks(drift, geometry["num_floor"], sp.recorded_story_heights_in(geometry),
                                               geometry.get("num_bay_x"), geometry.get("num_bay_y"),
                                               declared=(record.get("demand_basis") or {}).get("drift") or {},
                                               risk_category=(record.get("seismic") or {}).get("risk_category"),
                                               redundancy_basis=(((record.get("request_identity") or {}).get("policy") or {})
                                                                 .get("demands") or (record.get("demand_basis") or {})
                                                                 .get("policy") or {}).get("redundancy_basis"),
                                               # Read only for a screen made under the story-strength stability basis.
                                               story_strength=(((record.get("demand_basis") or {}).get("torsion") or {})
                                                               .get("strength_distribution")),
                                               # Read for the drift force basis (2026-11-13): the policy that must name
                                               # what the screen declares, the strength-level story forces beta keeps,
                                               # and the site values Cs of the drift forces is formed from again.
                                               drift_force_policy=(((record.get("request_identity") or {}).get("policy") or {})
                                                                   .get("demands") or (record.get("demand_basis") or {})
                                                                   .get("policy") or None),
                                               strength_story_forces=(record.get("demand") or {}).get("story_forces_kip"),
                                               seismic=record.get("seismic"))
            checks.append(rebuilt["integrity"])
            checks.extend(rebuilt["checks"])
        except Exception as exc:                      # noqa: BLE001 -- an unreadable saved screen is a finding, not a pass
            checks.append(not_evaluated("demands.drift_and_stability_results", "ASCE 7-22 12.8.6--12.8.7",
                                        f"The saved drift results cannot be rebuilt: {type(exc).__name__}: {exc}"))
    else:
        checks.append(not_evaluated("demands.drift_and_stability_results", "ASCE 7-22 12.8.6--12.8.7",
                                    "Independent QEx/QEy drift/stability results are not available."))
    checks.extend(common_checks)
    checks.extend(_floor_checks(record, state, transfers, common_checks))

    # 6. The quantities the search compared candidates on.
    try:
        amounts = _canonical(gd.quantities(state, record.get("slab"), record.get("slab_reinforcement"), capacity))
        found = (differences(record.get("quantities"), amounts) if capacity is not None
                 else ["no usable capacity design to price the transitions"])
    except Exception as exc:                          # noqa: BLE001
        found = [f"recomputation failed: {type(exc).__name__}: {exc}"]
    checks.append(make_check("grouped.quantities_recomputed", "Evidence integrity", int(not found), 1, "==",
                             details={"differences": found}))
    checks.extend(_open_checks(record, capacity or {}))
    return checks


def replay_summary(qualification):
    """What a replay of a saved record established, kept apart: the rows that rebuild the record from its own inputs (evidence
    integrity), the engineering rows, and the rows that wait on a person. A review item is not a failed design."""
    rows = qualification.get("checks") or []
    review = [row for row in rows if row.get("id") in REVIEW_ROW_IDS]
    others = [row for row in rows if row.get("id") not in REVIEW_ROW_IDS]
    integrity = [row for row in others if row.get("clause") == "Evidence integrity"]
    failed = [f"{row.get('id')}@{row.get('location', '')}" for row in others if row.get("status") == "fail"]
    unknown = [f"{row.get('id')}@{row.get('location', '')}" for row in others if row.get("status") == "not_evaluated"]
    return {"replayed": bool(integrity) and all(row.get("status") == "pass" for row in integrity),
            "integrity_rows": len(integrity), "engineering_rows": len(others) - len(integrity),
            "failed": failed[:60], "failed_count": len(failed), "unknown": unknown[:60], "unknown_count": len(unknown),
            "engineering_passed": not failed and not unknown,
            "review_items": [row.get("id") for row in review if row.get("status") != "pass"]}


REVIEW_ROW_IDS = ("qualification.strength_model_verification", "qualification.detailing_model_consistency",
                  "floor.independent_hand_verification", "floor.compatibility_idealization_reviewed")


def build_record_from_evaluation(evaluation, cfg, seed, identity=None, verbose=False):
    """The saved record of one evaluated candidate, with the slab, transfer and detailing basis it was evaluated on.
    The run's model state is put back afterwards."""
    evidence = evaluation["evidence"]
    slab = evidence["slab"]
    search = {"final": {**evaluation, "evidence": evidence, "state": evidence["state"]}, "version": "single_evaluation_record_v1",
              "policy": None, "stop": {"reason": "evaluated_candidate", "detail": evaluation.get("label")},
              "counts": {"evaluations": 1}, "elapsed_seconds": evaluation.get("elapsed_seconds"), "log": [], "tradeoffs": [],
              "interpretation": "one candidate of a generation run"}
    with scratch_state():
        mg.install(evidence["state"])
        driver._apply_slab(slab["slab"])
        sp.FLOOR_TRANSFER, sp.SLAB_ACTIONS, sp.SLAB_REINFORCEMENT = slab["transfer"], slab["evidence"], slab["reinforcement"]
        sp.DETAIL_BASIS = evaluation.get("detail_basis", sp.DETAIL_BASIS)
        return build_record(search, cfg, seed, identity=identity, verbose=verbose)


def save_evaluation_record(evaluation, cfg, seed, path):
    """Build, qualify and write the record of one evaluated candidate. The identity is taken with no design installed, as
    a request identity is; the installed design and model are put back. Returns the file hash and the replay summary."""
    previous = mg.active()
    if previous is not None:
        mg.clear()
    try:
        identity = grouped_request_identity(cfg, seed, grouping_policy_id=evaluation["evidence"]["state"].policy_id)
    finally:
        if previous is not None:
            mg.install(previous)
    record = build_record_from_evaluation(evaluation, cfg, seed, identity=identity)
    # Written in the record's canonical order, not with sorted keys: evidence texts that embed mappings (the slab strip
    # demand_location) are rebuilt on replay from the reloaded mappings and must read the same (2026-11-07).
    text = json.dumps(record, separators=(",", ":"), allow_nan=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wt", encoding="utf-8") as handle:
        handle.write(text)
    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "replay": replay_summary(record["qualification"])}


def load_saved_record(path):
    with gzip.open(Path(path), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def require_accepted_grouped_design(record):
    """Recompute the checklist; a saved accepted=True is insufficient."""
    qualification = qualify_grouped_design(record)
    if not qualification["accepted"]:
        counts = qualification["counts"]
        raise RuntimeError(f"Grouped SMRF design not qualified: {counts['fail']} failed and {counts['not_evaluated']} "
                           "unevaluated checks. No time-history analysis was launched.")
    return qualification


# ---- design and cache ------------------------------------------------------------------------------------------
def _search_with_grade_retry(cfg, seed_state, policy, log_path, verbose):
    """At most two complete searches, each with its own bounded budget and fresh caches.

    Grade 60 is retained when feasible. Only its terminal strength/congestion
    failure permits a Grade 80 search from the same original section seed.
    Failed/error retry state is restored; no Grade 60 response is relabelled.
    """
    policy = policy or gs.SearchPolicy()
    initial = float(sp.FY_KSI)
    if cfg.materials.fy_ksi != initial:
        raise ValueError("Search configuration and model longitudinal grades must agree.")
    sp.require_a706(cfg.materials.reinforcement_specification, initial)
    primary = gs.search(seed_state, cfg, policy, log_path=log_path, verbose=verbose)
    terminal = next((e for e in reversed(primary["log"]) if e.get("phase") == "feasibility"), {})
    triggers = gs.grade80_retry_reasons(terminal.get("evaluation") or {})
    attempt = lambda search, grade, path: {
        "grade_ksi": grade, "candidate_log": None if path is None else Path(path).name,
        "found_candidate": search.get("final") is not None, "stop": search["stop"], "counts": search["counts"]}
    decision = {"rule": gs.STEEL_GRADE_RETRY_RULE, "initial_grade_ksi": initial, "selected_grade_ksi": initial,
                "attempted": False, "budget_basis": "max_feasibility_trials and max_reduction_trials apply per grade",
                "scope": "one common beam/column longitudinal grade; hoops and slab mats remain Grade 60",
                "attempts": [attempt(primary, initial, log_path)]}
    primary["steel_grade_trial"] = decision
    if primary["final"] is not None or initial != 60. or not policy.grade80_retry_on_limits or not triggers:
        return primary, cfg
    retry_path = None if log_path is None else Path(log_path).with_name(Path(log_path).stem + "_grade80.jsonl")
    decision.update(attempted=True, trigger_candidate_index=terminal["index"], triggers=triggers, status="running")
    audit_path = None if log_path is None else Path(log_path).with_name("grouped_steel_grade_trial.json")
    if audit_path:
        audit_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    if verbose:
        print("[grouped] Grade 60 search ended at strength/congestion limits; full Grade 80 retry from original seed "
              "with unchanged section cap and per-grade budgets", flush=True)
    try:
        with scratch_state():
            sp.apply_reinforcement_grade(fy_ksi=80.)
            retry_cfg = replace(cfg, materials=replace(cfg.materials, fy_ksi=80.,
                                                       reinforcement_specification=sp.REINFORCEMENT_SPECIFICATION))
            mg.clear()
            sp.FLOOR_TRANSFER = sp.SLAB_REINFORCEMENT = sp.SLAB_ACTIONS = None
            retry = gs.search(seed_state, retry_cfg, policy, log_path=retry_path, verbose=verbose)
    except Exception as exc:
        decision.update(status="error", error=f"{type(exc).__name__}: {exc}")
        if audit_path:
            audit_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
        raise
    selected = retry["final"] is not None
    decision.update(status="candidate_found" if selected else "no_feasible_candidate",
                    selected_grade_ksi=80. if selected else initial)
    decision["attempts"].append(attempt(retry, 80., retry_path))
    if audit_path:
        audit_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    offset = len(primary["log"])
    combined = {**retry, "steel_grade_trial": decision,
                "log": [{**e, "longitudinal_grade_ksi": initial} for e in primary["log"]] +
                       [{**e, "attempt_index": e["index"], "index": e["index"] + offset,
                         "longitudinal_grade_ksi": 80.} for e in retry["log"]],
                "counts": {key: value + primary["counts"][key] for key, value in retry["counts"].items()},
                "elapsed_seconds": primary["elapsed_seconds"] + retry["elapsed_seconds"],
                "tradeoffs": [{**t, "candidate_index": t["candidate_index"] + offset} for t in retry["tradeoffs"]]}
    if selected:
        sp.apply_reinforcement_grade(fy_ksi=80.)
        gd.install_evaluation(retry["final"])
        return combined, retry_cfg
    return combined, cfg


def _search_with_layout_ladder(cfg, seed_state, seed, policy, log_path, verbose, search=None):
    """The grade-retry search under the seed's layout and, when it finds no design, under each next layout of the
    ladder (perimeter, core ring, core lines; user direction 2026-10-18), the same sections re-seeded under the next
    policy, each attempt with its own budget, grade retry and candidate log. Only an explicit-section seed of a system
    policy on a frame of at least 3 bays per direction climbs; the decision is recorded as search["sfrs_layout_trial"].
    ``search`` is the per-layout search (tests inject one)."""
    search = search or _search_with_grade_retry
    policy = policy or gs.SearchPolicy()

    def attempt(result, policy_id, path):
        from Design.Section_Design import column_size_cap_in
        cap = column_size_cap_in(mg.layout_of(policy_id))
        terminal = next((e for e in reversed(result.get("log") or []) if e.get("phase") == "feasibility"), {})
        sections = ((terminal.get("evaluation") or {}).get("sections") or {})
        at_cap = sorted(gid for gid, s in sections.items() if "__column__" in gid and max(s["b_in"], s["h_in"]) >= cap - 1e-9)
        return {"grouping_policy": policy_id, "sfrs_layout": mg.layout_of(policy_id), "column_size_cap_in": cap,
                "columns_at_cap_in_last_candidate": at_cap,
                "concrete_grades_in_last_candidate": cg.family_grades(policy_id, sections) if sections else {},
                "candidate_log": None if path is None else Path(path).name,
                "found_candidate": result.get("final") is not None, "stop": result["stop"], "counts": result["counts"],
                "error": result.get("error")}

    def failed_attempt(exc):
        """A search that raised: no candidate, the error recorded, so the ladder can go on to the next layout."""
        return {"version": gs.SEARCH_VERSION, "final": None, "log": [], "counts": {}, "elapsed_seconds": 0.0, "tradeoffs": [],
                "stop": {"reason": "attempt_error", "detail": f"{type(exc).__name__}: {exc}"}, "error": f"{type(exc).__name__}: {exc}"}

    def run(state, path):
        try:
            return search(cfg, state, policy, path, verbose)
        except Exception as exc:                                             # noqa: BLE001 - recorded, not hidden
            if verbose:
                print(f"[grouped] the {mg.layout_of(state.policy_id)} attempt raised {type(exc).__name__}: {exc}", flush=True)
            return failed_attempt(exc), cfg

    result, cfg_out = run(seed_state, log_path)
    decision = {"rule": gs.SFRS_LAYOUT_LADDER_RULE, "initial_policy": seed_state.policy_id,
                "selected_policy": seed_state.policy_id, "attempted": False, "ladder": list(mg.SFRS_LAYOUT_LADDER),
                "budget_basis": "max_feasibility_trials and max_reduction_trials apply per layout (and per grade within it)",
                "restart_basis": ("each next layout is re-seeded from the original seed sections, never from the sections the "
                                  "failed layout grew to: with more frames the members start small again, the feasibility "
                                  "phase grows only what the new system needs and the reduction phase then steps the groups "
                                  "down (user direction 2026-10-18). Concrete grades are re-seeded by the new layout's "
                                  "roles (Design.Concrete_Grades): a member it brings into the SFRS starts at the seed's "
                                  "special-frame grade, a member still outside it at the gravity ladder's start"),
                "trigger_basis": ("advance only when the current layout returns no feasible candidate, including a "
                                  "budget stop or recorded attempt error; reaching the column size cap alone does not "
                                  "discard a feasible design. Each layout's cap is recorded in attempts. Concrete and "
                                  "reinforcement trials follow their existing rules within the search budget; a stop "
                                  "does not prove all permitted designs were exhausted"),
                "attempts": [attempt(result, seed_state.policy_id, log_path)]}
    logs = [[{**e, "grouping_policy": seed_state.policy_id} for e in result["log"]]]
    elapsed = [float(result.get("elapsed_seconds") or 0.0)]
    state = seed_state
    while result.get("final") is None:
        if not policy.sfrs_layout_ladder_on_no_design:
            decision["stop"] = "ladder disabled by the search policy"
            break
        if (seed or {}).get("kind") not in SEED_SECTION_KINDS:
            decision["stop"] = "the ladder needs an explicit-section seed"
            break
        nxt = mg.layout_ladder_next(state.policy_id)
        if nxt is None:
            decision["stop"] = "top of the layout ladder, or a policy outside it"
            break
        if sp.NUM_BAY_X < 3 or sp.NUM_BAY_Y < 3:
            decision["stop"] = "the core layouts need at least 3 bays in each direction"
            break
        decision.update(attempted=True, status="running")
        retry_path = None if log_path is None else Path(log_path).with_name(f"{Path(log_path).stem}_{mg.layout_of(nxt)}.jsonl")
        if verbose:
            print(f"[grouped] no design under {state.policy_id}; the original seed sections {seed['column']} / {seed['beam']} "
                  f"are searched again under {nxt} ({mg.layout_of(nxt)}) with its own budget; the grown sections of the "
                  "failed layout are discarded", flush=True)
        with scratch_state():
            mg.clear()
            sp.FLOOR_TRANSFER = sp.SLAB_REINFORCEMENT = sp.SLAB_ACTIONS = None
            state, _description = seed_from_sections(seed["column"], seed["beam"], policy_id=nxt,
                                                     gravity_column=seed.get("gravity_column"),
                                                     gravity_beam=seed.get("gravity_beam"))
            result, cfg_out = run(state, retry_path)
        decision["attempts"].append(attempt(result, nxt, retry_path))
        logs.append([{**e, "grouping_policy": nxt} for e in result["log"]])
        elapsed.append(float(result.get("elapsed_seconds") or 0.0))
    found = result.get("final") is not None
    errors = [a for a in decision["attempts"] if a.get("error")]
    decision.update(selected_policy=state.policy_id if found else seed_state.policy_id,
                    status="candidate_found" if found else "no_feasible_candidate",
                    attempt_errors=[{"grouping_policy": a["grouping_policy"], "error": a["error"]} for a in errors])
    if not found and errors and len(errors) == len(decision["attempts"]):
        raise RuntimeError("every layout attempt raised: " + "; ".join(f"{a['grouping_policy']}: {a['error']}" for a in errors))
    if len(logs) > 1:
        combined, offset = [], 0
        for entries in logs:
            combined.extend({**e, "attempt_index": e["index"], "index": e["index"] + offset} for e in entries)
            offset += len(entries)
        counts = {}
        for a in decision["attempts"]:
            for key, value in a["counts"].items():
                counts[key] = counts.get(key, 0) + value
        selected_offset = offset - len(logs[-1])
        result = {**result, "log": combined, "counts": counts, "elapsed_seconds": sum(elapsed),
                  "tradeoffs": [{**t, "candidate_index": t["candidate_index"] + selected_offset} for t in result["tradeoffs"]]}
        # The selected layout's Grade 60 trigger now lives in the combined log.
        # Keep the per-layout decision/log objects in their original index space.
        grade_trial = result.get("steel_grade_trial")
        if grade_trial and "trigger_candidate_index" in grade_trial:
            result["steel_grade_trial"] = {**grade_trial,
                "trigger_candidate_index": grade_trial["trigger_candidate_index"] + selected_offset}
        if found and cfg_out is not None and isinstance(result["final"], dict) and "evidence" in result["final"]:
            # scratch_state restored the preceding attempt, including its grade and
            # slab. Record construction needs the winning evaluation's full state.
            # (An injected test search returns a bare final without evidence or cfg; nothing to install then.)
            sp.apply_reinforcement_grade(fy_ksi=cfg_out.materials.fy_ksi)
            gd.install_evaluation(result["final"])
    result["sfrs_layout_trial"] = decision
    return result, cfg_out


def design_grouped_structure(cfg, seed_state, seed, policy=None, log_path=None, identity=None, verbose=True):
    """Run the grouped search from a seed and return its record. Raises GroupedDesignNotFound with the search."""
    search, cfg = _search_with_layout_ladder(cfg, seed_state, seed, policy, log_path, verbose)
    return build_record(search, cfg, seed, identity=identity, verbose=verbose)


def load_or_create_grouped_design(design_path, cfg, seed_state, seed, policy=None, verbose=True):
    """Read a cached grouped record, or run the grouped search and write it. Returns (record, created).

    The candidate log is written beside the record as the search runs (``grouped_candidates.jsonl``), so a
    search that ends without a feasible design, or is interrupted, leaves every candidate it evaluated;
    a log that already exists is never appended to or replaced: a new attempt takes a new directory.
    """
    design_path = Path(design_path)
    identity = grouped_request_identity(cfg, seed, policy, grouping_policy_id=seed_state.policy_id)
    if design_path.exists():
        record = json.loads(design_path.read_text(encoding="utf-8"))
        if record.get("schema_version") != SCHEMA or (record.get("request_identity") or {}).get("sha256") != identity["sha256"]:
            raise RuntimeError("The existing grouped design uses different inputs, source, grouping, seed or search policy. "
                               "Preserve it and choose a new output directory.")
        apply_grouped_design(record)
        return record, False
    design_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = design_path.with_name(f".{design_path.name}.lock")
    try:
        lock = lock_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RuntimeError(f"The grouped design is already reserved, or an interrupted lock needs review: {lock_path}") from exc
    temporary = design_path.with_name(f".{design_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with lock:
            lock.write(json.dumps({"pid": os.getpid(), "request_sha256": identity["sha256"]}))
        record = design_grouped_structure(cfg, seed_state, seed, policy, log_path=design_path.with_name(CANDIDATE_LOG_NAME),
                                          identity=identity, verbose=verbose)
        temporary.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        if design_path.exists():
            raise RuntimeError("The grouped design destination appeared during the search; the existing artifact is preserved.")
        temporary.rename(design_path)
        return record, True
    finally:
        if temporary.exists():
            temporary.unlink()
        lock_path.unlink()
