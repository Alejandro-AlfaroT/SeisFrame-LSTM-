"""Connect design-candidate artifacts to an explicit, fail-closed checklist.

The current revision deliberately does not certify complete SMRF designs.
Open checks are retained until the relevant design algorithms and inputs
exist. Callers cannot turn an unevaluated check into a pass with a DCR flag.
"""
from __future__ import annotations

import math

from Design.SMRF_Common import SCOPE_EXCLUSIONS, make_check, not_evaluated, split_scope_exclusions, summarize_checks
from Design.SMRF_Demands import demand_scope_checks
from Design.SMRF_Detailing import evaluate_detailing
from Design.SMRF_Joints import evaluate_joints
from Design.SMRF_Slab import evaluate_slab
from Design.SMRF_Slab_Reinforcement import evaluate_slab_reinforcement


QUALIFICATION_VERSION = "smrf_qualification_v6_slab_structural_gates_fire_scope"
# This gate is lifted only after required design algorithms and independent
# verification exist. A passing subset of unit tests is not release approval.
GENERATION_RELEASE_READY = False


def qualification_scope(system="RC special moment frame archetype; every grid line in X and Y",
                        diaphragm_evaluated=True):
    """The declared scope of a qualification, from the system it checks and the checks it runs (2026-10-30).

    The uniform path runs SMRF_Diaphragm.evaluate_slab_diaphragm (ACI 318-19 18.12 on the ASCE 7-22 12.10.1.1
    forces, with the no-collector premise of frames on every grid line); a path that runs no diaphragm check says
    so and keeps the requirement open instead of inheriting that premise.
    """
    return {
        "system": system,
        "geometry": "regular rectangular grid; shared beam and column section families",
        "diaphragm": ("rigid idealization in the frame analysis; the slab diaphragm is checked by SMRF_Diaphragm "
                      "(18.12 on the 12.10.1.1 forces, no collectors: frames on every grid line)" if diaphragm_evaluated
                      else "rigid idealization in the frame analysis; diaphragm, collector and chord design NOT evaluated "
                           "(diaphragm.design_and_collectors stays open)"),
        "foundation": "fixed supports; foundation design not included",
        "nonlinear_model": "the nonlinear (IMK) model review is separate from the code checks and does not replace them",
        "basis": ["ACI 318-19", "ASCE 7-22"],
        "excluded": dict(SCOPE_EXCLUSIONS),
        "claim": "research frame qualification, NOT full building-code certification",
    }


SCOPE = qualification_scope()


def reinforcement_consistency_checks(record):
    """Check redundant saved values against bar numbers and model clear cover."""
    import Structure_Parameters as sp
    bars, material = record.get("reinforcement", {}), record.get("materials", {})
    checks = []
    for prefix in ("beam", "col"):
        try:
            size, hoop = bars[f"{prefix}_bar_size"], bars[f"{prefix}_stirrup_bar_size"]
            if type(size) is not int or type(hoop) is not int:
                raise ValueError("Bar numbers must be integers.")
            clear = bars[f"{prefix}_clear_cover_in"]
            if isinstance(clear, bool) or not math.isfinite(clear) or clear < 1.5:
                raise ValueError("Frame clear cover must be at least 1.5 in outside hoops.")
            # on the record's own grid (None: a record from before the 2026-10-14 rule, even spacing)
            offset = sp.first_bar_offset_in(clear, sp.rebar_diameter(hoop), sp.rebar_diameter(size),
                                            grid_in=bars.get("bar_position_grid_in"))
            expected = {f"{prefix}_bar_area_in2": sp.rebar_area(size),
                        f"{prefix}_bar_diameter_in": sp.rebar_diameter(size),
                        f"{prefix}_stirrup_diameter_in": sp.rebar_diameter(hoop),
                        f"{prefix}_longitudinal_centroid_offset_in": offset}
            # The cover as built (the first bars in the hoop corners on the grid) and, for beams, the
            # per-face hoop covers, where the record carries them (design-basis rule 2026-10-14).
            if f"{prefix}_clear_cover_provided_in" in bars:
                expected[f"{prefix}_clear_cover_provided_in"] = offset - sp.rebar_diameter(hoop) - sp.rebar_diameter(size) / 2
            matches = all(not isinstance(bars.get(key), bool) and
                          math.isclose(bars[key], value, rel_tol=0, abs_tol=1e-12)
                          for key, value in expected.items())
            if prefix == "beam" and "beam_hoop_cover_in" in bars:
                rows = (bars.get("beam_bar_stacking") or {}).get("layers") or {}
                inset = sp.rebar_diameter(hoop) + sp.rebar_diameter(size) / 2
                hoop_covers = bars["beam_hoop_cover_in"]
                matches = matches and all(
                    isinstance(hoop_covers.get(axis), dict)
                    and math.isclose(float(hoop_covers[axis][face]),
                                     float(rows[axis][face]["offsets_in"][0]) - inset, rel_tol=0, abs_tol=1e-12)
                    and float(hoop_covers[axis][face]) >= clear - 1e-12
                    for axis in ("x", "y") for face in ("top", "bottom"))
            checks.append(make_check(f"reinforcement.{prefix}_model_consistency",
                                     "Saved bar database / actual clear-cover geometry", int(matches), 1, "=="))
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            checks.append(not_evaluated(f"reinforcement.{prefix}_model_consistency",
                                        "Saved bar database / actual clear-cover geometry", str(exc)))
    aggregate = material.get("aggregate_size_in")
    import Structure_Parameters as _sp
    grade = material.get("fy_ksi")
    supported = (isinstance(grade, (float, int)) and not isinstance(grade, bool)
                 and material.get("reinforcement_specification") == _sp.REINFORCEMENT_SPECIFICATION_BY_GRADE.get(float(grade))
                 and material.get("exposure") == "sheltered_interior"
                 and material.get("fyt_ksi", 60) == 60
                 and isinstance(aggregate, (float, int)) and not isinstance(aggregate, bool)
                 and math.isfinite(aggregate) and aggregate > 0)
    checks.append(make_check("reinforcement.declared_material_scope",
                             "Approved sheltered interior research scope: ASTM A706 Grade 60 or 80 longitudinal bars "
                             "(Grade 80 at story heights of 16 ft and more), A706 Grade 60 transverse steel", int(supported), 1, "=="))
    return checks


def detailing_inputs(record):
    """Use saved, reproducible inputs only; do not invent a slab or hoop cage."""
    sections, bars = record.get("sections", {}), record.get("reinforcement", {})
    geometry, material = record.get("geometry", {}), record.get("materials", {})
    inputs = {"material": material, "geometry": {
        "span_x_in": geometry.get("bay_x_in"), "span_y_in": geometry.get("bay_y_in")}}
    for member, prefix in (("beam", "beam"), ("column", "col")):
        values = {"b_in": sections.get(f"b_{prefix}_in"),
                  "h_in": sections.get(f"h_{prefix}_in"),
                  "fc_ksi": sections.get(f"fc_{prefix}_ksi"),
                  "bar_db_in": bars.get(f"{prefix}_bar_diameter_in"),
                  "bar_area_in2": bars.get(f"{prefix}_bar_area_in2"),
                  "stirrup_db_in": bars.get(f"{prefix}_stirrup_diameter_in"),
                  "n_top": bars.get(f"{prefix}_top_bars"),
                  "n_bottom": bars.get(f"{prefix}_bot_bars"),
                  "n_side_per_face": bars.get(f"{prefix}_side_bars"),
                  "hoop_spacing_in": bars.get(f"{prefix}_stirrup_spacing_in"),
                  "aggregate_size_in": material.get("aggregate_size_in")}
        try:
            # The specified clear cover the layout was set from (the record carries it since the slab-aware
            # route); the legacy COVER means centroid offset, NOT clear concrete cover, so an older record
            # shows the actual consequence and is never silently relabelled as 1.5 in clear.
            if bars.get(f"{prefix}_clear_cover_in") is not None and bars.get("bar_position_grid_in") is not None:
                values["clear_cover_in"] = bars[f"{prefix}_clear_cover_in"]
            else:
                centroid = bars.get(f"{prefix}_longitudinal_centroid_offset_in", bars.get("longitudinal_centroid_offset_in"))
                values["clear_cover_in"] = (centroid -
                                            values["stirrup_db_in"] - values["bar_db_in"] / 2)
        except (KeyError, TypeError):
            pass
        # the bar grid the record was laid out on (None: even spacing, a record from before the 2026-10-14 rule)
        values["bar_position_grid_in"] = bars.get("bar_position_grid_in")
        if member == "column":
            try:
                values["clear_height_in"] = geometry["story_h_in"] - sections["h_beam_in"]
            except (KeyError, TypeError):
                pass
        elif "beam_bar_stacking" in bars:
            # The detailing evaluator independently rebuilds the layered cage.
            # Preserve an explicitly malformed declaration so it fails closed;
            # only records without this field use the legacy single-row check.
            values["bar_stacking"] = bars["beam_bar_stacking"]
        # These must be outputs of an actual detailing procedure, not defaults.
        for key, value in record.get("detailing", {}).get(member, {}).items():
            if key not in values and not (member == "beam" and key == "bar_stacking"):
                values[key] = value
        inputs[member] = values
    return inputs


_VERIFICATION_ITEMS = {
    "floor.independent_hand_verification": "floor_hand_check_verified",
    "qualification.strength_model_verification": "strength_model_verified",
    "qualification.detailing_model_consistency": "detailing_model_consistency_verified",
    "detailing.congestion_and_placement": "congestion_and_placement_accepted",
    "floor.compatibility_idealization_reviewed": "floor_frame_compatibility_reviewed",
}


def _apply_verification_assertions(record, checks):
    """Replace human-verification items with asserted ones (Design.Config.IndependentVerification).

    The assertion is recorded with its author and basis; the code neither
    checks the assertion nor makes it. Without an author and basis an
    asserted flag is ignored.
    """
    policy = ((record.get("request_identity") or {}).get("policy") or {}).get("verification") \
        or (record.get("demand_basis") or {}).get("verification") or {}
    from Design.SMRF_Common import assertion_provenance_valid
    if not assertion_provenance_valid(policy):
        return checks
    result = []
    for check in checks:
        flag = _VERIFICATION_ITEMS.get(check.get("id"))
        if flag and check.get("status") == "not_evaluated" and policy.get(flag) is True:
            result.append(make_check(check["id"], check["clause"], 1, 1, "==", location=check.get("location", ""),
                                     details={"asserted_by": policy["asserted_by"], "assertion_date": policy.get("assertion_date"),
                                              "assertion_basis": policy["assertion_basis"],
                                              "original_reason": check.get("details", {}).get("reason")}))
        else:
            result.append(check)
    return result


def recomputed_evidence(record):
    """Rebuild the capacity design and slab strengths from the record; compare with the saved copies.

    Returns {"capacity": recomputed capacity or {} when unusable, "strengths":
    recomputed entries or {}, "families", "checks": the integrity checks}.
    Downstream qualification consumes only these recomputed objects: nothing
    nested in the saved copies is read once they have been compared. The
    Capacity evidence is unusable when recomputation differs or any selected
    hoop cage differs from the installed one. An unsuccessful hoop selection
    is an incomplete design, not inconsistent evidence: its independently
    recomputed failures remain available, while selection completeness fails.
    """
    from Design.SMRF_Design_Evidence import capacity_design_recomputation, slab_strength_recomputation
    rebar = record.get("reinforcement", {})
    checks, capacity, strengths, families = [], {}, {}, {}
    if record.get("capacity_design"):
        recomputation = capacity_design_recomputation(record)
        checks.append(make_check(
            "qualification.capacity_evidence_recomputed", "Evidence integrity",
            int(recomputation["consistent"]), 1, "==",
            details={"basis": "capacity design rebuilt from the record's sections, bars, slab layout, transfer and "
                              "saved combination actions; every check, the hoops, joint shear, anchorage and "
                              "acceptance compared with the saved evidence; the recomputed object is what "
                              "qualification consumes",
                     "differences": recomputation["differences"]}))
        recomputed = recomputation["recomputed"] or {}
        transverse = recomputed.get("transverse") or {}
        missing, mismatched, member_states = [], [], {}
        for member, prefix in (("beam", "beam"), ("column", "col")):
            hoops = transverse.get(member)
            if not hoops:
                missing.append(member)
                member_states[member] = "not_selected"
                continue
            fields = ((f"{prefix}_stirrup_bar_size", "bar_size"),
                      (f"{prefix}_stirrup_legs", "legs_model" if member == "column" else "legs"),
                      (f"{prefix}_stirrup_spacing_in", "spacing_in"))
            # Column legs are directional; its legacy scalar is the lighter
            # direction. Both representations must match an actual selection.
            if member == "column":
                fields += (("col_stirrup_legs_by_direction", "legs"),)
            mismatch = any(rebar.get(key) != hoops.get(field) for key, field in fields)
            member_states[member] = "installed_mismatch" if mismatch else "installed_match"
            if mismatch:
                mismatched.append(member)
        details = {
            "basis": "each selected capacity-design hoop cage must match reinforcement.*_stirrup_* read by "
                     "the model and IMK calibration; seed values for an unselected cage are not a designed cage",
            "members": member_states, "missing_selections": missing, "mismatched_members": mismatched,
            "reinforcement": {k: rebar.get(k) for k in ("beam_stirrup_bar_size", "beam_stirrup_legs",
                                "beam_stirrup_spacing_in", "col_stirrup_bar_size", "col_stirrup_legs",
                                "col_stirrup_legs_by_direction", "col_stirrup_spacing_in")},
            "recomputed_capacity_design": transverse}
        if recomputed:
            checks.append(make_check(
                "qualification.hoop_selection_complete", "Capacity-design completion",
                int(not missing), 1, "==", details={"missing_selections": missing}))
        if not recomputed or (missing and not mismatched):
            reason = ("Capacity design could not be recomputed." if not recomputed else
                      "No capacity-design hoop selection for: " + ", ".join(missing) +
                      ". Installed seed values cannot establish a complete designed-cage identity.")
            identity = not_evaluated("qualification.hoops_match_design", "Evidence integrity", reason)
            identity["details"].update(details)
            checks.append(identity)
        else:
            checks.append(make_check("qualification.hoops_match_design", "Evidence integrity",
                                     int(not mismatched), 1, "==", details=details))
        if recomputation["consistent"] and not mismatched:
            capacity = recomputed
    if record.get("beam_slab_strengths") is not None or record.get("slab_reinforcement") is not None:
        strength = slab_strength_recomputation(record)
        checks.append(make_check(
            "qualification.slab_strength_evidence_recomputed", "Evidence integrity",
            int(strength["consistent"]), 1, "==",
            details={"basis": "beam-plus-slab strengths rebuilt from the record's sections, bars and slab layout and "
                              "compared entry by entry with the saved ones; the recomputed entries feed the joints",
                     "differences": strength["differences"]}))
        if strength["consistent"]:
            strengths, families = strength["entries"], strength["families"]
    return {"capacity": capacity, "strengths": strengths, "families": families, "checks": checks}


def uniform_slab_context_check(record):
    """Was the saved slab reinforcement priced on the record's own frame (2026-10-30)? The cage- and section-dependent
    fields of its floor context (Design_Driver._slab_completion_context: clear spans, perimeter beam width, cover and
    hoop, column core, beam f'c, the corner hooks) are rebuilt from the record and compared; a hoop or cage installed
    after the slab was priced makes the slab completion rows stale."""
    name, clause = "slab.completion_context_current", "Evidence integrity: slab completion context of the saved frame"
    context = ((record.get("slab_reinforcement") or {}).get("inputs") or {}).get("context")
    if context is None:
        return not_evaluated(name, clause, "the saved slab reinforcement carries no floor context")
    try:
        sections, rebar, geometry = record["sections"], record["reinforcement"], record["geometry"]
        rebuilt = {"clear_span_x_in": geometry["bay_x_in"] - sections["h_col_in"],
                   "clear_span_y_in": geometry["bay_y_in"] - sections["b_col_in"],
                   "beam_width_in": sections["b_beam_in"],
                   "column_core_width_in": min(sections["b_col_in"], sections["h_col_in"])
                                           - 2.0 * rebar["col_longitudinal_centroid_offset_in"],
                   "beam_clear_cover_in": rebar["beam_clear_cover_in"],
                   "beam_hoop_diameter_in": rebar["beam_stirrup_diameter_in"],
                   "fc_beam_ksi": sections["fc_beam_ksi"]}
        differ = sorted(key for key, value in rebuilt.items()
                        if not math.isclose(float(context.get(key)), float(value), rel_tol=1e-9, abs_tol=1e-9))
        # The corner hooks of the slab's own anchorage row and screen, from the same sections, covers and hoops.
        from Design.SMRF_Beam_Slab_Strength import uniform_perimeter_hook_corners
        rebuilt["perimeter_hook_corners"] = uniform_perimeter_hook_corners(
            sections["h_col_in"], sections["b_col_in"], rebar["col_clear_cover_in"], rebar["col_stirrup_diameter_in"],
            sections["b_beam_in"], rebar["beam_stirrup_diameter_in"], rebar["beam_clear_cover_in"])
        if context.get("perimeter_hook_corners") != rebuilt["perimeter_hook_corners"]:
            differ.append("perimeter_hook_corners")
    except (KeyError, TypeError, ValueError) as exc:
        return not_evaluated(name, clause, f"the floor context cannot be rebuilt: {type(exc).__name__}: {exc}")
    return make_check(name, clause, int(not differ), 1, "==", details={"fields_that_differ": differ, "rebuilt": rebuilt})


def uniform_beam_axial_check(record):
    """ACI 318-19 18.6.4.7 for the uniform frame beams from the record's validated solved actions (2026-10-30).

    Every beam member of every canonical combination, both ends, compression positive; the beam web of the record's
    section. Actions that do not validate leave the check not evaluated (never an assumed low axial load).
    """
    from Design.SMRF_Capacity_Design import beam_axial_check, beam_axial_envelope
    from Design.SMRF_Design_Evidence import validated_combinations
    sections = record.get("sections") or {}
    try:
        actions, expected = validated_combinations(record)
        tags = sorted({tag for action in actions for tag, member in (action.get("members") or {}).items()
                       if isinstance(member, dict) and member.get("member_type") != "column"})
        envelope = beam_axial_envelope([("strength", a) for a in actions], tags, sections["b_beam_in"],
                                       sections["h_beam_in"], sections["fc_beam_ksi"], "beam", expected_ids=expected)
    except (KeyError, ValueError, TypeError) as exc:
        envelope = {"group_id": "beam", "status": "unknown", "problems": [f"{type(exc).__name__}: {exc}"]}
    return beam_axial_check(envelope)


def _apply_capacity_design_evidence(record, checks, evidence):
    """Settle the checks the recomputed capacity design and slab strengths answer.

    The detailing module reports the cage-level provisions it cannot see as
    not_evaluated; where the capacity design carries the numbers (confinement
    area, supported-bar spacing, hoops from probable shear) those entries are
    replaced with evaluated ones, deterministic from the record. Only the
    recomputed objects in ``evidence`` are read.
    """
    capacity = evidence["capacity"]
    replaced = {}
    if capacity:
        checks = list(checks) + [c for c in capacity.get("checks", [])]
        columns, beams = capacity.get("columns", {}), capacity.get("beams", {})
        conf, hoops = columns.get("confinement", {}), columns.get("hoops")
        if hoops and conf:
            # Ash is per direction (18.7.5.4): the check reports the direction
            # with the smallest margin and carries both in its details.
            by_direction = hoops.get("by_direction") or {}
            if by_direction:
                tightest = min(by_direction.values(),
                               key=lambda v: v["ash_provided_per_in"] - v["ash_required_per_in"])
                demand, provided = tightest["ash_required_per_in"], tightest["ash_provided_per_in"]
            else:
                demand, provided = conf["ash_ratio_required"] * conf["bc_in"], hoops["ash_provided_per_in"]
            replaced["column.confinement_area_and_support"] = make_check(
                "column.confinement_area_and_support", "ACI 318-19 18.7.5.2--18.7.5.4",
                demand, provided, "<=", "in2/in",
                details={"legs": hoops["legs"], "bar_size": hoops["bar_size"], "spacing_in": hoops["spacing_in"],
                         "high_axial": conf["high_axial"],
                         "by_direction": {axis: {k: v[k] for k in ("legs_key", "legs", "bc_in", "ash_required_per_in",
                                                                  "ash_provided_per_in")}
                                          for axis, v in by_direction.items()},
                         "scope": "confinement steel quantity Ash/s against 18.7.5.4 in each direction with the leg "
                                  "count the generated arrangement realizes across that direction's faces "
                                  "(detailing.cage_layout); the tightest direction is the reported pair"})
            limit = 8.0 if conf["high_axial"] else 14.0
            replaced["column.supported_bar_distance_basic"] = make_check(
                "column.supported_bar_distance_basic", "ACI 318-19 18.7.5.2(e)/(f)",
                conf["hx_in"], limit, "<=", "in",
                details={"scope": "hx is the supported-bar spacing of the generated arrangement (detailing.cage_layout)"})
        beam_hoops = beams.get("hoops")
        axial = uniform_beam_axial_check(record)
        checks = checks + [axial]
        if beam_hoops:
            # The shear section and the evaluated 18.6.4.7 axial applicability (never a statement that axial load is small).
            if axial["status"] == "not_evaluated":
                replaced["beam.hoop_layout_and_axial_applicability"] = not_evaluated(
                    "beam.hoop_layout_and_axial_applicability", "ACI 318-19 18.6.2.1 / 18.6.4 / 18.6.4.7 / 18.6.5",
                    "the frame beams' axial applicability (18.6.4.7) is not evaluated: " + str(axial["details"].get("reason")))
            else:
                replaced["beam.hoop_layout_and_axial_applicability"] = make_check(
                    "beam.hoop_layout_and_axial_applicability", "ACI 318-19 18.6.2.1 / 18.6.4 / 18.6.4.7 / 18.6.5",
                    int(bool(beams.get("section_adequate")) and axial["status"] == "pass"), 1, "==",
                    details={"hoops": beam_hoops, "vc_zero_hinge_zone": beams.get("vc_zero_hinge_zone"),
                             "section_adequate": bool(beams.get("section_adequate")),
                             "axial_check": {k: axial.get(k) for k in ("status", "demand", "capacity", "units")},
                             "axial_basis": axial["details"].get("branch")})
        splices = capacity.get("splices")
        if splices:
            legal = all((splices.get(member) or {}).get("placement", {}).get("legal_placement") is True
                        for member in ("beam", "column"))
            replaced["detailing.anchorage_splices_and_cover"] = make_check(
                "detailing.anchorage_splices_and_cover",
                "ACI 318-19 18.6.3.3 / 18.7.4.4 / 18.8.5 / 18.2.7 / 20.5 / 25.4--25.5",
                int(capacity.get("anchorage", {}).get("all_pass", False) and legal), 1, "==",
                details={"anchorage": capacity.get("anchorage", {}).get("directions"),
                         "beam_splice": splices["beam"], "column_splice": splices["column"],
                         "splice_locations_legal": legal,
                         "cover": "member clear covers audited by reinforcement consistency checks",
                         "scope": "hooked anchorage, through-bar depth, splice type, permitted interval and proposed "
                                  "location (detailing.splice_location) and cover; coupler product qualification, "
                                  "congestion and placement are reviews"})
            mechanical = [member for member in ("beam", "column")
                          if str((splices.get(member) or {}).get("splice_type", "")).startswith("type_2")]
            if mechanical:
                from Design.SMRF_Common import awaiting_review
                review = awaiting_review("detailing.mechanical_splice_product_qualification", "ACI 318-19 25.5.7, 18.2.7.1",
                                         "Type 2 mechanical splices are selected for: " + ", ".join(mechanical)
                                         + "; the coupler's Type 2 qualification for the bar grade and sizes used and its "
                                           "actual length are product evidence", "mechanical_splice_product_qualification")
                checks = checks + [review]
            replaced["detailing.congestion_and_placement"] = not_evaluated(
                "detailing.congestion_and_placement", "ACI 318-19 25.2 / 26.6; constructability",
                "Bar-placement drawings, mechanical-splice staggering and congestion at joints are not designed.")
            replaced["beam.continuity_and_strength_balance"] = make_check(
                "beam.continuity_and_strength_balance", "ACI 318-19 18.6.3.1--18.6.3.3",
                1, 1, "==",
                details={"basis": "uniform top and bottom bars continuous through every support; end and along-span "
                                  "strength balance are the beam.span_strength checks; splices per detailing.splices_designed"})
        open_items = [c for c in capacity.get("checks", []) if c.get("status") == "not_evaluated"]
        failed_items = [c for c in capacity.get("checks", []) if c.get("status") == "fail"]
        if open_items and not failed_items:
            # Missing classification or detailing evidence stays open here; a
            # conservative numeric screen is not completion.
            replaced["qualification.joint_capacity_completion"] = not_evaluated(
                "qualification.joint_capacity_completion", "ACI 318-19 18.7.3; 18.8",
                "capacity-design items without supporting evidence: " + ", ".join(
                    f"{c.get('id')}@{c.get('location', '')}" if c.get("location") else str(c.get("id")) for c in open_items[:8]))
        else:
            replaced["qualification.joint_capacity_completion"] = make_check(
                "qualification.joint_capacity_completion", "ACI 318-19 18.7.3; 18.8",
                int(bool(capacity.get("accepted"))), 1, "==",
                details={"method_version": capacity.get("method_version"),
                         "joint_shear_all_pass": capacity.get("joints", {}).get("all_pass"),
                         "joint_evidence_complete": capacity.get("joints", {}).get("evidence_complete"),
                         "anchorage_all_pass": capacity.get("anchorage", {}).get("all_pass")})
        replaced["qualification.column_capacity_shear"] = make_check(
            "qualification.column_capacity_shear", "ACI 318-19 18.7.6",
            int(bool(hoops) and bool(columns.get("section_adequate"))), 1, "==",
            details={"governing": columns.get("governing")})
        replaced["qualification.detailing_model_consistency"] = {
            **not_evaluated("qualification.detailing_model_consistency", "Research model-to-design consistency",
                            "Independent validation (methodology item 7): confirm that confinement zones, bar "
                            "positions, cover and the selected hoops propagate consistently to section strength, "
                            "IMK calibration and exports. The mechanical identity of the saved hoops and the "
                            "designed hoops is qualification.hoops_match_design, evaluated here, not asserted."),
            "details": {"reason": "awaiting independent validation",
                        "rho_sh_source": "reinforcement.*_stirrup_* read by Model.IMK_Calibration.transverse_steel_ratio"}}
        cages = {member: (capacity.get(group) or {}).get("cage") or {} for member, group in (("column", "columns"), ("beam", "beams"))}
        from Design.SMRF_Cage_Layout import cage_passes
        replaced["detailing.cage_layout"] = make_check(
            "detailing.cage_layout", "ACI 318-19 18.6.4.4 / 18.7.5.2(b)-(f) / 25.7.2.3",
            int(all(cage_passes(c) for c in cages.values())), 1, "==",
            details={member: {"legs": c.get("legs"), "hx_in": c.get("hx_in"), "legs_min": c.get("legs_min"),
                              "legs_max": c.get("legs_max"),
                              "arrangement": {face: {"positions_in": a["positions_in"], "supported": a["supported"],
                                                     "crossties": a["crossties"]}
                                              for face, a in (c.get("arrangement") or {}).items()},
                              "failing": [x for x in c.get("checks", []) if not x.get("passes")]}
                     for member, c in cages.items()} | {
                "scope": "perimeter hoop plus crossties engaging bars, generated from the bar positions: alternate-bar "
                         "support, the 6-in clear rule and the supported-bar spacing are checked on the arrangement; "
                         "the leg count Av and Ash use is the arrangement's in both directions; 135-degree hooks, "
                         "crosstie end alternation and placement are fabrication requirements (detailing.congestion_and_placement)"})
    else:
        for name, clause, reason in (
            ("qualification.joint_capacity_completion", "ACI 318-19 18.7.3; 18.8",
             "No usable capacity design is saved with this record."),
            ("qualification.column_capacity_shear", "ACI 318-19 18.7.6",
             "No usable capacity design is saved with this record."),
            ("qualification.detailing_model_consistency", "Research model-to-design consistency",
             "No usable capacity design is saved with this record."),
            ("detailing.cage_layout", "ACI 318-19 18.6.4.4 / 18.7.5.2(b)-(f) / 25.7.2.3",
             "No usable capacity design is saved with this record."),
        ):
            replaced[name] = not_evaluated(name, clause, reason)
    strengths = evidence["strengths"] or {}
    layout = (record.get("slab_reinforcement") or {}).get("layout")
    established = {"developed_effective_width", "terminated_undeveloped", "flange_concrete_undeveloped_bars"}
    developed = bool(strengths) and layout is not None and all(
        v.get("slab_basis") in established for v in strengths.values())
    if developed:
        undeveloped_ends = sorted({key.rsplit("/", 1)[0] for key, v in strengths.items()
                                   if v.get("slab_basis") != "developed_effective_width"})
        replaced["qualification.slab_contribution"] = make_check(
            "qualification.slab_contribution", "ACI 318-19 18.7.3.2 / 6.3.2", 1, 1, "==",
            details={"basis": "slab mats within the effective flange, developed as continuous uniform mats at interior "
                              "ends and by the perimeter hook (25.4.3.1) at exterior ends, in SCWB, joint shear and the "
                              "beam hinges; where the hook does not fit, the exterior end carries no slab bars in either "
                              "sign (rectangular hogging, flange-concrete sagging)",
                     "undeveloped_exterior_ends": undeveloped_ends})
    else:
        from Design.SMRF_Slab_Reinforcement import slab_strength_eligibility
        eligibility = slab_strength_eligibility(record.get("slab_reinforcement"))
        replaced["qualification.slab_contribution"] = not_evaluated(
            "qualification.slab_contribution", "ACI 318-19 18.7.3.2 / 6.3.2",
            "The developed slab contribution is not established (" + str(eligibility.get("reason")) + "); beam "
            "strengths in the screen and hinges are rectangular proxies. Do not read this as zero slab strength.")
        replaced["qualification.slab_contribution"]["details"].update(reason_code=eligibility.get("reason_code"))
    result = []
    seen = set()
    for check in checks:
        name = check.get("id")
        if name in replaced and check.get("status") == "not_evaluated":
            if name not in seen:
                result.append(replaced[name])
                seen.add(name)
            continue
        result.append(check)
    for name, check in replaced.items():
        if name not in seen and not any(c.get("id") == name for c in result):
            result.append(check)
    return result


def qualify_design(record):
    from Design import ACI_Edition as aci
    policy = (record.get("request_identity") or {}).get("policy") or {}
    if aci.is_2025() or policy.get("design_basis") is not None:
        raise ValueError("Uniform design qualification cannot certify the grouped ACI 318-25 pilot")
    inputs = detailing_inputs(record)
    checks = evaluate_detailing(inputs)
    checks.extend(reinforcement_consistency_checks(record))
    for member in ("beam", "column"):
        conflicts = [key for key, value in record.get("detailing", {}).get(member, {}).items()
                     if inputs[member].get(key) != value]
        checks.append(make_check(f"detailing.{member}_authoritative_inputs",
                                 "Detailing cannot replace the saved frame geometry or bars",
                                 int(not conflicts), 1, "==", details={"conflicting_fields": conflicts}))
    # Everything nested that the joints and the capacity items read is
    # recomputed from the record first; the saved copies are compared, then
    # ignored (a saved joint_evidence is never consumed at qualification).
    recomputed = recomputed_evidence(record)
    checks.extend(recomputed["checks"])
    evidence = {}
    if record.get("design_actions") is not None:
        from Design.SMRF_Design_Evidence import joint_evidence
        try:
            evidence = joint_evidence(record, capacity=recomputed["capacity"],
                                      beam_slab_strengths=recomputed["strengths"] or None)
        except (KeyError, ValueError, TypeError) as exc:
            evidence = {}
            checks.append(not_evaluated("joint.reproducible_actions", "ACI 318-19 18.7--18.8", str(exc)))
    checks.extend(evaluate_joints(evidence))
    checks.extend(evidence.get("completeness_checks", []))
    from Design.SMRF_Demands import evaluate_demand_basis
    # The strength-distribution evidence is checked against the beam families
    # rebuilt from the record's final cage (never against the saved copies).
    checks.extend(evaluate_demand_basis(record, strength_families=recomputed["families"] or None))
    checks.extend(evaluate_slab(record.get("slab")))
    if record.get("gravity_load_model") == "slab_transfer" or record.get("floor_transfer") is not None:
        from Design.SMRF_Floor_Transfer import validate_floor_transfer
        try:
            geometry, loads = record["geometry"], record["floor_loads"]
            area = geometry["num_bay_x"] * geometry["num_bay_y"] * geometry["bay_x_in"] * geometry["bay_y_in"] / 144.0
            validate_floor_transfer(record.get("floor_transfer"), geometry, record["sections"],
                                    record["slab"]["thickness_in"],
                                    loads["floor_dead_load_ksf"] * area, loads["floor_live_load_ksf"] * area)
            transfer_error = None
        except (KeyError, ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
            transfer_error = str(exc)
        checks.append(make_check("floor.transfer_load_integrity", "Recomputed frame load inventory and force/moment balance",
                                 int(transfer_error is None), 1, "==", details={"error": transfer_error}))
        from Design.SMRF_Coupled_Comparison import evaluate_coupled_comparison
        checks.extend(evaluate_coupled_comparison(record))
    from Design.SMRF_Beam_Actions import evaluate_saved_beam_bending
    checks.append(evaluate_saved_beam_bending(record))
    from Design.SMRF_Design_Evidence import slab_strength_inputs, analysis_input_signature
    strength = record.get("slab_reinforcement") or {}
    strength_inputs = strength.get("inputs", {}).get("slab")
    if strength_inputs is not None or record.get("slab_reinforcement_inputs") is not None:
        try:
            from Design.SMRF_Slab_Reinforcement import slab_input_signature
            expected = slab_input_signature(slab_strength_inputs(record))
            saved = [value for value in (strength_inputs, record.get("slab_reinforcement_inputs"))
                     if value is not None]
            matches = all(slab_input_signature(value) == expected for value in saved)
        except (KeyError, ValueError, TypeError, OverflowError):
            matches = False
        checks.append(make_check("slab_strip.frame_input_consistency", "Slab strength / current frame inputs",
                                 int(matches), 1, "=="))
        if not matches:
            strength = None  # Never display capacities for a different slab as current checks.
        checks.append(uniform_slab_context_check(record))
    checks.extend(evaluate_slab_reinforcement(strength))
    from Design.SMRF_Slab_Actions import evaluate_slab_actions
    # Asserted evidence lives in the reinforcement inputs (audited by exact
    # recomputation); the computed evidence is always saved beside it so an
    # unasserted design still shows what there is to review.
    checks.extend(evaluate_slab_actions((strength or {}).get("inputs", {}).get("demand_evidence")
                                        or record.get("slab_actions")))
    # The slab as the diaphragm (ACI 318-19 18.12 on the ASCE 7-22 12.10.1.1 forces; 2026-10-14): the saved
    # design is recomputed from its inputs and its inputs are checked against the record.
    from Design.SMRF_Diaphragm import evaluate_slab_diaphragm
    checks.extend(evaluate_slab_diaphragm(record))
    slab_inputs = (record.get("slab") or {}).get("inputs", {})
    if slab_inputs:
        for group in ("geometry", "sections"):
            matches = all(record.get(group, {}).get(key) == value
                          for key, value in slab_inputs.get(group, {}).items())
            checks.append(make_check(f"slab.frame_{group}_consistency",
                                     "Slab/frame model consistency", int(matches), 1,
                                     comparison="=="))
    dcr = record.get("dcr", {})
    for member in ("column", "beam"):
        checks.append(make_check(f"candidate.{member}_strength_screen",
                                 "Preliminary current member-strength implementation",
                                 dcr.get(member), 1.0, units="DCR"))
    drift = record.get("drift_screen")
    try:
        drift_matches = isinstance(drift, dict) and drift.get("analysis_input_sha256") == analysis_input_signature(record)
    except (KeyError, ValueError, TypeError):
        drift_matches = False
    if drift_matches:
        # The input digest binds the model inputs, not the check rows: the checks are rebuilt from the saved
        # numbers and compared, and the rebuilt ones are consumed (2026-10-30).
        from Design.SMRF_Demands import reconstruct_drift_checks
        geometry = record.get("geometry") or {}
        try:
            # The limit basis comes from the digest-covered declaration (demand_basis.drift) and the seismic block.
            rebuilt = reconstruct_drift_checks(drift, geometry["num_floor"], geometry["story_h_in"],
                                               geometry.get("num_bay_x"), geometry.get("num_bay_y"),
                                               declared=(record.get("demand_basis") or {}).get("drift") or {},
                                               risk_category=(record.get("seismic") or {}).get("risk_category"))
            checks.append(rebuilt["integrity"])
            checks.extend(rebuilt["checks"])
        except Exception as exc:                      # noqa: BLE001 -- an unreadable saved screen is a finding, not a pass
            checks.append(not_evaluated("demands.drift_and_stability_results", "ASCE 7-22 12.8.6--12.8.7",
                                        f"The saved drift results cannot be rebuilt: {type(exc).__name__}: {exc}"))
    else:
        checks.append(not_evaluated("demands.drift_and_stability_results", "ASCE 7-22 12.8.6--12.8.7",
                                    "Independent QEx/QEy drift/stability results are not available."))
    checks = _apply_capacity_design_evidence(record, checks, recomputed)
    checks.append(not_evaluated("qualification.strength_model_verification", "ACI 318-19 Chapters 6, 18, 21, 22",
                                "Verify biaxial P-M capacity, force signs and joint-face actions, beam axial effects, "
                                "strength reduction factors and cracked-stiffness assumptions independently."))
    checks, excluded = split_scope_exclusions(_apply_verification_assertions(record, checks))
    return {"schema_version": QUALIFICATION_VERSION, "scope": SCOPE.copy(),
            "implementation_stage": "partial_not_release_ready", "checks": checks, "scope_exclusions": excluded,
            **summarize_checks(checks)}


def require_accepted_design(record):
    """Recompute the checklist; a cached/hand-edited accepted=True is insufficient."""
    qualification = qualify_design(record)
    if not qualification["accepted"]:
        counts = qualification["counts"]
        raise RuntimeError(
            f"SMRF design not qualified: {counts['fail']} failed and "
            f"{counts['not_evaluated']} unevaluated checks. No time-history analysis was launched. "
            "Review design.json qualification and SMRF_METHODOLOGY.md. "
            "This implementation is not yet release-ready for dataset generation."
        )
    return qualification


def ensure_generation_release_ready():
    if not GENERATION_RELEASE_READY:
        raise RuntimeError(
            "SMRF methodology overhaul is not release-ready. Generation is disabled before "
            "design/analysis work starts. Use --design-only to investigate a candidate in a NEW "
            "output root; no NTHA will run. Complete the open checks in SMRF_METHODOLOGY.md first."
        )
