"""Bounded slab strip strength and reinforcement design, with no invented loads.

This module accepts an independently verified OUT-OF-PLANE slab action envelope;
the project's rigid-diaphragm frame analysis is not such an envelope. It selects
one bar size and four uniform building-wide spacings (x/y, top/bottom), using
the worst per-unit-width demand in every supplied panel and floor. The strip
screen is not a complete slab design: punching, development, corner torsion,
integrity, fire resistance, and serviceability remain explicit open checks.
An optional diaphragm requirement (policy "diaphragm", 2026-11-08) also tightens
the mats along an axis whose diaphragm in-plane flexure or interface-transfer
rows fail (SMRF_Conventional_Floor.diaphragm_mat_capacity), within the same
catalog and selection checks; the record keeps it and diaphragm_selection.

Basis: ACI 318-19 8.3.3.1, 8.6.1.1, 8.7.2.2, Table 20.5.1.3.1,
21.2.2, 22.2, Table 22.5.5.1(c), 22.5.5.1.1/.3, and 25.2.
Original primary text:
https://www.ocf.berkeley.edu/~chiep/wp-content/uploads/2024/01/CE-123-ACI-318-19.pdf

Input contract is documented on ``design_slab_reinforcement``. Verification
flags record the upstream analyst's assertions; they do not verify an analysis
by themselves. No code in this module creates those assertions for the caller.
"""
from __future__ import annotations

import hashlib
import json
import math

from Design import ACI_Edition as aci
from Design.SMRF_Slab_Code import shear_size_factor
from .SMRF_Common import SCOPE_EXCLUDED_ROWS, make_check, not_evaluated, scope_exclusion, summarize_checks


METHOD_VERSION = "aci318_19_verified_slab_strip_strength_v5_structural_gates_corner_hooks"
METHOD_2025 = "aci318_25_verified_slab_strip_strength_v2_phased_mat_selection"
ELIGIBILITY_VERSION = "slab_strength_credit_eligibility_v2_scope_exclusions"
_BARS = {4: (0.5, 0.20), 5: (0.625, 0.31), 6: (0.75, 0.44)}
_DEFAULT_POLICY = {"bar_sizes": [4, 5, 6], "spacing_options_in": list(range(3, 13)),
                   "clear_cover_in": 0.75, "outer_axis": "x"}
# The diaphragm rows' requirement (SMRF_Conventional_Floor.diaphragm_requirement, 2026-11-08): an optional policy
# field, present only where a requirement applies, so a policy without it resolves exactly as before.
_OPTIONAL_POLICY = {"diaphragm", "placement_policy", aci.LAP_ROOM}
_DIAPHRAGM_KEYS = {"version", "fpx_kip", "plan_in", "thickness_in", "slab_fc_ksi", "fy_ksi", "gravity_ratio",
                   "edge_flange_in"}
_INPUT_KEYS = {"thickness_in", "fc_ksi", "fy_ksi", "max_aggregate_size_in",
               "exposure", "steel_specification", "concrete_type", "panel_ids", "num_floor"}
_VERIFIED_FLAGS = ("verified", "analysis_applicability_verified", "all_floors_enveloped",
                   "load_pattern_envelope_verified", "spatial_envelope_per_unit_width",
                   "twisting_moment_resolution_verified", "zero_membrane_force_verified")


def _number(value, name, zero=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must not be boolean.")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}.")
    return value


def _inputs(inputs):
    if not isinstance(inputs, dict) or set(inputs) != _INPUT_KEYS:
        raise ValueError(f"Slab inputs must contain exactly {sorted(_INPUT_KEYS)}.")
    result = dict(inputs)
    for key in ("thickness_in", "fc_ksi", "fy_ksi", "max_aggregate_size_in", "num_floor"):
        result[key] = _number(inputs[key], key)
    if not result["num_floor"].is_integer():
        raise ValueError("num_floor must be an integer.")
    result["num_floor"] = int(result["num_floor"])
    if result["fy_ksi"] != 60 or not 2.5 <= result["fc_ksi"] <= 10:
        raise ValueError("Only Grade 60 and 2.5 <= fc <= 10 ksi are supported.")
    if (result["exposure"] != "sheltered_interior"
            or result["steel_specification"] != "ASTM A706"
            or result["concrete_type"] != "normalweight"):
        raise ValueError("Only sheltered interior, ASTM A706, normalweight slabs are supported.")
    panels = result["panel_ids"]
    if (not isinstance(panels, list) or not panels
            or any(not isinstance(p, str) or not p.strip() for p in panels)
            or len(set(panels)) != len(panels)):
        raise ValueError("panel_ids must be a nonempty list of unique nonblank strings.")
    result["panel_ids"] = sorted(panels)
    return result


def slab_input_signature(inputs):
    """Bind upstream action evidence to this thickness/material/panel inventory."""
    normalized = _inputs(inputs)
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _policy(policy):
    if policy is None:
        policy = {}
    if not isinstance(policy, dict) or set(policy) - set(_DEFAULT_POLICY) - _OPTIONAL_POLICY:
        raise ValueError("Unsupported slab reinforcement policy fields.")
    result = {**_DEFAULT_POLICY, **policy}
    if "placement_policy" in result and (not aci.is_2025() or result["placement_policy"] != aci.LOCAL_PLACEMENT):
        raise ValueError("Continuous supplemental placement requires the 318-25 grouped slab selector.")
    if aci.LAP_ROOM in result and (result[aci.LAP_ROOM] != aci.STAGGERED_LAPS or "placement_policy" not in result):
        raise ValueError("Room for the staggered beam laps requires continuous supplemental placement.")
    bars, spacings = result["bar_sizes"], result["spacing_options_in"]
    if (not isinstance(bars, list) or not bars
            or any(type(b) is not int or b not in _BARS for b in bars)
            or len(set(bars)) != len(bars)):
        raise ValueError("bar_sizes must be a unique nonempty subset of [4, 5, 6].")
    if not isinstance(spacings, list) or not spacings or len(spacings) > 1000:
        raise ValueError("spacing_options_in must contain 1-1000 positive spacings.")
    result["spacing_options_in"] = sorted({_number(s, "spacing") for s in spacings}, reverse=True)
    result["bar_sizes"] = sorted(bars)
    result["clear_cover_in"] = _number(result["clear_cover_in"], "clear_cover_in")
    if result["clear_cover_in"] < 0.75:
        raise ValueError("Slab cover must be at least 0.75 in for this exposure/bar scope.")
    if result["outer_axis"] not in ("x", "y"):
        raise ValueError("outer_axis must be x or y.")
    if result.get("diaphragm") is None:
        result.pop("diaphragm", None)
    else:
        result["diaphragm"] = _diaphragm_requirement(result["diaphragm"])
    return result


def _diaphragm_requirement(value):
    """The validated, JSON-safe diaphragm requirement of a policy (2026-11-08)."""
    if not isinstance(value, dict) or set(value) != _DIAPHRAGM_KEYS:
        raise ValueError("The diaphragm requirement needs exactly its declared fields.")
    result = {"version": str(value["version"])}
    for name in ("fpx_kip", "thickness_in", "slab_fc_ksi", "fy_ksi", "gravity_ratio"):
        result[name] = _number(value[name], f"diaphragm.{name}")
    for name, zero in (("plan_in", False), ("edge_flange_in", True)):
        item = value[name]
        if not isinstance(item, dict) or set(item) != {"x", "y"}:
            raise ValueError(f"The diaphragm requirement's {name} needs x and y.")
        result[name] = {axis: _number(item[axis], f"diaphragm.{name}.{axis}", zero) for axis in ("x", "y")}
    return result


def _mat_share(layer, gravity_ratio):
    """The share of one mat left after slab flexure under the seismic gravity load (SMRF_Conventional_Floor._reserve)."""
    return 1.0 - gravity_ratio * float(layer["demand_envelope"]["mu_kip_in_per_ft"]) / float(layer["flexure"]["phi_mn_kip_in_per_ft"])


def _size_for_diaphragm(layers, bar, inputs, policy, hook_rejected, envelopes, corner_demand):
    """Tighten the mats along an axis whose diaphragm rows fail (SMRF_Conventional_Floor.diaphragm_mat_capacity), one
    spacing option at a time, on the face whose share after slab flexure governs, then on the other face; every
    selection check applies to a tightened layer and the hook-rejected spacings stay out. Bounded by the spacing
    options. A failing row slab steel cannot raise stops its axis at once (_steel_independent_limit). Returns
    (layers, {axis: {met, steps, failing_rows, steel_independent_limit, stops (per face: the next spacing and what
    blocks it: catalog_end, perimeter_hook with its ldh, or the strip selection checks that fail), the rows'
    numbers}})."""
    from Design.SMRF_Conventional_Floor import diaphragm_mat_capacity
    requirement, layers, trace = policy["diaphragm"], dict(layers), {}
    for axis in ("x", "y"):
        steps, stops, limit = [], {}, None
        while True:
            mat = diaphragm_mat_capacity({"layers": layers}, axis, requirement)
            failing = [name for name, ok in (
                ("in_plane_flexure", mat["flexure"]["demand_kip"] <= mat["flexure"]["capacity_kip"]),
                ("interface_shear_transfer", mat["transfer"]["demand_kip_per_in"] <= mat["transfer"]["capacity_kip_per_in"]))
                if not ok]
            met = not failing
            if met:
                break
            # A failing row slab steel cannot raise stops the axis at once with its cause (2026-11-08 review).
            limit = _steel_independent_limit(mat, failing)
            if limit:
                break
            moved, stops = False, {}
            for face in sorted(("top", "bottom"),
                               key=lambda f: (_mat_share(layers[f"{axis}_{f}"], requirement["gravity_ratio"]), f)):
                key = f"{axis}_{face}"
                smaller = [s for s in policy["spacing_options_in"] if s < layers[key]["spacing_in"]]
                usable = [s for s in smaller if s not in hook_rejected]
                if not usable:
                    stops[face] = ({"next_spacing_in": smaller[0], "blocked_by": "perimeter_hook",
                                    "hook_ldh_in": hook_rejected[smaller[0]]} if smaller
                                   else {"next_spacing_in": None, "blocked_by": "catalog_end"})
                    continue
                layer = _layout(inputs, policy, bar, axis, usable[0])      # the next smaller option
                failed = (["layer_geometry"] if not layer else
                          sorted({c["id"] for c in _selection_checks(layer, envelopes[key], inputs, "trial", corner_demand)
                                  if c["status"] != "pass"}))
                if failed:
                    stops[face] = {"next_spacing_in": usable[0], "blocked_by": failed}
                    continue
                steps.append({"face": face, "from_spacing_in": layers[key]["spacing_in"], "to_spacing_in": usable[0]})
                layers[key] = {**layer, "face": face, "demand_envelope": envelopes[key],
                               "corner_moment_demand_kip_in_per_ft": corner_demand,
                               "selection_flexural_demand_kip_in_per_ft": max(envelopes[key]["mu_kip_in_per_ft"],
                                                                               corner_demand or 0.0)}
                moved = True
                break
            if not moved:
                break
        trace[axis] = {"met": met, "steps": steps, "failing_rows": [] if met else failing,
                       "steel_independent_limit": limit, "stops": {} if met else stops,
                       "flexure_demand_kip": mat["flexure"]["demand_kip"], "flexure_capacity_kip": mat["flexure"]["capacity_kip"],
                       "transfer_demand_kip_per_in": mat["transfer"]["demand_kip_per_in"],
                       "transfer_capacity_kip_per_in": mat["transfer"]["capacity_kip_per_in"]}
    return layers, trace


def _steel_independent_limit(mat, failing):
    """The cause when a failing diaphragm row is one slab steel cannot raise, else None: in-plane flexure with no mat
    within h/4 of the tension edge outside the edge-beam flange; interface transfer at the 22.9.4.4 concrete term."""
    if "in_plane_flexure" in failing and mat["flexure"]["mat_width_in"] <= 0.0:
        return ("in_plane_flexure: no slab mat lies within h/4 of the tension edge outside the edge-beam flange (the "
                "plan depth and the edge flange set it, not the slab steel)")
    if "interface_shear_transfer" in failing and mat["transfer"].get("concrete_limited"):
        return ("interface_shear_transfer: the 22.9.4.4 concrete term governs (the slab thickness and f'c set it, not "
                "the slab steel)")
    return None


def _diaphragm_causes(trace):
    """{axis: why the tightening stopped short} for the axes a diaphragm selection did not meet (2026-11-08)."""
    return {axis: {k: item.get(k) for k in ("failing_rows", "steel_independent_limit", "stops")}
            for axis, item in sorted((trace or {}).items()) if not item.get("met")}


def _diaphragm_reason(causes):
    """One sentence per unmet axis from its causes."""
    parts = []
    for axis, cause in sorted(causes.items()):
        if cause.get("steel_independent_limit"):
            parts.append(f"{axis}: {cause['steel_independent_limit']}")
            continue
        faces = []
        for face, stop in sorted((cause.get("stops") or {}).items()):
            blocked = stop.get("blocked_by")
            blocked = blocked if isinstance(blocked, str) else ", ".join(blocked or [])
            at = stop.get("next_spacing_in")
            faces.append(f"{face} mat {'at its smallest spacing' if at is None else f'at {at:g} in'}: {blocked}")
        parts.append(f"{axis} ({', '.join(cause.get('failing_rows') or [])}): " + "; ".join(faces))
    return " | ".join(parts)


def _demands(evidence, inputs):
    if not isinstance(evidence, dict):
        raise ValueError("Verified slab action evidence is missing.")
    from Design.SMRF_Conventional_Floor import SLAB_EVIDENCE_COMPUTED, slab_acceptance_problems
    computed_basis = evidence.get("acceptance_basis") == SLAB_EVIDENCE_COMPUTED
    if computed_basis:
        problems = slab_acceptance_problems(evidence)
        if problems:
            raise ValueError(f"The computed slab demands are not accepted: {problems}.")
    elif any(evidence.get(flag) is not True for flag in _VERIFIED_FLAGS):
        missing = [flag for flag in _VERIFIED_FLAGS if evidence.get(flag) is not True]
        raise ValueError(f"Upstream slab analysis verification is incomplete: {missing}.")
    if "engineering_assertions" in evidence and not computed_basis:
        from Design.SMRF_Common import assertion_provenance_valid
        assertions = evidence["engineering_assertions"]
        if (not assertion_provenance_valid(assertions)
                or any(assertions.get(flag) is not True for flag in _VERIFIED_FLAGS)):
            raise ValueError("Generated slab actions require explicit, named, dated engineering assertions.")
    for key in ("method", "source", "load_combination_basis", "analysis_model_sha256"):
        if not isinstance(evidence.get(key), str) or not evidence[key].strip():
            raise ValueError(f"Slab evidence requires {key} provenance.")
    if evidence["source"].startswith("Design/SMRF_Slab_Actions.py "):
        from Design.SMRF_Slab_Refinement import refinement_verified
        if not refinement_verified(evidence):
            raise ValueError("Generated slab actions require completed, identity-matched mesh refinement.")
    fingerprint = evidence["analysis_model_sha256"]
    if len(fingerprint) != 64 or any(c not in "0123456789abcdefABCDEF" for c in fingerprint):
        raise ValueError("analysis_model_sha256 must identify the upstream analysis model.")
    if evidence.get("method") not in ("plate_finite_element", "equivalent_frame", "direct_design"):
        raise ValueError("An applicable out-of-plane plate/equivalent-frame/direct-design analysis is required.")
    if evidence.get("slab_input_sha256") != slab_input_signature(inputs):
        raise ValueError("Slab demand evidence belongs to different slab inputs.")
    if evidence.get("shear_envelope_basis") != "support_face_maximum":
        raise ValueError("Use maximum support-face shears; candidate-dependent d-section reductions are not accepted.")
    if evidence.get("load_scope") != "uniform_area_gravity_no_concentrated_loads":
        raise ValueError("Only uniform area gravity actions without concentrated loads are supported.")
    records = evidence.get("strips")
    if not isinstance(records, list):
        raise ValueError("Slab strip action inventory is missing.")
    expected = {(panel, axis, face) for panel in inputs["panel_ids"]
                for axis in ("x", "y") for face in ("top", "bottom")}
    result = {}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Every slab strip must be a dictionary.")
        key = (row.get("panel_id"), row.get("axis"), row.get("face"))
        if any(not isinstance(item, str) for item in key) or key not in expected or key in result:
            raise ValueError("Unexpected or duplicate panel/axis/face in slab strip inventory.")
        if not isinstance(row.get("demand_location"), str) or not row["demand_location"].strip():
            raise ValueError("Each strip must identify the source demand location.")
        if row.get("tension_face_at_shear_verified") is not True:
            raise ValueError("Each shear envelope must identify its longitudinal tension face.")
        result[key] = {**row,
                       "mu_kip_in_per_ft": _number(row.get("mu_kip_in_per_ft"), "Mu", True),
                       "vu_kip_per_ft": _number(row.get("vu_kip_per_ft"), "Vu", True)}
    if set(result) != expected:
        raise ValueError("Provide every panel, both axes, and both faces; zero demand must be explicit.")
    return [result[key] for key in sorted(result)]


def rectangular_strip_strength(fc_ksi, fy_ksi, effective_depth_in, area_in2_per_ft):
    """Strain-compatible singly reinforced 12-in strip, no membrane axial force.

    Opposite-face reinforcement is ignored, and no compression-steel credit is
    taken. Returned phi varies with actual steel strain; slab acceptance still
    separately requires a tension-controlled section, not merely sufficient Mn.
    """
    fc, fy, d, area = [_number(v, n) for v, n in zip(
        (fc_ksi, fy_ksi, effective_depth_in, area_in2_per_ft), ("fc", "fy", "d", "As"))]
    if fy != 60 or not 2.5 <= fc <= 10:
        raise ValueError("This section routine supports Grade 60 and fc 2.5-10 ksi.")
    beta = max(0.65, 0.85 - 0.05 * max(0.0, fc - 4.0))
    low, high = 0.0, d
    for _ in range(80):
        c = (low + high) / 2.0
        strain = 0.003 * (d - c) / c
        steel_stress = min(fy, 29000.0 * strain)
        if 0.85 * fc * 12.0 * beta * c < area * steel_stress:
            low = c
        else:
            high = c
    c = (low + high) / 2.0
    a = beta * c
    strain = 0.003 * (d - c) / c
    yield_strain = fy / 29000.0
    phi = 0.65 + 0.25 * min(1.0, max(0.0, (strain - yield_strain) / 0.003))
    moment = 0.85 * fc * 12.0 * a * (d - a / 2.0)
    return {"beta1": beta, "neutral_axis_in": c, "stress_block_in": a,
            "steel_stress_ksi": min(fy, 29000.0 * strain), "tension_strain": strain,
            "minimum_tension_controlled_strain": yield_strain + 0.003,
            "tension_controlled": strain >= yield_strain + 0.003,
            "phi": phi, "mn_kip_in_per_ft": moment, "phi_mn_kip_in_per_ft": phi * moment}


def one_way_shear_strength(fc_ksi, effective_depth_in, area_in2_per_ft):
    """ACI 318-19 Table 22.5.5.1(c): normalweight, Nu=0, no shear steel.

    As must be longitudinal tension reinforcement at the checked section; the
    caller checks layer location and development separately. No 2sqrt(fc) floor
    is added. The result is capped by 22.5.5.1.1 and uses phi=0.75.
    """
    fc, d, area = [_number(v, n) for v, n in zip(
        (fc_ksi, effective_depth_in, area_in2_per_ft), ("fc", "d", "As"))]
    if not 2.5 <= fc <= 10:
        raise ValueError("This shear routine supports fc 2.5-10 ksi.")
    size_factor = shear_size_factor(d)
    rho = area / (12.0 * d)
    root_fc_psi = math.sqrt(fc * 1000.0)
    vc_psi = min(8.0 * size_factor * rho ** (1.0 / 3.0), 5.0) * root_fc_psi
    vc = vc_psi * 12.0 * d / 1000.0
    return {"rho_longitudinal": rho, "lambda_s": size_factor, "lambda": 1.0,
            "vc_psi": vc_psi, "vc_kip_per_ft": vc, "phi": 0.75,
            "phi_vc_kip_per_ft": 0.75 * vc}


def _layout(inputs, policy, bar, axis, spacing):
    diameter, area = _BARS[bar]
    offset = 0.5 * diameter + (0.0 if axis == policy["outer_axis"] else diameter)
    depth = inputs["thickness_in"] - policy["clear_cover_in"] - offset
    if depth <= 0:
        return None
    steel_area = area * 12.0 / spacing
    return {"bar_size": bar, "bar_diameter_in": diameter, "bar_area_in2": area,
            "spacing_in": spacing, "clear_cover_outer_mat_in": policy["clear_cover_in"],
            "layer": "outer" if axis == policy["outer_axis"] else "inner",
            "axis": axis, "effective_depth_in": depth, "area_in2_per_ft": steel_area,
            "minimum_area_in2_per_ft": 0.0018 * 12.0 * inputs["thickness_in"],
            "horizontal_clear_spacing_in": spacing - diameter,
            "minimum_clear_spacing_in": max(1.0, diameter, 4.0 / 3.0 * inputs["max_aggregate_size_in"]),
            "maximum_spacing_in": min(2.0 * inputs["thickness_in"], 18.0),
            "flexure": rectangular_strip_strength(inputs["fc_ksi"], inputs["fy_ksi"], depth, steel_area),
            "one_way_shear": one_way_shear_strength(inputs["fc_ksi"], depth, steel_area)}


def _layer_checks(layout, demand, inputs, location):
    return [make_check("slab_strip_minimum_flexural_steel", "ACI 318-19 8.6.1.1 (8.6.1.2 still open)",
                       layout["area_in2_per_ft"], layout["minimum_area_in2_per_ft"], ">=", "in2/ft", location),
            make_check("slab_strip_maximum_spacing", "ACI 318-19 8.7.2.2, critical sections",
                       layout["spacing_in"], layout["maximum_spacing_in"], units="in", location=location),
            make_check("slab_strip_horizontal_clear_spacing", "ACI 318-19 25.2.1",
                       layout["horizontal_clear_spacing_in"], layout["minimum_clear_spacing_in"], ">=", "in", location),
            make_check("slab_strip_tension_controlled", "ACI 318-19 8.3.3.1 / Table 21.2.2",
                       layout["flexure"]["tension_strain"], layout["flexure"]["minimum_tension_controlled_strain"],
                       ">=", "strain", location),
            make_check("slab_strip_flexure", "ACI 318-19 22.2 / 21.2.2",
                       demand["mu_kip_in_per_ft"], layout["flexure"]["phi_mn_kip_in_per_ft"],
                       units="kip-in/ft", location=location),
            make_check("slab_strip_shear_tension_layer", "ACI 318-19 R22.5.5.1, longitudinal As location",
                       layout["effective_depth_in"], 2.0 / 3.0 * inputs["thickness_in"], ">=", "in", location),
            make_check("slab_strip_one_way_shear", ("ACI 318-25" if aci.is_2025() else "ACI 318-19")
                       + " Table 22.5.5.1(c), 22.5.5.1.1/.3",
                       demand["vu_kip_per_ft"], layout["one_way_shear"]["phi_vc_kip_per_ft"],
                       units="kip/ft", location=location)]


_CONTEXT_KEYS = {"clear_span_x_in", "clear_span_y_in", "beam_width_in", "alpha_f_min", "alpha_f_l2_l1_min",
                 "thickness_screen_passed", "column_core_width_in", "two_way_shear_path_assessed",
                 "slab_column_local_steel_assessed", "columns_at_beam_intersections", "beam_clear_cover_in",
                 "beam_hoop_diameter_in", "fc_beam_ksi", "perimeter_hook_corners"}


def _context(context):
    """Floor context for the completion checks; None keeps them not_evaluated."""
    if context is None:
        return None
    if not isinstance(context, dict) or set(context) != _CONTEXT_KEYS:
        raise ValueError(f"Slab context must contain exactly {sorted(_CONTEXT_KEYS)}.")
    result = dict(context)
    for key in ("clear_span_x_in", "clear_span_y_in", "beam_width_in", "column_core_width_in",
                "beam_clear_cover_in", "beam_hoop_diameter_in", "fc_beam_ksi"):
        result[key] = _number(context[key], key)
    result["alpha_f_min"] = _number(context["alpha_f_min"], "alpha_f_min", True)
    result["alpha_f_l2_l1_min"] = _number(context["alpha_f_l2_l1_min"], "alpha_f_l2_l1_min", True)
    for key in ("thickness_screen_passed", "two_way_shear_path_assessed", "slab_column_local_steel_assessed",
                "columns_at_beam_intersections"):
        if context[key] is not True and context[key] is not False:
            raise ValueError(f"{key} must be a boolean.")
    # The least favourable building-corner hook of each axis (SMRF_Beam_Slab_Strength.corner_hook_geometry).
    from Design.SMRF_Beam_Slab_Strength import CORNER_HOOK_KEYS, HOOK_CORNER_CONVENTION
    corners = context["perimeter_hook_corners"]
    if not isinstance(corners, dict) or set(corners) != {"x", "y"}:
        raise ValueError("perimeter_hook_corners must give the corner hook of the x and y mats.")
    result["perimeter_hook_corners"] = {}
    for axis in ("x", "y"):
        corner = corners[axis]
        if (not isinstance(corner, dict) or set(corner) != set(CORNER_HOOK_KEYS)
                or corner["convention"] != HOOK_CORNER_CONVENTION or type(corner["in_column_core"]) is not bool):
            raise ValueError(f"perimeter_hook_corners.{axis} must give {CORNER_HOOK_KEYS} under {HOOK_CORNER_CONVENTION}.")
        result["perimeter_hook_corners"][axis] = {
            "side_cover_in": _number(corner["side_cover_in"], f"perimeter_hook_corners.{axis}.side_cover_in", True),
            "in_plane_cover_in": _number(corner["in_plane_cover_in"], f"perimeter_hook_corners.{axis}.in_plane_cover_in",
                                         True),
            "in_column_core": corner["in_column_core"], "convention": corner["convention"]}
    return result


def development_length_in(bar, fc_ksi, fy_ksi):
    """ACI 318-19 25.4.2.4 straight development for #6 and smaller, slab mats.

    Clear spacing >= 2db and clear cover >= db hold for every allowed layout
    (spacing >= 3 in, cover >= 0.75 in), so the (fy psi_t psi_e psi_g)/(25 lambda
    sqrt(fc)) form applies. Slab bars have less than 12 in of fresh concrete
    below them, so psi_t = 1.0; uncoated A706 Grade 60: psi_e = psi_g = 1.0;
    normalweight: lambda = 1.0. 25.4.2.1 floor of 12 in.
    """
    diameter, _ = _BARS[bar]
    ld = fy_ksi * 1000.0 * 1.0 * 1.0 * 1.0 / (25.0 * 1.0 * math.sqrt(fc_ksi * 1000.0)) * diameter
    return max(12.0, ld)


def _legacy_support_check(context):
    """Legacy applicability decision, evaluated only for 318-19 strip designs."""
    # Shear path. ACI 318-19 8.4.3 is the slab's one-way shear (8.4.3.1: Vu at
    # the face of the support; the strip check above, at the beam faces).
    # 8.4.4 is two-way shear: 8.4.4.1.1 requires it "in the vicinity of
    # columns, loads, and reaction areas" at the 22.6.4 critical sections.
    # This slab's reactions are line reactions on beams, and every column
    # stands at the intersection of beams in both directions, so the slab's
    # load reaches the columns through the beams; how much of it the beams
    # take is the beam-supported-slab rule of ACI 318-14 8.10.8 (the 2019
    # body text no longer carries it; R8.2.1 keeps the method available):
    # Table 8.10.8.1 assigns 100% of the panel shear on the 45-degree
    # tributaries to a beam with alpha_f1 l2/l1 >= 1.0 (8.10.8.2 interpolates
    # below that), 8.10.8.3 adds the loads applied to the beam directly
    # including its stem, and 8.10.8.4 requires resistance to the total shear
    # on the panel. Here the beams carry the plate's actual reactions (their
    # sum is checked against the floor load by the transfer ledger) plus the
    # drop weight (SMRF_Capacity_Design._drop_weight) in the beam shear
    # design, which is 8.10.8.3/8.10.8.4 by analysis rather than by
    # tributary; the criterion recorded here is the Table 8.10.8.1 one,
    # alpha_f1 l2/l1 on every edge of every panel, not alpha_f alone. Using a
    # direct-design-method clause as the load-path criterion for a slab
    # analysed as a plate is an interpretation, and it is the engineer's:
    # two_way_shear_path_assessed.
    shear_clause = ("ACI 318-19 8.4.3.1 / 8.4.4.1.1 / 22.6.4; ACI 318-14 Table 8.10.8.1, 8.10.8.3, 8.10.8.4 "
                    "via 318-19 R8.2.1")
    path_ok = _beam_supported(context)
    if path_ok and context["two_way_shear_path_assessed"]:
        return make_check("slab_two_way_shear_applicability", shear_clause,
                          1.0, context["alpha_f_l2_l1_min"], "<=", "alpha_f1 l2/l1",
                          details={"columns_at_beam_intersections": True,
                                   "alpha_f_min": context["alpha_f_min"],
                                   "alpha_f_l2_l1_min": context["alpha_f_l2_l1_min"],
                                   "beam_share_of_panel_shear": "100% (Table 8.10.8.1 at alpha_f1 l2/l1 >= 1.0)",
                                   "basis": "assessed: the slab bears on beams on every edge and every column is at "
                                            "a beam intersection, so its reactions are line reactions and no "
                                            "slab-column critical section (8.4.4.1.1 / 22.6.4) exists; with "
                                            "alpha_f1 l2/l1 >= 1.0 on every edge the beams take the whole panel "
                                            "shear (318-14 Table 8.10.8.1) and are designed for the plate's "
                                            "reactions plus their stem weight (8.10.8.3, 8.10.8.4 by analysis: "
                                            "the transfer ledger closes the floor load); the slab itself is "
                                            "checked for one-way shear at the beam faces (8.4.3.1, the strip "
                                            "check above)"})
    elif path_ok:
        # A structural item, not a non-blocking review: unresolved, it is an unknown row (2026-11-01).
        return _unresolved("slab_two_way_shear_applicability", shear_clause,
                           f"alpha_f >= 1.0 (min {context['alpha_f_min']:.2f}) and alpha_f1 l2/l1 >= 1.0 (min "
                           f"{context['alpha_f_l2_l1_min']:.2f}) on every edge, and every column is at a beam "
                           "intersection; whether the beam-supported shear path (318-14 8.10.8) replaces a "
                           "slab-column two-way shear check for a plate-analysed slab is an engineering "
                           "assessment to assert in Design.Config.SlabActionAssertions.two_way_shear_path_assessed; "
                           "until then the two-way shear item is unresolved.",
                           "two_way_shear_path_assessment_required")
    else:
        return _unresolved("slab_two_way_shear_applicability", "ACI 318-19 8.4.4.1.1 / 22.6",
                           f"alpha_f1 l2/l1 < 1.0 on some edge (min {context['alpha_f_l2_l1_min']:.2f}; alpha_f min "
                           f"{context['alpha_f_min']:.2f}) or a column bears on the slab directly: the beams do not "
                           "take the whole panel shear and slab-column two-way shear is not implemented.",
                           "slab_two_way_shear_not_implemented")


def _completion_checks(inputs, layout, demands, context):
    """Checks beyond the strip section that a uniform continuous mat can settle.

    Continuous uniform top and bottom mats through every support satisfy the
    extension/continuity provisions of 8.7.4.1 by construction; what remains
    to verify numerically is listed here. The two-way shear path and the
    slab-column local steel (8.6.1.2) are each resolved as passing (assessed
    not applicable to this beam-supported floor) or stay unknown with their
    own reason code; fire resistance is a declared scope exclusion.
    """
    if context is None:
        return [not_evaluated("slab_completion_context", "ACI 318-19 8.3, 8.7, 22.6, 24.3, 25.4",
                              "Floor context (spans, beam width, alpha_f, thickness screen) was not supplied."),
                *_open_checks()]
    checks = []
    fc, fy, h = inputs["fc_ksi"], inputs["fy_ksi"], inputs["thickness_in"]
    bar = layout["bar_size"]
    ld = development_length_in(bar, fc, fy)
    shortest_clear = min(context["clear_span_x_in"], context["clear_span_y_in"])
    local = layout.get("placement_policy") == aci.LOCAL_PLACEMENT
    checks.append(make_check("slab_bar_development", ("ACI 318-25 Table 25.4.2.3 with 8.7.4.1 continuity"
                                                     if aci.is_2025() else "ACI 318-19 25.4.2.4 with 8.7.4.1 continuity"),
                             ld, shortest_clear / 2.0, "<=", "in",
                             details={"development_length_in": ld, "basis": ("continuous base and supplemental bars; " if local
                                                                              else "continuous uniform mats; ") + "at interior "
                                      "supports the embedment beyond the critical section is at least half the "
                                      "shortest clear span; the perimeter is slab_perimeter_bar_anchorage"}))
    from Design.SMRF_Beam_Slab_Strength import perimeter_slab_bar_anchorage
    for axis in ("x", "y"):
        # The least favourable bar of the mat is the outermost one at a building corner (psi_o by Table 25.4.3.2 on
        # the declared corner convention, 25.4.3.4 where the slab confines the hook on one side only).
        anchorage = perimeter_slab_bar_anchorage(layout, axis, context["beam_width_in"], context["beam_clear_cover_in"],
                                                 context["beam_hoop_diameter_in"], context["fc_beam_ksi"], fy,
                                                 corner=context["perimeter_hook_corners"][axis])
        details = {**{k: v for k, v in anchorage.items() if k not in ("axis",)},
                   "requirement": "the mats parallel to this axis terminate at the building edge with a standard hook "
                                  "into the perimeter beam, developed at its support face (8.7.4.1.1(b)); the least "
                                  "favourable bar is the outermost one at a building corner"}
        if anchorage["confinement_required_25_4_3_4"]:
            # The hook fits or not, it needs ties enclosing it (25.4.3.4) that the slab mats do not have.
            checks.append(make_check("slab_perimeter_bar_anchorage",
                                     ("ACI 318-25 25.4.3.3" if aci.is_2025() else "ACI 318-19 25.4.3.4")
                                     + " / 8.7.4.1.1(b) at a discontinuous edge", 1, 0, "<=",
                                     "enclosing ties (1 = required)", axis, details=details))
            continue
        checks.append(make_check("slab_perimeter_bar_anchorage", ("ACI 318-25" if aci.is_2025() else "ACI 318-19")
                                 + " 25.4.3.1 / 8.7.4.1.1(b) at a discontinuous edge",
                                 anchorage["ldh_required_in"], anchorage["embedment_available_in"], "<=", "in", axis,
                                 details=details))
    checks.append(make_check("slab_continuity_and_extensions", "ACI 318-19 8.7.4.1.3 / Fig. 8.7.4.1.3",
                             int(not local or bool(layout.get("installed_paths"))), 1, "==",
                             details={"basis": "Full-length base and supplemental runs, without cutoffs." if local else
                                                  "top and bottom mats continuous through all supports at "
                                                  "uniform spacing; no cutoffs, so every minimum extension is exceeded"}))
    s_max = min(15.0 * (40.0 / (2.0 / 3.0 * fy)) - 2.5 * layout["layers"]["x_top"]["clear_cover_outer_mat_in"],
                12.0 * (40.0 / (2.0 / 3.0 * fy)))
    for name, layer in sorted(layout["layers"].items()):
        checks.append(make_check("slab_crack_control_spacing", "ACI 318-19 24.3.2 with fs = 2/3 fy",
                                 layer["spacing_in"], s_max, "<=", "in", name))
    # In 2025 both support checks move to the installed floor with its actual
    # point reactions, signed couples and pattern loads. Never infer an exemption here.
    if not aci.is_2025():
        checks.append(_legacy_support_check(context))
    checks.append(make_check("slab_deflection_control", "ACI 318-19 8.3.2.1 via 8.3.1.2 minimum thickness",
                             int(context["thickness_screen_passed"]), 1, "==",
                             details={"basis": "thickness at or above the Table 8.3.1.2 minimum; deflections need not be calculated"}))
    if aci.is_2025():
        pitches = {axis: layout["layers"][axis + "_bottom"]["spacing_in"] for axis in ("x", "y")}
        checks.append(make_check("slab_integrity_bottom_bars_through_column", "ACI 318-25 8.7.4.2 spacing screen only",
                                 max(pitches.values()), context["column_core_width_in"], "<=", "in",
                                 details={"bottom_spacing_in": pitches, "installed_count_verified": False,
                                          "required_floor_row": "slab.installed_integrity_bars"}))
    else:
        checks.append(make_check("slab_integrity_bottom_bars_through_column", "ACI 318-19 8.7.4.2",
                                 2.0 * layout["layers"]["x_bottom"]["spacing_in"], context["column_core_width_in"] + layout["layers"]["x_bottom"]["spacing_in"],
                                 "<=", "in", details={"basis": "continuous bottom mat; two bars fit within the column core",
                                                      "placement_requirement": "centre the bottom mat on every column line"}))
    max_positive = _corner_moment_demand(demands, context)
    for name in ("x_top", "y_top", "x_bottom", "y_bottom"):
        checks.append(_corner_check(layout["layers"][name], max_positive, name))
    checks.extend(_open_checks(context))
    return checks


def _hook_rejected_spacings(bar, inputs, policy, context):
    """Spacings whose perimeter hook is not developed at the least favourable building corner of either axis (ACI
    318-19 25.4.3.1 with psi_o by Table 25.4.3.2, and 25.4.3.4), with the embedment offered: ({spacing: ldh},
    embedment). Without floor context nothing is rejected."""
    if context is None:
        return {}, None
    from Design.SMRF_Beam_Slab_Strength import perimeter_hook
    # Both mats must fit. Their actual 90-degree tails occupy separate
    # axial planes; the bottom hook is inset by db + max(1 in, db).
    db=_BARS[bar][0]
    embedment = (context["beam_width_in"] - context["beam_clear_cover_in"] - context["beam_hoop_diameter_in"]
                 - db-max(1.,db))
    rejected = {}
    # Uniform bar size: the bottom candidate must be usable as exterior integrity
    # steel. The floor row separately identifies the bars that actually qualify.
    stress = inputs["fy_ksi"] * (1.25 if aci.is_2025() else 1.0)
    for spacing in policy["spacing_options_in"]:
        hooks = [perimeter_hook(bar, spacing, context["fc_beam_ksi"], stress, embedment,
                                context["perimeter_hook_corners"][axis]) for axis in ("x", "y")]
        if not all(hook["developed"] for hook in hooks):
            rejected[spacing] = max(hook["ldh_in"] for hook in hooks)
    return rejected, embedment


def _envelopes(demands):
    """The governing Mu and Vu of each layer (axis_face) over every panel and floor."""
    envelopes = {}
    for axis in ("x", "y"):
        for face in ("top", "bottom"):
            rows = [row for row in demands if row["axis"] == axis and row["face"] == face]
            envelopes[f"{axis}_{face}"] = {"mu_kip_in_per_ft": max(row["mu_kip_in_per_ft"] for row in rows),
                                           "vu_kip_per_ft": max(row["vu_kip_per_ft"] for row in rows)}
    return envelopes


def _corner_moment_demand(demands, context):
    """The existing completion check's demand, shared by mat selection.

    With no floor context the completion provisions remain unevaluated.
    Otherwise every uniform mat must carry the largest positive moment in
    either direction, as required by the corner check already in this module.
    This does not replace or change any layer's own strip-demand envelope.
    """
    if context is None:
        return None
    return max(row["mu_kip_in_per_ft"] for row in demands if row["face"] == "bottom")


def _corner_check(layer, demand, location):
    return make_check("slab_corner_reinforcement", "ACI 318-19 8.7.3.1 (alpha_f > 1.0 discontinuous corners)",
                      demand, layer["flexure"]["phi_mn_kip_in_per_ft"], "<=", "kip-in/ft", location,
                      details={"basis": "uniform mats extend over the full corner region in both directions"})


def _selection_checks(layer, envelope, inputs, location, corner_demand):
    checks = _layer_checks(layer, envelope, inputs, location)
    if corner_demand is not None:
        checks.append(_corner_check(layer, corner_demand, location))
    return checks


def _size_for_integrity(layout, inputs, policy, hook_rejected, envelopes, corner_demand, met, trace):
    """Retry deficient mats on the current cages. The final installed floor check remains mandatory.

    Each trial tightens at least one pitch from the offered catalog. Phasing is independent
    per layer for a fixed bar size and cover. Keep the original strip/diaphragm proposal if
    all retries fail so provisional cages can still change before the next repricing.
    """
    from Model import Member_Groups as mg
    from Design.SMRF_Slab_Integrity import trial_integrity
    state = mg.active()
    trials = []
    if state is None:
        if layout.get("placement_policy") == aci.LOCAL_PLACEMENT:
            trials.append({"status": "not_evaluated", "reason": "No active grouped state for bar placement."})
        return layout, met, trace, trials
    original = layout, met, trace, trials
    bar = layout["bar_size"]
    while True:
        trial = trial_integrity(state, layout, inputs)
        trials.append(trial)
        if trial["status"] == "pass":
            if layout.get("placement_policy") == aci.LOCAL_PLACEMENT:
                # Include installed coordinates in the decision identity. Two cages
                # can require different paths for exactly the same nominal pitches.
                layout = {**layout, "installed_paths": trial["installed_paths"]}
            return layout, met, trace, trials
        if not trial["retry_layers"]:
            return original
        layers = dict(layout["layers"])
        for key in trial["retry_layers"]:
            current = layers[key]
            for spacing in policy["spacing_options_in"]:
                if spacing >= current["spacing_in"] or spacing in hook_rejected:
                    continue
                layer = _layout(inputs, policy, bar, current["axis"], spacing)
                if layer and all(c["status"] == "pass" for c in
                                 _selection_checks(layer, envelopes[key], inputs, "trial", corner_demand)):
                    layers[key] = {**current, **layer}
                    break
            else:
                trial["no_tighter_option_for"] = key
                return original
        if trace is not None:
            # Recompute both axes on changed mats. Preserve the actual steps taken
            # in the initial diaphragm pass but never its stale capacities.
            tightened, updated = _size_for_diaphragm(layers, bar, inputs, policy, hook_rejected, envelopes,
                                                      corner_demand)
            if met:
                for axis in ("x", "y"):
                    updated[axis]["steps"] = trace[axis]["steps"] + updated[axis]["steps"]
            trace = updated
            met = all(item["met"] for item in trace.values())
            if met:
                layers = tightened
        layout = {**layout, "layers": layers}


def explain_unsized_layers(record):
    """Why the ladder found no four-layer layout, read from the record's own inputs (the record is not changed).

    For each layer that no offered bar sized: its demand envelope and the offered candidate (bar, spacing whose
    hook fits) that fails the fewest layer checks, with those checks' demand and capacity. A candidate that fails
    only one-way shear says the thickness or the supporting beams govern, not the steel.
    """
    data = record.get("inputs") or {}
    try:
        inputs, policy, context = _inputs(data.get("slab")), _policy(data.get("policy")), _context(data.get("context"))
        demands = _demands(data.get("demand_evidence"), inputs)
    except (ValueError, TypeError, OverflowError) as exc:
        return {"reason": str(exc)}
    sized = None
    for trial in record.get("trial_history", []):
        layers = set(trial.get("layers_sized", []))
        sized = layers if sized is None else sized | layers
    offered = []
    for bar in policy["bar_sizes"]:
        rejected, _embedment = _hook_rejected_spacings(bar, inputs, policy, context)
        offered.extend((bar, spacing) for spacing in policy["spacing_options_in"] if spacing not in rejected)
    explanation = {}
    corner_demand = _corner_moment_demand(demands, context)
    for name, envelope in _envelopes(demands).items():
        if name in (sized or set()):
            continue
        axis = name.split("_")[0]
        best = None
        for bar, spacing in offered:
            layer = _layout(inputs, policy, bar, axis, spacing)
            if layer is None:
                continue
            failed = [c for c in _selection_checks(layer, envelope, inputs, name, corner_demand)
                      if c["status"] != "pass"]
            key = (len(failed), -bar, spacing)
            if best is None or key < best[0]:
                best = (key, layer, failed)
        entry = {"demand_envelope": envelope, "corner_moment_demand_kip_in_per_ft": corner_demand,
                 "closest_offered_candidate": None, "failed_checks": [],
                 "offered_candidates": len(offered)}
        if best is not None:
            _key, layer, failed = best
            entry["closest_offered_candidate"] = {
                "bar_size": layer["bar_size"], "spacing_in": layer["spacing_in"],
                "effective_depth_in": layer["effective_depth_in"], "area_in2_per_ft": layer["area_in2_per_ft"],
                "phi_mn_kip_in_per_ft": layer["flexure"]["phi_mn_kip_in_per_ft"],
                "phi_vc_kip_per_ft": layer["one_way_shear"]["phi_vc_kip_per_ft"]}
            entry["failed_checks"] = [{"id": c["id"], "clause": c["clause"], "demand": c["demand"],
                                       "capacity": c["capacity"], "comparison": c["comparison"], "units": c["units"]}
                                      for c in failed]
        explanation[name] = entry
    return explanation


def _beam_supported(context):
    """The beam-supported premise: beams take the whole panel shear on every edge (318-14 Table 8.10.8.1) and
    every column stands at a beam intersection, so the slab has no slab-column critical section of its own."""
    return (context["alpha_f_min"] >= 1.0 and context["alpha_f_l2_l1_min"] >= 1.0
            and context["columns_at_beam_intersections"])


def _unresolved(check_id, clause, reason, code, location=""):
    """A not_evaluated structural row with its reason code: an unknown, never a non-blocking review."""
    row = not_evaluated(check_id, clause, reason, location)
    row["details"]["reason_code"] = code
    return row


def _local_steel_check(context):
    """ACI 318-19 8.6.1.2, the slab-column local minimum steel, resolved on its own (2026-11-01).

    The provision applies at a two-way critical section around a column whose shear stress exceeds its
    threshold. On a beam-supported floor (_beam_supported) the slab has no such section, which is an engineering
    assessment asserted in SlabActionAssertions.slab_column_local_steel_assessed; the two-way shear assessment
    does not settle it. Without the premise the provision may apply and is not computed here.
    """
    clause = "ACI 318-19 8.6.1.2 (two-way critical sections, 22.6.4)"
    if context is None:
        return _unresolved("slab_column_local_minimum_steel", clause,
                           "No floor context: the beam-supported premise cannot be established.",
                           "slab_column_local_steel_assessment_required")
    if not _beam_supported(context):
        return _unresolved("slab_column_local_minimum_steel", clause,
                           f"alpha_f1 l2/l1 < 1.0 on some edge (min {context['alpha_f_l2_l1_min']:.2f}; alpha_f min "
                           f"{context['alpha_f_min']:.2f}) or a column bears on the slab directly: a slab-column critical "
                           "section exists and its local minimum steel is not computed.",
                           "slab_column_local_steel_not_implemented")
    if context["slab_column_local_steel_assessed"]:
        return make_check("slab_column_local_minimum_steel", clause, 1.0, context["alpha_f_l2_l1_min"], "<=",
                          "alpha_f1 l2/l1",
                          details={"columns_at_beam_intersections": True, "alpha_f_min": context["alpha_f_min"],
                                   "alpha_f_l2_l1_min": context["alpha_f_l2_l1_min"],
                                   "basis": "not applicable by the beam-supported premise computed here: the slab bears on "
                                            "beams on every edge with alpha_f1 l2/l1 >= 1 and every column is at a beam "
                                            "intersection, so no slab-column two-way critical section exists at which "
                                            "8.6.1.2 would require local steel"})
    return _unresolved("slab_column_local_minimum_steel", clause,
                       "The floor meets the beam-supported premise; whether 8.6.1.2 applies to it is an engineering "
                       "assessment to assert in Design.Config.SlabActionAssertions.slab_column_local_steel_assessed; "
                       "until then the local-steel item is unresolved.",
                       "slab_column_local_steel_assessment_required")


def _open_checks(context=None):
    fire = scope_exclusion("slab_fire_resistance", "ACI 318-19 4.11 / applicable building code",
                           "Fire-resistance design is excluded from the declared research scope (user decision "
                           "2026-11-01): not checked, not passed.", "fire_resistance")
    return [fire] if aci.is_2025() else [_local_steel_check(context), fire]


def design_slab_reinforcement(slab_inputs, demand_evidence, policy=None, context=None):
    """Return a repeatable strength screen; never accepts the complete slab.

    ``slab_inputs``: thickness_in, fc_ksi, fy_ksi=60,
    max_aggregate_size_in, exposure='sheltered_interior',
    steel_specification='ASTM A706', concrete_type='normalweight',
    panel_ids (the entire unique panel inventory), num_floor.

    ``demand_evidence`` must provide all flags in _VERIFIED_FLAGS as True;
    method ('plate_finite_element', 'equivalent_frame', or 'direct_design'),
    source, load_combination_basis, analysis_model_sha256; slab_input_sha256
    from slab_input_signature; shear_envelope_basis='support_face_maximum';
    load_scope='uniform_area_gravity_no_concentrated_loads'. Its ``strips``
    list contains exactly one row for every (panel_id, axis x/y, face top/bottom),
    with nonnegative mu_kip_in_per_ft and vu_kip_per_ft, demand_location, and
    tension_face_at_shear_verified=True. Actions must envelope ALL floors,
    spatial locations within a panel (not an average strip moment), applicable
    factored combinations and live-load patterns, including twisting-moment
    resolution into orthogonal reinforcement demands. Support-face maximum
    shear is deliberately not reduced to d, so changing bar layout cannot
    invalidate its section location. Membrane axial force is outside scope.

    Optional policy: bar_sizes subset [4,5,6], spacing_options_in, clear_cover_in
    >=0.75, outer_axis x/y, and diaphragm (SMRF_Conventional_Floor
    .diaphragm_requirement): the mats along an axis whose diaphragm rows fail are
    tightened within the catalog, the least steel meeting them is selected and
    diaphragm_selection says why when none does. Optional ``context`` (clear_span_x_in,
    clear_span_y_in, beam_width_in, alpha_f_min, alpha_f_l2_l1_min,
    thickness_screen_passed, column_core_width_in, two_way_shear_path_assessed,
    columns_at_beam_intersections) enables the development, crack-control, shear-path,
    deflection, integrity and corner checks; without it they stay open. Crossing orthogonal bars touch within each face mat;
    two face mats retain at least max(1 in, 4/3 aggregate) clear gap. One bar size
    is shared by all four layers; spacings may differ by axis/face but are
    uniform across the building. The corner requirement participates in mat
    selection while each saved demand_envelope remains the original strip
    envelope. Failure of every strip candidate leaves the layout empty.

    Under 318-25 with an installed grouped state and floor context, retry
    tighter catalog pitches on layers that cannot be phased or lack two
    developed integrity bars. Replay requires the same grouped state. When
    no tried grid works, keep the provisional strip layout for cage repricing,
    mark the screen unsuccessful, and require a separate installed floor check.

    ``strip_screen_passed`` records the strip-only result; ``screen_passed``
    additionally requires no failed completion checks and any grouped
    integrity selection to have succeeded. Explicitly unevaluated
    scope checks remain open and never imply complete slab acceptance.
    """
    record = {"method_version": METHOD_2025 if aci.is_2025() else METHOD_VERSION, "stage": "verified_strip_strength_only",
              "accepted": False, "strip_screen_passed": False, "screen_passed": False,
              "layout": None, "trial_history": []}
    try:
        inputs, resolved_policy = _inputs(slab_inputs), _policy(policy)
        resolved_context = _context(context)
        if "placement_policy" in resolved_policy and resolved_context is None:
            raise ValueError("Local slab placement requires the installed floor context.")
        # Preserve immutable-by-copy, JSON-safe provenance in saved designs.
        # A caller changing its source dictionary must not silently change the
        # demand evidence underneath already-computed reinforcement capacities.
        # Retain valid inputs even when demands are unverified. Otherwise the
        # later audit replaces the actual verification gap with a misleading
        # "missing slab inputs" error and cannot reproduce the rejected attempt.
        saved_evidence = json.loads(json.dumps(demand_evidence, allow_nan=False))
        record["inputs"] = {"slab": inputs, "demand_evidence": saved_evidence, "policy": resolved_policy,
                            "context": resolved_context}
        demands = _demands(saved_evidence, inputs)
    except (ValueError, TypeError, OverflowError) as exc:
        # The local-steel gate on the saved floor context when there is one (none when the context itself failed).
        checks = [not_evaluated("slab_verified_strip_action_inputs", "ACI 318-19 8.4 / Chapter 6",
                                str(exc)), *_open_checks((record.get("inputs") or {}).get("context"))]
        return {**record, "checks": checks, "summary": summarize_checks(checks)}
    candidates = []
    phased_candidates = []
    envelopes = _envelopes(demands)
    corner_demand = _corner_moment_demand(demands, resolved_context)
    for bar in resolved_policy["bar_sizes"]:
        diameter, _ = _BARS[bar]
        gap = inputs["thickness_in"] - 2.0 * resolved_policy["clear_cover_in"] - 4.0 * diameter
        minimum_gap = max(1.0, 4.0 / 3.0 * inputs["max_aggregate_size_in"])
        if gap < minimum_gap:
            record["trial_history"].append({"bar_size": bar, "passed": False,
                                            "reason": "Two orthogonal face mats do not fit with required clear gap."})
            continue
        # The mats end at the building perimeter, hooked into the perimeter
        # beam (ACI 318-19 25.4.3.1). The hook length depends on the hook
        # spacing (psi_r = 1.6 below 6 db), so each candidate spacing is
        # checked with its own hook: a spacing whose hook does not fit is
        # not offered for that bar, and a bar with no fitting spacing at
        # all is not offered. The check on the selected layout is
        # slab_perimeter_bar_anchorage.
        hook_rejected, embedment = _hook_rejected_spacings(bar, inputs, resolved_policy, resolved_context)
        if resolved_context is not None:
            if len(hook_rejected) == len(resolved_policy["spacing_options_in"]):
                from Design.SMRF_Beam_Slab_Strength import hook_location_factor
                ldh = min(hook_rejected.values())
                ties = any(hook_location_factor(bar, resolved_context["perimeter_hook_corners"][axis])
                           ["confinement_required_25_4_3_4"] for axis in ("x", "y"))
                record["trial_history"].append({"bar_size": bar, "passed": False,
                                                "reason": (f"Hook development {ldh:.2f} in exceeds the {embedment:.2f} in "
                                                           "the perimeter beam offers (25.4.3.1) at every spacing offered."
                                                           if not ties else
                                                           "The plan cannot establish corner hook confinement under 25.4.3.3."
                                                           if aci.is_2025() else
                                                           "The corner hook needs ties enclosing it (25.4.3.4: side and "
                                                           "in-plane covers below 2.5 in), which the slab mats do not have.")})
                continue
        layers = {}
        for axis in ("x", "y"):
            for face in ("top", "bottom"):
                envelope = envelopes[f"{axis}_{face}"]
                for spacing in resolved_policy["spacing_options_in"]:
                    if spacing in hook_rejected:
                        continue
                    if (aci.is_2025() and face == "bottom" and resolved_context is not None
                            and spacing > resolved_context["column_core_width_in"]):
                        continue
                    layer = _layout(inputs, resolved_policy, bar, axis, spacing)
                    if layer and all(c["status"] == "pass" for c in
                                     _selection_checks(layer, envelope, inputs, "trial", corner_demand)):
                        layers[f"{axis}_{face}"] = {
                            **layer, "face": face, "demand_envelope": envelope,
                            "corner_moment_demand_kip_in_per_ft": corner_demand,
                            "selection_flexural_demand_kip_in_per_ft": max(
                                envelope["mu_kip_in_per_ft"], corner_demand or 0.0)}
                        break
        success = len(layers) == 4
        trace, met = None, True
        if success and resolved_policy.get("diaphragm") is not None:
            # The diaphragm rows read these mats (2026-11-08): tighten them within the catalog where the rows fail. A
            # tightening that does not meet them is not installed; the strip-sized layout stays, with the reason.
            tightened, trace = _size_for_diaphragm(layers, bar, inputs, resolved_policy, hook_rejected, envelopes,
                                                   corner_demand)
            met = all(item["met"] for item in trace.values())
            if met:
                layers = tightened
        integrity_trials = []
        if success:
            layout = {"bar_size": bar, "outer_axis": resolved_policy["outer_axis"],
                      "mat_clear_gap_in": gap, "minimum_mat_clear_gap_in": minimum_gap,
                      "uniform_all_panels_and_floors": True, "layers": layers}
            if "placement_policy" in resolved_policy:
                layout.update(placement_policy=resolved_policy["placement_policy"], uniform_all_panels_and_floors=False)
            if aci.LAP_ROOM in resolved_policy:
                layout[aci.LAP_ROOM] = resolved_policy[aci.LAP_ROOM]
            if aci.is_2025() and resolved_context is not None:
                layout, met, trace, integrity_trials = _size_for_integrity(
                    layout, inputs, resolved_policy, hook_rejected, envelopes, corner_demand, met, trace)
            score = sum(layer["area_in2_per_ft"] for layer in layout["layers"].values())
            if "placement_policy" in layout:
                # Rank successful layouts by actual cut volume, including the
                # supplemental runs. Unplaced proposals are diagnostic only.
                score = layout.get("installed_paths", {}).get("steel_volume_in3", score)
            candidate = (score, bar, layout, met, trace)
            candidates.append(candidate)
            if integrity_trials and integrity_trials[-1]["status"] == "pass":
                phased_candidates.append(candidate)
        record["trial_history"].append({"bar_size": bar, "passed": success,
                                        "layers_sized": sorted(layers),
                                        "spacings_rejected_by_hook_in": sorted(hook_rejected),
                                        **({"integrity_trials": integrity_trials} if integrity_trials else {}),
                                        **({"diaphragm": trace} if trace is not None else {})})
    if not candidates:
        checks = [make_check("slab_strip_reinforcement_ladder", "ACI 318-19 Chapters 8, 20, 21, 22, 25",
                             1, 0, details={"reason": "No allowed four-layer layout passes; increase slab thickness or revisit demands/policy."}),
                  *_open_checks(resolved_context)]
    else:
        # The least steel among the layouts that meet the diaphragm rows, else the strip-sized least steel (2026-11-08).
        _, _, selected, met, trace = min(phased_candidates or candidates, key=lambda item: (not item[3], item[0], item[1]))
        record["layout"] = selected
        if any("integrity_trials" in trial for trial in record["trial_history"]):
            record["integrity_selection"] = {"met": bool(phased_candidates), "bar_size": selected["bar_size"],
                                             "reason": None if phased_candidates else
                                             "No tried grid established integrity. Original proposal retained for repricing."}
        if resolved_policy.get("diaphragm") is not None:
            record["diaphragm_selection"] = {
                "version": resolved_policy["diaphragm"]["version"], "met": met, "bar_size": selected["bar_size"],
                "axes": trace, "causes": None if met else _diaphragm_causes(trace),
                "reason": None if met else ("the diaphragm rows are not met with the permitted mats; the strip-sized "
                                             "least-steel layout is kept and those rows fail: "
                                             + _diaphragm_reason(_diaphragm_causes(trace)))}
        checks = [make_check("slab_strip_cover", "ACI 318-19 Table 20.5.1.3.1, sheltered slab #11 and smaller",
                             resolved_policy["clear_cover_in"], .75, ">=", "in"),
                  make_check("slab_strip_face_mat_clearance", "ACI 318-19 25.2; conservative mat placement constraint",
                             selected["mat_clear_gap_in"], selected["minimum_mat_clear_gap_in"], ">=", "in")]
        for demand in demands:
            layer = selected["layers"][f"{demand['axis']}_{demand['face']}"]
            location = f"{demand['panel_id']}:{demand['axis']}:{demand['face']}"
            checks.extend(_layer_checks(layer, demand, inputs, location))
        record["strip_screen_passed"] = all(check["status"] == "pass" for check in checks)
        completion = _completion_checks(inputs, selected, demands, resolved_context)
        checks.extend(completion)
        record["screen_passed"] = (record["strip_screen_passed"]
                                   and record.get("integrity_selection", {}).get("met", True)
                                   and not any(check["status"] == "fail" for check in completion))
    return {**record, "checks": checks, "summary": summarize_checks(checks)}


def evaluate_slab_reinforcement(record):
    """Recompute saved evidence, including every bar selection and capacity."""
    from Design import SMRF_Computed_Slab as computed
    if isinstance(record,dict) and record.get('method_version')==computed.METHOD:
        try:
            expected=computed.replay(record)
            return [make_check('slab_computed_saved_evidence','Exact physical slab replay',int(record==expected),1,'=='),*expected['checks']]
        except Exception as exc:
            return [not_evaluated('slab_computed_saved_evidence','Exact physical slab replay',f'{type(exc).__name__}: {exc}')]
    if not isinstance(record, dict) or not isinstance(record.get("inputs"), dict):
        return design_slab_reinforcement(None, None)["checks"]
    data = record["inputs"]
    expected = design_slab_reinforcement(data.get("slab"), data.get("demand_evidence"), data.get("policy"),
                                         data.get("context"))
    match = record == expected
    return [make_check("slab_strip_saved_evidence", "Deterministic slab strip strength evidence audit", int(match), 1, "=="),
            *expected["checks"]]


def _status_of(rows):
    """pass / fail / unknown of the rows for one check (unknown when there is none, or more than one)."""
    if len(rows) != 1:
        return "unknown"
    return {"pass": "pass", "fail": "fail"}.get(rows[0].get("status"), "unknown")


def slab_strength_eligibility(record, current_context=None):
    """What a slab reinforcement record establishes for the beam-plus-slab strength credit (2026-10-30).

    A selected layout, or a layout that stayed the same on re-pricing, is not by itself proof that the slab
    design passed: ``design_slab_reinforcement`` keeps the selected layout when a completion check fails. The
    slab mats are credited in a beam's strength (as developed) only where the record's own
    ``slab_bar_development`` check passes on the current floor context; a failed or unknown development check
    leaves the credit not established, never zero. The exterior ends whose perimeter hook does not fit keep
    their own, separate treatment (no slab bars, flange concrete in sagging: Model.Member_Properties
    .beam_strengths), which needs no development and is not decided here.

    ``current_context`` is the completion context rebuilt on the final design
    (Design.Grouped_Design.slab_completion_context); when given and different from the record's, the record
    is stale for this design and nothing is established. Returns a JSON-safe dict with ``layout_selected``,
    ``slab_checks_complete`` (no computed check left unevaluated), ``slab_checks_passed``, the development
    and perimeter-anchorage statuses, ``credit`` ("developed" or "not_established"), ``reason_code`` and
    ``reason``, the failed, unknown and review-dependent checks, and a ``signature`` of everything read.
    """
    from Design import SMRF_Computed_Slab as computed
    if isinstance(record,dict) and record.get('method_version')==computed.METHOD:
        return computed.eligibility(record,current_context)
    result = {"version": ELIGIBILITY_VERSION, "record_present": isinstance(record, dict), "layout_selected": False,
              "slab_checks_complete": False, "slab_checks_passed": False, "interior_development": "unknown",
              "perimeter_anchorage": {"x": "unknown", "y": "unknown"}, "context_current": None,
              "credit": "not_established", "reason_code": "no_slab_action_evidence",
              "reason": "no slab action evidence was computed (no floor transfer to the frame, or no strip demands)",
              "failed_checks": [], "unknown_checks": [], "review_dependencies": [], "scope_exclusions": [],
              "signature": None}
    # No record, and a record written without any demand evidence (the placeholder a record keeps when the floor
    # transfer is disabled), are the same state and say the same thing.
    if not isinstance(record, dict) or (record.get("layout") is None and isinstance(record.get("inputs"), dict)
                                        and record["inputs"].get("demand_evidence") is None):
        return result
    checks = [c for c in (record.get("checks") or []) if isinstance(c, dict)]
    layout = record.get("layout")
    if (aci.is_2025() != (record.get("method_version") == METHOD_2025)
            or (aci.is_2025() and not all(aci.matches_row(c) for c in checks))):
        result.update(reason_code="slab_edition_mismatch", reason="Recompute the slab under the active ACI edition.")
        return result

    def label(check):
        return {"id": check.get("id"), "location": check.get("location", ""),
                "reason": (check.get("details") or {}).get("reason")}
    review = [label(c) | {"item": (c.get("details") or {})["review_dependency"].get("item")} for c in checks
              if c.get("status") == "not_evaluated" and isinstance((c.get("details") or {}).get("review_dependency"), dict)]
    # A declared scope exclusion (SMRF_Common.SCOPE_EXCLUDED_ROWS) is not checked and not passed: listed apart.
    excluded = [label(c) | {"item": (c.get("details") or {})["scope_exclusion"].get("item")} for c in checks
                if c.get("status") == "not_evaluated" and c.get("id") in SCOPE_EXCLUDED_ROWS
                and isinstance((c.get("details") or {}).get("scope_exclusion"), dict)
                and (c.get("details") or {})["scope_exclusion"].get("item") == SCOPE_EXCLUDED_ROWS[c.get("id")]]
    unknown = [label(c) for c in checks if c.get("status") == "not_evaluated"
               and not isinstance((c.get("details") or {}).get("review_dependency"), dict)
               and label(c)["id"] not in {e["id"] for e in excluded}]
    failed = [label(c) for c in checks if c.get("status") == "fail"]
    complete = layout is not None and bool(checks) and not unknown
    result.update(layout_selected=layout is not None, slab_checks_complete=complete,
                  slab_checks_passed=complete and not failed, failed_checks=failed, unknown_checks=unknown,
                  review_dependencies=review, scope_exclusions=excluded)
    if layout is None:
        by_id = {c.get("id"): c for c in checks}
        if "slab_verified_strip_action_inputs" in by_id:
            reason = (by_id["slab_verified_strip_action_inputs"].get("details") or {}).get("reason") or ""
            code = ("slab_action_refinement_incomplete" if "refinement" in reason
                    else "slab_action_review_missing" if ("verification is incomplete" in reason or "assertion" in reason)
                    else "slab_action_evidence_not_accepted")
            result.update(reason_code=code, reason=f"no slab layout: the strip action evidence was not accepted ({reason})")
        elif "slab_strip_reinforcement_ladder" in by_id:
            result.update(reason_code="no_admissible_slab_layout",
                          reason="no slab layout: no allowed four-layer layout passes the strip checks")
        else:
            result.update(reason_code="no_slab_layout", reason="no slab layout is selected")
        return result
    saved_context = (record.get("inputs") or {}).get("context")
    if current_context is not None:
        try:
            current = _context(current_context)
        except (ValueError, TypeError):
            current = None
        result["context_current"] = current is not None and current == saved_context
        if not result["context_current"]:
            result.update(reason_code="slab_evidence_stale",
                          reason="the slab completion checks were made on another floor context than the final design's "
                                 "(cages, hoops, cover or column cores changed after the slab was priced)")
            return result
    development = _status_of([c for c in checks if c.get("id") == "slab_bar_development"])
    anchorage = {axis: _status_of([c for c in checks if c.get("id") == "slab_perimeter_bar_anchorage"
                                   and c.get("location") == axis]) for axis in ("x", "y")}
    result.update(interior_development=development, perimeter_anchorage=anchorage)
    if layout.get("placement_policy") == aci.LOCAL_PLACEMENT and not (
            layout.get("installed_paths") and record.get("integrity_selection", {}).get("met")):
        result.update(reason_code="slab_paths_unverified", reason="No verified continuous slab inventory.")
    elif development == "pass":
        result.update(credit="developed", reason_code="developed",
                      reason="slab_bar_development passes on this floor context: the mats are developed by continuity")
    elif development == "fail":
        result.update(reason_code="slab_bar_development_failed",
                      reason="slab_bar_development fails: the mats are not shown developed within half the shortest clear "
                             "span, so their strength is not established (it is not zero)")
    else:
        result.update(reason_code="slab_bar_development_unknown",
                      reason="slab_bar_development was not evaluated (no floor context) or is not unique")
    payload = {"layout": layout, "slab": (record.get("inputs") or {}).get("slab"), "context": saved_context,
               "development": development, "anchorage": anchorage, "method_version": record.get("method_version")}
    result["signature"] = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    return result


def computed_layout(slab_inputs,bar_size,spacings,policy=None):
    """Construct an explicit trial from the unchanged four-layer catalog, with no demand assertion."""
    inputs,resolved=_inputs(slab_inputs),_policy(policy)
    names=('x_top','x_bottom','y_top','y_bottom')
    if bar_size not in resolved['bar_sizes'] or not isinstance(spacings,dict) or set(spacings)!=set(names):
        raise ValueError('Explicit shared bar and all four layer spacings are required')
    layers={}
    for name in names:
        spacing=spacings[name]
        if spacing not in resolved['spacing_options_in']:raise ValueError('Spacing is outside the existing catalog')
        axis,face=name.split('_');layer=_layout(inputs,resolved,bar_size,axis,spacing)
        if layer is None:raise ValueError('The selected layer has no positive effective depth')
        layers[name]={**layer,'face':face}
    db=_BARS[bar_size][0]
    return {'bar_size':bar_size,'outer_axis':resolved['outer_axis'],
            'mat_clear_gap_in':inputs['thickness_in']-2*resolved['clear_cover_in']-4*db,
            'minimum_mat_clear_gap_in':max(1.,4/3*inputs['max_aggregate_size_in']),
            'uniform_all_panels_and_floors':True,'layers':layers}


def computed_slab_reinforcement(slab_inputs,layout,*,state,material_inventory,common_actions=None,procedure=None,
                               policy=None,slab_geometry_record=None):
    """Explicit common-action physical detailing; never calls the asserted zero-N strip selector."""
    from Design.SMRF_Computed_Slab import computed_record
    return computed_record(slab_inputs,layout,state=state,material_inventory=material_inventory,
        common_actions=common_actions,procedure=procedure,policy=policy,slab_geometry_record=slab_geometry_record)
