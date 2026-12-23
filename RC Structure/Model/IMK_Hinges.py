import math

import openseespy.opensees as ops

import Structure_Parameters as sp
from Model import Member_Groups as mg
from Model.IMK_Calibration import (
    bond_slip_indicator,
    backbone_for_member,
    column_axial_domain,
    column_gravity_axial,
    column_grid_position,
    column_moment_at_axial,
    column_pm_nominal,
)
from Model.IMK_Materials import (
    CANONICAL_BASELINE_VERSION, MAPPING_VERSION, PROVISIONAL_ANCHOR_VERSION, CyclicParameters, RotationalBackbone,
    active_energy_modes, define_rotational_imk, define_anchored_rotational_imk, define_canonical_rotational_imk,
    define_mapped_rotational_imk, validate_energy_calibration,
)
from Model import IMK_Spring_Mapping as spring_mapping
# Energy mappings that derive each spring's physical reference energy from its own physical branches (no supplied
# profile): they need the member's canonical connectivity to place the branches on the input coordinates.
DERIVED_ENERGY_MODES = (CANONICAL_BASELINE_VERSION, PROVISIONAL_ANCHOR_VERSION)


# Per-hinge backbones recorded as the model is built, keyed by physical
# element tag.
_HINGE_REGISTRY = {}

# The nominal P-M sweep is identical for every column in a build, so it is
# computed once per model rather than once per member.
_PM_DIAGRAM_CACHE = {}


def reset_hinge_registry():
    """Clear per-build hinge state. Called when a new model is built."""
    _HINGE_REGISTRY.clear()
    _PM_DIAGRAM_CACHE.clear()


def hinge_registry():
    """All recorded hinge backbones, keyed by physical element tag."""
    return dict(_HINGE_REGISTRY)


def hinge_backbone(ele_tag):
    """Backbone recorded for one element, or None if it has no IMK hinges."""
    return _HINGE_REGISTRY.get(int(ele_tag))


def _cached_pm_diagram():
    key = (sp.B_COL, sp.H_COL, sp.FC_COL_KSI, sp.COL_BAR_SIZE,
           sp.COL_TOP_BARS, sp.COL_BOT_BARS, sp.COL_SIDE_BARS)
    if key not in _PM_DIAGRAM_CACHE:
        _PM_DIAGRAM_CACHE.clear()
        _PM_DIAGRAM_CACHE[key] = column_pm_nominal()
    return _PM_DIAGRAM_CACHE[key]


def hinge_node_tag(ele_tag, end_id):
    return sp.IMK_HINGE_NODE_TAG_BASE + 10 * ele_tag + end_id


def hinge_element_tag(ele_tag, end_id):
    return sp.IMK_HINGE_ELEMENT_TAG_BASE + 10 * ele_tag + end_id


def imk_material_tag(ele_tag, end_id, local_rot_dir):
    return sp.IMK_MATERIAL_TAG_BASE + 100 * ele_tag + 10 * end_id + local_rot_dir


def _member_length(n_i, n_j):
    xi, yi, zi = ops.nodeCoord(n_i)
    xj, yj, zj = ops.nodeCoord(n_j)
    dx = xj - xi
    dy = yj - yi
    dz = zj - zi
    length = math.sqrt(dx * dx + dy * dy + dz * dz)

    if length <= 0.0:
        raise ValueError(f"Zero-length physical member between nodes {n_i} and {n_j}.")

    return length


def beam_yield_moments(member_type, n_i, n_j, *, family_record=False):
    """(hogging, sagging) yield moments for a beam member, kip-in.

    Slab-aware designs use the developed beam-plus-slab strengths from
    Design.SMRF_Beam_Slab_Strength -- the same numbers the SCWB screen and
    the joint qualification compare columns against -- for the beam's
    family (x/y, perimeter/interior line). Without a slab the two signs
    come from the actual top and bottom bars. The legacy bundled-load model
    keeps its symmetric max(top, bottom) strength.

    ``family_record`` returns the beam's composite_beam_strengths record instead (None without a slab in the model);
    the beam candidate calibration reads the sagging steel couple from it.
    """
    if sp.SLAB_THICKNESS_IN is None:
        if family_record:
            return None
        symmetric = sp.beam_nominal_moment_y()
        return symmetric, symmetric, {"basis": "legacy symmetric max(top, bottom) bars", "family": None}
    from Design.SMRF_Beam_Slab_Strength import (composite_beam_strengths, beam_family,
                                                perimeter_slab_bar_anchorage, exterior_ends)
    xi, yi, _ = ops.nodeCoord(n_i)
    xj, yj, _ = ops.nodeCoord(n_j)
    if member_type == "beam_x":
        line = int(round(yi / sp.BAY_Y)) if sp.BAY_Y > 0 else 0
        span = int(round(min(xi, xj) / sp.BAY_X)) if sp.BAY_X > 0 else 0
        reversed_connectivity = xj < xi
    else:
        line = int(round(xi / sp.BAY_X)) if sp.BAY_X > 0 else 0
        span = int(round(min(yi, yj) / sp.BAY_Y)) if sp.BAY_Y > 0 else 0
        reversed_connectivity = yj < yi
    axis, position = beam_family(member_type, line, sp.NUM_BAY_X, sp.NUM_BAY_Y)
    exterior = exterior_ends(member_type, span, sp.NUM_BAY_X, sp.NUM_BAY_Y)
    if reversed_connectivity:
        exterior = {"i": exterior["j"], "j": exterior["i"]}
    layout = (sp.SLAB_REINFORCEMENT or {}).get("layout")
    beam = {"b_in": sp.B_BEAM, "h_in": sp.H_BEAM, "fc_ksi": sp.FC_BEAM_KSI, "fy_ksi": sp.FY_KSI,
            "bar_size": sp.BEAM_BAR_SIZE, "top_bars": sp.BEAM_TOP_BARS, "bot_bars": sp.BEAM_BOT_BARS,
            # This direction's top/bottom offsets and actual bar rows: the orthogonal cages stack at
            # the joints and the column lanes may force a second row (2026-09-27).
            "centroid_offset_in": sp.beam_bar_stacking_offsets_in()[axis],
            "layers": sp.beam_bar_layers()[axis]}
    # The chosen slab thickness enters whether or not a reinforcement layout
    # is established: with no layout composite_beam_strengths counts no slab
    # mats (hogging is the bare rectangle) but keeps the flange concrete in
    # compression under sagging, which needs no reinforcement to act. This is
    # the convention the design's family strengths, its SCWB pricing and the
    # F1 strength-distribution evidence use (SMRF_Beam_Slab_Strength
    # .beam_slab_strengths), and the elastic spine already carries the T/L
    # section; a hinge priced on thickness 0 was weaker in sagging than the
    # design assumed (2026-09-21).
    slab = {"thickness_in": sp.SLAB_THICKNESS_IN, "fy_ksi": sp.SLAB_FY_KSI}
    geometry = {"bay_x_in": sp.BAY_X, "bay_y_in": sp.BAY_Y, "h_col_in": sp.H_COL, "b_col_in": sp.B_COL}
    family = composite_beam_strengths(beam, slab, layout, geometry, axis, position)
    if family_record:
        return family
    anchorage = perimeter_slab_bar_anchorage(layout, axis, sp.B_BEAM, sp.BEAM_CLEAR_COVER_IN,
                                             sp.rebar_diameter(sp.BEAM_STIRRUP_BAR_SIZE), sp.FC_BEAM_KSI, sp.SLAB_FY_KSI)
    hogging, sagging = family["mn_negative_kip_in"], family["mn_positive_kip_in"]
    undeveloped = layout is not None and anchorage is not None and not anchorage["developed"]
    # An exterior end whose slab bars are not developed at the perimeter
    # yields without them in either sign: rectangular hogging, and sagging
    # with the flange concrete but no bottom mat (SMRF_Beam_Slab_Strength).
    hogging_ends = {end: (family["mn_undeveloped_negative_kip_in"] if (undeveloped and exterior[end]) else hogging)
                    for end in ("i", "j")}
    sagging_ends = {end: (family["mn_undeveloped_positive_kip_in"] if (undeveloped and exterior[end]) else sagging)
                    for end in ("i", "j")}
    return hogging, sagging, {
        "basis": "beam plus developed slab mats in the ACI 6.3.2 flange" if layout is not None
                 else ("rectangular beam in hogging; the chosen slab's flange concrete in compression under sagging with no "
                       "slab mats counted (slab reinforcement not established)"),
        "family": f"{axis}_{position}",
        "effective_flange_width_in": family["effective_flange_width_in"],
        "slab_steel_in_flange_in2": family["slab_steel_in_flange_in2"],
        "hogging_i_kip_in": hogging_ends["i"], "hogging_j_kip_in": hogging_ends["j"],
        "sagging_i_kip_in": sagging_ends["i"], "sagging_j_kip_in": sagging_ends["j"],
        "exterior_ends": exterior, "exterior_anchorage": anchorage}


def beam_line_family(member_type, n_i):
    """(axis, 'edge' | 'interior') for the beam member starting at node n_i, from its coordinates."""
    from Design.SMRF_Beam_Slab_Strength import beam_family
    xi, yi, _ = ops.nodeCoord(n_i)
    if member_type == "beam_x":
        line = int(round(yi / sp.BAY_Y)) if sp.BAY_Y > 0 else 0
    else:
        line = int(round(xi / sp.BAY_X)) if sp.BAY_X > 0 else 0
    return beam_family(member_type, line, sp.NUM_BAY_X, sp.NUM_BAY_Y)


def _member_properties(member_type, axial_kip=0.0, family=None):
    """Elastic properties for an IMK member, on effective (cracked) stiffness.

    The stiffness modifier is applied once, here, so it reaches both the
    elastic element between the springs and the spring calibration itself
    (Ke = n * 6EI/L), keeping the two consistent. A beam's vertical-bending
    I is its line's T/L section (Structure_Parameters.beam_flexural_section),
    the same section the design frame analysed; ``family`` is (axis,
    position) from beam_line_family, and defaults to the interior line when
    the caller has no member in hand.
    """
    modifier = sp.section_stiffness_modifier(member_type)

    if member_type == "column":
        # Zero-axial flexural capacity understates a column badly: it ignores
        # the compression and side steel, and ignores axial load entirely.
        if getattr(sp, "IMK_USE_CALIBRATED_BACKBONE", True):
            diagram = _cached_pm_diagram()
            low, high = column_axial_domain(diagram)
            if not low <= axial_kip <= high:
                # Outside the nominal surface the section has no flexural
                # strength: it cannot carry the axial load.
                raise ValueError(f"Column gravity axial estimate {axial_kip:.1f} kip is outside the nominal "
                                 f"P-M surface [{low:.1f}, {high:.1f}] kip (0.80 P0 cap, ACI 318-19 22.4.2.1); "
                                 "the section cannot carry it and the hinge cannot be calibrated.")
            capacity = column_moment_at_axial(axial_kip, diagram)
            my = mz = capacity
        else:
            my, mz = sp.column_nominal_moment_y(), sp.column_nominal_moment_z()
        props = {
            "area": sp.rect_area(sp.B_COL, sp.H_COL),
            "e": sp.concrete_ec_ksi(sp.FC_COL_KSI),
            "g": sp.concrete_shear_modulus_ksi(sp.concrete_ec_ksi(sp.FC_COL_KSI)),
            "j": modifier * sp.approx_rect_j(sp.B_COL, sp.H_COL),
            "iy": modifier * sp.rect_iy(sp.B_COL, sp.H_COL),
            "iz": modifier * sp.rect_iz(sp.B_COL, sp.H_COL),
            "my": my,
            "mz": mz,
            "theta_y": sp.IMK_COLUMN_THETA_Y,
            "stiffness_modifier": modifier,
        }
        if _response_stiffness_active():
            _apply_response_column_stiffness(props, axial_kip, sp.B_COL, sp.H_COL, sp.FC_COL_KSI)
        return props

    axis, position = family if family is not None else (member_type[-1] if member_type in ("beam_x", "beam_y") else "x", "interior")
    section = sp.beam_flexural_section(axis, position)
    iy, iy_basis = _beam_vertical_inertia(section["iy_in4"], section["basis"], sp.B_BEAM, sp.H_BEAM, modifier)
    return {
        "area": sp.rect_area(sp.B_BEAM, sp.H_BEAM),
        "e": sp.concrete_ec_ksi(sp.FC_BEAM_KSI),
        "g": sp.concrete_shear_modulus_ksi(sp.concrete_ec_ksi(sp.FC_BEAM_KSI)),
        "j": modifier * sp.approx_rect_j(sp.B_BEAM, sp.H_BEAM),
        "iy": iy,
        "iz": modifier * sp.rect_iz(sp.B_BEAM, sp.H_BEAM),
        "iy_basis": iy_basis,
        "flange_width_in": section["flange_width_in"],
        "family": f"{axis}_{position}",
        "my": sp.beam_nominal_moment_y(),
        "mz": sp.beam_nominal_moment_z(),
        "theta_y": sp.IMK_BEAM_THETA_Y,
        "stiffness_modifier": spring_mapping.RESPONSE_BEAM_WEB_FRACTION if _response_stiffness_active() else modifier,
    }


def _beam_candidate_active():
    """Whether the configured member spring calibration is the beam candidate of 2026-11-26 (never raises)."""
    return spring_mapping.active_calibration() == spring_mapping.BEAM_CANDIDATE


def _response_stiffness_active():
    """Whether the hinge member model takes the member stiffness decided on 2026-12-07 (never raises)."""
    return spring_mapping.active_calibration() in spring_mapping.RESPONSE_CALIBRATIONS


def _apply_response_column_stiffness(props, axial_kip, b_in, h_in, fc_ksi):
    """The column stiffness of the 2026-12-07 decision on a column's hinge properties, in place: both bending axes take
    the fraction of Ig its gravity axial ratio gives. Torsion, the axial area and the strengths are not changed."""
    ratio = axial_kip / (b_in * h_in * fc_ksi)
    fraction = spring_mapping.response_column_fraction(ratio)
    props.update(iy=fraction * sp.rect_iy(b_in, h_in), iz=fraction * sp.rect_iz(b_in, h_in), stiffness_modifier=fraction,
                 iy_basis=(f"{fraction:.4g} Ig at gravity axial ratio {ratio:.4g}, hinge member model only "
                           f"({spring_mapping.active_calibration()})"))


def _beam_vertical_inertia(gross_iy, basis, b_in, h_in, modifier):
    """(effective Iy, basis) of a beam's vertical bending in the hinge member model.

    The frozen calibration and the replay use the configured modifier on the frame's gross section (the T/L section
    with a slab). The beam candidate and the member stiffness decided on 2026-12-07 use 0.30 Ig of the rectangular web:
    the secant stiffness to yield of the beam component study (2026-11-26), for the hinge member model only; the design's
    elastic model is not changed."""
    if _beam_candidate_active() or _response_stiffness_active():
        fraction = (spring_mapping.CANDIDATE_BEAM_STIFFNESS_FRACTION if _beam_candidate_active()
                    else spring_mapping.RESPONSE_BEAM_WEB_FRACTION)
        return (fraction * sp.rect_iy(b_in, h_in),
                f"{fraction:g} Ig of the rectangular web, hinge member model only ({spring_mapping.active_calibration()})")
    return modifier * gross_iy, basis


def _apply_beam_candidate(props, fc_ksi, b_in, h_in, family):
    """The beam candidate's strength rules on a beam's hinge properties (vertical bending), in place.

    Hogging: the yield moment is unchanged and the peak ratio is Haselton Eq. 3.17 at zero axial load. Sagging without
    a compression flange: the same. Sagging with a slab flange in compression: the yield moment becomes the steel
    couple (Design.SMRF_Beam_Slab_Strength.sagging_steel_couple), not below CANDIDATE_SAGGING_YIELD_FLOOR of the
    section-function sagging strength, and the peak is the Eq. 3.17 ratio times the section-function sagging strength,
    which the props carried until now. ``family`` is the beam's composite_beam_strengths record, None without a slab
    in the model. After this call ``my_sagging*`` are the installed yield moments and ``my_sagging_section*`` the
    section-function strengths.
    """
    from Design.SMRF_Beam_Slab_Strength import sagging_steel_couple
    ratio = spring_mapping.haselton_peak_ratio(0.0, fc_ksi)
    floor_fraction = spring_mapping.CANDIDATE_SAGGING_YIELD_FLOOR
    flange = family is not None and family["effective_flange_width_in"] > b_in
    record = {"peak_ratio_eq_3_17": ratio, "fc_ksi": fc_ksi, "compression_flange_in_sagging": bool(flange),
              "sagging_yield_floor_fraction": floor_fraction, "ends": {}}
    installed = {}
    for end in ("i", "j"):
        section = props.get(f"my_sagging_{end}", props.get("my_sagging", props["my"]))
        couple = None
        if flange:
            # An exterior end whose slab bars are not developed carries the undeveloped sagging strength.
            undeveloped = (section == family["mn_undeveloped_positive_kip_in"]
                           and family["mn_undeveloped_positive_kip_in"] != family["mn_positive_kip_in"])
            couple = sagging_steel_couple(family, h_in, sp.FY_KSI, slab_developed=not undeveloped)
        use_couple = couple is not None and couple["moment_kip_in"] < section
        floored = use_couple and couple["moment_kip_in"] < floor_fraction * section
        if floored:
            # Below the tested range of the rule (owner decision 2026-11-26): the bound, not the couple.
            installed[end], rule = floor_fraction * section, "floor of the tested range"
        elif use_couple:
            installed[end], rule = couple["moment_kip_in"], "steel couple"
        else:
            installed[end], rule = section, "section-function strength"
        props[f"my_sagging_section_{end}"] = section
        props[f"my_sagging_{end}"] = installed[end]
        props[f"fmax_sagging_{end}"] = ratio * section / installed[end]
        props[f"fmax_hogging_{end}"] = ratio
        record["ends"][end] = {"sagging_rule": rule,
                               "sagging_yield_kip_in": installed[end], "sagging_section_function_kip_in": section,
                               "sagging_peak_over_yield": props[f"fmax_sagging_{end}"],
                               "hogging_peak_over_yield": ratio, "steel_couple": couple}
    props["my_sagging_section"] = props.get("my_sagging", props["my"])
    if flange:
        props["my_sagging"] = max(installed.values())
    props["web_iy_gross_in4"] = sp.rect_iy(b_in, h_in)
    props["depth_in"] = h_in
    props["beam_candidate"] = record


def _resolved_member_properties(member, axial_kip=0.0):
    """The same properties for one resolved member of a grouped design: its own section, concrete,
    cage and, for a beam, the T/L flange of its line from its actual end columns and neighbouring webs.

    Returns (props, strength_basis); the beam's two signs and two ends are already in ``props``.
    """
    from Model import Member_Properties as mp
    design = member.design
    section = mp.elastic_section(member)
    modifier = section["stiffness_modifier"]
    props = {"area": section["area"], "e": section["e"], "g": section["g"], "j": modifier * section["j"],
             "iy": modifier * section["iy"], "iz": modifier * section["iz"], "stiffness_modifier": modifier,
             "group_id": member.group_id}
    if member.is_column:
        if getattr(sp, "IMK_USE_CALIBRATED_BACKBONE", True):
            diagram = mp.column_pm_diagram(design)
            low, high = column_axial_domain(diagram)
            if not low <= axial_kip <= high:
                raise ValueError(f"Column {member.member_tag} ({member.group_id}): gravity axial estimate {axial_kip:.1f} kip "
                                 f"is outside the nominal P-M surface [{low:.1f}, {high:.1f}] kip (0.80 P0 cap, ACI 318-19 "
                                 "22.4.2.1); the section cannot carry it and the hinge cannot be calibrated.")
            my = mz = column_moment_at_axial(axial_kip, diagram)
        else:
            my, mz = mp.rc_nominal_moment_kip_in(design, "y"), mp.rc_nominal_moment_kip_in(design, "z")
        props.update(my=my, mz=mz, theta_y=sp.IMK_COLUMN_THETA_Y)
        if _response_stiffness_active():
            _apply_response_column_stiffness(props, axial_kip, design.b_in, design.h_in, design.fc_ksi)
        return props, None
    flexural = section["flexural_section"]
    strengths = mp.beam_strengths(member)
    basis = {**strengths["basis"], "bar_rows": strengths.get("bar_rows")}
    hogging, sagging = strengths["hogging"], strengths["sagging"]
    props.update(iy_basis=flexural["basis"], flange_width_in=flexural["flange_width_in"],
                 family=f"{mp.beam_axis(member)}_{member.location_class}",
                 mz=mp.rc_nominal_moment_kip_in(design, "z"), theta_y=sp.IMK_BEAM_THETA_Y,
                 my_hogging=hogging, my_sagging=sagging, my=max(hogging, sagging),
                 my_hogging_i=basis.get("hogging_i_kip_in", hogging), my_hogging_j=basis.get("hogging_j_kip_in", hogging),
                 my_sagging_i=basis.get("sagging_i_kip_in", sagging), my_sagging_j=basis.get("sagging_j_kip_in", sagging))
    if _beam_candidate_active():
        props["iy"], props["iy_basis"] = _beam_vertical_inertia(section["iy"], flexural["basis"], design.b_in,
                                                                design.h_in, modifier)
        _apply_beam_candidate(props, design.fc_ksi, design.b_in, design.h_in, strengths.get("family"))
    elif _response_stiffness_active():
        props["iy"], props["iy_basis"] = _beam_vertical_inertia(section["iy"], flexural["basis"], design.b_in,
                                                                design.h_in, modifier)
        props["stiffness_modifier"] = spring_mapping.RESPONSE_BEAM_WEB_FRACTION
    return props, basis


def _resolved_frame_member(ele_tag, member_type, joint_i, joint_j):
    """The grouped design's member for a physical frame element; a tag that is not that member is refused."""
    member = mg.resolve(ele_tag)
    if (member.member_type, member.node_i, member.node_j) != (member_type, int(joint_i), int(joint_j)):
        raise mg.GroupedStateError(
            f"Element {ele_tag} is being built as a {member_type} between joints {joint_i} and {joint_j}, but the grouped "
            f"design holds a {member.member_type} between {member.node_i} and {member.node_j} under that tag.")
    return member


def imk_member_properties(member_type):
    return _member_properties(member_type).copy()


def _elastic_rotational_stiffness(e_mod, inertia, length):
    return 6.0 * e_mod * inertia / length


def _hinge_yield_data(props, rot_dir):
    if rot_dir in (5, "rot_y"):
        return props["my"], props["iy"]

    if rot_dir in (6, "rot_z"):
        return props["mz"], props["iz"]

    raise ValueError(f"Unknown IMK hinge rotation direction: {rot_dir}")


def imk_hinge_stiffness_components(member_type, rot_dir, length, *, props=None, family=None, axial_kip=0.0):
    """Spring stiffness for a member; pass the member's own ``props`` (or its
    family/axial load) so an edge beam's spring uses its line's I and a
    column's its axial state, the same properties its elastic element gets."""
    props = props if props is not None else _member_properties(member_type, axial_kip=axial_kip, family=family)
    yield_moment, inertia = _hinge_yield_data(props, rot_dir)

    if props["theta_y"] <= 0.0:
        raise ValueError(f"IMK theta_y must be positive for {member_type} {rot_dir}.")

    yield_based_stiffness = yield_moment / props["theta_y"]
    member_based_stiffness = (
        sp.IMK_HINGE_STIFFNESS_FACTOR
        * _elastic_rotational_stiffness(props["e"], inertia, length)
    )

    mode = getattr(sp, "IMK_HINGE_STIFFNESS_MODE", "yield_rotation")

    if mode == "yield_rotation":
        selected_stiffness = yield_based_stiffness
    elif mode == "member_stiffness_factor":
        selected_stiffness = member_based_stiffness
    elif mode == "max":
        selected_stiffness = max(yield_based_stiffness, member_based_stiffness)
    else:
        raise ValueError(
            "Unknown IMK_HINGE_STIFFNESS_MODE "
            f"{mode!r}; use 'yield_rotation', 'member_stiffness_factor', or 'max'."
        )

    return {
        "mode": mode,
        "yield_moment": yield_moment,
        "target_theta_y": props["theta_y"],
        "yield_based_stiffness": yield_based_stiffness,
        "member_based_stiffness": member_based_stiffness,
        "selected_stiffness": selected_stiffness,
        "actual_theta_y": yield_moment / selected_stiffness,
    }


def imk_hinge_stiffness(member_type, rot_dir, length, *, props=None, family=None, axial_kip=0.0):
    return imk_hinge_stiffness_components(
        member_type, rot_dir, length, props=props, family=family, axial_kip=axial_kip,
    )["selected_stiffness"]


def installed_spring_points(ele_tag, end, axis):
    """Native and member-reference rotations of one INSTALLED spring (Model/IMK_Spring_Mapping.spring_points), per
    native input sign; None for a released end or a member without hinges."""
    entry = hinge_backbone(ele_tag)
    if entry is None:
        return None
    material = ((entry.get("installed_materials") or {}).get(end) or {}).get(axis)
    return spring_mapping.spring_points(material)


def imk_hinge_thresholds(member_type, rot_dir, length, *, props=None, family=None, axial_kip=0.0):
    """Legacy member-level thresholds from the GLOBAL IMK_THETA_P/U constants (not the calibrated backbone).

    Kept for the legacy replay only. Under the frozen calibration the capping and cutoff rotations are per end, axis
    and sign of the installed material; read them with installed_spring_points.
    """
    if spring_mapping.uses_half_member():
        raise ValueError(f"imk_hinge_thresholds reads the global IMK_THETA_* constants; under {spring_mapping.active_calibration()} "
                         "read the installed spring with Model.IMK_Hinges.installed_spring_points(ele_tag, end, axis)")
    components = imk_hinge_stiffness_components(member_type, rot_dir, length, props=props, family=family,
                                                axial_kip=axial_kip)
    theta_y = components["actual_theta_y"]
    theta_p = max(sp.IMK_THETA_P_POS, sp.IMK_THETA_P_NEG)

    return {
        "theta_y": theta_y,
        "target_theta_y": components["target_theta_y"],
        "theta_cap": theta_y + theta_p,
        "theta_u": max(sp.IMK_THETA_U_POS, sp.IMK_THETA_U_NEG),
        "stiffness_mode": components["mode"],
        "selected_stiffness": components["selected_stiffness"],
    }


def imk_elastic_inertia_factor():
    """(n+1)/n stiffness correction for the elastic segment between springs.

    With a rotational spring of stiffness Ke = n * (6EI/L) at each end, the
    elastic element between them uses I * (n+1)/n (Ibarra & Krawinkler 2005;
    Zareian & Medina 2010) so the spring-element-spring assembly comes close
    to the member stiffness. It is not exact: in double curvature each end of
    the element is 3 EIe/Ls = (n+1)/n K0 in series with n K0, which assembles
    to n(n+1)/(n^2 + n + 1) K0 = 420/421 K0 for n = 20 (0.2375 % soft); an
    exact split would need a spring of (n+1) K0 instead. The frozen V2
    calibration (Model/IMK_Spring_Mapping) retains this split as approved and
    states the 420/421; it is not silently corrected here.

    Only the member-stiffness calibration carries this correction. The
    yield-rotation mode sets Ke from My/theta_y, which is not referenced to
    6EI/L, so no correction applies.
    """
    mode = getattr(sp, "IMK_HINGE_STIFFNESS_MODE", "yield_rotation")
    if mode != "member_stiffness_factor":
        return 1.0

    n = float(sp.IMK_HINGE_STIFFNESS_FACTOR)
    if n <= 0.0:
        raise ValueError("IMK_HINGE_STIFFNESS_FACTOR must be positive.")
    return (n + 1.0) / n


def _orientation(member_type):
    if member_type == "column":
        return (0.0, 0.0, 1.0, 1.0, 0.0, 0.0), (1, 2, 3, 6)

    if member_type == "beam_x":
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1, 2, 3, 4)

    if member_type == "beam_y":
        return (0.0, 1.0, 0.0, -1.0, 0.0, 0.0), (1, 2, 3, 5)

    raise ValueError(f"Unknown member_type: {member_type}")


def _deformation_scope(indicator, owner):
    """What a member-end spring's rotation contains. Bar slip is owned per member end (Model/Deformation_Ownership):
    the backbone built for the end carries the owner and Haselton's a_sl. No end has been given a calibrated
    interface, so the decomposition is the legacy included scope unless a diagnostic registered one in-process."""
    if indicator == 0.0 and owner == "face_interface":
        return ("member_end_spring; flexure only; bar slip owned by a registered face interface; "
                "decomposition_not_certified")
    if indicator == 0.0:
        return ("member_end_spring; flexure only; bar slip removed without an owner "
                "(legacy 2026-09-27 state, diagnostic reproduction only)")
    return ("member_end_spring; flexure and bar slip inside the member hinge (legacy included scope); "
            "slip_partition_not_validated")


def _define_imk_peak_material(mat_tag, elastic_stiffness, yield_moment, backbone=None,
                              yield_moment_negative=None, *, energy_calibration=None,
                              reverse_physical=False, physical_directions=("section_positive", "section_negative"),
                              verification_only=False, spring_context=None, anchored=False, canonical=False, axis=None,
                              reference=None):
    """Install a member material with its explicit, modern OpenSees signature.

    The historical function name is retained for callers. Only Bilin and
    PeakOriented are member options; a joint Pinching spring requires its own
    topology and calibration. Legacy calls pass Lamda unchanged. The corrected
    path derives every Lamda from an explicit reviewed reference energy; the
    canonical baseline (``canonical``) and the min-yield anchor (``anchored``)
    derive it from the spring's own PHYSICAL branches, passed as
    (yield_moment, yield_moment_negative) with ``reverse_physical`` placing them.
    ``axis`` ("y" or "z") selects that spring's Eq. 3.20 deterioration when the
    backbone carries one per axis (s/d of the spring's own bending depth).

    Under the frozen V2 calibration (Model/IMK_Spring_Mapping, the default since 2026-10-29) a member-end spring
    on the canonical physical orientation is installed through that module: the backbone's member intervals are
    converted once to native dp/dpc on the spring's half-member reference and its S/C energy is the member-reference
    rule. ``reference`` carries the member's length, its section 6 EI0/L and the elastic element's inertia factor,
    which the conversion checks against the spring stiffness.
    """
    material_type = sp.IMK_MATERIAL_TYPE
    if material_type not in ("IMKBilin", "IMKPeakOriented"):
        raise ValueError("Member flexure requires IMKBilin or IMKPeakOriented; calibrate joint IMKPinching separately")
    if yield_moment_negative is None:
        yield_moment_negative = yield_moment
    # The half-member calibrations: the frozen V2 one, or the beam candidate of 2026-11-26 (same conversion; a beam's
    # vertical-bending spring brings its own peak ratios and energy stiffness in reference["beam_rules"]).
    frozen = spring_mapping.uses_half_member()
    calibration = spring_mapping.active_calibration()

    def rotation(sign, key):
        # Per-sign value, else the backbone's symmetric value, else the
        # global constant (a deterioration-only backbone carries no rotations).
        default = getattr(sp, f"IMK_{key.upper()}_{sign}")
        if backbone:
            return backbone.get(f"{key}_{sign.lower()}", backbone.get(key, default))
        return default

    def branch(sign, strength):
        return RotationalBackbone(rotation(sign, "theta_p"), rotation(sign, "theta_pc"), rotation(sign, "theta_u"),
                                  strength, getattr(sp, f"IMK_FMAXFY_{sign}"), getattr(sp, f"IMK_FRESFY_{sign}"))

    if frozen:
        # Mixed policies are refused, not reconciled: the frozen calibration is the canonical orientation with its
        # own energies, a Haselton backbone and the half-member conversion, nothing else.
        spring_mapping.require_configuration()
        if not canonical or anchored or energy_calibration is not None or verification_only:
            raise ValueError(f"{calibration} installs canonical-orientation member springs only "
                             f"({spring_mapping._context_label(spring_context)})")
        if not backbone or backbone.get("source") != "haselton_2008" \
                or backbone.get("member_spring_calibration") != calibration:
            raise ValueError(f"{spring_mapping._context_label(spring_context)}: {calibration} requires the "
                             "member's Haselton backbone built under the same calibration")
        by_axis = backbone.get("deterioration_by_axis") or {}
        if axis not in by_axis:
            raise ValueError(f"{spring_mapping._context_label(spring_context)}: no Eq. 3.20 lambda for spring axis {axis!r}")
        beam_rules = (reference or {}).get("beam_rules")

        def member_branch(sign, strength, direction):
            fmax = beam_rules["fmax_fy"][direction] if beam_rules is not None else getattr(sp, f"IMK_FMAXFY_{sign}")
            return spring_mapping.MemberBranch(direction, strength, rotation(sign, "theta_p"),
                                               rotation(sign, "theta_pc"), rotation(sign, "theta_u"),
                                               fmax, getattr(sp, f"IMK_FRESFY_{sign}"))
        indicator = backbone.get("bond_slip_indicator", bond_slip_indicator())
        owner = backbone.get("slip_owner", "member_hinge")
        provenance = {"backbone_source": backbone["source"],
                      "deterioration_source": backbone.get("deterioration_source"),
                      "deformation_scope": _deformation_scope(indicator, owner),
                      "bond_slip_indicator": indicator, "slip_owner": owner,
                      "end_location": backbone.get("end_location"),
                      "deterioration": {**{key: backbone[key] for key in backbone if key.startswith("deterioration_")},
                                        "spring_axis": axis,
                                        "lambda_haselton_dimensionless": by_axis[axis]["lambda_haselton_dimensionless"]},
                      "regression_guards": backbone.get("regression_guards"),
                      "legacy_cutoff_padding_rad": backbone.get("legacy_cutoff_padding_rad")}
        if backbone.get("theta_p_longitudinal_steel") is not None:
            provenance["theta_p_longitudinal_steel"] = backbone["theta_p_longitudinal_steel"]
        if spring_context is not None:
            provenance["spring_context"] = spring_context
        reference = reference or {}
        return spring_mapping.define_frozen_member_imk(
            material_type, mat_tag, elastic_stiffness,
            member_branch("POS", yield_moment, physical_directions[0]),
            member_branch("NEG", yield_moment_negative, physical_directions[1]),
            lambda_haselton=by_axis[axis]["lambda_haselton_dimensionless"],
            c_s=sp.IMK_C_S, c_c=sp.IMK_C_C, c_a=sp.IMK_C_A, c_k=sp.IMK_C_K, d_pos=sp.IMK_D_POS, d_neg=sp.IMK_D_NEG,
            reverse=reverse_physical, physical_directions=physical_directions, provenance=provenance,
            context=spring_context, length_in=reference.get("length_in"),
            k0_from_section=reference.get("k0_from_section"), element_factor=reference.get("element_factor"),
            calibration=calibration, beam_rules=beam_rules)

    # Deterioration capacities: the member backbone carries them when
    # IMK_DETERIORATION_MODE translated Haselton's lambda into the OpenSees
    # convention (Lamda = lambda * theta_y,member, S and C only; A and K
    # suppressed by a large finite capacity); otherwise the IMK_LAMBDA_*
    # constants are passed unchanged. Either way Lamda is a command-level
    # value here (E_ref = Lamda * My), never multiplied by a rotation again.
    modes = active_energy_modes(material_type)
    by_axis = (backbone or {}).get("deterioration_by_axis")
    if by_axis is not None and axis is not None:
        by_mode = by_axis[axis]["lambda_opensees_by_mode_rad"]       # this spring's own s/d (Eq. 3.20)
    else:
        by_mode = (backbone or {}).get("lambda_opensees_by_mode_rad")
    if by_mode is None and (backbone or {}).get("lambda_opensees_rad") is not None:
        # One translated value for every mode (the desktop's uniform form).
        by_mode = {mode: backbone["lambda_opensees_rad"] for mode in modes}
    if by_mode is not None:
        lamda = {mode: by_mode[mode] for mode in modes}
        deterioration_source = backbone.get("deterioration_source", "backbone_uniform_lambda")
        calibration_id = deterioration_source + "_v1"
    else:
        lamda = {mode: getattr(sp, f"IMK_LAMBDA_{mode}") for mode in modes}
        deterioration_source = (backbone or {}).get("deterioration_source", "direct_opensees")
        calibration_id = sp.IMK_CYCLIC_CALIBRATION_ID
    cyclic = CyclicParameters(
        lamda_s=lamda["S"], lamda_c=lamda["C"], lamda_k=lamda["K"],
        c_s=sp.IMK_C_S, c_c=sp.IMK_C_C, c_k=sp.IMK_C_K, d_pos=sp.IMK_D_POS, d_neg=sp.IMK_D_NEG,
        lamda_a=lamda.get("A"), c_a=sp.IMK_C_A if "A" in modes else None,
        energy_convention=sp.IMK_ENERGY_CONVENTION,
    )
    indicator = (backbone or {}).get("bond_slip_indicator", bond_slip_indicator())
    owner = (backbone or {}).get("slip_owner", "member_hinge")
    provenance = {"calibration_id": calibration_id,
                    "status": sp.IMK_CYCLIC_CALIBRATION_STATUS,
                    "deterioration_source": deterioration_source,
                    "backbone_source": (backbone or {}).get("source", "fixed"),
                    "deformation_scope": _deformation_scope(indicator, owner),
                    "bond_slip_indicator": indicator,
                    "slip_owner": owner,
                    "end_location": (backbone or {}).get("end_location")}
    if by_mode is not None:
        provenance["deterioration"] = {key: backbone[key] for key in backbone
                                       if key.startswith("deterioration_") or key.startswith("lambda_")
                                       or key == "energy_reference_member_theta_y_rad"}
        if axis is not None:
            provenance["deterioration"]["spring_axis"] = axis
    if (backbone or {}).get("theta_p_longitudinal_steel") is not None:
        provenance["theta_p_longitudinal_steel"] = backbone["theta_p_longitudinal_steel"]
    if spring_context is not None:
        provenance["spring_context"] = spring_context
    args = (material_type, mat_tag, elastic_stiffness, branch("POS", yield_moment),
            branch("NEG", yield_moment_negative), cyclic)
    if energy_calibration is not None:
        return define_mapped_rotational_imk(*args, calibration=energy_calibration,
            reverse=reverse_physical, physical_directions=physical_directions,
            provenance=provenance, verification_only=verification_only)
    if canonical:
        # The strengths passed are the PHYSICAL branches, the canonical one first.
        return define_canonical_rotational_imk(*args, reverse=reverse_physical,
            physical_directions=physical_directions, provenance=provenance)
    if anchored:
        # The strengths passed are the PHYSICAL branches; the adapter places them on the input coordinates.
        return define_anchored_rotational_imk(*args, reverse=reverse_physical,
            physical_directions=physical_directions, provenance=provenance)
    provenance["energy_mapping_status"] = "legacy_unmapped"
    return define_rotational_imk(*args, provenance=provenance)


def _create_hinge_node(source_node, hinge_node):
    ops.node(hinge_node, *ops.nodeCoord(source_node))


# The lateral design models that release the interior (gravity) beams (Structure_Parameters.LATERAL_DESIGN_MODELS).
RELEASED_BEAM_MODELS = ("perimeter_sfrs", "perimeter_leaning")


def gravity_beam_released(ele_tag, member_type):
    """Whether this beam's ends are released in the current model: a perimeter design model ("perimeter_sfrs" or
    "perimeter_leaning") and an interior (gravity) beam (Model.Member_Groups.member_system). Columns are released only
    under "perimeter_leaning" (gravity_column_leaning)."""
    if member_type not in ("beam_x", "beam_y") or getattr(sp, "LATERAL_DESIGN_MODEL", "all_frames") not in RELEASED_BEAM_MODELS:
        return False
    kind, _story, i, j = mg.member_position(ele_tag)
    if kind != member_type:
        raise mg.GroupedStateError(f"Element {ele_tag} is built as a {member_type} but its tag is a {kind}.")
    return mg.member_system(member_type, i, j, sp.NUM_BAY_X, sp.NUM_BAY_Y, mg.active_layout()) == mg.SYSTEM_GRAVITY


def gravity_column_leaning(ele_tag, member_type):
    """Whether this column is a leaning column of the current model: the perimeter-leaning design model (2026-11-14)
    and a column of no seismic force-resisting frame in either direction (Model.Member_Groups.member_system). A column
    of a perimeter frame keeps its bending stiffness about both axes: it is a designated member, designed for the
    actions it attracts in either direction."""
    if member_type != "column" or getattr(sp, "LATERAL_DESIGN_MODEL", "all_frames") != "perimeter_leaning":
        return False
    kind, _story, i, j = mg.member_position(ele_tag)
    if kind != member_type:
        raise mg.GroupedStateError(f"Element {ele_tag} is built as a {member_type} but its tag is a {kind}.")
    return mg.member_system(member_type, i, j, sp.NUM_BAY_X, sp.NUM_BAY_Y, mg.active_layout()) == mg.SYSTEM_GRAVITY


def _create_released_end_hinge(ele_tag, end_id, retained_node, hinge_node, member_type, props, length):
    """A pinned beam end for the perimeter-SFRS design model: the two bending rotations of the end carry an elastic
    spring of GRAVITY_BEAM_RELEASE_STIFFNESS_RATIO times the member hinge stiffness (a numerical pin); the other
    degrees of freedom stay tied as for a hinge. No design moment is read from such an end."""
    orient, tied_dofs = _orientation(member_type)
    ops.equalDOF(retained_node, hinge_node, *tied_dofs)
    ratio = float(getattr(sp, "GRAVITY_BEAM_RELEASE_STIFFNESS_RATIO", 1.0e-6))
    materials = {}
    for direction, axis in ((5, "y"), (6, "z")):
        tag = imk_material_tag(ele_tag, end_id, direction)
        ke = imk_hinge_stiffness(member_type, f"rot_{axis}", length, props=props)
        ops.uniaxialMaterial("Elastic", tag, ratio * ke)
        materials[axis] = {"material_type": "Elastic", "material_tag": tag, "released": True,
                           "elastic_stiffness_kip_in_per_rad": ratio * ke, "release_stiffness_ratio": ratio,
                           "basis": "perimeter-SFRS design model: interior beam end released in bending (LATERAL_DESIGN_MODEL)"}
    ops.element("zeroLength", hinge_element_tag(ele_tag, end_id), retained_node, hinge_node,
                "-mat", imk_material_tag(ele_tag, end_id, 5), imk_material_tag(ele_tag, end_id, 6), "-dir", 5, 6, "-orient", *orient)
    return materials


def _create_end_hinge(
    ele_tag, end_id, retained_node, hinge_node, member_type, props, length, backbone=None,
    *, energy_profiles=None, reverse_physical=False, verification_only=False, anchored=False, released=False,
    canonical=False
):
    if released:
        return _create_released_end_hinge(ele_tag, end_id, retained_node, hinge_node, member_type, props, length)
    orient, tied_dofs = _orientation(member_type)
    ops.equalDOF(retained_node, hinge_node, *tied_dofs)

    mat_y = imk_material_tag(ele_tag, end_id, 5)
    mat_z = imk_material_tag(ele_tag, end_id, 6)
    ke_y = imk_hinge_stiffness(member_type, "rot_y", length, props=props)
    ke_z = imk_hinge_stiffness(member_type, "rot_z", length, props=props)
    global_axes = {"column": ((1, 0, 0), (0, 1, 0)),
                   "beam_x": ((0, 1, 0), (0, 0, 1)),
                   "beam_y": ((-1, 0, 0), (0, 0, 1))}[member_type]
    contexts = [{"physical_member_tag": int(ele_tag), "end": "i" if end_id == 1 else "j",
                 "member_type": member_type, "spring_local_direction": direction,
                 "global_rotation_axis": vector, "zero_length_orientation": orient,
                 "retained_joint_node": int(retained_node), "member_hinge_node": int(hinge_node),
                 "rotation_definition": "hinge-node rotation minus retained-joint rotation projected on spring axis",
                 "tied_global_dofs": tied_dofs}
                for direction, vector in zip((5, 6), global_axes)]

    # Beam hinges are asymmetric. Measured on the zeroLength springs; hogging is POSITIVE spring
    # deformation at end i and NEGATIVE at end j, for beam_x and beam_y alike.
    # Both strengths can differ between the ends. At an exterior end whose
    # slab bars are not developed at the perimeter the hinge yields without
    # them in either sign (beam_yield_moments).
    hogging = props.get("my_hogging_i" if end_id == 1 else "my_hogging_j", props.get("my_hogging", props["my"]))
    sagging = props.get("my_sagging_i" if end_id == 1 else "my_sagging_j", props.get("my_sagging", props["my"]))
    if end_id == 1:
        positive, negative = hogging, sagging
    else:
        positive, negative = sagging, hogging
    # The physical directions, the canonical one first: hogging for a beam's vertical bending (the positive
    # input at the start end i of a canonically connected member), the section's positive direction otherwise.
    directions_y = (("hogging", "sagging") if member_type.startswith("beam")
                    else ("section_positive_y", "section_negative_y"))
    # The half-member reference each spring is calibrated on (frozen calibration): the member's centerline length,
    # its section's own 6 EI0/L about the spring axis and the inertia factor its elastic element receives.
    references = {axis: {"length_in": length, "element_factor": imk_elastic_inertia_factor(),
                         "k0_from_section": _elastic_rotational_stiffness(props["e"], props[inertia], length)}
                  for axis, inertia in (("y", "iy"), ("z", "iz"))}
    rules = props.get("beam_candidate")
    if rules is not None:
        # Beam candidate (2026-11-26): this end's peak ratios and the energy stiffness of a beam's vertical bending.
        end = "i" if end_id == 1 else "j"
        references["y"]["beam_rules"] = {
            "fmax_fy": {"hogging": props[f"fmax_hogging_{end}"], "sagging": props[f"fmax_sagging_{end}"]},
            "energy_stiffness": spring_mapping.candidate_energy_stiffness(
                props["e"], props["web_iy_gross_in4"], length, props["depth_in"]),
            "record": {"applied": True, "peak_ratio_eq_3_17": rules["peak_ratio_eq_3_17"], "fc_ksi": rules["fc_ksi"],
                       "compression_flange_in_sagging": rules["compression_flange_in_sagging"],
                       "sagging_yield_floor_fraction": rules["sagging_yield_floor_fraction"],
                       "beam_vertical_stiffness": props.get("iy_basis"), "end": rules["ends"][end]}}
    if energy_profiles is None and (anchored or canonical):
        material_y = _define_imk_peak_material(mat_y, ke_y, hogging, backbone, sagging, anchored=anchored,
            canonical=canonical, reverse_physical=reverse_physical, physical_directions=directions_y,
            spring_context=contexts[0], axis="y", reference=references["y"])
        material_z = _define_imk_peak_material(mat_z, ke_z, props["mz"], backbone, anchored=anchored, canonical=canonical,
            reverse_physical=reverse_physical, physical_directions=("section_positive_z", "section_negative_z"),
            spring_context=contexts[1], axis="z", reference=references["z"])
    elif energy_profiles is None:
        material_y = _define_imk_peak_material(mat_y, ke_y, positive, backbone, negative, spring_context=contexts[0],
                                               axis="y")
        material_z = _define_imk_peak_material(mat_z, ke_z, props["mz"], backbone, spring_context=contexts[1], axis="z")
    else:
        material_y = _define_imk_peak_material(mat_y, ke_y, hogging, backbone, sagging,
            energy_calibration=energy_profiles["y"], reverse_physical=reverse_physical,
            physical_directions=directions_y, verification_only=verification_only, spring_context=contexts[0], axis="y")
        material_z = _define_imk_peak_material(mat_z, ke_z, props["mz"], backbone,
            energy_calibration=energy_profiles["z"], reverse_physical=reverse_physical,
            physical_directions=("section_positive_z", "section_negative_z"),
            verification_only=verification_only, spring_context=contexts[1], axis="z")

    ops.element(
        "zeroLength",
        hinge_element_tag(ele_tag, end_id),
        retained_node,
        hinge_node,
        "-mat",
        mat_y,
        mat_z,
        "-dir",
        5,
        6,
        "-orient",
        *orient,
    )
    return {"y": material_y, "z": material_z}


def _member_energy_profiles(ele_tag, verification_profiles=None):
    mode = getattr(sp, "IMK_ENERGY_MAPPING_MODE", "legacy_unmapped")
    if verification_profiles is not None:
        if mode != MAPPING_VERSION:
            raise ValueError("Synthetic member fixtures require explicit corrected mapping mode")
        profiles = verification_profiles
    elif mode == "legacy_unmapped" or mode in DERIVED_ENERGY_MODES:
        return None                      # none reads a supplied profile; the derived modes work per spring
    elif mode == MAPPING_VERSION:
        profiles = sp.IMK_MEMBER_ENERGY_CALIBRATIONS.get(str(ele_tag))
    else:
        raise ValueError(f"Unknown IMK energy mapping mode: {mode}")
    if not isinstance(profiles, dict) or set(profiles) != {"i", "j"}:
        raise ValueError(f"Member {ele_tag} requires explicit energy profiles for ends i and j")
    validated = {}
    for end in ("i", "j"):
        if not isinstance(profiles[end], dict) or set(profiles[end]) != {"y", "z"}:
            raise ValueError(f"Member {ele_tag}/{end} requires energy profiles for axes y and z")
        validated[end] = {axis: validate_energy_calibration(profiles[end][axis], sp.IMK_MATERIAL_TYPE,
                           verification_only=verification_profiles is not None) for axis in ("y", "z")}
    return validated


def _beam_bar_rows(member_type, strength_basis, family):
    """The bar rows a beam's yield moments were computed on ({"top": {"centroid_in"}, "bottom": {...}}), for the
    effective depths of Haselton's Eq. 3.10 and 3.20: a grouped member's own rows (Model/Member_Properties
    .beam_strengths), the uniform beam's rows for its line's axis (beam_yield_moments). None for a column, and for a
    beam without a slab (one symmetric layer at the first-layer offset, which the calibration then states)."""
    if member_type not in ("beam_x", "beam_y") or sp.SLAB_THICKNESS_IN is None:
        return None
    if strength_basis is not None and strength_basis.get("bar_rows") is not None:
        return strength_basis["bar_rows"]
    if mg.is_grouped():
        return None
    axis = (family or "").split("_")[0] or member_type[-1]
    return sp.beam_bar_layers()[axis]


def _canonical_member_reversed(n_i, n_j, member_type):
    axis = {"beam_x": 0, "beam_y": 1, "column": 2}[member_type]
    delta = [b - a for a, b in zip(ops.nodeCoord(n_i), ops.nodeCoord(n_j))]
    if abs(delta[axis]) <= 1e-9 or any(abs(d) > 1e-9 for k, d in enumerate(delta) if k != axis):
        raise ValueError("Corrected member mapping currently requires axis-aligned physical members")
    return delta[axis] < 0


def create_imk_member(ele_tag, n_i, n_j, member_type, transf_tag, *, joint_nodes=None,
                      _verification_calibrations=None, _member_scope=None):
    """One IMK member between end nodes n_i and n_j.

    ``joint_nodes`` names the physical joints the member belongs to when the
    end nodes are not the joints themselves (a beam framing into the joint's
    beam core under the scissors joint model, Model/Joint_Springs; a column
    with joint zones, Model/Column_Joint_Zones). Grid
    position, beam family and strengths are read at the joints; the hinges
    tie to the end nodes.
    """
    joint_i, joint_j = (int(joint_nodes[0]), int(joint_nodes[1])) if joint_nodes is not None else (n_i, n_j)
    # The member spring calibration is checked before the domain is touched: the frozen calibration refuses a
    # configuration that would mix it with another policy (Model/IMK_Spring_Mapping.configuration_problems).
    if spring_mapping.uses_half_member():
        spring_mapping.require_configuration()
        if _verification_calibrations is not None:
            raise ValueError(f"{spring_mapping.active_calibration()} derives its own energies; synthetic member energy "
                             f"fixtures need the explicit legacy replay ({spring_mapping.LEGACY_REPLAY})")
    # Validate all four profiles before mutating the OpenSees domain. Normal
    # builders never pass the private synthetic-fixture argument.
    energy_profiles = _member_energy_profiles(ele_tag, _verification_calibrations)
    mapping_mode = getattr(sp, "IMK_ENERGY_MAPPING_MODE", "legacy_unmapped")
    anchored = energy_profiles is None and mapping_mode == PROVISIONAL_ANCHOR_VERSION
    canonical = energy_profiles is None and mapping_mode == CANONICAL_BASELINE_VERSION
    reverse_connectivity = (_canonical_member_reversed(n_i, n_j, member_type)
                            if energy_profiles is not None or anchored or canonical else False)
    # A column's backbone depends on how hard it is being squeezed, so the
    # gravity axial load is estimated from tributary area before its hinge
    # properties are fixed. Beams carry no meaningful axial force.
    axial_kip = 0.0
    # Under a grouped design the member is resolved from its tag (integer grid position, group and
    # that group's design); nothing is read from coordinates or from a one-section global.
    member = _resolved_frame_member(ele_tag, member_type, joint_i, joint_j) if mg.is_grouped() else None
    design = None if member is None else member.design
    if member is not None:
        if reverse_connectivity:
            raise mg.GroupedStateError(f"Member {ele_tag} is connected against its canonical direction.")
        if member.is_column:
            axial_kip = column_gravity_axial(member.story_or_floor, member.grid_i, member.grid_j)
        props, strength_basis = _resolved_member_properties(member, axial_kip)
    elif member_type == "column":
        story_index, grid_i, grid_j = column_grid_position(joint_j if reverse_connectivity else joint_i)
        axial_kip = column_gravity_axial(story_index, grid_i, grid_j)

    if member is None:
        family = beam_line_family(member_type, joint_i) if member_type in ("beam_x", "beam_y") else None
        props = _member_properties(member_type, axial_kip=axial_kip, family=family)
        strength_basis = None
    if member is None and member_type in ("beam_x", "beam_y"):
        hogging, sagging, strength_basis = beam_yield_moments(member_type, joint_i, joint_j)
        props.update(my_hogging=hogging, my_sagging=sagging, my=max(hogging, sagging),
                     my_hogging_i=strength_basis.get("hogging_i_kip_in", hogging),
                     my_hogging_j=strength_basis.get("hogging_j_kip_in", hogging),
                     my_sagging_i=strength_basis.get("sagging_i_kip_in", sagging),
                     my_sagging_j=strength_basis.get("sagging_j_kip_in", sagging))
        if _beam_candidate_active():
            _apply_beam_candidate(props, sp.FC_BEAM_KSI, sp.B_BEAM, sp.H_BEAM,
                                  beam_yield_moments(member_type, joint_i, joint_j, family_record=True))
    # One backbone per END: the bar-slip share of the plastic rotation is owned per end
    # (Model/Deformation_Ownership), so a first-story column's base end and joint end are
    # calibrated separately even though they share the axial load.
    from Model.Deformation_Ownership import member_end, ownership
    ends = {"i": member_end(ele_tag, member_type, "i", joint_i), "j": member_end(ele_tag, member_type, "j", joint_j)}
    rows = _beam_bar_rows(member_type, strength_basis, None if member is not None else props.get("family"))
    backbones = {end: backbone_for_member(member_type, axial_kip=axial_kip, end=ends[end], member_scope=_member_scope,
                                          design=design, rows=rows)
                 for end in ("i", "j")}
    backbone = backbones["i"]
    length = _member_length(n_i, n_j)
    i_hinge_node = hinge_node_tag(ele_tag, 1)
    j_hinge_node = hinge_node_tag(ele_tag, 2)

    _create_hinge_node(n_i, i_hinge_node)
    _create_hinge_node(n_j, j_hinge_node)
    released = gravity_beam_released(ele_tag, member_type)
    materials_i = _create_end_hinge(ele_tag, 1, n_i, i_hinge_node, member_type, props, length, backbones["i"],
        energy_profiles=None if energy_profiles is None else energy_profiles["i"],
        reverse_physical=reverse_connectivity, verification_only=_verification_calibrations is not None,
        anchored=anchored, released=released, canonical=canonical)
    materials_j = _create_end_hinge(ele_tag, 2, n_j, j_hinge_node, member_type, props, length, backbones["j"],
        energy_profiles=None if energy_profiles is None else energy_profiles["j"],
        reverse_physical=not reverse_connectivity, verification_only=_verification_calibrations is not None,
        anchored=anchored, released=released, canonical=canonical)

    ke_y = imk_hinge_stiffness(member_type, "rot_y", length, props=props)
    ke_z = imk_hinge_stiffness(member_type, "rot_z", length, props=props)
    frozen = spring_mapping.uses_half_member()
    _HINGE_REGISTRY[int(ele_tag)] = {
        "ele_tag": int(ele_tag),
        "member_type": member_type,
        "material_type": sp.IMK_MATERIAL_TYPE,
        "ke_y_kip_in_per_rad": ke_y,
        "ke_z_kip_in_per_rad": ke_z,
        "energy_mapping_mode": getattr(sp, "IMK_ENERGY_MAPPING_MODE", "legacy_unmapped"),
        # The member-to-native spring calibration the materials were installed under, and per end and axis the
        # native and member-reference rotations of each installed spring (Model/IMK_Spring_Mapping.spring_points).
        # The flat theta_p/theta_pc/theta_u below are the MEMBER intervals and the retained cutoff; under the frozen
        # calibration the native dp/dpc differ from them and are only in installed_materials and spring_points.
        "member_spring_calibration": spring_mapping.active_calibration(),
        "spring_points": {end: {axis: spring_mapping.spring_points(material) for axis, material in materials.items()}
                          for end, materials in (("i", materials_i), ("j", materials_j))},
        "verification_only": _verification_calibrations is not None,
        "installed_materials": {"i": materials_i, "j": materials_j},
        "ends_released": released,
        "lateral_design_model": getattr(sp, "LATERAL_DESIGN_MODEL", "all_frames"),
        # The element spans the two hinge nodes, so ops.eleNodes reports those
        # rather than the structural joints. Anything assembling forces at
        # joints needs the physical joints recorded here; the end nodes the
        # hinges tie to differ only under the scissors joint model and for
        # columns with joint zones, whose length_in is then the clear height.
        "node_i": joint_i,
        "node_j": joint_j,
        "end_node_i": int(n_i),
        "end_node_j": int(n_j),
        "length_in": length,
        "yield_moment_y_kip_in": props["my"],
        "yield_moment_y_hogging_kip_in": props.get("my_hogging", props["my"]),
        "yield_moment_y_hogging_i_kip_in": props.get("my_hogging_i", props.get("my_hogging", props["my"])),
        "yield_moment_y_hogging_j_kip_in": props.get("my_hogging_j", props.get("my_hogging", props["my"])),
        "yield_moment_y_sagging_kip_in": props.get("my_sagging", props["my"]),
        "yield_moment_y_sagging_i_kip_in": props.get("my_sagging_i", props.get("my_sagging", props["my"])),
        "yield_moment_y_sagging_j_kip_in": props.get("my_sagging_j", props.get("my_sagging", props["my"])),
        "exterior_slab_anchorage": (strength_basis or {}).get("exterior_anchorage"),
        "yield_moment_z_kip_in": props["mz"],
        "strength_basis": (strength_basis or {}).get("basis"),
        "beam_family": (strength_basis or {}).get("family") or props.get("family"),
        "stiffness_basis": props.get("iy_basis"),
        "flange_width_in": props.get("flange_width_in"),
        "iy_effective_in4": props["iy"],
        # The nominal member yield rotation (0.005 beam / 0.004 column). Under the frozen calibration it is no active
        # quantity (the member-reference yield is My/K0 per spring, in spring_points), so it is kept only as labelled
        # historical metadata; the legacy replay keeps it under its old name.
        "theta_y_target": None if frozen else props["theta_y"],
        "historical_nominal_theta_y_rad": props["theta_y"],
        # The spring's OWN elastic limit. theta_y_target is a member-level
        # nominal (a fixed 0.004 for columns, 0.005 for beams), but the spring
        # is deliberately IMK_HINGE_STIFFNESS_FACTOR times the member
        # stiffness, so it yields at My/Ke -- 26x to 65x smaller across the
        # pilot. Recorded hinge rotation is spring rotation, so plastic
        # rotation must be measured from this, not from the member nominal.
        # With asymmetric beam strengths the spring yields first in the
        # weaker (sagging) direction; that is the rotation the yielded flag
        # must be measured against.
        "theta_y_spring_y": (
            min(props.get("my_hogging", props["my"]), props.get("my_sagging", props["my"])) / ke_y
            if ke_y > 0 else 0.0
        ),
        # Per end, where the ends differ (exterior ends without developed
        # slab bars): the spring at that end yields in its weaker direction.
        "theta_y_spring_y_i": (
            min(props.get("my_hogging_i", props.get("my_hogging", props["my"])),
                props.get("my_sagging_i", props.get("my_sagging", props["my"]))) / ke_y
            if ke_y > 0 else 0.0
        ),
        "theta_y_spring_y_j": (
            min(props.get("my_hogging_j", props.get("my_hogging", props["my"])),
                props.get("my_sagging_j", props.get("my_sagging", props["my"]))) / ke_y
            if ke_y > 0 else 0.0
        ),
        "theta_y_spring_y_hogging": (
            props.get("my_hogging", props["my"]) / ke_y if ke_y > 0 else 0.0
        ),
        "theta_y_spring_z": (
            props["mz"] / ke_z if ke_z > 0 else 0.0
        ),
        "stiffness_modifier": props["stiffness_modifier"],
        # Flat backbone keys are end i's; the two ends differ only where a face interface is
        # registered at one end (none in production), and backbone_by_end keeps both.
        **backbone,
        "backbone_by_end": backbones,
        "ends_differ": any(backbones["i"].get(k) != backbones["j"].get(k) for k in ("theta_p", "theta_pc", "theta_u")),
        "deformation_ownership": {end: ownership(ends[end], member_scope=_member_scope) for end in ("i", "j")},
    }
    if member is not None:
        # What this member was built from, for the installed-design audit and the exports.
        _HINGE_REGISTRY[int(ele_tag)].update(
            group_id=member.group_id, band=member.band, location_class=member.location_class,
            story_or_floor=member.story_or_floor, grid_i=member.grid_i, grid_j=member.grid_j,
            installed_design=mg.design_record(design),
            beam_bar_rows=(strength_basis or {}).get("bar_rows"))

    inertia_factor = imk_elastic_inertia_factor()
    ops.element(
        "elasticBeamColumn",
        ele_tag,
        i_hinge_node,
        j_hinge_node,
        props["area"],
        props["e"],
        props["g"],
        props["j"],
        inertia_factor * props["iy"],
        inertia_factor * props["iz"],
        transf_tag,
    )
