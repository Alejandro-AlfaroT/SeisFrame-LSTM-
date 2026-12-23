"""ACI 318-25 §21.2.4.1 for grouped conventional columns, kip and inch.

The column-own probable mechanism sets design shear. A separate calculation
at specified fy determines whether each actual cage can use the table factor.
The common design of a group uses its least eligible member factor.
"""
import math

import Structure_Parameters as sp
from Design import SMRF_Capacity_Design as cd
from Design.SMRF_Common import SectionAxialDomainError, member_shear_cases
from Model import Member_Groups as mg


def _nominal_mechanism(section, ranges, height):
    """Maximize each end and bending sense separately, then combine opposite end moments."""
    reverse = {**section, "layers": cd._mirrored(section["layers"], section["h_in"])}
    moments = {}
    for end, (low, high) in ranges.items():
        moments[end] = {}
        for face, model in (("positive", section), ("negative", reverse)):
            mn, axial = cd.probable_moment_over_axial_range(model, low, high, peak_only=True)
            moments[end][face] = {"mn_kip_in": mn, "at_axial_kip": axial}
    sway = {i: (moments["i"][i]["mn_kip_in"] + moments["j"][j]["mn_kip_in"]) / height
            for i, j in (("positive", "negative"), ("negative", "positive"))}
    return {"mn_by_end_and_sense": moments, "sway_shear_kip": sway, "v_mn_kip": max(sway.values())}


def column_phi_context(local, member_heights, design, actions, expected_ids, gravity, compatibility):
    """Prepare one nominal check for each physical column and axis before selecting transverse steel."""
    try:
        seismic, imposed = member_shear_cases(actions, expected_ids, member_heights,
                                             compatibility=compatibility if gravity else None,
                                             require_imposed=gravity)
        cases, issue = seismic + imposed, None
    except ValueError as exc:
        cases, issue = [], str(exc)
    convention = local.get("column_clear_height_convention") or cd.CLEAR_HEIGHT_CONVENTION_DEFAULT
    height_key = "physical" if convention == cd.CLEAR_HEIGHT_PHYSICAL else "face"
    col, materials = local["column"], local["materials"]
    rows = []
    for tag, (story, heights) in member_heights.items():
        length = heights[height_key]
        ranges = {}
        if cases:
            for end in ("i", "j"):
                loads = [float(a["members"][str(tag)][f"axial_{end}_kip"]) for a in cases]
                ranges[end] = [min(loads), max(loads)]
        for axis, width, depth, layers in (("x", design.b_in, design.h_in, col["layers"]),
                                           ("y", design.h_in, design.b_in, col["layers_about_z"])):
            row = {"member_tag": int(tag), "axis": axis, "story": story, "clear_height_in": length,
                   "axial_ranges_kip": ranges, "v_mn_kip": None}
            if issue:
                row["reason"] = issue
            else:
                model = {"b_in": width, "h_in": depth, "fc_ksi": design.fc_ksi,
                         "fy_ksi": materials["fy_ksi"], "es_ksi": materials["es_ksi"], "layers": layers}
                try:
                    row.update(_nominal_mechanism(model, ranges, length))
                except SectionAxialDomainError as exc:
                    row["reason"] = "outside nominal section domain: " + str(exc)
            rows.append(row)
    installed = {"bar_size": design.stirrup_bar_size, "spacing_in": design.stirrup_spacing_in,
                 "legs": design.legs_by_direction or {key: design.stirrup_legs for key in mg.LEG_DIRECTIONS}}
    return {"members": rows, "installed": installed, "combinations": [a["id"] for a in cases],
            "fy_ksi": materials["fy_ksi"], "fyt_ksi": materials["fyt_ksi"], "fc_ksi": design.fc_ksi,
            "offset_in": col["centroid_offset_in"], "bar_size": col["bar_size"]}


def _cage_check(row, context, result, hoops):
    """Compare nominal shear and the separate §22.5.1.2 size limit to the nominal mechanism."""
    if not hoops or row["v_mn_kip"] is None:
        return {"phi": .60, "reason": row.get("reason", "no transverse cage selected")}
    axis = row["axis"]
    spec, entry = result["directions"][axis], result["stories"][axis][row["story"]]
    offset = sp.longitudinal_cover_in("column", context["bar_size"], hoops["bar_size"])
    if not math.isclose(offset, context["offset_in"]):
        return {"phi": .60, "reason": "trial hoop changes the longitudinal bar location"}
    width, depth = spec["width_in"], spec["depth_in"]
    d = depth - offset
    av_s = hoops["legs"][spec["legs_key"]] * sp.rebar_area(hoops["bar_size"]) / hoops["spacing_in"]
    fyt, fc = context["fyt_ksi"], context["fc_ksi"]
    vs = av_s * fyt * d
    # Do not take more concrete credit than the story design or than allowed
    # at the least compression over this member's E/compatibility envelope.
    p = min(r[0] for r in row["axial_ranges_kip"].values())
    ag, root = width * depth, math.sqrt(1000. * fc)
    min_av_s = max(.75 * root, 50.) * width / (1000. * fyt)
    vc = 0.
    if p >= ag * fc / 20. and av_s >= min_av_s:
        stress = min(5. * root, 2. * root + min(1000. * p / (6. * ag), .05 * 1000. * fc))
        vc = min(entry["vc_kip"], stress * width * d / 1000.)
    vn = vc + vs
    limit = vc + result["vs_limit_by_direction_kip"][axis]
    trigger = row["v_mn_kip"]
    reason = ("nominal_shear_below_mechanism" if vn < trigger else
              "section_limit_below_mechanism" if limit < trigger else "nominal_flexure_develops")
    return {"phi": cd.PHI_SHEAR if min(vn, limit) >= trigger else .60, "reason": reason,
            "av_per_s_in2_per_in": av_s, "d_in": d, "vc_kip": vc, "vs_kip": vs,
            "vn_kip": vn, "section_limit_kip": limit, "margin_kip": min(vn, limit) - trigger}


def design_with_phi(context, select):
    """Try Table 21.2.1(b), then reselect at 0.60 if the proposed cage cannot justify it."""
    def checks(result):
        return [{**row, **_cage_check(row, context, result, result["hoops"]),
                 "installed": _cage_check(row, context, result, context["installed"])}
                for row in context["members"]]

    phi = cd.PHI_SHEAR if context["members"] and all(r["v_mn_kip"] is not None for r in context["members"]) else .60
    result = select(phi)
    rows = checks(result)
    rejected = next((r for r in rows if r["phi"] < phi), None)
    if rejected:
        # Do not oscillate back if the heavier conservative cage would qualify.
        phi = .60
        result = select(phi)
        rows = checks(result)
    for axis, stories in result["stories"].items():
        for story, entry in stories.items():
            entry["phi_checks"] = [r for r in rows if r["axis"] == axis and r["story"] == story]
    result["phi"] = phi
    result["phi_check"] = {"basis": "ACI 318-25 21.2.4.1, member end Mn at fy over E axial ranges, both sways, "
                                    "minimum factor across both axes and all columns in the group",
                           "combinations": context["combinations"], "fy_ksi": context["fy_ksi"],
                           "installed_phi": min((r["installed"]["phi"] for r in rows), default=.60),
                           "phi": phi, "rejected_trial": rejected}
    return result
