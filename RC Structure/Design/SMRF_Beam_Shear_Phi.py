"""ACI 318-25 Table 21.2.1(b) and 21.2.4.1 for conventional grouped beams.

The group shares a cage. Each member must demonstrate eligibility at that
cage before using 0.75. Taking zero Vc and also requiring the section-size
bound is conservative, distinct from defining nominal Vn as Vc + Vs.
"""
from __future__ import annotations

import math

from Design.SMRF_Common import member_shear_cases


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _moment_sum(member, strength, seismic, imposed, torsion):
    """Upper envelope of both opposite-sign end moment sums in kip-in.

    For nonzero external P take moments about each compression face. Dropping
    the resisting concrete stress and letting all steel reach tensile yield
    bounds the moment by sum(As fy y) + P h/2 about the web mid-depth. The two
    opposite faces of this prismatic member give each common layer a combined
    lever arm h. This bound therefore covers both signs and all intermediate
    axial loads, including collector forces, without a zero-P extrapolation.
    """
    import Structure_Parameters as sp
    tag = str(member.member_tag)
    values = []
    for index, case in enumerate(seismic + imposed):
        record = case["members"][tag]
        floor = record.get("floor_actions") or {}
        extra = floor.get("n_diaphragm_kip", None if index < len(seismic) else 0.)
        if not _finite(extra) or extra < 0:
            raise ValueError(f"Missing or invalid diaphragm force for beam {tag}")
        for end in ("i", "j"):
            p = record[f"axial_{end}_kip"]
            values.extend((p - extra, p + extra))
    if not all(_finite(value) for value in values):
        raise ValueError(f"Invalid axial range for beam {tag}")
    low, high = min(values), max(values)
    nominal = strength["mn_positive_kip_in"] + strength["mn_negative_kip_in"]
    row = {"axial_min_kip": low, "axial_max_kip": high, "mn_sum_kip_in": nominal,
           "moment_basis": "zero axial, composite nominal moments including torsion side-bar allowance"}
    if low != 0 or high != 0:
        design = member.design
        web = (design.top_bars + design.bot_bars) * sp.rebar_area(design.bar_size)
        slab = strength["tension_steel_hogging_in2"] - design.top_bars * sp.rebar_area(design.bar_size)
        sides = 2 * (torsion.get("side_bars") or {}).get("area_per_side_in2", 0.)
        steel = (web + sides) * sp.FY_KSI + slab * sp.SLAB_FY_KSI
        if slab < 0 or sides < 0 or not _finite(steel) or steel <= 0:
            raise ValueError(f"Invalid steel inventory for beam {tag}")
        bound = design.h_in * (steel + max(0., high))
        row.update(mn_sum_kip_in=max(nominal, bound), steel_yield_kip=steel,
                   moment_basis="upper bound, h times full steel yield force plus peak axial compression")
    return row


def beam_phi_demand(state, strengths, members, actions, expected_ids, compatibility, gravity, torsion):
    """Check signed equilibrium at both faces using each member's own span and gravity reactions."""
    result = {"clause": "ACI 318-25 21.2.4.1", "status": "unverified", "max_vmn_kip": None,
              "members": {}, "torsion_at_per_in": float(torsion.get("at_per_in2") or 0.)}
    try:
        if not strengths or not _finite(result["torsion_at_per_in"]) or result["torsion_at_per_in"] < 0.:
            raise ValueError("Incomplete beam strengths or invalid torsion reserve")
        if torsion.get("branch") == "not_evaluated":
            raise ValueError("Torsion reserve could not be established")
        seismic, imposed = member_shear_cases(actions, expected_ids, list(strengths),
                                             compatibility=compatibility, require_imposed=gravity)
        result.update(seismic_cases=len(seismic), compatibility_cases=len(imposed))
        for tag, strength in strengths.items():
            row = _moment_sum(state.member(tag), strength, seismic, imposed, torsion)
            families = {}
            for m in members:
                if m["member_tag"] != tag:
                    continue
                r1, r2 = m["gravity_reactions_kip"]
                if not _finite(m["clear_span_in"]) or m["clear_span_in"] <= 0:
                    raise ValueError(f"Invalid clear span for beam {tag}")
                if m["gravity_family"] in families:
                    raise ValueError(f"Duplicate gravity reactions for beam {tag}")
                v = row["mn_sum_kip_in"] / m["clear_span_in"]
                faces = (r1 + v, r2 - v, r1 - v, r2 + v)
                if not all(_finite(x) for x in faces):
                    raise ValueError(f"Invalid nominal shear for beam {tag}")
                families[m["gravity_family"]] = max(map(abs, faces))
            if set(families) != {"seismic_high_gravity", "seismic_low_gravity"}:
                raise ValueError(f"Incomplete reactions for beam {tag}")
            row.update(vmn_kip=max(families.values()), vmn_by_family_kip=families)
            result["members"][str(tag)] = row
        governing = max(result["members"], key=lambda key: result["members"][key]["vmn_kip"])
        result.update(max_vmn_kip=result["members"][governing]["vmn_kip"],
                      governing_member=int(governing), status="evaluated")
    except ValueError as exc:
        result.update(reason=str(exc), members={})
    return result


def net_vs(area, legs, spacing, at_per_in, fy, d):
    """Reserve torsion At/s on every leg, consistent with equal shear per leg."""
    return legs * max(0., area / spacing - at_per_in) * fy * d


def finish_beam_phi(check, result, design, d):
    """Report independent proofs for selected and installed cages, which can differ."""
    import Structure_Parameters as sp
    selected = result["hoops"]
    installed_vs = net_vs(sp.rebar_area(design.stirrup_bar_size), design.stirrup_legs,
                          design.stirrup_spacing_in, check["torsion_at_per_in"], sp.FYT_KSI, d)
    selected_vs = selected["vs_net_kip"] if selected else 0.
    limit = result["vs_limit_kip"]
    for row in check["members"].values():
        row["phi"] = .75 if row["vmn_kip"] <= min(selected_vs, limit) else .60
        row["installed_phi"] = .75 if row["vmn_kip"] <= min(installed_vs, limit) else .60
    if check["members"]:
        selected_phi = min(r["phi"] for r in check["members"].values())
        installed_phi = min(r["installed_phi"] for r in check["members"].values())
    else:
        selected_phi = installed_phi = .60
    if result["phi"] > selected_phi:
        raise ValueError("Beam shear factor exceeds the selected cage's verified factor")
    check.update(phi=result["phi"], installed_phi=installed_phi, selected_vs_net_kip=selected_vs,
                 installed_vs_net_kip=installed_vs, section_limit_before_phi_kip=limit,
                 basis="minimum across members, zero Vc for eligibility, net of torsion and subject to 22.5.1.2")
    result["phi_check"] = check
