"""Gravity members under 18.14. ACI 318-19 remains the default edition.

The opt-in 318-25 comparison omits 18.7.4.3 on designated gravity columns in both
branches. The 18.14.3.3(c) exception does not extend to an SFRS column with one
gravity joint direction. The historical 318-19 basis follows.

Under the perimeter-frame basis (user decision 2026-10-16) the special moment frames are the four perimeter
frames and every interior beam and column is a gravity member: designed for the gravity combinations of 5.3
and detailed for compatibility with the design displacement delta_u (18.14.2.1, 18.14.3.1). The branch of
18.14.3 a member falls in depends on the moments and shears induced in it at delta_u:

* 18.14.3.2, induced effects within the design strengths (Mu <= phi Mn and Vu <= phi Vn):
  (a) beams: 18.6.3.1 longitudinal limits; transverse reinforcement per 25.7 over the whole length at not
      more than d/2; hoops per 18.7.5.2 at not more than the lesser of 6 db and 6 in where Pu > Ag f'c / 10;
  (b) columns: 18.7.4.1 (rho 1 to 6 percent) and 18.7.6 (design shear); hoops per 25.7.4 over the full length
      at not more than the lesser of 6 db and 6 in; the 18.7.5.2(a) to (e) configuration over l0 (18.7.5.1);
  (c) columns with Pu > 0.35 Po also provide half the greater of Table 18.7.5.4 (a) and (b) over l0;
  (d) joints per Chapter 15.
* 18.14.3.3, induced effects above phi Mn or phi Vn, or not calculated:
  (a) materials and splices per 18.2.5 to 18.2.8; (b) beams per 18.14.3.2(a) and 18.6.5 (capacity shear);
  (c) columns per 18.7.4, 18.7.5 and 18.7.6, all of 18.7.4 under the declared ACI 318-19 (the bond rule 18.7.4.3
      included; the 18.7.4.3 exception is ACI 318-25's and is not used), hoops beyond l0 per 18.7.5.5 (5 db for
      Grade 80 bars); (d) joints per 18.4.4.1 (joint detailing).

The text was read from the ACI 318-25 book on 2026-10-16; the record's declared edition stays 318-19. The editions
differ in 18.14.3.3(c) (ACI 318-19 has no 18.7.4.3 exception; 2026-11-14 source-checked review of the 318-19 text),
so a heavy-branch column requires 18.7.4.3 here. Every column group, gravity columns of either branch included, is held
to 18.7.4.3 by the separate check column.bar_bond_development (Design.Group_Capacity.column_group_bar_bond), which
column_requirements names and whose result the gravity evidence carries. The joint shear strength of a gravity
direction is the Chapter 15 rule (ACI 318-19 15.4.2, Table 15.4.2.3; Design.Group_Capacity.joint_rule). 18.14.1.1 limits the section to SDC D, E and F; the research population
applies it to its SDC C frames as well, as a declared design-basis choice, so one rule covers the dataset.

This module is the rule layer only: pure functions of a member's induced actions, strengths, section and
detailing. Where the induced actions come from (the imposed design displacement on the continuous frame) and
how the detailing is selected belong to the design route. Units: kip, inch, ksi.
"""
from __future__ import annotations

import math

from Design import ACI_Edition as aci
from Design.SMRF_Common import make_check, not_evaluated

BRANCH_WITHIN_STRENGTH = "18.14.3.2"
BRANCH_YIELDING = "18.14.3.3"
BRANCHES = (BRANCH_WITHIN_STRENGTH, BRANCH_YIELDING)
JOINT_RULE_25 = {
    BRANCH_WITHIN_STRENGTH: "ACI 318-25 18.14.3.2(d): Chapter 15 (15.4-15.5 strength, 15.7 detailing)",
    BRANCH_YIELDING: "ACI 318-25 18.14.3.3(d): 18.4.4.1 joint detailing, Chapter 15 gravity-direction shear",
}
BOND_BASIS_25 = {
    BRANCH_WITHIN_STRENGTH: "ACI 318-25 18.14.3.2(b) invokes 18.7.4.1 and 18.7.6, excluding 18.7.4.3",
    BRANCH_YIELDING: "ACI 318-25 18.14.3.3(c) expressly permits omission of 18.7.4.3",
}


def gravity_bond_exempt(state, gid):
    """Only a designated gravity column. An SFRS column can have a gravity joint direction."""
    if not aci.is_2025():
        return False
    from Model import Member_Groups as mg
    return (mg.is_system_policy(state.policy_id) and state.designs[gid].is_column
            and state.system_of(gid) == mg.SYSTEM_GRAVITY)


HOOP_SPACING_ABSOLUTE_MAX_IN = 6.0            # 18.14.3.2(a) and (b): the lesser of 6 db and 6 in
HOOP_SPACING_BAR_DIAMETERS = 6.0
BEAM_AXIAL_HOOP_FRACTION = 0.10               # 18.14.3.2(a): Pu > Ag f'c / 10 asks for hoops
HIGH_AXIAL_FRACTION_OF_PO = 0.35              # 18.14.3.2(c)
HIGH_AXIAL_ASH_FRACTION = 0.5                 # half of Table 18.7.5.4 (a) and (b)
JOINT_RULE = {BRANCH_WITHIN_STRENGTH: "ACI 318-19 Chapter 15 (15.3 ties, 15.4 joint shear) (18.14.3.2(d))",
              BRANCH_YIELDING: ("ACI 318-19 18.4.4.1 joint detailing (18.14.3.3(d)); the joint shear strength of a gravity "
                                "direction by the Chapter 15 rule (15.4.2, Table 15.4.2.3)")}
# The joint references of the earlier rules (before the 2026-11-14 edition reconciliation), kept so a record saved under
# the earlier design basis replays with its own evidence (column_requirements / beam_requirements, reconciled=False).
JOINT_RULE_EARLIER = {BRANCH_WITHIN_STRENGTH: "ACI 318-19 Chapter 15 (15.3 ties, 15.4 joint shear)",
                      BRANCH_YIELDING: "intermediate-frame joint shear (318-25 18.4.4.1; 318-19 18.4.4.1)"}
# ACI 318-19 18.7.4.3 (column bars developed within the clear height) by branch (2026-11-14 edition reconciliation).
BOND_CHECK_ID = "column.bar_bond_development"
BOND_BASIS = {BRANCH_WITHIN_STRENGTH: ("not required by ACI 318-19 18.14.3.2(b), which names 18.7.4.1 and 18.7.6 only; "
                                       "every column group is held to 18.7.4.3 by column.bar_bond_development all the same"),
              BRANCH_YIELDING: ("required: ACI 318-19 18.14.3.3(c), 18.7.4 in full (the 18.7.4.3 exception of ACI 318-25 "
                                "18.14.3.3(c) is not used); checked by column.bar_bond_development")}
# 18.7.5.5 beyond l0 (and 18.7.5.3 within it): 5 db of the smallest longitudinal bar for Grade 80, 6 db for Grade 60.
GRADE_80_HOOP_BAR_DIAMETERS = 5.0


def _number(value, name, minimum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}.")
    return float(value)


def nominal_axial_strength_kip(ag_in2, ast_in2, fc_ksi, fy_ksi):
    """Po of 22.4.2.2: 0.85 f'c (Ag - Ast) + fy Ast."""
    ag, ast = _number(ag_in2, "ag_in2", positive=True), _number(ast_in2, "ast_in2", minimum=0.0)
    if ast >= ag:
        raise ValueError("The longitudinal steel area must be less than the gross area.")
    return 0.85 * _number(fc_ksi, "fc_ksi", positive=True) * (ag - ast) + _number(fy_ksi, "fy_ksi", positive=True) * ast


def compatibility_branch(induced_mu_kip_in, induced_vu_kip, phi_mn_kip_in, phi_vn_kip, calculated=True):
    """Which branch of 18.14.3 a member falls in, with the reason.

    ``induced_*`` are the moment and shear induced by the gravity combination acting with the design
    displacement (18.14.2.1); ``phi_*`` the design strengths. ``calculated=False`` says the effects of
    delta_u were not computed, which 18.14.3.1 sends to 18.14.3.3 outright.
    """
    if not calculated:
        return branch_from_ratios(None, None, calculated=False)
    mu = abs(_number(induced_mu_kip_in, "induced_mu_kip_in"))
    vu = abs(_number(induced_vu_kip, "induced_vu_kip"))
    phi_mn = _number(phi_mn_kip_in, "phi_mn_kip_in", positive=True)
    phi_vn = _number(phi_vn_kip, "phi_vn_kip", positive=True)
    return branch_from_ratios(mu / phi_mn, vu / phi_vn)


def branch_from_ratios(moment_ratio, shear_ratio, calculated=True):
    """The 18.14.3 branch from the induced-to-design-strength ratios of a member or a group.

    A column's moment ratio is its P-M interaction ratio at the concurrent induced axial load (the induced
    moment against phi Mn at that load); a beam's is the larger of its sagging and hogging ratios; the shear
    ratio is Vu / phi Vn. The ratios are what Design.Group_Checks reports as DCRs for the compatibility
    cases, so the branch is decided by the same strength arithmetic as the strength checks.
    """
    if not calculated:
        return {"branch": BRANCH_YIELDING, "reason": "effects of the design displacement not calculated (18.14.3.1)",
                "moment_ratio": None, "shear_ratio": None}
    moment_ratio = _number(moment_ratio, "moment_ratio", minimum=0)
    shear_ratio = _number(shear_ratio, "shear_ratio", minimum=0)
    within = moment_ratio <= 1.0 + 1e-12 and shear_ratio <= 1.0 + 1e-12
    return {"branch": BRANCH_WITHIN_STRENGTH if within else BRANCH_YIELDING,
            "reason": ("induced moment and shear within phi Mn and phi Vn" if within else
                       "induced " + " and ".join(name for name, ratio in (("moment", moment_ratio), ("shear", shear_ratio))
                                                 if ratio > 1.0 + 1e-12) + " above the design strength"),
            "moment_ratio": moment_ratio, "shear_ratio": shear_ratio}


def induced_branch(induced, strengths=None):
    """The branch of an ``induced`` record: ratio form {"moment_ratio", "shear_ratio"} or action form
    {"mu_kip_in", "vu_kip"} against ``strengths`` {"phi_mn_kip_in", "phi_vn_kip"}; ``calculated`` False in either
    form sends the member to 18.14.3.3 (18.14.3.1)."""
    calculated = induced.get("calculated", True)
    if "moment_ratio" in induced or "shear_ratio" in induced:
        return branch_from_ratios(induced.get("moment_ratio"), induced.get("shear_ratio"), calculated=calculated)
    strengths = strengths or {}
    return compatibility_branch(induced["mu_kip_in"], induced["vu_kip"], strengths["phi_mn_kip_in"], strengths["phi_vn_kip"],
                                calculated=calculated)


def hoop_spacing_limit_in(smallest_bar_db_in, bar_diameters=HOOP_SPACING_BAR_DIAMETERS):
    """The lesser of ``bar_diameters`` (6 by default) db of the smallest enclosed longitudinal bar and 6 in
    (18.14.3.2(a), (b); 18.7.5.5 with 5 for Grade 80 bars)."""
    return min(bar_diameters * _number(smallest_bar_db_in, "smallest_bar_db_in", positive=True),
               HOOP_SPACING_ABSOLUTE_MAX_IN)


STIRRUP_SPACING_ABSOLUTE_MAX_IN = 24.0        # Table 9.7.6.2.2: d/2 and 24 in with Vs <= 4 sqrt(f'c) bw d
STIRRUP_SPACING_HIGH_SHEAR_MAX_IN = 12.0      # Table 9.7.6.2.2: d/4 and 12 in above it


def beam_requirements(branch, d_in, smallest_bar_db_in, pu_kip=0.0, ag_in2=None, fc_ksi=None,
                      vs_required_kip=None, vs_four_root_fc_kip=None, reconciled=True):
    """What 18.14.3 asks of a gravity beam in ``branch``: transverse kind and spacing, the provisions that apply.

    ``vs_required_kip`` and ``vs_four_root_fc_kip`` (4 sqrt(f'c) bw d) select the Table 9.7.6.2.2 row: d/2 and
    24 in, or d/4 and 12 in where the required Vs exceeds 4 sqrt(f'c) bw d; without them the 18.14.3.2(a) d/2 holds."""
    if branch not in BRANCHES:
        raise ValueError(f"branch must be one of {BRANCHES}, got {branch!r}.")
    d = _number(d_in, "d_in", positive=True)
    pu = abs(_number(pu_kip, "pu_kip"))
    axial_threshold = None
    if ag_in2 is not None and fc_ksi is not None:
        axial_threshold = BEAM_AXIAL_HOOP_FRACTION * _number(ag_in2, "ag_in2", positive=True) * _number(fc_ksi, "fc_ksi", positive=True)
    axial_hoops = axial_threshold is not None and pu > axial_threshold
    if axial_hoops:
        transverse = {"kind": "hoops per 18.7.5.2", "spacing_max_in": hoop_spacing_limit_in(smallest_bar_db_in),
                      "basis": "18.14.3.2(a): Pu above Ag f'c / 10"}
        if aci.is_2025():
            high_shear = (vs_required_kip is not None and vs_four_root_fc_kip is not None
                          and _number(vs_required_kip, "vs_required_kip") > _number(vs_four_root_fc_kip, "vs_four_root_fc_kip"))
            transverse["spacing_max_in"] = min(transverse["spacing_max_in"], d / (4. if high_shear else 2.))
            transverse["basis"] += " with Table 9.7.6.2.2"
    elif (vs_required_kip is not None and vs_four_root_fc_kip is not None
          and _number(vs_required_kip, "vs_required_kip") > _number(vs_four_root_fc_kip, "vs_four_root_fc_kip")):
        transverse = {"kind": "closed stirrups per 25.7.1 throughout the length",
                      "spacing_max_in": min(d / 4.0, STIRRUP_SPACING_HIGH_SHEAR_MAX_IN),
                      "basis": "18.14.3.2(a) throughout the length; Table 9.7.6.2.2 d/4 and 12 in with Vs above 4 sqrt(f'c) bw d"}
    else:
        transverse = {"kind": "closed stirrups per 25.7.1 throughout the length",
                      "spacing_max_in": min(d / 2.0, STIRRUP_SPACING_ABSOLUTE_MAX_IN),
                      "basis": "18.14.3.2(a): throughout the length at not more than d/2 (Table 9.7.6.2.2: and 24 in)"}
    provisions = ["18.6.3.1 longitudinal limits", "transverse reinforcement throughout (18.14.3.2(a))"]
    if branch == BRANCH_YIELDING:
        provisions += ["18.6.5 design shear from the probable moments (18.14.3.3(b))",
                       "18.2.5 to 18.2.8 materials and splices (18.14.3.3(a))"]
    return {"branch": branch, "transverse": transverse, "axial_hoops": axial_hoops,
            "axial_threshold_kip": axial_threshold, "capacity_shear_required": branch == BRANCH_YIELDING,
            "provisions": provisions, "joints": (JOINT_RULE_25 if aci.is_2025() else
                                                JOINT_RULE if reconciled else JOINT_RULE_EARLIER)[branch]}


def column_requirements(branch, smallest_bar_db_in, pu_kip, po_kip, ash_ratio_table_18_7_5_4=None, fy_ksi=None,
                        reconciled=True):
    """What 18.14.3 asks of a gravity column in ``branch``.

    ``ash_ratio_table_18_7_5_4`` is the greater of Table 18.7.5.4 (a) and (b) as Ash / (s bc); the 18.14.3.2(c)
    column provides half of it over l0, the 18.14.3.3 column all of it (18.7.5). ``fy_ksi`` of the longitudinal bars
    sets the 18.7.5.5 spacing of an 18.14.3.3 column (5 db for Grade 80); without it 6 db is used.
    """
    if branch not in BRANCHES:
        raise ValueError(f"branch must be one of {BRANCHES}, got {branch!r}.")
    pu = abs(_number(pu_kip, "pu_kip"))
    po = _number(po_kip, "po_kip", positive=True)
    high_axial = pu > HIGH_AXIAL_FRACTION_OF_PO * po
    grade_80 = (reconciled or aci.is_2025()) and fy_ksi is not None and _number(fy_ksi, "fy_ksi", positive=True) >= 80.0 - 1e-9
    diameters = GRADE_80_HOOP_BAR_DIAMETERS if (branch == BRANCH_YIELDING and grade_80) else HOOP_SPACING_BAR_DIAMETERS
    spacing = hoop_spacing_limit_in(smallest_bar_db_in, diameters)
    if branch == BRANCH_YIELDING:
        ash_fraction = 1.0
        confinement = "18.7.5 in full over l0 (18.14.3.3(c))"
    elif high_axial:
        ash_fraction = HIGH_AXIAL_ASH_FRACTION
        confinement = "half the greater of Table 18.7.5.4 (a) and (b) over l0 (18.14.3.2(c))"
    else:
        ash_fraction = 0.0
        confinement = "18.7.5.2(a) to (e) configuration over l0, no Ash quantity (18.14.3.2(b))"
    ash_required = None
    if ash_ratio_table_18_7_5_4 is not None:
        ash_required = ash_fraction * _number(ash_ratio_table_18_7_5_4, "ash_ratio_table_18_7_5_4", minimum=0.0)
    provisions = ["18.7.4.1 longitudinal ratio 1 to 6 percent", "18.7.6 design shear from the probable moments",
                  "hoops per 25.7.4 over the full length (18.14.3.2(b))", confinement]
    if aci.is_2025():
        if branch == BRANCH_YIELDING:
            provisions += ["18.7.4 except 18.7.4.3, 18.7.5 and 18.7.6 (18.14.3.3(c))",
                           "18.2.5 to 18.2.8 materials and splices (18.14.3.3(a))"]
        return {"branch": branch, "high_axial": high_axial, "axial_ratio_to_po": pu / po,
                "hoop_spacing_full_length_max_in": spacing, "hoop_spacing_bar_diameters": diameters,
                "confinement_zone": "l0 from each joint face (18.7.5.1)",
                "ash_fraction_of_table_18_7_5_4": ash_fraction, "ash_ratio_required": ash_required,
                "bond_18_7_4_3_required": False, "bond_18_7_4_3_basis": BOND_BASIS_25[branch],
                "bond_check": BOND_CHECK_ID, "provisions": provisions, "joints": JOINT_RULE_25[branch]}
    if not reconciled:
        # The earlier rules' requirements, exactly as records saved under the earlier design basis hold them.
        if branch == BRANCH_YIELDING:
            provisions += ["18.7.4 in full except 18.7.4.3 (18.14.3.3(c))", "18.2.5 to 18.2.8 materials and splices (18.14.3.3(a))"]
        return {"branch": branch, "high_axial": high_axial, "axial_ratio_to_po": pu / po,
                "hoop_spacing_full_length_max_in": spacing, "confinement_zone": "l0 from each joint face (18.7.5.1)",
                "ash_fraction_of_table_18_7_5_4": ash_fraction, "ash_ratio_required": ash_required,
                "bond_18_7_4_3_required": False, "provisions": provisions, "joints": JOINT_RULE_EARLIER[branch]}
    if branch == BRANCH_YIELDING:
        provisions += ["18.7.4 in full, the 18.7.4.3 bond rule included (ACI 318-19 18.14.3.3(c))",
                       "hoops beyond l0 per 18.7.5.5 (5 db for Grade 80 bars)",
                       "18.2.5 to 18.2.8 materials and splices (18.14.3.3(a))"]
    return {"branch": branch, "high_axial": high_axial, "axial_ratio_to_po": pu / po,
            "hoop_spacing_full_length_max_in": spacing, "hoop_spacing_bar_diameters": diameters,
            "confinement_zone": "l0 from each joint face (18.7.5.1)",
            "ash_fraction_of_table_18_7_5_4": ash_fraction, "ash_ratio_required": ash_required,
            "bond_18_7_4_3_required": branch == BRANCH_YIELDING, "bond_18_7_4_3_basis": BOND_BASIS[branch],
            "bond_check": BOND_CHECK_ID, "provisions": provisions, "joints": JOINT_RULE[branch]}


# ---- checks -----------------------------------------------------------------------------------------------
def evaluate_gravity_beam(location, induced, strengths, section, detailing, reconciled=True):
    """Checks of one gravity beam group.

    ``induced``: {"mu_kip_in", "vu_kip", "calculated": bool} or the ratio form {"moment_ratio", "shear_ratio"} of
    induced_branch; ``strengths``: {"phi_mn_kip_in", "phi_vn_kip",
    optional "ve_kip" (18.6.5 capacity shear demand) and "phi_vn_capacity_kip"}; ``section``: {"b_in", "d_in",
    "ag_in2", "fc_ksi", "fy_ksi", "as_top_in2", "as_bot_in2", "pu_kip"}; ``detailing``: {"stirrup_spacing_in",
    "smallest_bar_db_in", "hoops": bool}.
    """
    checks = []
    try:
        branch = induced_branch(induced, strengths)
        need = beam_requirements(branch["branch"], section["d_in"], detailing["smallest_bar_db_in"],
                                 pu_kip=section.get("pu_kip", 0.0), ag_in2=section.get("ag_in2"), fc_ksi=section.get("fc_ksi"),
                                 vs_required_kip=strengths.get("vs_required_kip"), vs_four_root_fc_kip=strengths.get("vs_four_root_fc_kip"),
                                 reconciled=reconciled)
    except (KeyError, TypeError, ValueError) as exc:
        return [not_evaluated("gravity.beam_compatibility_branch", "ACI 318-19 18.14.3.1", str(exc), location)]
    checks.append(make_check("gravity.beam_compatibility_branch", "ACI 318-19 18.14.3.1 / 18.14.2.1", 1, 1, "==", location=location,
                             details={**branch, "requirements": need}))
    spacing = detailing.get("stirrup_spacing_in")
    checks.append(make_check("gravity.beam_transverse_spacing", "ACI 318-19 18.14.3.2(a)", spacing, need["transverse"]["spacing_max_in"],
                             "<=", "in", location, details={"kind": need["transverse"]["kind"], "basis": need["transverse"]["basis"]}))
    if need["axial_hoops"] and aci.is_2025() and detailing.get("hoops_18_7_5_2_verified") is not True:
        checks.append(not_evaluated("gravity.beam_hoops_for_axial_force", "ACI 318-25 18.14.3.2(a) with 18.7.5.2",
                                    "A closed stirrup selection does not establish the required hoop configuration.", location))
    elif need["axial_hoops"]:
        checks.append(make_check("gravity.beam_hoops_for_axial_force", "ACI 318-19 18.14.3.2(a) with 18.7.5.2",
                                 int(bool(detailing.get("hoops"))), 1, "==", location=location,
                                 details={"pu_kip": section.get("pu_kip"), "threshold_kip": need["axial_threshold_kip"]}))
    # 18.6.3.1 longitudinal limits on each face
    try:
        b, d, fc, fy = (float(section[k]) for k in ("b_in", "d_in", "fc_ksi", "fy_ksi"))
        import Structure_Parameters as sp
        # 9.6.1.2 plus the declared margin, as for the frame beams (0.0 = the code minimum; 2026-11-11).
        as_min = sp.beam_rho_min(fc, fy) * b * d
        for face in ("top", "bottom"):
            area = float(section[f"as_{face[:3]}_in2"])
            checks.append(make_check("gravity.beam_minimum_steel", "ACI 318-19 18.6.3.1 / 9.6.1.2 (18.14.3.2(a))", area, as_min, ">=", "in2",
                                     f"{location} {face}".strip()))
            checks.append(make_check("gravity.beam_maximum_steel_ratio", "ACI 318-19 18.6.3.1", area / (b * d),
                                     0.02 if fy >= 80.0 - 1e-9 else 0.025, "<=", "ratio",
                                     f"{location} {face}".strip()))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        checks.append(not_evaluated("gravity.beam_minimum_steel", "ACI 318-19 18.6.3.1", str(exc), location))
    if need["capacity_shear_required"]:
        ve, phi_vn = strengths.get("ve_kip"), strengths.get("phi_vn_capacity_kip")
        if ve is None or phi_vn is None:
            checks.append(not_evaluated("gravity.beam_capacity_shear", "ACI 318-19 18.6.5 (18.14.3.3(b))",
                                        "the probable-moment shear of the gravity beam was not supplied", location))
        else:
            checks.append(make_check("gravity.beam_capacity_shear", "ACI 318-19 18.6.5 (18.14.3.3(b))", ve, phi_vn, "<=", "kip", location))
    return checks


def evaluate_gravity_column(location, induced, strengths, section, detailing, reconciled=True):
    """Checks of one gravity column group.

    ``induced``: {"mu_kip_in", "vu_kip", "calculated"} or the ratio form {"moment_ratio", "shear_ratio"};
    ``strengths``: {"phi_mn_kip_in", "phi_vn_kip", optional
    "ve_kip", "phi_vn_capacity_kip" (one direction's Ve and that direction's phi Vn, 22.5.1.1),
    "capacity_shear_axis", "capacity_shear_by_direction"}; ``section``: {"ag_in2", "ast_in2", "fc_ksi", "fy_ksi", "pu_kip"};
    ``detailing``: {"hoop_spacing_in", "smallest_bar_db_in", "ash_ratio_provided" (Ash / (s bc) over l0),
    "ash_ratio_table_18_7_5_4", "configuration_18_7_5_2_ok": bool}.
    """
    checks = []
    try:
        branch = induced_branch(induced, strengths)
        po = nominal_axial_strength_kip(section["ag_in2"], section["ast_in2"], section["fc_ksi"], section["fy_ksi"])
        need = column_requirements(branch["branch"], detailing["smallest_bar_db_in"], section.get("pu_kip", 0.0), po,
                                   ash_ratio_table_18_7_5_4=detailing.get("ash_ratio_table_18_7_5_4"),
                                   fy_ksi=section.get("fy_ksi"), reconciled=reconciled)
    except (KeyError, TypeError, ValueError) as exc:
        return [not_evaluated("gravity.column_compatibility_branch", "ACI 318-19 18.14.3.1", str(exc), location)]
    checks.append(make_check("gravity.column_compatibility_branch", "ACI 318-19 18.14.3.1 / 18.14.2.1", 1, 1, "==", location=location,
                             details={**branch, "po_kip": po, "requirements": need}))
    rho = float(section["ast_in2"]) / float(section["ag_in2"])
    checks.append(make_check("gravity.column_minimum_rho", "ACI 318-19 18.7.4.1 (18.14.3.2(b))", rho, 0.01, ">=", "ratio", location))
    checks.append(make_check("gravity.column_maximum_rho", "ACI 318-19 18.7.4.1 (18.14.3.2(b))", rho, 0.06, "<=", "ratio", location))
    diameters = need.get("hoop_spacing_bar_diameters", HOOP_SPACING_BAR_DIAMETERS)
    spacing_clause = ("ACI 318-19 18.14.3.2(b)" if diameters == HOOP_SPACING_BAR_DIAMETERS
                      else "ACI 318-19 18.14.3.2(b) with 18.7.5.5 (18.14.3.3(c), Grade 80 bars)")
    checks.append(make_check("gravity.column_hoop_spacing_full_length", spacing_clause, detailing.get("hoop_spacing_in"),
                             need["hoop_spacing_full_length_max_in"], "<=", "in", location,
                             details={"basis": f"hoops per 25.7.4 over the full length, the lesser of {diameters:g} db and 6 in"}))
    checks.append(make_check("gravity.column_hoop_configuration_lo", "ACI 318-19 18.7.5.2(a)-(e) over l0 (18.14.3.2(b))",
                             int(bool(detailing.get("configuration_18_7_5_2_ok"))), 1, "==", location=location))
    if need["ash_ratio_required"] is None:
        if need["ash_fraction_of_table_18_7_5_4"] > 0.0:
            checks.append(not_evaluated("gravity.column_confinement_lo", "ACI 318-19 Table 18.7.5.4 (18.14.3.2(c) / 18.14.3.3(c))",
                                        "the Table 18.7.5.4 ratio was not supplied", location))
    elif need["ash_fraction_of_table_18_7_5_4"] > 0.0:
        checks.append(make_check("gravity.column_confinement_lo", "ACI 318-19 Table 18.7.5.4 (18.14.3.2(c) / 18.14.3.3(c))",
                                 need["ash_ratio_required"], detailing.get("ash_ratio_provided"), "<=", "Ash/(s bc)", location,
                                 details={"fraction_of_table": need["ash_fraction_of_table_18_7_5_4"], "high_axial": need["high_axial"],
                                          "axial_ratio_to_po": need["axial_ratio_to_po"]}))
    ve, phi_vn = strengths.get("ve_kip"), strengths.get("phi_vn_capacity_kip")
    if ve is None or phi_vn is None:
        checks.append(not_evaluated("gravity.column_capacity_shear", "ACI 318-19 18.7.6 (18.14.3.2(b))",
                                    "the probable-moment shear of the gravity column was not supplied", location))
    else:
        axis = strengths.get("capacity_shear_axis")
        details = ({"axis": axis, "by_direction": strengths.get("capacity_shear_by_direction"),
                    "basis": "each direction's Ve against that direction's phi Vn (22.5.1.1 with 18.7.6.1.1); the direction "
                             "with the larger ratio"} if axis is not None else None)
        checks.append(make_check("gravity.column_capacity_shear", "ACI 318-19 18.7.6 (18.14.3.2(b))", ve, phi_vn, "<=", "kip", location,
                                 details=details))
    return checks
