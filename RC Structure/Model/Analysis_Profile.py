"""Named nonlinear-model profiles: one explicit set of model settings, applied in one place, with an
identity that travels into the design request, and a check of the INSTALLED OpenSees domain (2026-10-01).

A profile is a small table of Structure_Parameters settings plus the state it requires and what it
declares about itself. ``apply_profile`` sets the settings (and nothing else), refuses a required state
that does not hold, and stamps ``Structure_Parameters.ANALYSIS_PROFILE_ID``. ``profile_identity`` is
what ``Design_Driver.design_request_identity`` stores under ``policy.model_profile``, so a design made
under one profile is refused under another (Verification_Integrity.validate_record), and a parent
process, its worker, the saved record and a later nonlinear build can be shown to agree.
``verify_installed_domain`` reads the live domain and the per-build registries rather than the
configuration text: member hinges present on every member, no joint spring, no face slip interface.

Profile ``v2_nonlinear_flexure_screening_v1`` (user decision 2026-10-01, "v2 we will carry over with the
nonlinear-flexure model for now, so lets just shelf imkpinching for now"): IMKPeakOriented hinges at
both ends of every beam and column, rigid centerline joints, no IMKPinching joint spring and no explicit
face slip interface. IMKPinching and its joint/interface calibration are deferred, not deleted: their
sources, fixtures and reference work stay in the repository and are simply not installed here.

Since 2026-10-29 the profile requires the frozen V2 member spring calibration
(``seisframe_imk_v2_frozen_20261029``, Model/IMK_Spring_Mapping; approved by the principal researcher with the
RA's agreement): half-member conversion of the member intervals to native dp/dpc, member-reference S/C energy on
the canonical orientation, the retained native du. ``v2_nonlinear_flexure_screening_v1_legacy_imk_replay`` is the
same model with the pre-freeze member spring rule, for explicit historical replay of designs made for V2.

``v2_nonlinear_flexure_screening_risk_ii_v1`` (owner decision 2026-11-12: the generated population moves from Risk
Category III to II) is the same model declared under Risk Category II. The risk category is part of every profile
identity, so the two profiles never stand for each other.

What the profile does NOT do: it does not create clear spans or rigid end offsets (``rigid_centerline``
is a centerline idealisation: beams and columns meet at one node; the one exception is the profile with column joint
zones, V2_FLEXURE_RESPONSE_STIFFNESS_COLUMN_ZONES, 2026-12-22), it does not defer joint DESIGN (joint
shear, confinement, anchorage, bar fit and strong-column/weak-beam checks stay in the design loop), it
does not establish experimental validation of the member calibration (the freeze is a modelling choice) and it
does not release generation. The hinge rotation it produces is the total relative spring rotation of a member
calibration that still contains Haselton's bar-slip share (a_sl = 1, Model/Deformation_Ownership); it is not
experimentally isolated plastic flexure.
"""
from __future__ import annotations

import hashlib
import json

import Structure_Parameters as sp

UNPROFILED = "unprofiled_repository_defaults"
V2_FLEXURE = "v2_nonlinear_flexure_screening_v1"
# The same model declared under Risk Category II (owner decision 2026-11-12).
V2_FLEXURE_RISK_II = "v2_nonlinear_flexure_screening_risk_ii_v1"
V2_FLEXURE_ANCHORED = "v2_nonlinear_flexure_anchored_energy_research_v1"
# Explicit historical replay of the V2 model with the pre-freeze member spring rule (commit 66f964c1).
V2_FLEXURE_LEGACY_IMK_REPLAY = "v2_nonlinear_flexure_screening_v1_legacy_imk_replay"

FROZEN_IMK = "seisframe_imk_v2_frozen_20261029"          # Model/IMK_Spring_Mapping.FROZEN_V2
LEGACY_IMK = "legacy_direct_interval_nominal_energy_66f964c1"   # Model/IMK_Spring_Mapping.LEGACY_REPLAY

# The Structure_Parameters names every profile governs; the unprofiled identity reports the same names.
GOVERNED_KEYS = ("ELEMENT_FORMULATION", "IMK_MATERIAL_TYPE", "IMK_APPLY_TO_BEAMS", "IMK_APPLY_TO_COLUMNS",
                 "JOINT_MODEL", "NTHA_HINGE_HISTORY_STRIDE")
# State a profile is declared under; reported in the identity and checked, never set, by apply_profile.
# The member spring calibration and its stiffness rule are reported since the 2026-10-29 freeze, so a design or an
# output made under the pre-freeze rule never carries the same profile identity as one made under the frozen rule.
REPORTED_STATE_KEYS = ("JOINT_DEFORMATION_SCOPE", "IMK_ENERGY_MAPPING_MODE", "IMK_CYCLIC_CALIBRATION_ID",
                       "IMK_CYCLIC_CALIBRATION_STATUS", "IMK_DETERIORATION_MODE", "IMK_USE_CALIBRATED_BACKBONE",
                       "IMK_MEMBER_SPRING_CALIBRATION", "IMK_HINGE_STIFFNESS_MODE", "IMK_HINGE_STIFFNESS_FACTOR",
                       "ASCE_RISK_CATEGORY", "ASCE_IE")

PROFILES = {
    V2_FLEXURE: {
        "settings": {
            "ELEMENT_FORMULATION": "imk",
            "IMK_MATERIAL_TYPE": "IMKPeakOriented",
            "IMK_APPLY_TO_BEAMS": True,
            "IMK_APPLY_TO_COLUMNS": True,
            "JOINT_MODEL": "rigid_centerline",
            # Full-rate hinge histories for the first screening runs (screening decision 2026-10-01).
            "NTHA_HINGE_HISTORY_STRIDE": 1,
        },
        "required_state": {
            # The experimentally calibrated member energy mapping stays disabled until experimentally supported
            # energies exist (user decision 2026-09-24); this profile neither enables nor certifies it. Its member
            # energies are oriented by the coordinate-invariant canonical baseline (V6 IMK audit correction,
            # 2026-10-23).
            "IMK_ENERGY_MAPPING_MODE": "canonical_physical_orientation_baseline_v1",
            # The frozen member spring calibration (approved 2026-10-29). Required, not set: a process configured
            # for the legacy replay is refused here rather than silently switched; the replay has its own profile.
            "IMK_MEMBER_SPRING_CALIBRATION": FROZEN_IMK,
            "ASCE_RISK_CATEGORY": "III",
        },
        "explicit_face_slip_interfaces": False,
        "joint_springs": False,
        "declarations": {
            "scope": "nonlinear member-flexure baseline for V2 screening; diagnostic, not production acceptance",
            "joint_idealisation": ("rigid_centerline: beams and columns meet at one node; no joint spring, no clear spans, "
                                   "no rigid end offsets, no elastic panel model"),
            "joint_design": ("joint shear, confinement, anchorage, bar fit and strong-column/weak-beam checks remain active "
                             "in the design loop; deferring nonlinear joint response does not defer joint design"),
            "deferred": "IMKPinching joint springs and explicit face slip interfaces, with their calibration",
            "slip": ("the member hinge keeps Haselton's bar-slip share (a_sl = 1) because no face interface owns it; the "
                     "recorded quantity is total relative spring rotation, not isolated plastic flexure"),
            "member_energy": ("seisframe_imk_v2_frozen_20261029 on the canonical_physical_orientation_baseline_v1 "
                              "orientation: S and C energies lambda_H * My_canonical^2 / K0 of each spring's half-member "
                              "reference, A and K suppressed by 1e12 * My_canonical, where My_canonical is one declared "
                              "physical direction (hogging for a beam's vertical bending), so the energy does not depend "
                              "on the spring's sign convention; a frozen modelling choice, not an experimental "
                              "calibration"),
            "member_spring_calibration": (
                "seisframe_imk_v2_frozen_20261029 (approved 2026-10-29 by the principal researcher with the RA's "
                "agreement; numerically equivalent to research profile v2_imk_half_member_reference_research_20261028): "
                "member intervals converted once to native dp/dpc on a nominal half-member reference (Ls = L/2, "
                "K0 = Kh/20, Kb = 1.05 K0); native du retained as theta_p + theta_pc + 0.005 beam / 0.004 column "
                "padding, a provisional numerical cutoff. Not experimentally validated; not a dataset-release "
                "certification"),
            "fidelity": ("the benefit of calibrated pinching has not been established by a matched comparison; deferral does "
                         "not establish that its effect is negligible"),
            "release": "GENERATION_RELEASE_READY stays False; a profile is not a qualification",
        },
    },
}

_LEGACY_SPRING_DECLARATION = (
    "legacy_direct_interval_nominal_energy_66f964c1: the pre-freeze member spring rule, member intervals installed "
    "as native dp/dpc and Lamda = lambda times a nominal 0.005 beam / 0.004 column yield rotation; explicit "
    "historical replay, superseded for V2 by seisframe_imk_v2_frozen_20261029 on 2026-10-29")

# The same model with the provisional member energy anchor (pre-generation review, 2026-10-04). It is a
# separate profile so that a design or a run made under the legacy mapping is never read as this one. The anchor
# is a pre-freeze research convention: it is defined on the pre-freeze member spring rule, which the profile sets
# explicitly (the frozen calibration refuses the anchored energy mapping).
PROFILES[V2_FLEXURE_ANCHORED] = {
    "settings": {**PROFILES[V2_FLEXURE]["settings"], "IMK_ENERGY_MAPPING_MODE": "provisional_min_yield_anchor_v1",
                 "IMK_MEMBER_SPRING_CALIBRATION": LEGACY_IMK},
    "required_state": {"ASCE_RISK_CATEGORY": "III"},
    "explicit_face_slip_interfaces": False,
    "joint_springs": False,
    "declarations": {
        **PROFILES[V2_FLEXURE]["declarations"],
        "scope": ("nonlinear member-flexure model for a declared diagnostic research batch; not production acceptance, "
                  "and a surrogate trained on it emulates this specified model, not physical RC structures"),
        "member_energy": ("provisional_min_yield_anchor_v1: every mode's reference energy is the base Lamda times the "
                          "smaller physical yield moment of the spring, so it is independent of the spring's sign "
                          "convention; a modelling convention, not an experimental calibration, an ACI requirement or a "
                          "proven bound on response; cyclic calibration stays provisional"),
        "member_spring_calibration": _LEGACY_SPRING_DECLARATION,
        "columns": ("column hinges use a fixed strength at the gravity axial load on two independent bending axes; "
                    "changing axial load and coupled P-M-M response are not represented"),
    },
}

# The V2 model exactly as it was before the freeze (commit 66f964c1): the canonical orientation with the pre-freeze
# member spring rule. Explicit historical replay only; it reinstalls designs made for V2_FLEXURE (design_profile)
# and its own identity says what it is, so its outputs are never read as V2 outputs.
PROFILES[V2_FLEXURE_LEGACY_IMK_REPLAY] = {
    "settings": {**PROFILES[V2_FLEXURE]["settings"], "IMK_MEMBER_SPRING_CALIBRATION": LEGACY_IMK},
    "required_state": {"IMK_ENERGY_MAPPING_MODE": "canonical_physical_orientation_baseline_v1",
                       "ASCE_RISK_CATEGORY": "III"},
    "design_profile": V2_FLEXURE,
    "explicit_face_slip_interfaces": False,
    "joint_springs": False,
    "declarations": {
        **PROFILES[V2_FLEXURE]["declarations"],
        "scope": ("explicit historical replay of the V2 nonlinear member-flexure model under the pre-freeze member "
                  "spring rule (commit 66f964c1); not the V2 calibration and not production acceptance"),
        "member_energy": ("canonical_physical_orientation_baseline_v1: every mode's reference energy is the base Lamda "
                          "times the yield moment of one declared physical direction (hogging for a beam's vertical "
                          "bending); the magnitudes are the pre-freeze provisional cyclic baseline"),
        "member_spring_calibration": _LEGACY_SPRING_DECLARATION,
    },
}


# The V2 model for the Risk Category II population (owner decision 2026-11-12). Settings, required model state and
# declarations are those of V2_FLEXURE; only the risk basis the profile is declared under differs, and with it the
# profile identity, so a design or an output made under one category is never read as the other's.
PROFILES[V2_FLEXURE_RISK_II] = {
    "settings": dict(PROFILES[V2_FLEXURE]["settings"]),
    "required_state": {**PROFILES[V2_FLEXURE]["required_state"], "ASCE_RISK_CATEGORY": "II"},
    "explicit_face_slip_interfaces": False,
    "joint_springs": False,
    "declarations": {
        **PROFILES[V2_FLEXURE]["declarations"],
        "risk_basis": ("Risk Category II (Ie = 1.0, ASCE 7-22 Table 1.5-2; story drift limit 0.020 hsx, Table 12.12-1), "
                       "owner decision 2026-11-12; the model is that of v2_nonlinear_flexure_screening_v1"),
    },
}


# The Risk Category II model with the beam candidate member spring calibration (owner authorization 2026-11-26: a new
# identity beside the frozen one). A candidate for research comparison: it reinstalls designs made for
# V2_FLEXURE_RISK_II (design_profile) and its own identity says what it is, so its outputs are never read as V2 outputs.
BEAM_CANDIDATE_IMK = "seisframe_imk_v3_beam_candidate_20261126"   # Model/IMK_Spring_Mapping.BEAM_CANDIDATE
V2_FLEXURE_BEAM_CANDIDATE = "v2_nonlinear_flexure_risk_ii_beam_candidate_20261126"
PROFILES[V2_FLEXURE_BEAM_CANDIDATE] = {
    "settings": {**PROFILES[V2_FLEXURE]["settings"], "IMK_MEMBER_SPRING_CALIBRATION": BEAM_CANDIDATE_IMK},
    "required_state": {"IMK_ENERGY_MAPPING_MODE": "canonical_physical_orientation_baseline_v1",
                       "ASCE_RISK_CATEGORY": "II"},
    "design_profile": V2_FLEXURE_RISK_II,
    "explicit_face_slip_interfaces": False,
    "joint_springs": False,
    "declarations": {
        **PROFILES[V2_FLEXURE_RISK_II]["declarations"],
        "scope": ("research comparison of the beam candidate member spring calibration on designs made for the Risk "
                  "Category II V2 model; a candidate, not the V2 calibration and not production acceptance"),
        "member_energy": ("seisframe_imk_v3_beam_candidate_20261126: a beam's vertical-bending springs carry S and C "
                          "energies of 4 lambda_H * My_canonical^2 / K_E with Haselton's Eq. 3.1 yield stiffness; every "
                          "other spring keeps the frozen V2 rule; a lower bound from five beam tests, not a calibration "
                          "of the energy magnitude"),
        "member_spring_calibration": (
            "seisframe_imk_v3_beam_candidate_20261126 (authorized 2026-11-26 by the principal researcher as a new "
            "identity beside the frozen one): the half-member conversion of the frozen calibration, with four beam "
            "rules for vertical bending: effective Iy = 0.30 Ig of the rectangular web in the hinge member model; "
            "Mc/My from Haselton Eq. 3.17; sagging yield at the steel couple where a slab flange is in compression, not "
            "below 0.74 of the section-function sagging strength (a provisional bound of the tested range); the "
            "energy rule above. Columns and a beam's lateral axis keep the frozen rules. Component tested on five "
            "half-scale beams of one laboratory; not validated for columns or at frame level; not a dataset-release "
            "certification"),
        "member_stiffness": ("beams in the hinge member model are softer than in the design's elastic model (0.30 Ig of "
                             "the web against 0.35 Ig of the T/L section); periods and drifts of the two models differ"),
    },
}


# The Risk Category II model on the member stiffness decided for the next dataset (2026-12-07). Only the stiffness of the
# hinge member model differs, so it reinstalls designs made for V2_FLEXURE_RISK_II (design_profile); its own identity
# keeps its outputs apart from V2 outputs.
RESPONSE_STIFFNESS_IMK = "seisframe_imk_v2_response_stiffness_20261207"   # Model/IMK_Spring_Mapping.RESPONSE_STIFFNESS
V2_FLEXURE_RESPONSE_STIFFNESS = "v2_nonlinear_flexure_risk_ii_response_stiffness_20261207"
PROFILES[V2_FLEXURE_RESPONSE_STIFFNESS] = {
    "settings": {**PROFILES[V2_FLEXURE]["settings"], "IMK_MEMBER_SPRING_CALIBRATION": RESPONSE_STIFFNESS_IMK},
    "required_state": {"IMK_ENERGY_MAPPING_MODE": "canonical_physical_orientation_baseline_v1",
                       "ASCE_RISK_CATEGORY": "II"},
    "design_profile": V2_FLEXURE_RISK_II,
    "explicit_face_slip_interfaces": False,
    "joint_springs": False,
    "declarations": {
        **PROFILES[V2_FLEXURE_RISK_II]["declarations"],
        "scope": ("nonlinear member-flexure model of the next dataset, on designs made for the Risk Category II V2 model; "
                  "diagnostic, not production acceptance"),
        "member_energy": ("the frozen V2 rule lambda_H * My_canonical^2 / K0 on the canonical_physical_orientation_baseline_v1 "
                          "orientation, with K0 from the member stiffness below, so a softer member carries a larger S and C "
                          "energy; A and K suppressed; a modelling choice, not an experimental calibration"),
        "member_spring_calibration": (
            "seisframe_imk_v2_response_stiffness_20261207: every rule of the frozen V2 calibration on another member "
            "stiffness (decided 2026-12-07 by the principal researcher). Not experimentally validated; no column test has "
            "been replayed; not a dataset-release certification"),
        "member_stiffness": ("columns 0.30 Ig at a gravity axial ratio up to 0.1, rising linearly to 0.70 Ig at 0.5 (ACI "
                             "318-25 Table A.8.4); beams 0.30 Ig of the web. The design's elastic model keeps 0.70 Ig and "
                             "0.35 Ig of the T/L section; periods and drifts of the two models differ"),
    },
}

# The same with rigid joint zones in the columns (decided 2026-12-22; Model/Column_Joint_Zones). A separate identity, so
# that the member stiffness of 2026-12-07 on the centerline frame stays available for comparison.
COLUMN_ZONES_IMK = "seisframe_imk_v2_response_stiffness_column_zones_20261222"   # IMK_Spring_Mapping, same name
V2_FLEXURE_RESPONSE_STIFFNESS_COLUMN_ZONES = "v2_nonlinear_flexure_risk_ii_response_stiffness_column_zones_20261222"
PROFILES[V2_FLEXURE_RESPONSE_STIFFNESS_COLUMN_ZONES] = {
    **PROFILES[V2_FLEXURE_RESPONSE_STIFFNESS],
    "settings": {**PROFILES[V2_FLEXURE_RESPONSE_STIFFNESS]["settings"], "IMK_MEMBER_SPRING_CALIBRATION": COLUMN_ZONES_IMK},
    "declarations": {
        **PROFILES[V2_FLEXURE_RESPONSE_STIFFNESS]["declarations"],
        "joint_idealisation": ("rigid joints: a column is rigid from the joint center to the face of the deepest beam there, "
                               "with its hinges at the beam faces and no zone at the base; beams reach the joint center "
                               "(PEER/ATC-72-1, 3.4.3). No joint spring, no elastic panel model"),
        "member_spring_calibration": (
            "seisframe_imk_v2_response_stiffness_column_zones_20261222: the member stiffness decided on 2026-12-07 with the "
            "column joint zones decided on 2026-12-22 by the principal researcher; the half-member of a column is taken on "
            "its clear height. Not experimentally validated; no column test has been replayed; no history has been run; not a "
            "dataset-release certification"),
        "member_stiffness": (PROFILES[V2_FLEXURE_RESPONSE_STIFFNESS]["declarations"]["member_stiffness"]
                             + ". The design's elastic model has no joint zones"),
    },
}


def _value(key):
    if key == "NTHA_HINGE_HISTORY_STRIDE":
        return int(getattr(sp, key, 8))
    return getattr(sp, key, None)


def active_profile_id():
    return getattr(sp, "ANALYSIS_PROFILE_ID", UNPROFILED) or UNPROFILED


def _require_known(profile_id):
    if profile_id not in PROFILES:
        raise ValueError(f"Unknown analysis profile {profile_id!r}; known profiles: {sorted(PROFILES)}.")
    return PROFILES[profile_id]


def configuration_problems(profile_id=None):
    """Why the current Structure_Parameters state is not the named (default: active) profile; empty when it is."""
    profile_id = profile_id or active_profile_id()
    if profile_id == UNPROFILED:
        return []
    profile = _require_known(profile_id)
    problems = [f"{key} is {_value(key)!r}, the profile sets {want!r}"
                for key, want in profile["settings"].items() if _value(key) != want]
    problems += [f"{key} is {_value(key)!r}, the profile requires {want!r}"
                 for key, want in profile["required_state"].items() if _value(key) != want]
    if active_profile_id() != profile_id:
        problems.append(f"ANALYSIS_PROFILE_ID is {active_profile_id()!r}, not {profile_id!r}")
    return problems


def apply_profile(profile_id):
    """Set the profile's settings on Structure_Parameters, check its required state, stamp its id.

    Call it after the geometry, site and saved design are applied and before a model is built, in every
    process that builds or identifies a model (launcher, worker, later diagnostic). Returns the identity.
    """
    profile = _require_known(profile_id)
    unmet = [f"{key} is {_value(key)!r}, the profile requires {want!r}"
             for key, want in profile["required_state"].items() if _value(key) != want]
    if unmet:
        raise ValueError(f"Profile {profile_id} cannot be applied: " + "; ".join(unmet))
    for key, value in profile["settings"].items():
        setattr(sp, key, value)
    sp.ANALYSIS_PROFILE_ID = profile_id
    problems = configuration_problems(profile_id)
    if problems:                                           # cannot happen unless a setter was shadowed
        raise RuntimeError(f"Profile {profile_id} was applied but the state disagrees: " + "; ".join(problems))
    return profile_identity(profile_id)


def profile_identity(profile_id=None):
    """Identity of the active (or named) profile from the CURRENT Structure_Parameters state.

    A named profile whose state does not hold raises: an identity is a statement about what is
    configured, not about what was asked for. The unprofiled identity reports the same governed and
    reported names under UNPROFILED, so a change of any of them still changes the design identity.
    """
    profile_id = profile_id or active_profile_id()
    if profile_id != UNPROFILED:
        problems = configuration_problems(profile_id)
        if problems:
            raise ValueError(f"Profile {profile_id} is not the configured state: " + "; ".join(problems))
    payload = {"id": profile_id,
               "settings": {key: _value(key) for key in GOVERNED_KEYS},
               "state": {key: _value(key) for key in REPORTED_STATE_KEYS},
               "explicit_face_slip_interfaces": (PROFILES[profile_id]["explicit_face_slip_interfaces"]
                                                 if profile_id in PROFILES else None),
               "joint_springs": (PROFILES[profile_id]["joint_springs"] if profile_id in PROFILES
                                 else _value("JOINT_MODEL") == "imk_pinching_scissors"),
               "declarations": PROFILES[profile_id]["declarations"] if profile_id in PROFILES else {}}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**payload, "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def expected_member_count():
    n_col = sp.NUM_FLOOR * (sp.NUM_BAY_X + 1) * (sp.NUM_BAY_Y + 1)
    n_beam_x = sp.NUM_FLOOR * sp.NUM_BAY_X * (sp.NUM_BAY_Y + 1)
    n_beam_y = sp.NUM_FLOOR * (sp.NUM_BAY_X + 1) * sp.NUM_BAY_Y
    return {"column": n_col, "beam_x": n_beam_x, "beam_y": n_beam_y}


def installed_topology():
    """What the live domain and the per-build registries actually contain. Reads only; no judgement."""
    import openseespy.opensees as ops
    from Model.IMK_Hinges import hinge_registry, hinge_element_tag
    from Model.Joint_Springs import joint_registry
    from Model import Column_Joint_Zones as column_zones
    from Model import Deformation_Ownership as own

    try:
        tags = set(int(t) for t in ops.getEleTags())
    except Exception:                                      # noqa: BLE001 -- no domain is an observation, not an error here
        tags = set()
    hinge_base = sp.IMK_HINGE_ELEMENT_TAG_BASE
    joint_base = getattr(sp, "JOINT_ELEMENT_TAG_BASE", None)
    registry = hinge_registry()
    member_types = {}
    material_types = {}
    missing_springs = []
    for ele_tag, entry in registry.items():
        member_types[entry.get("member_type")] = member_types.get(entry.get("member_type"), 0) + 1
        material_types[entry.get("material_type")] = material_types.get(entry.get("material_type"), 0) + 1
        for end_id in (1, 2):
            if hinge_element_tag(int(ele_tag), end_id) not in tags:
                missing_springs.append([int(ele_tag), "i" if end_id == 1 else "j"])
    hinge_elements = sorted(t for t in tags if t >= hinge_base)
    expected_hinge_tags = {hinge_element_tag(int(e), k) for e in registry for k in (1, 2)}
    joint_elements = sorted(t for t in tags if joint_base is not None and joint_base <= t < hinge_base)

    def tally(table, key):
        table[str(key)] = table.get(str(key), 0) + 1

    slip_owners, panel_owners, slip_indicators, installed_material_types, energy_modes = {}, {}, {}, {}, {}
    spring_calibrations = {}
    members_framing_into_a_beam_core = 0
    zone_columns = sum(1 for entry in registry.values() if entry.get("joint_zones"))
    zone_elements = sum(1 for t in tags if column_zones.ZONE_TAG_BASE < t < (joint_base or hinge_base))
    for entry in registry.values():
        tally(energy_modes, entry.get("energy_mapping_mode"))
        # The calibration each installed material's own provenance records (a released end has none), so the
        # check reads what was installed, not the configuration string.
        for end_materials in (entry.get("installed_materials") or {}).values():
            for material in (end_materials or {}).values():
                material = material or {}
                if material.get("released") or material.get("material_type") == "Elastic":
                    continue
                provenance = material.get("provenance") or {}
                mapping = provenance.get("member_spring_calibration")
                tally(spring_calibrations, mapping["calibration_id"] if mapping else LEGACY_IMK)
        if not entry.get("joint_zones") and (entry.get("end_node_i") != entry.get("node_i")
                                             or entry.get("end_node_j") != entry.get("node_j")):
            members_framing_into_a_beam_core += 1
        for end in ("i", "j"):
            owned = (entry.get("deformation_ownership") or {}).get(end) or {}
            tally(slip_owners, owned.get("bar_slip")); tally(panel_owners, owned.get("panel_shear"))
            tally(slip_indicators, owned.get("bond_slip_indicator"))
            for material in ((entry.get("installed_materials") or {}).get(end) or {}).values():
                material = material or {}
                tally(installed_material_types, material.get("material_type") or (material.get("command") or [None])[0])
    core_base = getattr(sp, "JOINT_BEAM_CORE_TAG_BASE", None)
    try:
        beam_core_nodes = sorted(int(t) for t in ops.getNodeTags()
                                 if core_base is not None and core_base <= int(t) < sp.IMK_HINGE_NODE_TAG_BASE)
    except Exception:                                      # noqa: BLE001
        beam_core_nodes = []
    return {
        "installed_spring_material_types": installed_material_types,
        "member_energy_mapping_modes": energy_modes,
        "installed_member_spring_calibrations": spring_calibrations,
        "bar_slip_owner_by_end": slip_owners,
        "panel_shear_owner_by_end": panel_owners,
        "bond_slip_indicator_by_end": slip_indicators,
        "members_framing_into_a_beam_core": members_framing_into_a_beam_core,
        "joint_beam_core_nodes_in_domain": len(beam_core_nodes),
        "domain_element_count": len(tags),
        "members_with_hinges": len(registry),
        "members_with_hinges_by_type": member_types,
        "member_material_types": material_types,
        "hinge_spring_elements_in_domain": len(hinge_elements),
        "hinge_spring_elements_expected": len(expected_hinge_tags),
        "hinge_springs_missing_from_domain": missing_springs[:20],
        "hinge_range_elements_not_in_registry": sorted(set(hinge_elements) - expected_hinge_tags)[:20],
        "joint_spring_elements_in_domain": len(joint_elements),
        "joint_spring_element_tags": joint_elements[:20],
        "joint_registry_entries": len(joint_registry()),
        "face_slip_interfaces_registered": len(own.slip_interfaces()),
        "slip_domain": own.slip_domain(),
        "joint_model_configured": getattr(sp, "JOINT_MODEL", None),
        "joint_springs_installed": bool(joint_elements) or bool(joint_registry()) or bool(beam_core_nodes),
        # Only where a build has them (the profile with column joint zones), so every other record reads as before.
        **({"column_joint_zones": {"columns": zone_columns, "elements_in_domain": zone_elements}}
           if zone_columns or zone_elements else {}),
    }


def verify_installed_domain(profile_id=None, *, raise_on_failure=False):
    """Check the installed model against the profile: member hinges on every member, no joint spring,
    no face slip interface, the profile's member material. Returns the topology with ``problems``."""
    profile_id = profile_id or active_profile_id()
    topology = installed_topology()
    problems = list(configuration_problems(profile_id))
    if profile_id != UNPROFILED:
        profile = _require_known(profile_id)
        expected = expected_member_count()
        by_type = topology["members_with_hinges_by_type"]
        wanted = {"column": expected["column"] if profile["settings"]["IMK_APPLY_TO_COLUMNS"] else 0,
                  "beam_x": expected["beam_x"] if profile["settings"]["IMK_APPLY_TO_BEAMS"] else 0,
                  "beam_y": expected["beam_y"] if profile["settings"]["IMK_APPLY_TO_BEAMS"] else 0}
        for member_type, count in wanted.items():
            if by_type.get(member_type, 0) != count:
                problems.append(f"{by_type.get(member_type, 0)} {member_type} members carry hinges, the geometry has {count}")
        if topology["hinge_spring_elements_in_domain"] != topology["hinge_spring_elements_expected"] or topology["hinge_springs_missing_from_domain"]:
            problems.append(f"{topology['hinge_spring_elements_in_domain']} hinge springs are in the domain, the registry expects "
                            f"{topology['hinge_spring_elements_expected']}")
        if topology["hinge_range_elements_not_in_registry"]:
            problems.append(f"elements in the hinge tag range are not member hinges: {topology['hinge_range_elements_not_in_registry']}")
        wanted_material = profile["settings"]["IMK_MATERIAL_TYPE"]
        wrong_material = {k: v for k, v in {**topology["member_material_types"], **topology["installed_spring_material_types"]}.items()
                          if k != wanted_material}
        if wrong_material:
            problems.append(f"member hinges of another material are installed: {wrong_material}")
        if not profile["joint_springs"]:
            # No spring owns panel shear and every member end keeps its own bar-slip share (a_sl = 1).
            if set(topology["panel_shear_owner_by_end"]) - {"None"}:
                problems.append(f"member ends report a panel-shear owner: {topology['panel_shear_owner_by_end']}")
            if topology["members_framing_into_a_beam_core"] or topology["joint_beam_core_nodes_in_domain"]:
                problems.append(f"{topology['members_framing_into_a_beam_core']} members frame into a joint beam core "
                                f"({topology['joint_beam_core_nodes_in_domain']} core nodes in the domain)")
        if not profile["explicit_face_slip_interfaces"]:
            if set(topology["bar_slip_owner_by_end"]) - {"member_hinge"}:
                problems.append(f"bar slip is not owned by the member hinge at every end: {topology['bar_slip_owner_by_end']}")
            if set(topology["bond_slip_indicator_by_end"]) - {"1.0"}:
                problems.append(f"the member bond-slip indicator is not 1 at every end: {topology['bond_slip_indicator_by_end']}")
        required_mode = {**profile["settings"], **profile["required_state"]}.get("IMK_ENERGY_MAPPING_MODE")
        if required_mode and set(topology["member_energy_mapping_modes"]) - {required_mode}:
            problems.append(f"member energy mapping modes installed: {topology['member_energy_mapping_modes']}")
        required_calibration = {**profile["settings"], **profile["required_state"]}.get("IMK_MEMBER_SPRING_CALIBRATION")
        if required_calibration and set(topology["installed_member_spring_calibrations"]) - {required_calibration}:
            problems.append(f"member spring calibrations installed: {topology['installed_member_spring_calibrations']}, "
                            f"the profile requires {required_calibration}")
        if required_calibration == COLUMN_ZONES_IMK:
            from Model import Column_Joint_Zones as column_zones
            wrong = column_zones.installation_problems()
            problems.extend(wrong[:5] + ([f"and {len(wrong) - 5} more column ends"] if len(wrong) > 5 else []))
        elif topology.get("column_joint_zones"):
            problems.append(f"column joint zones are installed ({topology['column_joint_zones']}); the profile has none")
        if not profile["joint_springs"] and topology["joint_springs_installed"]:
            problems.append(f"{topology['joint_spring_elements_in_domain']} joint spring elements / "
                            f"{topology['joint_registry_entries']} joint registry entries are installed; the profile installs none")
        if not profile["explicit_face_slip_interfaces"] and topology["face_slip_interfaces_registered"]:
            problems.append(f"{topology['face_slip_interfaces_registered']} face slip interfaces are registered; the profile has none")
    result = {"profile_id": profile_id, "consistent": not problems, "problems": problems, **topology,
              "basis": "live OpenSees domain element tags and the per-build hinge, joint and slip registries; not the configuration text"}
    if problems and raise_on_failure:
        raise RuntimeError(f"Installed model does not match profile {profile_id}: " + "; ".join(problems))
    return result
