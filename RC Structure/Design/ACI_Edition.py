"""Run-local concrete basis. The legacy path deliberately keeps its original wire format.

The 2025 branch is a scoped research comparison, never an attestation of qualification.
The context covers the entire search, including candidate generation and verification.
"""
from contextlib import contextmanager
from contextvars import ContextVar


LEGACY = "318-19"
REDESIGN = "318-25"
EDITIONS = (LEGACY, REDESIGN)
REDESIGN_ID = "aci318_25_us_202501_errata_20260924_asce7_22"
LOCAL_PLACEMENT = "local_continuous_v1"
STAGGERED_LAPS = "staggered_beam_contact_laps_v1"      # Design.SMRF_Staggered_Laps
LAP_ROOM = "beam_lap_room"                            # slab policy and layout key: beam rows and slab runs make room for those laps
_edition = ContextVar("aci_edition", default=LEGACY)


def is_2025():
    return _edition.get() == REDESIGN


def check_floor_path(cfg):
    """The alternate common-action procedure has its own separate slab design and proof."""
    choice = getattr(getattr(cfg, "floor_analysis", None), "slab_placement", None)
    if choice is not None and (choice != LOCAL_PLACEMENT or not is_2025() or not cfg.floor_analysis.transfer_to_frame):
        raise ValueError("Local continuous bars require grouped 318-25 conventional slab transfer.")
    capacity = getattr(cfg, "capacity", None)
    if getattr(capacity, "beam_lap_method", None) is not None or getattr(capacity, "beam_lap_choices", None):
        from Design.SMRF_Staggered_Laps import declared_choices
        declared_choices(cfg)                      # refuses 318-19, unknown names and choices without the method
    if not is_2025():
        return
    floor = cfg.floor_analysis
    if (floor.detail_basis != "conventional_detailing_v1" or floor.common_action_procedure is not None
            or getattr(floor, "slab_procedure", None) is not None):
        raise ValueError("318-25 currently supports conventional grouped detailing only. "
                         "The computed common-action path needs its own 2025 verification.")


@contextmanager
def use(edition):
    """Reject ambiguous input and restore the caller's basis, even on an exception."""
    if edition not in EDITIONS:
        raise ValueError(f"Unsupported ACI edition {edition!r}. Choose one of {EDITIONS}.")
    token = _edition.set(edition)
    try:
        yield
    finally:
        _edition.reset(token)


def basis():
    """Return a fresh serializable record for policy, cache and readback comparisons."""
    if not is_2025():
        return {"concrete": "ACI 318-19", "loads": "ASCE 7-22"}
    return {"basis_id": REDESIGN_ID, "concrete": "ACI CODE-318-25", "units": "inch-pound",
            "printing": "January 2025, first printing", "errata_through": "2026-09-24",
            "loads": "ASCE 7-22", "scope": "research_candidate_checks"}


def matches_row(row):
    """A new tag cannot make an explicitly old clause into 2025 evidence."""
    if not isinstance(row, dict):
        return False
    if not is_2025():
        return row.get("basis_id") is None
    clause = str(row.get("clause", "")).replace(" ", "")
    return row.get("basis_id") == REDESIGN_ID and "ACI318-19" not in clause


# Chapter 15 was reorganized. Do not carry the former section numbers, coupler
# classification, or exemption language over to new-edition candidate records.
_REFERENCES = {
    "joint.classification_evidence": "15.5.2.2-5 / 18.8.4.3",
    "joint.shear_screen": "15.4.2, 15.5.2 / 18.8.4, 21.2.4.4",
    "joint_shear": "15.4.2, 15.5.2 / 18.8.4, 21.2.4.4",
    "column.transition": "10.7.4, 10.7.6.4, 15.5.2, 18.7.4.4, 25.5",
    "column.bar_bond_development": "18.7.4.3, 25.4.2",
    "detailing.splice_location": "18.2.7, 18.6.3.3, 18.7.4.4, 25.5",
    "detailing.transition_splice_location": "18.2.7, 18.7.4.4, 25.5",
    "detailing.mechanical_splice_product_qualification": "18.2.7, 25.5.7, 26.6.1.2(c)",
    "slab_two_way_shear_applicability": "8.2.1, 8.4.4, 22.6",
    "slab_strip_minimum_flexural_steel": "8.6.1.1 (8.6.1.2 checked separately at the supports)",
    "slab_perimeter_bar_anchorage": "8.7.4.1.1, 8.7.4.2.2, 25.4.3",
    "diaphragm.in_plane_shear": "12.5, 18.12.9, 21.2.4.2",
    "diaphragm.in_plane_flexure": "12.5, 18.12.8",
    "diaphragm.interface_shear_transfer": "12.5, 22.9",
}


def reference(check):
    """Report the scoped reference on newly computed rows only, never on saved rows."""
    clause = check.get("clause")
    if not is_2025() or not isinstance(clause, str) or "ACI 318-19" not in clause:
        return clause
    sections = _REFERENCES.get(check.get("id"))
    if sections:
        return "ACI 318-25 " + sections
    # Remaining shared member and slab checks retain their clause numbering.
    return clause.replace("ACI 318-19", "ACI 318-25")
