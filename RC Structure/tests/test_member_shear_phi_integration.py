"""Cross-check the new 318-25 shear factors through the saved evidence path."""
from types import SimpleNamespace

import pytest

from Design import ACI_Edition as aci
from Design import Code_Check_Contract as contract
from Design import Group_Capacity as capacity
from Design import Group_Checks as checks
from Design import SMRF_Conventional_Detail as conventional
from Design import SMRF_Common as common
from Design import Perimeter_Systems as systems
from Model import Member_Groups as mg


@pytest.fixture
def active(monkeypatch):
    monkeypatch.setattr(conventional, "active", lambda: True)
    with aci.use(aci.REDESIGN):
        yield


def test_selected_factor_needs_every_installed_beam(active):
    info = {"installed_phi": .75, "torsion_at_per_in": .01,
            "members": {"1": {"phi": .75, "installed_phi": .75}}}
    beam = {"phi": .75, "phi_check": info}
    assert capacity._member_phi_check("g", [1, 2], beam, False)["status"] == "fail"
    info["members"]["2"] = {"phi": .75, "installed_phi": .60}
    info["installed_phi"] = .60
    assert capacity._member_phi_check("g", [1, 2], beam, False)["status"] == "fail"
    assert checks._installed_shear_inputs({"beams": {"g": beam}}, "g", False) == (.60, .01)
    info["members"]["2"]["installed_phi"] = info["installed_phi"] = .75
    row = capacity._member_phi_check("g", [1, 2], beam, False)
    assert row["status"] == "pass"
    assert contract.compact_row("capacity", row)["details"]["installed_phi"] == .75
    assert checks._installed_shear_inputs(None, "g", False) == (.60, 0.)


def test_every_column_needs_both_directions(active):
    def axis():
        return {1: {"phi_checks": [{"member_tag": 4, "phi": .75, "installed": {"phi": .75}}]}}
    col = {"phi": .75, "phi_check": {"installed_phi": .75}, "stories": {"x": axis()}}
    assert capacity._member_phi_check("c", [4], col, True)["status"] == "fail"
    col["stories"]["y"] = axis()
    assert capacity._member_phi_check("c", [4], col, True)["status"] == "pass"
    col["stories"]["y"][1]["phi_checks"][0]["phi"] = .60
    assert capacity._member_phi_check("c", [4], col, True)["status"] == "fail"


def test_compatibility_uses_installed_beam_factor_and_torsion_reserve(active, monkeypatch):
    beam = mg.MemberDesign("beam_x", 12., 22., 6., 6, 4, 4, 0, 4, 3, 4.)
    state = SimpleNamespace(designs={"g": beam}, system_of=lambda gid: mg.SYSTEM_GRAVITY, tie_of=lambda gid: "t")
    monkeypatch.setattr(checks, "group_tags", lambda s: {"g": [1]})
    monkeypatch.setattr(checks.bar_layers, "arrangement", lambda: {"g": {}})
    strengths = {k: {"d_in": 17., "phi_mn_kip_in": 100.} for k in ("positive", "negative")}
    monkeypatch.setattr(checks, "beam_flexural_strengths", lambda *_: strengths)
    monkeypatch.setattr(checks, "resolved_beam_flexural_strengths", lambda *_: strengths)
    monkeypatch.setattr(checks, "beam_section_context", lambda m: "g")
    monkeypatch.setattr(checks, "beam_demand_rows", lambda *_: [(1, "a", 10., 10., 25.)])
    state.member = lambda t: t
    cfg = SimpleNamespace(dcr=SimpleNamespace())
    info = {"installed_phi": .75, "torsion_at_per_in": .01}
    cap = {"beams": {"g": {"phi_check": info}}}
    a = systems.gravity_group_induced({"cases": [{}]}, cfg, state, capacity=cap)["g"]["governing"]["shear"]
    assert a["phi"] == .75
    assert a["av_net_in2"] == pytest.approx(3 * (.20 - 4 * .01))
    info["installed_phi"] = .60
    b = checks.strength_checks([{}], cfg, state, capacity=cap)["groups"]["g"]["shear"]
    assert b["phi"] == .60
    assert b["dcr"] == pytest.approx(a["dcr"] * .75 / .60)


def test_seismic_case_cannot_be_silently_dropped(active):
    cases = [dict(id=key, ex=ex, ey=0., members={}, analysis_succeeded=True, axial_reference="joint_faces")
             for key, ex in [("seismic_1", 1.), ("seismic_2", 0.)]]
    with pytest.raises(ValueError, match="no horizontal"):
        common.member_shear_cases(cases, ["seismic_1", "seismic_2"], [])
