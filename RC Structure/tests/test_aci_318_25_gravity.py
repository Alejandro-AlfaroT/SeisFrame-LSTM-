"""Gravity exceptions and joint classification, no analysis or external fixtures."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

import Structure_Parameters as sp
from Design import ACI_Checks as checks
from Design import ACI_Edition as aci
from Design import Gravity_Frame_Members as gravity
from Design import Group_Capacity as capacity
from Design import Group_Checks as groups
from Design import Perimeter_Systems as perimeter
from Design import SMRF_Capacity_Design as cd
from Design import SMRF_Conventional_Detail as conventional
from Design import SMRF_Joints as joints
from Model import Member_Groups as mg


COLUMN = mg.MemberDesign("column", 28., 28., 5., 10, 4, 4, 2, 5, 4, 3., (4, 4))


def test_gravity_exception_respects_system_and_branch():
    state = SimpleNamespace(policy_id=mg.SYSTEM_POLICY_ID, designs={"gravity": COLUMN, "edge": COLUMN},
                            system_of=lambda gid: mg.SYSTEM_GRAVITY if gid == "gravity" else "sfrs")
    assert not gravity.gravity_bond_exempt(state, "gravity")
    with aci.use("318-25"):
        assert gravity.gravity_bond_exempt(state, "gravity")
        assert not gravity.gravity_bond_exempt(state, "edge")
        for branch in gravity.BRANCHES:
            req = gravity.column_requirements(branch, 1., 500., 1000., fy_ksi=80., reconciled=False)
            assert not req["bond_18_7_4_3_required"]
            assert "318-25" in req["bond_18_7_4_3_basis"]
            assert req["hoop_spacing_full_length_max_in"] == (5. if branch == "18.14.3.3" else 6.)
            evidence = perimeter.gravity_column_bond_evidence(None, req)
            assert evidence["status"] == "not_applicable" and not evidence["evaluated"]
        state.policy_id = "band"
        assert not gravity.gravity_bond_exempt(state, "gravity")
    assert gravity.column_requirements("18.14.3.3", 1., 500., 1000.)["bond_18_7_4_3_required"]


def test_ktr_threshold_and_length_are_independent():
    # The clear height forces a length failure even at the maximum confinement term.
    args = (8, 5., 60., 2., 40.)
    assert not checks.column_bar_bond_18_7_4_3(*args, ktr_in=1.2)["passes"]
    with aci.use("318-25"):
        assert not checks.column_bar_bond_18_7_4_3(*args, ktr_in=1.1999)["passes"]
        bond = checks.column_bar_bond_18_7_4_3(*args, ktr_in=1.2)
        assert bond["passes"] and bond["method"] == "ktr" and not bond["length_passes"]
        assert bond["dcr"] == 1. and bond["length_ktr_in"] == 0.
        with pytest.raises(ValueError):
            checks.column_bar_bond_18_7_4_3(*args, ktr_in=float("nan"))


def test_hoop_selection_and_installed_evidence(monkeypatch):
    monkeypatch.setattr(sp, "FY_KSI", 60.)
    monkeypatch.setattr(conventional, "active", lambda: True)
    monkeypatch.setattr(capacity, "column_clear_heights", lambda _: {"face": 72.})
    state = SimpleNamespace(designs={"c": COLUMN}, groups={"c": {"member_tags": [1]}}, member=lambda _: None)
    data = {"hoops": {"bar_size": 5, "spacing_in": 3., "legs": COLUMN.legs_by_direction},
            "cage": {"constructible": True, "legs": COLUMN.legs_by_direction}}
    with aci.use("318-25"):
        ok, proposal = cd.column_hoop_feasibility(COLUMN, 0., require_ktr=True)
        assert ok and proposal["hoop_bar"] == 5
        bond = capacity.column_group_bar_bond("c", state, data)
        assert bond["method"] == "ktr"
        assert bond["installed_ktr"]["gap_in"] == 6.
        assert bond["ktr_in"] == pytest.approx(40 * .31 / 6)
        assert capacity._column_bond_check("c", bond)["status"] == "pass"
        state.designs["c"] = replace(COLUMN, stirrup_bar_size=4)
        unverified = capacity.column_group_bar_bond("c", state, data)
        assert capacity._column_bond_check("c", unverified)["status"] == "not_evaluated"
        data["hoops"]["bar_size"] = 4
        smaller = capacity.column_group_bar_bond("c", state, data)
        assert capacity._column_bond_check("c", smaller)["status"] == "fail"


def test_weaker_projected_face_governs():
    bound = checks.column_ktr_bound(10, 60., 4, 3, 5, {"across_b_face": 4, "across_h_face": 3},
                                    3., projection=.9)
    assert bound["ktr_in"] == pytest.approx(40 * 2.8 * .31 / (6 * 5))
    assert bound["ktr_in"] < bound["required_in"]


def _classify(other, depth=30.):
    face = dict(tag=101, width_in=24., depth_in=30., clear_in=160., bars_ok=True, stirrups_ok=True)
    continuity = {"beam_reinforcement_continuous_through_interior_joints": True,
                  "column_reinforcement_continuous_through_floor_joints": True}
    return cd.classify_joint_shear_inputs("floor", 2, 2, 24., 24., depth, 24., 160., 160., 130.,
                                         (5, 5), 4, continuity, transverse_faces=[face, {**face, "tag": 102, **other}])


def test_two_faces_and_deep_joint():
    assert _classify({"depth_in": 20.})["confinement"]["confined"]
    with aci.use("318-25"):
        assert _classify({"depth_in": 22.5})["gamma"] == 20
        for change in ({"depth_in": 22.49}, {"width_in": 17.99}, {"width_in": 18., "depth_in": 28.},
                       {"clear_in": 29.}, {"bars_ok": False}, {"stirrups_ok": False}, {"tag": 101}):
            row = _classify(change)
            assert row["gamma"] == 15 and not row["confinement"]["confined"]
        assert _classify({}, depth=48.)["evidence_complete"]
        assert not _classify({}, depth=48.01)["evidence_complete"]


def test_single_beam_demands_keep_the_same_sign(monkeypatch):
    monkeypatch.setattr(sp, "FY_KSI", 60.)
    monkeypatch.setattr(sp, "STORY_H", 150.)
    monkeypatch.setattr(capacity.mp, "beam_clear_span_in", lambda b: 160.)
    core = SimpleNamespace(group_id="c", design=COLUMN)
    beam = SimpleNamespace(member_tag=10, group_id="b", design=SimpleNamespace(b_in=20., h_in=30.))
    entry = dict(core=core, above=None, type_id="j", beams={"x": [beam], "y": []}, is_roof=True)
    strengths = {10: dict(tension_steel_hogging_in2=3., tension_steel_sagging_in2=2.5,
                          mn_negative_kip_in=2250., mn_positive_kip_in=3750.)}
    args = (entry, "x", strengths, None, {}, capacity.JOINT_RULE_GRAVITY, cd.GRAVITY_JOINT_CHAPTER_15_TABLE)
    assert capacity.joint_shear(*args)["vj_kip"] == 130.
    with aci.use("318-25"):
        row = capacity.joint_shear(*args)
        assert row["vj_kip"] == 150. and row["column_shear_kip"] == 30.
        assert row["classification"]["table"] == cd.CHAPTER_15_JOINT_TABLE_25


def test_concurrent_column_shear_uses_directional_cage_and_low_axial_force(monkeypatch):
    monkeypatch.setattr(conventional, "active", lambda: True)
    monkeypatch.setattr(sp, "FYT_KSI", 60.)
    column = replace(COLUMN, b_in=24., h_in=32., stirrup_legs=2, stirrup_legs_by_direction=(4, 2),
                     stirrup_spacing_in=5.)
    with aci.use("318-25"):
        zero = groups.column_end_shear(column, 0., 0., 0.)["directions"]
        cover = groups.mp.longitudinal_cover_in(column)
        for axis, width, depth, legs in (("x", 24., 32., 4), ("y", 32., 24., 2)):
            d = depth - cover
            vs = min(legs * .31 * 60. * d / 5., 8. * 5000.**.5 * width * d / 1000.)
            assert zero[axis]["phi_vn_kip"] == pytest.approx(.60 * vs)
            assert zero[axis]["vc_zero"]
        cx, cy = (zero[axis]["phi_vn_kip"] for axis in ("x", "y"))
        paired = groups.column_end_shear(column, 0., .8 * cy, -.8 * cx)
        assert paired["ratios"] == pytest.approx({"x": .8, "y": .8})
        assert paired["governs"] == "interaction" and paired["dcr"] == pytest.approx(1.6 / 1.5)
        boundary = groups.column_end_shear(column, 0., .5 * cy, cx)
        assert not boundary["interaction_required"] and boundary["dcr"] == 1.
        threshold = column.gross_area_in2 * column.fc_ksi / 20.
        high = groups.column_end_shear(column, threshold, .8 * cy, -.8 * cx)
        assert high["dcr"] < paired["dcr"] and not high["directions"]["x"]["vc_zero"]


def test_column_interaction_never_pairs_different_ends_or_combinations(monkeypatch):
    monkeypatch.setattr(conventional, "active", lambda: True)
    monkeypatch.setattr(groups, "column_pm_diagrams", lambda d: {})
    monkeypatch.setattr(groups, "column_pm_envelope", lambda *a: {"index": 0})
    monkeypatch.setattr(groups, "column_pm_dcr", lambda *a: {"dcr": .2})

    def action(name, yi, zi, yj, zj):
        forces = [0., yi, zi, 0., 0., 0., 0., yj, zj, 0., 0., 0.]
        return {"id": name, "members": {"42": {"local_force_kip_kipin": forces}}}

    with aci.use("318-25"):
        strength = groups.column_end_shear(COLUMN, 0., 0., 0.)["phi_vn_kip"]
        v = .95 * strength
        actions = [action("a", v, 0., 0., -v), action("b", 0., -v, v, 0.)]
        rows = groups.column_demand_rows([42], actions)
        assert groups.column_group_strength(COLUMN, rows)["shear"]["dcr"] == pytest.approx(.95)
        actions.append(action("c", 0., 0., -.8 * strength, .8 * strength))
        result = groups.column_group_strength(COLUMN, groups.column_demand_rows([42], actions))["shear"]
        assert (result["member_tag"], result["combination"], result["end"]) == (42, "c", "j")
        assert result["dcr"] == pytest.approx(1.6 / 1.5)
        with pytest.raises(ValueError):
            groups.column_group_strength(COLUMN, [rows[0][:-1]])


def test_member_shear_strength_and_shortfall_use_consistent_phi(monkeypatch):
    monkeypatch.setattr(conventional, "active", lambda: True)
    assert joints.member_shear_phi() == .75
    data = {"hoops": None, "section_adequate": True, "vs_limit_kip": 100., "vs_required_kip": 65.}
    with aci.use("318-25"):
        fields = capacity.beam_shear_fields(data)
        assert joints._shear_shortfall(fields)["phi"] == .60
        monkeypatch.setattr(conventional, "active", lambda: False)
        assert joints.member_shear_phi() == .75
    with pytest.raises(ValueError):
        joints._shear_shortfall(fields)


def test_gravity_high_axial_needs_actual_hoop_evidence():
    section = dict(b_in=16., d_in=18., ag_in2=320., fc_ksi=5., fy_ksi=60., as_top_in2=3., as_bot_in2=3., pu_kip=161.)
    detailing = {"stirrup_spacing_in": 5., "smallest_bar_db_in": 1., "hoops": True}
    strengths = {"vs_required_kip": 140., "vs_four_root_fc_kip": 105.}

    def rows():
        return {row["id"]: row for row in gravity.evaluate_gravity_beam(
            "b", {"moment_ratio": .5, "shear_ratio": .5}, strengths, section, detailing)}

    assert rows()["gravity.beam_hoops_for_axial_force"]["status"] == "pass"
    with aci.use("318-25"):
        evidence = rows()
        assert "318-25" in evidence["gravity.beam_hoops_for_axial_force"]["clause"]
        assert evidence["gravity.beam_hoops_for_axial_force"]["status"] == "not_evaluated"
        assert evidence["gravity.beam_transverse_spacing"]["status"] == "fail"
        section["pu_kip"] = 160.
        assert "gravity.beam_hoops_for_axial_force" not in rows()


def test_joint_faces_require_continuity_and_transverse_bar_evidence(monkeypatch):
    monkeypatch.setattr(sp, "FY_KSI", 60.)
    monkeypatch.setattr(sp, "FYT_KSI", 60.)
    monkeypatch.setattr(capacity.mp, "beam_clear_span_in", lambda b: 160.)
    design = SimpleNamespace(b_in=18., h_in=26., fc_ksi=5., bar_size=8, top_bars=4, bot_bars=3)
    pair = [SimpleNamespace(member_tag=t, group_id="b", design=design) for t in (1, 2)]
    hoops = {"b": {"bar_size": 4, "spacing_in": 5., "av_in2": .4}}
    shear = {"b": {"effective_depth_in": 23., "vs_required_kip": 80., "vs_four_root_fc_kip": 120.}}
    with aci.use("318-25"):
        faces = capacity._transverse_faces(pair, hoops, shear)
        assert cd._confinement_25(faces, 24., 26.)["confined"]
        shear["b"]["vs_required_kip"] = 121.
        assert not any(face["stirrups_ok"] for face in capacity._transverse_faces(pair, hoops, shear))
        pair[1].group_id = "other"
        assert not any(face["bars_ok"] for face in capacity._transverse_faces(pair, hoops, shear))


def test_probable_moment_shear_uses_same_phi_and_caps_vs(monkeypatch):
    monkeypatch.setattr(conventional, "active", lambda: True)
    stories = {"x": {1: {"ve_kip": 65., "vc_kip": 0.}}}
    hoops = {"bar_size": 5, "spacing_in": 3., "by_direction": {"x": {"av_in2": .62, "d_in": 22., "legs": 2}}}
    assert cd.column_shear_screen(stories, hoops, {"x": 100.}, 60.)["all_pass"]
    with aci.use("318-25"):
        screen = cd.column_shear_screen(stories, hoops, {"x": 100.}, 60.)
        assert not screen["all_pass"]
        assert screen["rows"]["x"][1]["phi_vn_capped_kip"] == 60.
        beam = cd.select_beam_hoops(14., 23.5, 5., 60., 7, 1.5, 2, 2, 40., 30.)
        assert beam["vc_kip"] == 0. and beam["vs_required_kip"] == pytest.approx(40. / .60)
        selected = beam["hoops"]
        nominal = selected["av_in2"] * 60. * 23.5 / selected["spacing_in"]
        assert selected["phi_vn_kip"] == pytest.approx(.60 * min(nominal, beam["vs_limit_kip"]))
        assert joints.JOINT_SHEAR_PHI == {"18.8": .85, "chapter_15": .75}
