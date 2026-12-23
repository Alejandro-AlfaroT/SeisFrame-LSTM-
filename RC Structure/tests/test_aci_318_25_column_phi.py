"""ACI 318-25 column shear-factor checks on synthetic grouped actions."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design import Column_Shear_Phi as phi
from Design import Group_Capacity as groups
from Design import SMRF_Capacity_Design as cd
from Design import SMRF_Conventional_Detail as conventional
from Model import Member_Groups as mg


def _action(name, p, ex):
    return dict(id=name, ex=ex, ey=0, axial_reference="joint_faces", analysis_succeeded=True,
                members={str(t): dict(member_type="column", axial_i_kip=p+t, axial_j_kip=p+t-5.,
                                      local_force_kip_kipin=[0.] * 12) for t in (1, 2)})


@pytest.fixture
def group(monkeypatch):
    for attr, val in dict(STORY_H=168., NUM_BAY_X=3, NUM_BAY_Y=3, NUM_FLOOR=6,
                          SLAB_THICKNESS_IN=7., MODULE_GRID=.5, FY_KSI=60., FYT_KSI=60.).items():
        monkeypatch.setattr(sp, attr, val)
    monkeypatch.setattr(conventional, "active", lambda: True)
    monkeypatch.setattr(groups, "column_clear_heights", lambda m: {"face": 148.-m.tag, "physical": 158.-m.tag})
    column = mg.MemberDesign("column", 28., 28., 6., 9, 3, 3, 1, 5, 3, 4., (3, 3))
    state = SimpleNamespace(policy_id=mg.SYSTEM_POLICY_ID, designs={"c": column},
                            groups={"c": {"member_tags": [1, 2], "stories_or_floors": [1]}},
                            member=lambda tag: SimpleNamespace(story_or_floor=1, tag=tag),
                            system_of=lambda gid: mg.SYSTEM_SFRS)
    actions = [_action("gravity", 500, 0), _action("plus", 350, 1), _action("minus", -20, -1)]
    cfg = SimpleNamespace(capacity=SimpleNamespace(column_clear_height_convention=cd.CLEAR_HEIGHT_PHYSICAL))

    def run(compatibility=None):
        with aci.use("318-25"):
            return groups.column_group_capacity("c", state, actions, cfg, expected_ids=["gravity", "plus", "minus"],
                                                compatibility=compatibility)

    return state, actions, run


def test_column_member_axial_ranges_and_selected_screen(group):
    _, _, run = group
    result = run()
    assert result["phi"] == result["phi_check"]["installed_phi"] == .75
    for axis in ("x", "y"):
        story = result["stories"][axis][1]
        a, b = story["phi_checks"]
        assert (a["clear_height_in"], b["clear_height_in"]) == (157., 156.)
        assert a["axial_ranges_kip"] == {"i": [-19., 351.], "j": [-24., 346.]}
        # Gravity-only compression of 501 kip belongs to Mpr, not the Mn factor test.
        assert story["axial_max_kip"] == 502.
        assert a["v_mn_kip"] == pytest.approx((9726.50237938 + 9674.96047051) / 157.)
        assert story["ve_kip"] > a["v_mn_kip"]
        assert story["phi"] == a["phi"] == b["phi"] == .75
        screen = result["screen"]["rows"][axis][1]
        assert screen["phi_vn_capped_kip"] == pytest.approx(.75 * (screen["vc_kip"] + screen["vs_counted_kip"]))


def test_installed_directional_cage_cannot_borrow_strength_from_selected_cage(group):
    state, _, run = group
    state.designs["c"] = replace(state.designs["c"], stirrup_bar_size=4, stirrup_legs_by_direction=(4, 2),
                                  stirrup_legs=2, stirrup_spacing_in=6.)
    result = run()
    assert result["phi"] == .75 and result["phi_check"]["installed_phi"] == .60
    x, y = [result["stories"][axis][1]["phi_checks"][0]["installed"] for axis in ("x", "y")]
    assert x["vn_kip"] == pytest.approx(2 * y["vn_kip"])
    assert x["phi"] == .75 and y["phi"] == .60
    assert y["reason"] == "nominal_shear_below_mechanism"


def test_no_earthquake_evidence_retains_conservative_design(group):
    _, actions, run = group
    for action in actions:
        action["ex"] = 0.
    result = run()
    assert result["phi_check"]["installed_phi"] == result["phi"] == .60
    assert result["stories"]["x"][1]["phi_checks"][0]["reason"] == "no combinations including E"
    assert result["stories"]["x"][1]["phi"] == .60


def test_gravity_compatibility_inventory_and_ranges(group):
    state, _, run = group
    state.system_of = lambda gid: mg.SYSTEM_GRAVITY
    cases = [_action(f"compatibility_{family}_gravity_{axis}{sign}", 375., 0.)
             for family in ("low", "high") for axis in ("x", "y") for sign in ("+", "-")]
    assert run({"cases": cases[:-1]})["phi"] == .60
    result = run({"cases": cases})
    assert result["phi"] == .75
    assert result["stories"]["y"][1]["phi_checks"][0]["axial_ranges_kip"]["i"] == [-19., 376.]


def test_failed_trial_is_reselected_conservatively(group, monkeypatch):
    _, _, run = group
    monkeypatch.setattr(groups, "column_clear_heights", lambda m: {"face": 40., "physical": 40.})
    result = run()
    assert result["phi"] == .60
    assert result["phi_check"]["rejected_trial"]["reason"] == "no transverse cage selected"
    assert result["stories"]["x"][1]["phi"] == .60
    assert not result["section_adequate"]


def test_nominal_equality_and_independent_section_limit(group):
    state, _, run = group
    result = run()
    row = result["stories"]["x"][1]["phi_checks"][0]
    design = state.designs["c"]
    ctx = dict(fc_ksi=design.fc_ksi, fyt_ksi=sp.FYT_KSI, bar_size=design.bar_size, offset_in=3.)
    ties = result["hoops"]
    def check(value):
        return phi._cage_check({**row, "v_mn_kip": value}, ctx, result, ties)
    assert check(row["vn_kip"])["phi"] == .75
    assert check(row["vn_kip"] + 1.e-8)["phi"] == .60
    result["vs_limit_by_direction_kip"]["x"] = row["vn_kip"] - 1.
    assert check(row["vn_kip"])["reason"] == "section_limit_below_mechanism"


def test_asymmetric_nominal_sway_uses_interior_maximum():
    layers = [(3., 3.), (2., 14.), (1., 25.)]
    section = dict(b_in=28., h_in=28., fc_ksi=6., fy_ksi=60., es_ksi=29000., layers=layers)
    ranges = {"i": [-100., 3000.], "j": [-100., 500.]}
    row = phi._nominal_mechanism(section, ranges, 120.)
    ends = row["mn_by_end_and_sense"]
    peak = ends["i"]["positive"]
    assert -100. < peak["at_axial_kip"] < 3000.
    for p in ranges["i"]:
        assert peak["mn_kip_in"] > cd.section_moment_at_axial(28., 28., 6., 60., 29000., layers, p)
    assert row["sway_shear_kip"]["positive"] > row["sway_shear_kip"]["negative"]
    assert row["v_mn_kip"] == pytest.approx((peak["mn_kip_in"] + ends["j"]["negative"]["mn_kip_in"]) / 120.)


def test_outside_nominal_domain_never_uses_probable_strength_to_qualify(group):
    _, actions, run = group
    # Eight #9 bars have 480 kip nominal tensile strength and 600 kip probable.
    for m in actions[-1]["members"].values():
        m["axial_i_kip"] = -500.
    result = run()
    assert result["phi"] == result["phi_check"]["installed_phi"] == .60
    assert result["stories"]["x"][1]["phi_checks"][0]["reason"].startswith("outside nominal")
