"""Member shear under ACI 318-25. No model solve or dependence on saved buildings."""
from types import SimpleNamespace as NS

import pytest

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design import Group_Capacity as gc
from Design import SMRF_Beam_Shear_Phi as beam
from Design import SMRF_Capacity_Design as cd
from Design import SMRF_Conventional_Detail as conventional
from Design import SMRF_Joints as joints


@pytest.fixture
def active(monkeypatch):
    monkeypatch.setattr(conventional, "active", lambda: True)
    with aci.use("318-25"):
        yield


def inputs():
    design = NS(top_bars=4, bot_bars=4, bar_size=6, h_in=22., stirrup_legs=3, stirrup_bar_size=4,
                stirrup_spacing_in=3.)
    state = NS(member=lambda tag: NS(member_tag=tag, design=design))
    strengths = {tag: dict(mn_positive_kip_in=4112.433, mn_negative_kip_in=6334.309,
                           tension_steel_hogging_in2=5.36) for tag in (175, 176)}
    members = [dict(member_tag=tag, clear_span_in=303., gravity_family=family,
                    gravity_reactions_kip=[20., -37.437 if tag == 175 else 10.])
               for tag in strengths for family in ("seismic_high_gravity", "seismic_low_gravity")]

    def action(cid, ex):
        return dict(id=cid, ex=ex, ey=0., analysis_succeeded=True, axial_reference="joint_faces",
                    members={str(tag): dict(axial_i_kip=0., axial_j_kip=0.,
                                            floor_actions=dict(n_diaphragm_kip=0.)) for tag in strengths})

    actions = [action("gravity", 0.), action("E", 1.), action("-E", -1.)]
    compat = [action(f"compatibility_{family}_gravity_{axis}{sign}", 0.)
              for family in ("high", "low") for axis in ("x", "y") for sign in ("+", "-")]
    return dict(state=state, strengths=strengths, members=members, actions=actions,
                expected_ids=[a["id"] for a in actions], compatibility={"cases": compat}, gravity=True,
                torsion=dict(at_per_in2=.009702123, side_bars={"area_per_side_in2": 1.}))


def selection(check, **options):
    params = dict(bw=12., d=17., fc=6., fy=60., bar_size=6, clear_cover_in=1.5, top_bars=4, bot_bars=4,
                  worst_ve=79.588, worst_mechanism=42.151, transverse_rule=cd.BEAM_TRANSVERSE_GRAVITY,
                  torsion_at_per_in=check["torsion_at_per_in"], phi_check=check)
    return cd.select_beam_hoops(**{**params, **options})


def test_gravity_member_governs_both_directions_and_reselects(active):
    args = inputs()
    args["actions"][0]["members"]["175"]["axial_i_kip"] = 500.  # gravity-only case
    check = beam.beam_phi_demand(**args)
    assert check["status"] == "evaluated" and check["governing_member"] == 175
    assert check["max_vmn_kip"] == pytest.approx(37.437 + (4112.433 + 6334.309) / 303)
    assert check["members"]["176"]["vmn_kip"] == pytest.approx(20. + (4112.433 + 6334.309) / 303)
    result = selection(check)
    design = args["state"].member(175).design
    beam.finish_beam_phi(check, result, design, 17.)
    assert result["phi"] == check["installed_phi"] == .75
    assert result["vc_kip"] == 0 and result["ve_kip"] == 79.588
    assert check["selected_vs_net_kip"] == pytest.approx(123.3115, abs=1e-4)
    assert result["hoops"]["phi_vn_kip"] == pytest.approx(.75 * check["selected_vs_net_kip"])
    # The selected proof cannot be transferred to a lighter installed cage.
    design.stirrup_spacing_in = 7.  # net Vs = 57.74 kip, between the two members' VMn values
    beam.finish_beam_phi(check, result, design, 17.)
    assert result["phi"] == .75 and check["installed_phi"] == .60
    assert check["members"]["176"]["installed_phi"] == .75


def test_frame_collector_force_and_full_steel_bound(active):
    args = inputs()
    args.update(gravity=False, compatibility=None)
    args["actions"][-1]["members"]["175"]["floor_actions"]["n_diaphragm_kip"] = 6.
    args["actions"][-1]["members"]["175"]["axial_j_kip"] = 10.
    row = beam.beam_phi_demand(**args)["members"]["175"]
    assert (row["axial_min_kip"], row["axial_max_kip"]) == (-6., 16.)
    expected = (8 * .44 + 2.) * sp.FY_KSI + (5.36 - 4 * .44) * sp.SLAB_FY_KSI
    assert row["mn_sum_kip_in"] == pytest.approx(22 * (expected + 16))
    assert row["vmn_kip"] == pytest.approx(37.437 + row["mn_sum_kip_in"] / 303)


@pytest.mark.parametrize("problem", ["expected", "duplicate", "axial", "diaphragm", "compatibility", "reaction"])
def test_incomplete_evidence_falls_back(active, problem):
    args = inputs()
    if problem == "expected":
        args["actions"].pop()
    elif problem == "duplicate":
        args["actions"].append(args["actions"][1])
    elif problem == "axial":
        args["actions"][1]["members"]["175"]["axial_j_kip"] = float("nan")
    elif problem == "diaphragm":
        args["actions"][1]["members"]["175"].pop("floor_actions")
    elif problem == "compatibility":
        args["compatibility"]["cases"].pop()
    else:
        args["members"].pop()
    check = beam.beam_phi_demand(**args)
    assert check["status"] == "unverified" and selection(check)["phi"] == .60


def test_section_limit_equality_and_shortfall_validation(active):
    check = beam.beam_phi_demand(**inputs())
    limit = selection(check)["vs_limit_kip"]
    check["max_vmn_kip"] = limit
    result = selection(check, worst_ve=100., worst_mechanism=60.)
    assert result["phi"] == .75 and not result["section_adequate"]
    fields = gc.beam_shear_fields({**result, "phi_check": check})
    assert joints._shear_shortfall(fields)["phi_vn_kip"] == pytest.approx(.75 * limit)
    fields["shear_capacity_outcome"]["max_vmn_kip"] += .01
    with pytest.raises(ValueError):
        joints._shear_shortfall(fields)
    check["max_vmn_kip"] = limit + .01
    assert selection(check)["phi"] == .60


def test_unavailable_hoop_is_not_eligible(active):
    check = beam.beam_phi_demand(**inputs())
    result = selection(check, torsion_at_per_in=.5)
    assert result["phi"] == .60 and result["hoops"] is None


def test_legacy_and_unproven_paths():
    check = beam.beam_phi_demand(**inputs())
    assert "phi" not in selection(check)
    assert selection(check) == selection(check, phi_check=None)
