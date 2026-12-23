"""Hand checks and small geometric fixtures only. No frame or plate solve."""
import math
from types import SimpleNamespace

import pytest

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design import SMRF_Beam_Slab_Strength as strength
from Design import SMRF_Conventional_Floor as floor
from Design import SMRF_Slab_Integrity as integrity
from Design import SMRF_Slab_Local_Shear as shear
from Design import SMRF_Slab_Reinforcement as slab
from Design.SMRF_Actual_Bar_Development import hook_tension
from Design.SMRF_Roof_Anchorage import headed_development
from Model import Member_Bar_Layers as layers
from Model import Member_Groups as mg
from tests import grouped_fixture as gf
from tests.test_smrf_slab_reinforcement import CORNERS, evidence, inputs


@pytest.mark.parametrize("depth, ratio", [(6., 1.), (10., 1.), (20., 2/3)])
def test_size_effect_reaches_strip_cut_punching_and_local_steel(depth, ratio):
    footprint = dict(x_min_in=-100., x_max_in=100., y_min_in=-100., y_max_in=100.)
    legacy = slab.one_way_shear_strength(6., depth, 0.2)
    assert legacy["lambda_s"] == pytest.approx(math.sqrt(ratio))
    with aci.use("318-25"):
        strip = slab.one_way_shear_strength(6., depth, 0.2)
        cut = shear.check_one_way_strength(fc_ksi=6., slab_thickness_in=depth+2, cut_width_in=12.,
                                           effective_depth_in=depth, developed_tension_area_in2=.2,
                                           n_tension_kip=0., q_vertical_kip=2.)
        assert cut["lambda_s"] == strip["lambda_s"] == pytest.approx(ratio)
        assert cut["phi_vc_kip"] == pytest.approx(strip["phi_vc_kip_per_ft"])
        perimeter = shear.critical_perimeter(footprint, column_x_in=0., column_y_in=0., column_h_x_in=24.,
                                            column_b_y_in=24., effective_depth_x_in=depth, effective_depth_y_in=depth)
        punch = shear.check_two_way_strength(perimeter, fc_ksi=6., slab_resultant_kip_kipin=[10.,0.,0.],
                                              direct_shear_peak_ksi=0.)
        assert punch["lambda_s"] == pytest.approx(ratio)
        trigger = .75 * 2 * ratio * math.sqrt(6000) / 1000
        for stress, required in [(trigger, False), (trigger+1e-6, True)]:
            result = shear.local_minimum_steel(perimeter, footprint, slab_thickness_in=depth+2,
                                               fc_ksi=6., fy_ksi=60., vuv_ksi=stress, provided_developed_area_in2={})
            assert result["triggered"] is required
    assert legacy == slab.one_way_shear_strength(6., depth, 0.2)


def _hook(**kwargs):
    args = dict(db_in=.5,bar_size=4,fy_ksi=60.,fc_ksi=6.,minimum_hook_spacing_in=6.,
                side_cover_in=3.,top_bottom_cover_in=1.,radius_in=1.75,extension_in=6.,
                tail_fits=True,available_in=9.)
    return hook_tension(**{**args, **kwargs})


def test_hooks_distinguish_ordinary_and_integrity_stress():
    assert _hook()["ldh_required_in"] == 6.
    with aci.use("318-25"):
        ordinary = _hook()
        required = _hook(exterior_integrity=True)
        assert ordinary["ldh_required_in"] == pytest.approx(7.745966692)
        assert required["ldh_required_in"] == pytest.approx(9.682458366)
        assert (ordinary["status"], required["status"]) == ("pass", "fail")
        assert _hook(exterior_integrity=True, available_in=required["ldh_required_in"])["status"] == "pass"
        assert _hook(side_cover_in=2.49)["status"] == "unknown"
        assert _hook(side_cover_in=2.5)["status"] == "pass"
        assert _hook(side_cover_in=2.49, top_bottom_cover_in=2.5)["status"] == "pass"
        assert _hook(tail_fits=False)["status"] == "fail"
        assert _hook(side_cover_in=math.nan)["status"] == "unknown"
        assert strength.hook_development_length_in(4,6.,60.,2.,1.25)[0] == ordinary["ldh_required_in"]
        length, factors = strength.hook_development_length_in(10,12.,60.,6.)
        assert length == pytest.approx(60000*1.15*1.27/(50*100))
        assert "psi_o" not in factors and factors["psi_r"] == factors["psi_cc"] == 1.


def test_strip_selector_reserves_integrity_length_without_reducing_ordinary_credit():
    ctx = dict(clear_span_x_in=120., clear_span_y_in=130., beam_width_in=12.5,
               alpha_f_min=3., alpha_f_l2_l1_min=3., thickness_screen_passed=True,
               column_core_width_in=18., two_way_shear_path_assessed=True, slab_column_local_steel_assessed=True,
               columns_at_beam_intersections=True, beam_clear_cover_in=1.5, beam_hoop_diameter_in=.5,
               fc_beam_ksi=6., perimeter_hook_corners=CORNERS)
    data = inputs(fc_ksi=6.)
    loads = evidence(data,mu=0.,vu=0.)
    old = slab.design_slab_reinforcement(data,loads,context=ctx)
    assert old["layout"] is not None
    with aci.use("318-25"):
        assert slab.slab_strength_eligibility(old)["reason_code"] == "slab_edition_mismatch"
        screen = slab.design_slab_reinforcement(data,loads,context=ctx)
        assert screen["layout"] is None  # 9 in after bottom stagger
        ordinary = strength.perimeter_slab_bar_anchorage(old["layout"],"x",12.5,1.5,.5,6.,60.)
        assert ordinary["developed"] and not ordinary["integrity_verified"]
        assert ordinary["psi_o"] is None
        record = slab.design_slab_reinforcement(data,loads,context={**ctx, "beam_width_in": 18.})
        assert record["method_version"] == slab.METHOD_2025
        assert slab.evaluate_slab_reinforcement(record)[0]["status"] == "pass"
        row = next(c for c in record["checks"] if c["id"] == "slab_integrity_bottom_bars_through_column")
        assert not row["details"]["installed_count_verified"]
    assert slab.slab_strength_eligibility(record)["reason_code"] == "slab_edition_mismatch"
    assert old == slab.design_slab_reinforcement(data,loads,context=ctx)


@pytest.mark.parametrize("spacing, psi", [(3.,1.6), (6.,1.25), (8.,1.), (9.,1.)])
def test_headed_spacing_no_parallel_tie_credit(spacing,psi):
    design = SimpleNamespace(bar_size=8, fc_ksi=6., b_in=26., h_in=26.)
    coords = [{"x_in":0.,"y_in":10.}, {"x_in":spacing,"y_in":10.}]
    legacy = headed_development(design,coords,60.)
    with aci.use("318-25"):
        row = headed_development(design,coords,60.)
        assert row["psi_p"] == pytest.approx(psi)
        assert row["tension_ldt_in"] == pytest.approx(75000 * psi * 1.25 / (90 * math.sqrt(6000)))
    assert legacy == headed_development(design,coords,60.)


def test_installed_grid_checks_both_axes_and_exterior_ends(monkeypatch):
    monkeypatch.setattr(layers,"joint_inventory",lambda *_: None)
    monkeypatch.setattr(sp,"NUM_BAY_X",2)
    monkeypatch.setattr(sp,"NUM_BAY_Y",2)
    monkeypatch.setattr(sp,"BAY_X",120.)
    monkeypatch.setattr(sp,"BAY_Y",120.)
    support = SimpleNamespace(design=SimpleNamespace(b_in=14.,h_in=20.,fc_ksi=6.))
    core = SimpleNamespace(design=SimpleNamespace(bar_size=8,b_in=26.,h_in=26.,fc_ksi=6.,
                                               stirrup_bar_size=4,top_bars=3,bot_bars=3,side_bars=1))
    joint = dict(id="j", grid_i=0,grid_j=0,level=1,core=core,beams={"x":[support],"y":[support]})
    mat = dict(db_in=.5,bar_size=4,phase_in=0.,spacing_in=6.,hook_vertical_axes_in=[-3.25,243.25],
               hook_radius_in=1.75,hook_extension_in=6.,hook_tail_fits=True,
               straight_run_interval_in=[-1.5,241.5],hook_tail_depth_in=13.75,centroid_from_top_in=6.)
    placed = {"footprint":dict(x_min_in=-7., x_max_in=247., y_min_in=-7., y_max_in=247.),
              "layers":{"x_bottom":dict(mat,runs_along="x",global_transverse_coordinates_in=[0.,6.]),
                        "y_bottom":dict(mat,runs_along="y",global_transverse_coordinates_in=[0.])}}
    with aci.use("318-25"):
        def check(axis):
            return integrity._axis_evidence(joint,axis,placed,6.,60.)

        assert check("x")["status"] == "pass"
        assert check("y")["status"] == "fail"
        placed["layers"]["x_bottom"]["hook_vertical_axes_in"] = [-2.,243.25]
        assert check("x")["count"] == 0
        joint["grid_i"] = 2
        assert check("x")["status"] == "pass"
        placed["layers"]["x_bottom"]["global_transverse_coordinates_in"] = [0.,0.]
        with pytest.raises(ValueError):
            check("x")


@pytest.fixture
def grouped_floor(monkeypatch):
    for key, value in dict(NUM_BAY_X=gf.NX, NUM_BAY_Y=gf.NY, NUM_FLOOR=gf.NZ, BAY_X=gf.BAY_X, BAY_Y=gf.BAY_Y,
                           STORY_H=gf.STORY_H, SLAB_THICKNESS_IN=7., SLAB_FY_KSI=60., SLAB_REINFORCEMENT=None).items():
        monkeypatch.setattr(sp, key, value)
    with mg.installed(gf.uniform_state()) as state:
        yield state


def test_conventional_integrity_inventory_requires_matching_placement(monkeypatch, grouped_floor):
    name = ("floor", integrity.ROW_ID, "")
    assert name not in floor.floor_row_inventory()
    with aci.use("318-25"):
        assert name in floor.floor_row_inventory()
        assert integrity.installed_integrity_row(None,None)["status"] == "not_evaluated"
        data = inputs(thickness_in=7.)
        layout = slab.computed_layout(data,4,{f"{axis}_{face}":12 for axis in "xy" for face in ("top","bottom")})
        monkeypatch.setattr(sp, "SLAB_REINFORCEMENT", {"layout":layout,"inputs":{"slab":data}})
        state = grouped_floor
        row = integrity.installed_integrity_row(state,layout)
        assert row["status"] == "fail", row  # actual edge bars, despite 12 in pitch fitting in the core
        assert row["details"]["joint_axis_count"] == 2*gf.NZ*(gf.NX+1)*(gf.NY+1)
        assert len(row["details"]["governing"]["designated_bar_ids"]) < 2
        assert integrity.installed_integrity_row(state,{"layers":{}})["status"] == "not_evaluated"
        tighter = slab.computed_layout(data,4,{f"{axis}_{face}":8 for axis in "xy" for face in ("top","bottom")})
        monkeypatch.setattr(sp, "SLAB_REINFORCEMENT", {"layout":tighter,"inputs":{"slab":data}})
        row = integrity.installed_integrity_row(state,tighter)
        assert row["status"] == "pass", row
        assert row["details"]["governing"]["stress_ksi"] == 75.
        assert len(row["details"]["governing"]["designated_bar_ids"]) == 2
    assert name not in floor.floor_row_inventory()


def test_grouped_selector_tightens_only_missing_layers_and_replays(monkeypatch, grouped_floor):
    ctx = dict(clear_span_x_in=214., clear_span_y_in=190., beam_width_in=18.,
               alpha_f_min=3., alpha_f_l2_l1_min=3., thickness_screen_passed=True,
               column_core_width_in=18., two_way_shear_path_assessed=True, slab_column_local_steel_assessed=True,
               columns_at_beam_intersections=True, beam_clear_cover_in=1.5, beam_hoop_diameter_in=.5,
               fc_beam_ksi=4., perimeter_hook_corners=CORNERS)
    data = inputs(thickness_in=7.)
    loads = evidence(data, mu=0., vu=0.)
    requirement = dict(version=floor.DIAPHRAGM_REQUIREMENT_VERSION, fpx_kip=10.,
                       plan_in={"x": gf.NX*gf.BAY_X, "y": gf.NY*gf.BAY_Y}, edge_flange_in={"x":18., "y":18.},
                       thickness_in=7., slab_fc_ksi=4., fy_ksi=60., gravity_ratio=.9)

    def design(spacings):
        policy = dict(bar_sizes=[4], spacing_options_in=spacings, diaphragm=requirement)
        return slab.design_slab_reinforcement(data, loads, policy, ctx)

    old = design([12., 8.])
    assert "integrity_selection" not in old
    assert all(layer["spacing_in"] == 12. for layer in old["layout"]["layers"].values())
    monkeypatch.setattr(sp, "SLAB_REINFORCEMENT", old)
    with aci.use("318-25"):
        result = design([12., 8.])
        trials = result["trial_history"][0]["integrity_trials"]
        assert [t["status"] for t in trials] == ["fail", "pass"], trials
        assert trials[0]["retry_layers"] == ["x_bottom", "y_bottom"]
        assert result["integrity_selection"]["met"]
        assert sp.SLAB_REINFORCEMENT is old
        layout = result["layout"]
        for axis in ("x", "y"):
            assert layout["layers"][axis + "_top"]["spacing_in"] == 12.
            assert layout["layers"][axis + "_bottom"]["spacing_in"] == 8.
            mat = floor.diaphragm_mat_capacity(layout, axis, requirement)
            saved = result["diaphragm_selection"]["axes"][axis]
            assert saved["met"] and saved["flexure_capacity_kip"] == mat["flexure"]["capacity_kip"]
        monkeypatch.setattr(sp, "SLAB_REINFORCEMENT", result)
        assert slab.evaluate_slab_reinforcement(result)[0]["status"] == "pass"
        assert sp.SLAB_REINFORCEMENT is result
        assert integrity.installed_integrity_row(grouped_floor, layout)["status"] == "pass"
        # A pitch can fail to clear the column cage even when it provides more steel.
        # For this plan only the x mats lack a phase at 10 in. The y top stays at 10 in.
        phased = design([10., 8.])
        first = phased["trial_history"][0]["integrity_trials"][0]
        assert first["status"] == "not_evaluated" and first["retry_layers"] == ["x_bottom", "x_top"]
        assert phased["integrity_selection"]["met"]
        assert phased["layout"]["layers"]["x_top"]["spacing_in"] == 8.
        assert phased["layout"]["layers"]["y_top"]["spacing_in"] == 10.
        default = slab.design_slab_reinforcement(data, loads, context=ctx)
        assert default["integrity_selection"]["met"]
        assert slab.evaluate_slab_reinforcement(default)[0]["status"] == "pass"
        blocked = design([12.])
        assert blocked["strip_screen_passed"] and not blocked["screen_passed"]
        assert not blocked["integrity_selection"]["met"]
        assert sp.SLAB_REINFORCEMENT is result
        monkeypatch.setattr(sp, "SLAB_REINFORCEMENT", blocked)
        assert integrity.installed_integrity_row(grouped_floor, blocked["layout"])["status"] == "fail"
        # The same base pitches can qualify with continuous extras and a different
        # grid. A changed inventory must invalidate both replay and floor credit.
        local = slab.design_slab_reinforcement(data, loads, dict(
            bar_sizes=[4], spacing_options_in=[12.], diaphragm=requirement,
            placement_policy=aci.LOCAL_PLACEMENT), ctx)
        assert local["integrity_selection"]["met"]
        assert all(layer["spacing_in"] == 12. for layer in local["layout"]["layers"].values())
        paths = local["layout"]["installed_paths"]
        assert sum(paths["supplemental_bars"].values()) > 0
        monkeypatch.setattr(sp, "SLAB_REINFORCEMENT", local)
        assert slab.evaluate_slab_reinforcement(local)[0]["status"] == "pass"
        assert integrity.installed_integrity_row(grouped_floor, local["layout"])["status"] == "pass"
        paths["paths_sha256"] = "tampered"
        assert slab.evaluate_slab_reinforcement(local)[0]["status"] == "fail"
        assert integrity.installed_integrity_row(grouped_floor, local["layout"])["status"] == "not_evaluated"
    assert old == design([12., 8.])


def test_trial_restores_installed_layout_on_exception(monkeypatch, grouped_floor):
    def interrupted(*_):
        raise RuntimeError("geometry interrupted")

    monkeypatch.setattr(integrity, "installed_integrity_row", interrupted)
    with aci.use("318-25"), pytest.raises(RuntimeError, match="geometry interrupted"):
        integrity.trial_integrity(grouped_floor, {"layers": {}}, inputs())
    assert sp.SLAB_REINFORCEMENT is None
