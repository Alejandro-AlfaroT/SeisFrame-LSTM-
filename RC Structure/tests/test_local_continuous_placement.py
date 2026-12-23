"""Geometry-only checks for opt-in continuous supplemental slab reinforcement."""
from copy import deepcopy

import pytest

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design import Group_Capacity as capacity
from Design import SMRF_Conventional_Detail as detail
from Design import SMRF_Joint_Mat_Physical as physical
from Design import SMRF_Local_Continuous_Mats as local
from Design import SMRF_Slab_Integrity as integrity
from Design import SMRF_Slab_Reinforcement as slab
from Design import SMRF_Splice_Physical as splice
from Model import Member_Groups as mg
from tests import grouped_fixture as gf
from tests.test_smrf_slab_reinforcement import inputs


@pytest.fixture
def floor():
    with gf.frame(DETAIL_BASIS=detail.BASIS, BAR_POSITION_GRID_IN=.5), aci.use("318-25"), mg.installed(gf.uniform_state()) as state:
        data = inputs(thickness_in=gf.SLAB)
        pitches = dict(x_top=12., x_bottom=12., y_top=9., y_bottom=12.)
        layout = slab.computed_layout(data, 4, pitches)
        layout["placement_policy"] = aci.LOCAL_PLACEMENT
        sp.SLAB_REINFORCEMENT = {"layout": layout, "inputs": {"slab": data}}
        yield state, layout, data


def test_supplemented_inventory_fits_and_replays(floor):
    state, layout, data = floor
    trial = integrity.trial_integrity(state, layout, data)
    assert trial["status"] == "pass"
    layout["installed_paths"] = trial["installed_paths"]
    placed = physical.global_mat_placement(state)
    assert placed["status"] == "pass"
    for record in placed["floors"].values():
        for name, mat in record["layers"].items():
            coords = mat["global_transverse_coordinates_in"]
            extra = set(mat["supplemental_indices"])
            low, high = mat["transverse_interval_in"]
            nominal = layout["layers"][name]["spacing_in"]
            assert low <= coords[0] <= low + nominal / 2
            assert high - nominal / 2 <= coords[-1] <= high
            assert mat["hook_tail_fits"] and mat["phase_rule"] == "columns_and_swept_parallel_lanes"
            assert all(3. <= b - a <= nominal for a, b in zip(coords, coords[1:]))
            if name.endswith("bottom"):
                # The two outside support lines each receive one additional run.
                assert extra == {0, len(coords)-1}
                base = coords[1:-1]
                assert all(b - a == 12. for a, b in zip(base, base[1:]))
            else:
                assert not extra
    assert placed["layers"]["y_top"]["base_pattern"] == "redistributed_base"
    assert placed["layers"]["y_top"]["minimum_spacing_in"] < 9.
    installed = integrity.installed_integrity_row(state, layout)
    assert installed["status"] == "pass"
    assert installed["details"]["joint_axis_count"] == 2 * gf.NZ * (gf.NX+1) * (gf.NY+1)
    assert installed["details"]["installed_paths"] == trial["installed_paths"]


def test_mat_segments_and_effective_flange_use_same_extra_bar(floor):
    state, _, _ = floor
    placed = physical.global_mat_placement(state)
    joint = next(j for j in capacity.joint_inventory(state)["joints"]
                 if j["grid_i"] == j["grid_j"] == 0 and j["level"] == 1)
    segments = physical.joint_mat_segments(joint, placed)
    assert segments["status"] == "pass"
    assert "slab/x_bottom/0" in {tube["id"] for tube in segments["segments"]}
    inventory = physical.member_slab_inventory(joint["beams"]["x"][0], {"overhangs": []}, placed)
    assert inventory["status"] == "pass"
    assert inventory["layers"]["bottom"]["supplemental_count"] == 1
    assert [b["id"] for b in inventory["bars"] if b["supplemental"]] == ["floor_1/slab/x_bottom/0"]


def test_missing_lane_evidence_never_falls_back_to_columns_only(floor, monkeypatch):
    state, _, _ = floor
    assert physical.global_mat_placement(state)["status"] == "pass"
    lanes = deepcopy(splice.group_beam_lanes(state))
    for member in lanes.values():
        member["status"] = "unknown"
    monkeypatch.setattr(splice, "group_beam_lanes", lambda _: lanes)
    failed = physical.global_mat_placement(state)
    assert failed["status"] == "fail"
    assert all("lane inventory" in mat["reason"] for mat in failed["layers"].values())
    assert physical.mat_quantities(failed)["steel_volume_in3"] is None


def test_cache_cannot_replay_opt_in_geometry_as_legacy(floor):
    state, _, _ = floor
    assert physical.global_mat_placement(state)["status"] == "pass"
    with aci.use("318-19"), pytest.raises(ValueError, match="incompatible"):
        physical.global_mat_placement(state)


def test_missing_pair_and_blocked_corridor_do_not_relax_pitch():
    # Two possible lanes lie too close together. They cannot both be counted.
    assert local._supplement([0, 12], {0, 5, 6, 12}, [(4, 8)], 3) is None
    assert local._supplement([0, 12], {0, 4, 8, 12}, [(4, 8)], 3) == ([0, 4, 8, 12], {4, 8})
    # A five-step jump would be needed here. Maximum spacing is four.
    assert local._redistribute({0, 4, 9, 12}, 0, 12, 2, 4) == []
