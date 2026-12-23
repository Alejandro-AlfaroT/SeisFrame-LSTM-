"""Hand takeoff for installed local bars. No frame or plate solves."""
import hashlib
import json

import pytest

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design import Grouped_Design as gd
from Design import SMRF_Conventional_Detail as detail
from Design import SMRF_Joint_Mat_Physical as physical
from Design import SMRF_Slab_Integrity as integrity
from Model import Member_Groups as mg
from tests import grouped_fixture as gf


@pytest.fixture
def placed(monkeypatch):
    with gf.frame(DETAIL_BASIS=detail.BASIS), aci.use("318-25"), mg.installed(gf.uniform_state()):
        state = mg.active()
        names = ("x_bottom", "x_top", "y_bottom", "y_top")
        layout = {"placement_policy": aci.LOCAL_PLACEMENT,
                  "layers": {k: {"area_in2_per_ft": .2, "bar_size": 4, "spacing_in": 12.,
                                 "minimum_clear_spacing_in": 1.} for k in names}}
        sp.SLAB_REINFORCEMENT = {"layout": layout}
        floors = {}
        for k in range(1, sp.NUM_FLOOR+1):
            layers = {name: {"bar_size": 4, "bar_cut_length_in": 100. if name.startswith("x") else 200.,
                             "phase_in": 1., "global_transverse_coordinates_in": [1., 13.],
                             "supplemental_indices": [], "transverse_interval_in": [0., 14.],
                             "placement_policy": aci.LOCAL_PLACEMENT, "hook_tail_fits": True,
                             "straight_run_interval_in": [0., 80.], "hook_vertical_axes_in": [-2., 82.],
                             "centroid_from_top_in": 1., "spacing_in": 12., "db_in": .5} for name in names}
            floors[str(k)] = {"layers": layers, "footprint": {}}
        floors["1"]["layers"]["x_bottom"].update(global_transverse_coordinates_in=[1., 6., 13.],
                                                   supplemental_indices=[1])
        placement = {"state_identity": state.identity(), "floors": floors, "status": "pass", "method": "fixture"}
        layout["installed_paths"] = integrity._placement_summary(placement, layout)
        placement["layout_sha256"] = hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        monkeypatch.setattr(physical, "global_mat_placement", lambda s: placement)
        yield state, placement


def test_grouped_count_includes_each_extra_bar_once(placed):
    state, _ = placed
    q = gd.quantities(state, slab_reinforcement=sp.SLAB_REINFORCEMENT)
    inventory = q["slab_physical_quantities"]
    # Each floor has four 100 in X and four 200 in Y bars, plus one 100 in X on floor 1 only.
    volume = .2 * (sp.NUM_FLOOR * 1200. + 100.)
    assert inventory["bars"] == 8 * sp.NUM_FLOOR + 1
    assert inventory["supplemental_bars"] == 1
    assert inventory["supplemental_steel_volume_in3"] == pytest.approx(20.)
    assert q["slab_steel_in3"] == pytest.approx(volume)
    assert q["total_steel_in3"] == pytest.approx(q["frame_steel_in3"] + volume)
    assert q["slab_steel_lb"] == pytest.approx(volume * 490. / 1728.)
    with pytest.raises(ValueError, match="inventory"):
        detail.slab_steel_volume_in3(sp.SLAB_REINFORCEMENT["layout"], [1000.])


@pytest.mark.parametrize("issue", ["partial", "stale", "moved", "duplicated", "failed"])
def test_unsupported_placement_does_not_revert_to_uniform_takeoff(placed, issue):
    state, placement = placed
    if issue == "partial":
        del placement["floors"]["1"]
    elif issue == "stale":
        placement["layout_sha256"] = "other"
    elif issue == "moved":
        placement["floors"]["1"]["layers"]["x_bottom"]["global_transverse_coordinates_in"][1] = 7.
    elif issue == "duplicated":
        placement["floors"]["1"]["layers"]["x_bottom"]["supplemental_indices"] = [1, 1]
    else:
        placement["status"] = "fail"
    q = gd.quantities(state, slab_reinforcement=sp.SLAB_REINFORCEMENT)
    assert q["slab_physical_quantities"]["status"] == "not_evaluated"
    assert q["slab_steel_in3"] is q["slab_steel_lb"] is q["total_steel_in3"] is None
