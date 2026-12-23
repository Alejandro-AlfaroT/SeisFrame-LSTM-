"""Real nominal bar geometry, no structural solver."""
from copy import deepcopy
import pytest

from Design.SMRF_Beam_Laps import place_beam_laps
from Design import ACI_Edition as aci
from Design import Group_Capacity as gc
from Model.Member_Groups import MemberDesign


def _section(counts=(2, 2), legs=2):
    n = sum(counts)
    beam = MemberDesign("beam_x", 18., 28., 6., 8, n, n, 0, 4, legs, 4.)
    rows, bars = {}, []
    for face, sign in (("top", 1), ("bottom", -1)):
        offsets = [4., 8.][:len(counts)]
        rows[face] = {"per_layer": list(counts), "offsets_in": offsets,
                      "centroid_in": sum(x*k for x, k in zip(offsets, counts))/n}
        for i, count in enumerate(counts):
            for j, x in enumerate([-5., 5.][-count:]):
                bars.append(dict(id=f"{face}_{i}_{j}", face="interior" if i else face,
                                 source_face=face, index=j, row=i, x_in=x, y_in=sign*(14-offsets[i])))
    return beam, rows, {"status": "pass", "coordinates": bars, "rows": rows}


def _run(section, clear=240., **kw):
    return place_beam_laps(*section, lap_in=40., clear_span_in=clear, clear_cover_in=1.5,
                           aggregate_in=.75, spacing_in=4., mats=kw.pop("mats", ()), **kw)


def _byrule(result):
    return {c["rule"]: c for c in result["checks"]}


def test_stagger_keeps_bar_counts_alignment_and_hoop_pitch():
    section = _section()
    initial = deepcopy(section)
    result = _run(section, 196.)
    assert section == initial
    assert result["status"] == "pass" and result["stagger_laps"]
    assert result["proposed_interval_in"] == [56., 140.]
    assert len({p["main_id"] for p in result["pairs"]}) == 8
    assert len({p["closure"] for p in result["pairs"]}) == 2
    for p in result["pairs"]:
        assert abs(p["main_x_in"]-p["partner_x_in"]) == 1.
        assert p["z_interval_in"] in ([56., 96.], [100., 140.])
        matching = [q for q in result["pairs"] if q["face"] == p["face"] and q["main_x_in"] == p["main_x_in"]]
        assert len(matching) == 2
        assert all(q["partner_x_in"] == p["partner_x_in"] and q["z_interval_in"] == p["z_interval_in"]
                   for q in matching)
    assert _byrule(result)["lap_group_clear_spacing"]["detail"]["minimum_clear_in"] == 8.
    assert result["additional_transverse_steel_volume_in3"] == 0.


def test_single_station_keeps_length_but_detects_closure_clash():
    r = _run(_section(), 195.99)
    assert not r["stagger_laps"] and r["failure_rules"] == ["lap_bank_0_hoop_clearance"]
    assert _byrule(r)["lap_group_clear_spacing"]["detail"]["minimum_clear_in"] == 7.
    assert _byrule(r)["lap_bank_0_hoop_clearance"]["detail"]["collisions"]


def test_direction_of_upper_row_changes_across_faces():
    r = _run(_section((2, 1)))
    assert "top_lap_layer_alignment" in r["failure_rules"]
    assert _byrule(r)["bottom_lap_layer_alignment"]["passes"]
    assert _byrule(r)["top_lap_layer_alignment"]["detail"]["unmatched_upper_bars"] == ["top_0_0"]


def test_temporary_bars_never_support_third_hoop_leg():
    r = _run(_section(legs=3))
    assert r["failure_rules"] == ["beam_lap_permanent_cage"]
    assert r["unknown_rules"] == ["lap_bank_0_hoop_clearance"]
    assert _byrule(r)["top_lap_layer_alignment"]["passes"]


def test_missing_stale_or_truncated_evidence_cannot_pass():
    beam, rows, lane = _section()
    assert _run((beam, rows, None))["status"] == "not_evaluated"
    assert _run((beam, rows, lane), max_trials=1)["status"] == "not_evaluated"
    lane["coordinates"][1]["y_in"] -= .5
    assert _run((beam, rows, lane))["unknown_rules"] == ["beam_lap_main_inventory"]


def test_slab_collision_and_missing_placement_are_distinct():
    assert "beam_lap_slab_clearance" in _run(_section(), mats=None)["unknown_rules"]
    assert "beam_lap_slab_clearance" in _run(_section(), mats=(("x", -5., 10., .5),))["failure_rules"]
    near = _run(_section(), mats=(("x", -5.95, 10., .5),))
    assert "beam_lap_slab_clearance" in near["failure_rules"]
    gap = _byrule(near)["beam_lap_slab_clearance"]["detail"]["collisions"][0]
    assert 0 < gap["gap_in"] < gap["required_in"]


def test_wide_installed_hoops_fail_without_supplemental_steel():
    r = _run(_section(), enclosure_limit_in=3.)
    assert "beam_lap_hoop_spacing" in r["failure_rules"]
    assert r["additional_transverse_steel_volume_in3"] == 0


def test_conventional_group_member_uses_own_clear_span():
    beam, rows, lane = _section()
    with aci.use("318-25"), pytest.MonkeyPatch.context() as mp:
        mp.setattr(gc.bar_layers, "group_rows", lambda gid: rows)
        record = {"class_b_lap_top_in": 40., "class_b_lap_bottom_in": 32.,
                  "available_between_hinge_zones_in": 42., "lap_enclosure": {"applies": True, "satisfied": True}}
        r = gc._conventional_member_splice(beam, "beam", record, 196., 4., lane=lane, mats=())
        assert r["stagger_laps"] and r["status"] == "pass"
        assert gc._conventional_member_splice(beam, "beam", record, 154., 4., lane=lane, mats=())["status"] == "fail"
