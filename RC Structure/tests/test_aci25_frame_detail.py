"""Edition-dependent geometry and splice checks on prescribed sections, without a structural solve."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Design import ACI_Edition as aci
from Design import Grouped_Record as record
from Design import Grouped_Search as search
from Design import Section_Design as section
from Design import SMRF_Conventional_Detail as detail
from Design import SMRF_Transitions as transitions
from Design.SMRF_Coupler_Catalog import lookup_coupler
from Model import Member_Groups as mg
from Model import Member_Properties as mp


COLUMN = mg.MemberDesign("column", 30., 30., 6., 9, 4, 4, 2, 4, 3, 4., (3, 3))
BEAM = mg.MemberDesign("beam_x", 18., 28., 6., 8, 4, 4, 0, 4, 2, 4.)
SPEC = "ASTM A706 Grade 60"


def test_beam_minimum_at_both_sides_of_crossover():
    assert section.validate_rung((9., 18., 6.), "beam")
    assert section.beam_minimum_width_in(40.) == 10.
    with aci.use("318-25"):
        assert section.beam_minimum_width_in(18.) == 10.
        assert section.beam_minimum_width_in(40.) == 12.
        with pytest.raises(ValueError, match="18.6.2.1"):
            section.validate_rung((9., 18., 6.), "beam")
        assert section.validate_rung((10., 18., 6.), "beam")
        assert section.validate_rung((14., 28., 6.), "beam")
        assert section.validate_rung((16., 30., 6.), "beam")
    assert section.validate_rung((9., 18., 6.), "beam")


def _beam_group(monkeypatch, beam, system=mg.SYSTEM_SFRS):
    member = SimpleNamespace(member_type=beam.member_type, member_tag=17, story_or_floor=2, grid_i=1,
                             grid_j=1, design=beam, group_id="B")
    state = SimpleNamespace(groups={"B": {"member_tags": [17]}}, designs={"B": beam},
                            policy_id=mg.SYSTEM_POLICY_ID, system_of=lambda gid: system, member=lambda tag: member)
    data = {"materials": {"aggregate_size_in": .75, "beam_clear_cover_in": 1.5, "col_clear_cover_in": 1.5,
                          "fy_ksi": 60., "normalweight": True}, "geometry": {"bay_x_in": 240., "bay_y_in": 240.}}
    monkeypatch.setattr(search, "resized", lambda *args: state)
    monkeypatch.setattr(search, "_tied_groups", lambda *args: ["B"])
    monkeypatch.setattr(mg, "installed", lambda trial: nullcontext())
    monkeypatch.setattr(mp, "beam_clear_span_in", lambda member: 220.)
    monkeypatch.setattr(mp, "joint_core_column", lambda *args: SimpleNamespace(design=COLUMN, group_id="C"))
    monkeypatch.setattr(record.group_checks, "beam_group_representatives", lambda *args: [17])
    monkeypatch.setattr(record.group_checks, "beam_detailing_strengths", lambda *args: {})
    row = {"per_layer": [4], "layers": 1, "offsets_in": [2.5], "centroid_in": 2.5}
    monkeypatch.setattr(record.bar_layers, "arrangement", lambda: {"B": {"top": row, "bottom": row}})
    problem = search.beam_size_problem(state, "B", (beam.b_in, beam.h_in))
    rows = record.group_detailing_checks(data, state, {})
    return problem, {r["id"]: r for r in rows}


@pytest.mark.parametrize("axis,far,dimensions", [("x", (2, 2, 1), (12., 14.)), ("y", (2, 1, 2), (14., 12.))])
def test_projection_local_axes_and_far_end(monkeypatch, axis, far, dimensions):
    # c1=12, c2=14, so 9 in governs. The near end is wider and cannot certify the far end.
    monkeypatch.setattr(mp, "joint_core_dimensions", lambda *p: dimensions if p == far else (30., 30.))
    beam = replace(BEAM, member_type=f"beam_{axis}", b_in=33., h_in=44.)
    problem, legacy = _beam_group(monkeypatch, beam)
    assert problem is None
    assert legacy["beam.column_projection"]["status"] == "fail"
    with aci.use("318-25"):
        problem, rows = _beam_group(monkeypatch, beam)
        assert "18.6.2.1(c)" in problem
        check = rows["beam.column_projection"]
        assert check["status"] == "fail" and check["clause"] == "ACI 318-25 18.6.2.1(c)"
        assert (check["demand"], check["capacity"], check["details"]["member_tag"]) == (9.5, 9., 17)
        problem, rows = _beam_group(monkeypatch, replace(beam, b_in=32.))
        assert problem is None and rows["beam.column_projection"]["status"] == "pass"
        problem, gravity = _beam_group(monkeypatch, beam, mg.SYSTEM_GRAVITY)
        assert problem is None and "beam.column_projection" not in gravity and "beam.clear_span" not in gravity
        assert section.centered_beam_projection_in(36., 12., 24.) == (12., 12.)


def test_grouped_width_and_project_floor(monkeypatch):
    monkeypatch.setattr(mp, "joint_core_dimensions", lambda *args: (30., 30.))
    beam = replace(BEAM, b_in=9., h_in=18.)
    problem, legacy = _beam_group(monkeypatch, beam)
    assert problem is None and legacy["beam.minimum_width"]["status"] == "pass"
    with aci.use("318-25"):
        problem, rows = _beam_group(monkeypatch, beam)
        assert "318-25 18.6.2.1(b)" in problem and rows["beam.minimum_width"]["status"] == "fail"
        assert rows["beam.minimum_width"]["capacity"] == 10.
        assert set(rows) == set(legacy)
        problem, gravity = _beam_group(monkeypatch, beam, mg.SYSTEM_GRAVITY)
        assert "project gravity" in problem and "project gravity" in gravity["beam.minimum_width"]["clause"]


def test_column_overlap_distinguishes_partners_from_neighbors():
    lap = {"path": "lap_spliced", "target_xy_in": (-1.5, 0.), "upper_xy_in": (0., 0.)}
    end = {"path": "terminated", "target_xy_in": (2.5, 0.), "upper_xy_in": None}
    assert detail.lap_spacing([lap, end], 1.128, 1.128)["passes"]
    with aci.use("318-25"):
        assert detail.lap_spacing([lap], 1.128, 1.128)["passes"]
        result = detail.lap_spacing([lap, end], 1.128, 1.128)
        pair = result["minimum_margin_pair"]
        assert not result["passes"] and pair["bars"] == ["upper_0", "lower_1"]
        assert pair["clear_in"] == pytest.approx(1.372)
        assert pair["required_in"] == pytest.approx(1.692)
        end["target_xy_in"] = (2.82, 0.)
        assert detail.lap_spacing([lap, end], 1.128, 1.128)["passes"]
        assert not detail.lap_spacing([lap, end], 1.128, 1.128, aggregate_in=1.5)["passes"]


def _splice(design, zone=50., rows=None):
    return detail.lap_or_device(design, lap_in=40., zone_in=zone, rows=rows, clear_cover_in=1.5, spacing_in=4.,
                                fy_ksi=60., specification=SPEC, aggregate_in=.75, outside_limit_in=6.)


def test_column_contact_lap_stagger_requires_two_lengths(monkeypatch):
    monkeypatch.setattr(transitions, "bar_coordinates", lambda *_: [{"x_in": x, "y_in": 0.} for x in (0., 3.25)])
    column = replace(COLUMN, bar_size=8)
    assert _splice(column)["status"] == "pass"
    with aci.use("318-25"):
        short = _splice(column)
        assert short["status"] == "not_evaluated" and short["splice"] == "type_2_mechanical"
        assert short["rejected_lap"]["required_in"] == 1.5
        assert short["rejected_lap"]["same_level_clear_in"] == 1.25
        staggered = _splice(column, 80.)
        assert staggered["status"] == "pass" and staggered["stagger_laps"]


def test_beam_contact_lap_does_not_infer_alignment():
    single = {"per_layer": [4], "offsets_in": [2.5]}
    double = {"per_layer": [2, 2], "offsets_in": [2.5, 4.5]}
    rows = {"top": double, "bottom": single}
    assert _splice(BEAM, rows=rows)["status"] == "pass"
    with aci.use("318-25"):
        assert _splice(BEAM, rows={"top": single, "bottom": single})["status"] == "pass"
        result = _splice(BEAM, rows=rows)
        assert result["status"] == "not_evaluated" and result["unknown_rules"] == ["top_lap_layer_alignment"]
        double["offsets_in"][1] = 4.25
        result = _splice(BEAM, rows=rows)
        assert result["status"] == "fail" and result["failure_rules"] == ["top_lap_interlayer_spacing"]


@pytest.mark.parametrize("sizes,protected", [((9, 9), False), ((8, 9), True)])
def test_published_device_dimensions_are_not_class_evidence(sizes, protected):
    legacy = lookup_coupler(*sizes, 60., SPEC, protected)
    assert legacy["status"] == "pass"
    with aci.use("318-25"):
        product = lookup_coupler(*sizes, 60., SPEC, protected)
        assert product["status"] == "not_evaluated" and product["aci_318_25_class"] is None
        assert product["part_number"] == legacy["part_number"] and "Class G or S" in product["reason"]
        assert lookup_coupler(4, 11, 60., SPEC)["status"] == "not_evaluated"
    assert lookup_coupler(*sizes, 60., SPEC, protected) == legacy


def test_saved_type_2_pass_cannot_satisfy_318_25_completion():
    product = lookup_coupler(9, 9, 60., SPEC)
    context = {"member_tag": 5, "owner": "ordinary_member_splice", "splice_type": "type_2_mechanical_18.2.7",
               "physical_detail": {"product": product}}
    capacity = {"checks": [{"id": "joint.through_bar_depth", "status": "pass"}],
                "splices": {"C": {"placement": {"legal_placement": True}, "member_contexts": [context]}}}
    state = SimpleNamespace(designs={"C": COLUMN})
    def statuses():
        return {r["id"]: r["status"] for r in record._capacity_completion_checks(capacity, state)}
    ids = ["detailing.mechanical_splice_product_qualification", "detailing.anchorage_splices_and_cover"]
    assert all(statuses()[key] == "pass" for key in ids)
    with aci.use("318-25"):
        assert all(statuses()[key] == "not_evaluated" for key in ids)
    assert product["status"] == "pass"


def test_actual_transition_with_no_lap_length_cannot_pass_by_type_2():
    with aci.use("318-25"):
        result = transitions.column_transition(COLUMN, replace(COLUMN, bar_size=8), fy_ksi=60., clear_cover_in=1.5,
            upper_clear_height_in=48., joint_depth_in=30., physical_context={"conventional": True,
                                                                           "longitudinal_specification": SPEC})
    assert result["path_counts"]["mechanically_spliced"] > 0
    assert not result["physically_verified"]
    assert result["physical_detail"]["status"] == "not_evaluated"
    assert "mechanical_splice_product" in result["physical_detail"]["unknown_rules"]


def test_0516_corner_cages_at_the_assumed_common_section(monkeypatch):
    # Saved P22a and K28 cage dimensions and 132 in clear story. Only the local spacing rules are tested.
    monkeypatch.setattr(detail.sp, "BAR_POSITION_GRID_IN", .5)
    lower = mg.MemberDesign("column", 22., 22., 6., 9, 4, 4, 2, 4, 4, 3., (4, 4))
    upper = mg.MemberDesign("column", 22., 22., 6., 9, 3, 3, 2, 5, 3, 4., (3, 3))
    k28 = replace(upper, b_in=28., h_in=28., side_bars=1)
    kwargs = dict(fy_ksi=60., clear_cover_in=1.5, upper_clear_height_in=132., joint_depth_in=30.,
                  physical_context={"conventional": True, "longitudinal_specification": SPEC})
    legacy = transitions.column_transition(lower, upper, **kwargs)
    assert legacy["physically_verified"] and legacy["path_counts"]["lap_spliced"]
    with aci.use("318-25"):
        for cage, gap in [(lower, 2.744), (k28, 8.744)]:
            contact = _splice(cage, zone=66.)
            assert contact["status"] == "pass"
            assert contact["checks"][0]["detail"]["same_level_clear_in"] == pytest.approx(gap)
        result = transitions.column_transition(lower, upper, **kwargs)
        assert not result["physically_verified"]
        assert "lap_group_clear_spacing" in result["physical_detail"]["failure_rules"]
        assert transitions.column_transition(k28, k28, **kwargs)["physically_verified"]
