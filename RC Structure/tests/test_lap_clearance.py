"""Contact partners checked against the physical hoop, including closure and alternate ties."""
from copy import deepcopy

import pytest

from Design.SMRF_Lap_Clearance import check_alternate_ties, check_lap_cage
from Design.SMRF_Splice_Physical import beam_cage_geometry
from Model.Member_Groups import MemberDesign


def _cage(xs=(-5., 5.), top=8., bottom=-8., legs=2):
    beam = MemberDesign("beam_x", 18., 24., 6., 8, len(xs), len(xs), 0, 4, legs, 4.)
    coords = [{"id": f"{face}_{i}", "face": face, "index": i, "x_in": x, "y_in": y}
              for face, y in (("top", top), ("bottom", bottom)) for i, x in enumerate(xs)]
    return beam_cage_geometry(beam, coords, 1.5)


def _bar(x, y, name="partner"):
    return {"id": name, "x_in": x, "y_in": y}


def _check(cage, *partners):
    return check_lap_cage(cage, partners, 1., 18., 24., 1.5)


def test_same_spacing_different_hook_clearance():
    cage = _cage()
    assert cage["passes"]
    clear = _check(cage, _bar(-4., 8.))
    assert clear["passes"] and clear["minimum_clearance_in"] > 0
    both = _check(cage, _bar(-4., 8., "left"), _bar(4., 8., "right"))
    assert both["passes"] is False
    assert {c["bar"] for c in both["collisions"]} == {"right"}
    assert {c["segment"] for c in both["collisions"]} == {"perimeter_135_hook", "perimeter_135_tail"}
    assert both["minimum_clearance_in"] < 0


def test_outside_hoop_despite_no_intersection_and_sufficient_cover():
    cage = _cage()
    result = _check(cage, _bar(-7., 0.))
    assert result["passes"] is False and result["outside_hoop"] == ["partner"]
    assert result["minimum_cover_in"] == pytest.approx(1.5)
    assert not result["collisions"] and not result["cover_violations"]
    violation = _check(cage, _bar(-7.1, 0.))
    assert violation["cover_violations"][0]["provided_in"] == pytest.approx(1.4)


def test_reflected_crosstie_uses_actual_offset_and_does_not_modify_cage():
    cage = _cage(xs=(-4., 1., 5.5), top=7., legs=3)
    assert cage["passes"] and cage["alternation_center_in"] == [.75, -.5]
    original = deepcopy(cage)
    result = _check(cage, _bar(0., -8.))
    assert result["passes"] is False
    assert {c["tie_parity"] for c in result["collisions"]} == {1}
    assert all(c["segment"].startswith("crosstie_y") for c in result["collisions"])
    assert cage == original


def test_alternate_main_check_exempts_reflected_owner_and_flags_other_bar():
    xs = (-4., 1., 5.5)
    cage = _cage(xs=xs, top=7., legs=3)
    points = [_bar(x, y, f"{face}_{i}") for face, y in (("top", 7.), ("bottom", -8.))
              for i, x in enumerate(xs)]
    assert check_alternate_ties(cage, points, 1.) == {
        "rule": "alternate_crossties_clear_main_bars", "passes": True, "collisions": []}
    # This bar intersects the reflected tail only. The bottom hook owner
    # stays exempt even though the nominal hook belongs to the top bar.
    extra = _bar(-2.5, -6., "interior")
    result = check_alternate_ties(cage, points + [extra], 1.)
    assert result["passes"] is False
    assert {(c["bar"], c["segment"]) for c in result["collisions"]} == {("interior", "crosstie_y_tail")}


def test_unknown_inputs_and_failed_support_are_distinct():
    cage = _cage()
    bar = _bar(-4., 8.)
    assert _check(None, bar)["passes"] is None
    assert _check(cage)["passes"] is None
    assert _check(cage, _bar(float("nan"), 8.))["passes"] is None
    assert _check({**cage, "segments": []}, bar)["passes"] is None
    incomplete = [s for s in cage["segments"] if s["id"] != "perimeter_135_hook"]
    assert _check({**cage, "segments": incomplete}, bar)["passes"] is None
    assert _check({**cage, "alternation_center_in": None}, bar)["passes"] is None
    failed = _check(_cage(legs=3), bar)
    assert failed["passes"] is False
    assert failed["cage_failures"] == ["beam_hoop_actual_supported_bar_pattern"]
