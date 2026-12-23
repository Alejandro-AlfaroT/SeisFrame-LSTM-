"""Cross-edition boundaries and hand checks for the grouped research path."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from Design import ACI_Edition as aci, Code_Check_Contract as contract, Grouped_Record as records
from Design import SMRF_Conventional_Floor as floor, SMRF_Floor_Transfer as transfer
from Design import SMRF_Slab_Support as support
from Design.Config import DesignConfig
from Design.SMRF_Common import make_check
from tests import contract_fixture as cf, grouped_fixture as gf


def test_context_and_identity_do_not_leak():
    with gf.frame():
        legacy = records.grouped_request_identity(DesignConfig())
        realized = contract.realized_identity("frame", 7., cf.SLAB_RECORD)
        with aci.use("318-25"):
            fresh = records.grouped_request_identity(DesignConfig())
            assert fresh["policy"]["design_basis"]["errata_through"] == "2026-09-24"
            assert fresh["sha256"] != legacy["sha256"]
            assert fresh["rules"]["capacity_design"] != legacy["rules"]["capacity_design"]
            assert contract.realized_identity("frame", 7., cf.SLAB_RECORD) != realized
            with pytest.raises(RuntimeError), aci.use("318-19"):
                assert not aci.is_2025()
                raise RuntimeError
            assert aci.is_2025()
        assert "design_basis" not in legacy["policy"]
        assert not aci.is_2025()
    with pytest.raises(ValueError), aci.use("unspecified"):
        pass


def test_no_cross_edition_conversion_of_rows():
    old = make_check("joint_shear", "ACI 318-19 15.4", 1, 2)
    compact = contract.compact_row("joints", old)
    with aci.use(aci.REDESIGN):
        for row in (old, compact):
            with pytest.raises(ValueError):
                contract.compact_row("joints", row)
        new = make_check("joint_shear", "ACI 318-19 15.4", 1, 2)
        assert new["basis_id"] == aci.REDESIGN_ID
        assert "15.5.2" in new["clause"]
    with pytest.raises(ValueError):
        contract.compact_row("joints", new)


def _evaluation():
    record = cf.evaluation_record(gf.uniform_state())
    record["detail_basis"] = DesignConfig().floor_analysis.detail_basis
    record["code_checks"].update(contract_version=contract.contract_version(), design_basis=aci.basis(),
                                 scope=record["code_check"]["scope_id"])
    return record


def test_recompute_and_reject_mixed_or_malformed_records():
    with gf.frame():
        with aci.use(aci.REDESIGN):
            record = _evaluation()
            result = contract.assess_evaluation(record)
            assert result["classification"] == "accepted", result["problems"]
            expected = contract.expected_inventory(record["state"])
            rows = record["code_checks"]["rows"]
            assert set(support.CLAUSES) <= {r["id"] for r in rows}
            assert all(r["id"] != "slab_two_way_shear_applicability" for r in rows)
            for key in support.CLAUSES:
                stripped = [r for r in rows if r["id"] != key]
                assert contract.code_check_result(stripped, expected)["status"] == "incomplete"
            for bad in (None, {**rows[0], "basis_id": "old"}, {**rows[0], "clause": "ACI 318-19 18.6"}):
                assert contract.code_check_result([bad] + rows[1:], expected)["status"] == "invalid"
            record["code_checks"]["design_basis"]["errata_through"] = "2025-01-01"
            assert not contract.assess_evaluation(record)["valid"]
            record["code_checks"]["design_basis"] = aci.basis()
            record["detail_basis"] = "physical_3d_v2"
            assert not contract.assess_evaluation(record)["valid"]
            record = _evaluation()
        assert not contract.assess_evaluation(record)["valid"]


def test_grouped_replay_requires_basis_methods_and_conventional_detail():
    with gf.frame():
        with aci.use(aci.REDESIGN):
            request = records.grouped_request_identity(DesignConfig())
            e = _evaluation()
            saved = dict(request_identity=request, code_check_rows=e["code_checks"], detail_basis=e["detail_basis"],
                         capacity_design={"method_version": request["rules"]["capacity_design"]})
            assert records._matching_concrete_basis(saved)
            assert not records._matching_concrete_basis({**saved, "detail_basis": "physical_3d_v2"})
            assert not records._matching_concrete_basis({**saved, "capacity_design": {}})
            for rows in (None, [], [None], [{}], 5):
                bad = {**saved, "code_check_rows": {**saved["code_check_rows"], "rows": rows}}
                assert not records._matching_concrete_basis(bad)
                assert records.qualify_grouped_design(bad)["checks"][0]["status"] == "not_evaluated"
        assert not records._matching_concrete_basis(saved)


def test_collector_checks_same_level_and_corrected_ratio(monkeypatch):
    monkeypatch.setattr(floor.sp, "FYT_KSI", 60.)
    beam = replace(gf.BEAM, fc_ksi=6.)
    members = [SimpleNamespace(story_or_floor=i, design=beam, group_id=str(i)) for i in (1, 2)]
    levels = [{"level": 1, "fpx_kip": 100.}, {"level": 2, "fpx_kip": 85.}]
    with aci.use(aci.REDESIGN):
        tension, compression = floor.collector_2025_rows("x", 2, levels, [50., 110.], members)
        assert tension["details"]["level"] == 2
        assert tension["demand"] == 3*110/8
        assert compression["status"] == "pass"
        _, high = floor.collector_2025_rows("x", 2, levels, [50., 5000.], members)
        assert high["status"] == "not_evaluated"
        assert high["details"]["required_ash_over_s_bc"] == pytest.approx(.009)
        assert high["details"]["discontinue_below_ksi"] == pytest.approx(2.4)


def test_signed_cut_moments_and_pattern_clipping():
    cut = dict(centroid_in=(12., 12.), bounds_in=(0., 24., 0., 24.))
    # The beam at x=0 carries a local (2, 3) couple, global (-3, 2).
    case = {"columns": [], "beams": [dict(axis="y", line_index=0, span_index=0,
                                          node_loads=[[.5, 4.]], node_couples=[[.5, 2., 3.]])]}
    points = list(support._interface_nodes(case, 12., 12.)) + [(25., 0., 100., 100., 100.)]
    # Pressure removes 1 kip at (6,6). The exterior point is outside the cut.
    assert support.cut_resultant(cut, points, 1., [[0, 0]], 12., 12.) == (3., -15., 40.)
    assert support.cut_resultant(cut, [(12., 12., 4., 0., 0.)], 1., [[0, 0]], 24., 24.) == (0., 0., 0.)


def _plate(pressure):
    # A 10-ft square plate with equal corner reactions, zero line transfer.
    unit = dict(loadcase=dict(dead_factor=1., live_factor=0., live_load_ksf=0., live_pattern="none"),
                equilibrium=dict(numerical_balance_passed=True), beam_kip=0., column_direct_kip=100*pressure,
                applied_kip=100*pressure,
                columns=[dict(grid_i=i, grid_j=j, direct_load_kip=25*pressure,
                              couple_global_mx_kip_in=0., couple_global_my_kip_in=0.)
                         for i in (0, 1) for j in (0, 1)],
                beams=[dict(axis=axis, line_index=i, span_index=0, total_kip=0., node_loads=[[.5, 0.]],
                            equivalent_uniform_kip_per_in=0., node_couples=[[.5, 0., 0.]])
                       for axis in "xy" for i in (0, 1)])
    return dict(schema=transfer.TRANSFER_SCHEMA, method_version=transfer.METHOD_VERSION_FLEXIBLE,
                load_model=transfer.LOAD_MODEL_NAME, slab_thickness_in=7.,
                geometry=dict(num_bay_x=1, num_bay_y=1, bay_x_in=120., bay_y_in=120.),
                sections=dict(b_beam_in=14., h_beam_in=22., fc_beam_ksi=6., b_col_in=24., h_col_in=24.),
                unit_cases={"dead": unit, "live": None}, dead_pressure_ksf=pressure, live_pressure_ksf=0.,
                live_patterns=[])


def test_support_recovery_fails_closed_and_keeps_steel_separate():
    layout = dict(layers={f"{axis}_{face}": dict(effective_depth_in=6.) for axis in "xy" for face in ("top", "bottom")})

    def rows(t):
        return support.support_rows({1: t}, layout, 7., 6., 60., floors=1, sds=.75)

    with aci.use(aci.REDESIGN):
        peak, steel = rows(_plate(.1))
        assert peak["status"] == steel["status"] == "pass", peak["details"]
        assert peak["details"]["bo_in"] == 30.
        assert steel["demand"] == pytest.approx(1.4*(2.5-.1*15**2/144)/(30*6))
        high, unresolved = rows(_plate(2.))
        assert high["status"] == "fail"
        assert unresolved["status"] == "not_evaluated"
        bad = _plate(.1)
        bad["unit_cases"]["dead"]["columns"][0]["direct_load_kip"] = 0.
        assert all(r["status"] == "not_evaluated" for r in rows(bad))
