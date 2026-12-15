"""The declared stability basis (2026-11-12): beta of ASCE 7-22 12.8.7 from the story shear strength.

No solves. The default basis (beta = 1.0, theta_max = 0.10) must be untouched; under the story-strength basis beta is
the story shear demand over the story shear strength, not less than 1.25 / Omega0, and 1.0 where no strength exists.
"""
import copy
import os
import sys
import unittest
from dataclasses import replace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Design import SMRF_Demands as demands                                        # noqa: E402
from Design.Config import DemandPolicy, DesignConfig                              # noqa: E402

UNITY = demands.STABILITY_BETA_UNITY
STRENGTH = demands.STABILITY_BETA_STORY_STRENGTH
OMEGA = demands.STABILITY_OVERSTRENGTH_FACTOR
NODES = [f"{i},{j}" for j in range(2) for i in range(3)]


def story(k, axis, drift=0.25, shear=100.0, gravity=10000.0, capacity=None):
    row = {"id": f"{k}/Q{axis}", "height_in": 144.0, "node_deltas_in": {n: {"x": drift, "y": drift} for n in NODES},
           "expected_node_ids": NODES, "directions": [axis], "story_shear_kip": {axis: shear}, "gravity_above_kip": gravity}
    if capacity is not None:
        row["story_shear_capacity_kip"] = {axis: capacity}
    return row


def evaluate(stories, basis=None, rho=1.0, **keywords):
    return demands.evaluate_drift_and_stability(stories, importance_factor=1.0, risk_category="II", drift_limit_ratio=0.02,
                                                redundancy_factor=1.0, seismic_design_category="D",
                                                second_order_included=True, stability_beta_basis=basis,
                                                strength_redundancy_factor=rho, **keywords)


PHI_BEAM, PHI_COLUMN = demands.STABILITY_PHI_BEAM_FLEXURE, demands.STABILITY_PHI_COLUMN_LOWER_BOUND


def strength_result(values, verified=True):
    """A story strength result without its columns: {story: {axis: nominal kip}} in the layout of
    Grouped_Design.story_strength_distribution. Its design capacity is PHI_COLUMN times the value."""
    return {"method": "conventional_story_mechanism_strength_v1",
            "applicability": {"status": "verified" if verified else "incomplete", "verified": verified},
            "stories": [{"story": k, "by_direction": {axis: {"story_strength_kip": v, "story_strength_lower_kip": v,
                                                           "story_strength_upper_kip": v} for axis, v in by.items()}}
                        for k, by in sorted(values.items())]}


def record_strength(capacities, verified=True):
    """The story strength result whose design capacities are ``capacities``."""
    return strength_result({k: {axis: v / PHI_COLUMN for axis, v in by.items()} for k, by in capacities.items()}, verified)


def column(top, bottom, height=100.0):
    """One column of a story mechanism: each end (own, share), or a number for a fixed base."""
    row = {"tag": 1, "clear_height_in": height}
    for end, value in (("top", top), ("bottom", bottom)):
        if isinstance(value, tuple):
            row[f"{end}_kip_in"] = min(value)
            row[end] = {"own_kip_in": value[0], "beam_sum_kip_in": 2.0 * value[1], "share_kip_in": value[1]}
        else:
            row[f"{end}_kip_in"] = value
            row[end] = {"basis": "fixed base: the column's own strength"}
    row["shear_kip"] = (row["top_kip_in"] + row["bottom_kip_in"]) / height
    return row


def mechanism(positive, negative):
    signs = {"positive": {"strength_kip": sum(c["shear_kip"] for c in positive), "columns": positive},
             "negative": {"strength_kip": sum(c["shear_kip"] for c in negative), "columns": negative}}
    nominal = min(signs["positive"]["strength_kip"], signs["negative"]["strength_kip"])
    return {"story_strength_kip": nominal, "story_strength_lower_kip": nominal, "story_strength_upper_kip": nominal,
            "by_sign": signs}


def screen(capacities, rho=1.0):
    """A saved drift screen under the story-strength basis: 2 stories, 2 x 1 bays, both directions."""
    checks, rows = [], []
    for axis in ("x", "y"):
        stories = [story(k, axis, shear=100.0 * (3 - k), gravity=1000.0 * (3 - k), capacity=(capacities.get(k) or {}).get(axis))
                   for k in (1, 2)]
        result = evaluate(stories, STRENGTH, rho)
        checks += result["checks"]
        rows += result["stories"]
    return {"checks": checks, "stories": rows,
            "assumptions": {"cd": 5.5, "rho_for_drift_load": 1.0, "rho_for_limit": 1.0, "risk_category": "II",
                            "importance_factor": 1.0, "base_drift_limit_ratio": 0.02, "effective_drift_limit_ratio": 0.02,
                            "limit_seismic_design_category": "D", "stability_beta_basis": STRENGTH,
                            "stability_overstrength_factor": OMEGA, "stability_beta_lower_bound": 1.25 / OMEGA,
                            "stability_strength_redundancy_factor": rho, "stability_phi_beam_flexure": PHI_BEAM,
                            "stability_phi_column_lower_bound": PHI_COLUMN}}


def rebuild(saved, **keywords):
    return demands.reconstruct_drift_checks(saved, 2, 144.0, 2, 1,
                                            redundancy_basis=demands.REDUNDANCY_BASIS_DEMONSTRATED, **keywords)


CAPACITIES = {1: {"x": 400.0, "y": 500.0}, 2: {"x": 250.0, "y": 300.0}}


class BasisAndBeta(unittest.TestCase):
    def test_the_default_policy_takes_beta_as_1(self):
        self.assertEqual(DemandPolicy().stability_beta_basis, UNITY)
        self.assertEqual(demands.stability_beta_basis_id(DemandPolicy()), UNITY)
        self.assertEqual(demands.stability_beta_basis_id(None), UNITY)
        self.assertEqual(demands.stability_beta_basis_id({"risk_category": "III"}), UNITY)        # a policy saved earlier

    def test_an_unknown_basis_is_refused(self):
        with self.assertRaises(ValueError):
            demands.stability_beta_basis_id({"stability_beta_basis": "computed"})
        policy = {**vars(DemandPolicy()), "declared_by": "a", "declaration_date": "2026-11-12", "declaration_basis": "b",
                  "stability_beta_basis": "computed"}
        self.assertTrue(any("stability_beta_basis" in problem for problem in demands.demand_policy_problems(policy)))
        with self.assertRaises(ValueError):
            evaluate([story(1, "x")], "computed")

    def test_the_overstrength_factor_is_the_systems(self):
        from Design.SMRF_Conventional_Floor import OMEGA_0
        self.assertEqual(OMEGA, OMEGA_0)

    def test_beta_is_demand_over_capacity_not_less_than_1_25_over_omega(self):
        self.assertEqual(demands.stability_beta(100.0, 160.0), (0.625, "story_strength"))
        self.assertEqual(demands.stability_beta(100.0, 1000.0), (1.25 / OMEGA, "story_strength"))
        self.assertEqual(demands.stability_beta(150.0, 100.0), (1.5, "story_strength"))            # theta_max then 0.10
        for capacity in (None, 0.0, -5.0, float("nan"), float("inf"), True, "400"):
            self.assertEqual(demands.stability_beta(100.0, capacity), (1.0, "taken_as_1_0"))
        self.assertEqual(demands.stability_beta(0.0, 400.0), (1.0, "taken_as_1_0"))
        with self.assertRaises(ValueError):
            demands.stability_beta(100.0, 400.0, 0.0)

    def test_theta_max_follows_eq_12_8_19_between_0_10_and_0_25(self):
        self.assertEqual(demands.stability_theta_max(1.0, 5.5), 0.10)                               # 0.0909 raised to 0.10
        self.assertAlmostEqual(demands.stability_theta_max(0.5, 5.5), 0.5 / (0.5 * 5.5), places=15)
        self.assertAlmostEqual(demands.stability_theta_max(1.25 / OMEGA, 5.5), 0.5 / (1.25 / OMEGA * 5.5), places=15)
        self.assertEqual(demands.stability_theta_max(0.2, 5.5), 0.25)
        self.assertEqual(demands.stability_theta_max(1.5, 5.5), 0.10)

    def test_the_capacities_come_only_from_a_verified_result(self):
        capacities, problem = demands.story_shear_capacities(strength_result(CAPACITIES))
        self.assertIsNone(problem)
        self.assertEqual(capacities, {k: {axis: PHI_COLUMN * v for axis, v in by.items()} for k, by in CAPACITIES.items()})
        for bad in (None, {}, strength_result(CAPACITIES, verified=False),
                    {**strength_result(CAPACITIES), "premise_refusal": {"reason": "not established"}},
                    {**strength_result(CAPACITIES), "stories": []}):
            capacities, problem = demands.story_shear_capacities(bad)
            self.assertEqual(capacities, {})
            self.assertTrue(problem)
        partial = strength_result({1: {"x": 400.0, "y": 0.0}, 2: {"x": 250.0, "y": 300.0}})
        capacities, problem = demands.story_shear_capacities(partial)
        self.assertEqual(capacities, {1: {"x": PHI_COLUMN * 400.0}, 2: {"x": PHI_COLUMN * 250.0, "y": PHI_COLUMN * 300.0}})
        self.assertIn("1/y", problem)


class DesignCapacity(unittest.TestCase):
    """ASCE 7-22 12.8.7 takes beta against the design shear capacity: ACI 318-19 Table 21.2.2 factors on the mechanism."""

    def test_the_factors_are_the_tables(self):
        self.assertEqual((PHI_BEAM, PHI_COLUMN), (0.90, 0.65))

    def test_each_column_end_takes_the_lesser_of_its_own_and_its_share_with_their_factors(self):
        # Top: own 1000, share 600 -> min(650, 540) = 540 (the beams govern). Bottom: own 1000, share 2000 -> 650 (the
        # column governs). Clear height 100 in: (540 + 650) / 100 = 11.9 kip.
        one = column((1000.0, 600.0), (1000.0, 2000.0))
        self.assertAlmostEqual(demands.design_story_shear_capacity(mechanism([one], [one])), 11.9, places=12)

    def test_a_fixed_base_is_the_columns_own_strength_and_the_columns_add(self):
        base = column((1000.0, 600.0), 1200.0)                           # (540 + 0.65 * 1200) / 100 = 13.2
        other = column((800.0, 2000.0), (800.0, 300.0), height=80.0)      # (520 + 270) / 80 = 9.875
        self.assertAlmostEqual(demands.design_story_shear_capacity(mechanism([base, other], [base, other])), 23.075, places=12)

    def test_the_lesser_sway_sign_governs(self):
        strong, weak = column((1000.0, 2000.0), (1000.0, 2000.0)), column((1000.0, 300.0), (1000.0, 300.0))
        self.assertAlmostEqual(demands.design_story_shear_capacity(mechanism([strong], [weak])), 2 * PHI_BEAM * 300.0 / 100.0,
                               places=12)

    def test_it_is_between_0_65_and_0_90_of_the_nominal_mechanism(self):
        rows = [column((1000.0, 600.0), (900.0, 2000.0)), column((700.0, 650.0), 1500.0, height=120.0)]
        row = mechanism(rows, rows)
        design = demands.design_story_shear_capacity(row)
        self.assertLessEqual(design, PHI_BEAM * row["story_strength_kip"] + 1e-12)
        self.assertGreaterEqual(design, PHI_COLUMN * row["story_strength_kip"] - 1e-12)

    def test_a_result_without_its_columns_gives_the_least_factor_on_its_lower_bound(self):
        self.assertEqual(demands.design_story_shear_capacity({"story_strength_kip": 500.0, "story_strength_lower_kip": 400.0}),
                         PHI_COLUMN * 400.0)
        self.assertEqual(demands.design_story_shear_capacity({"story_strength_kip": 500.0}), PHI_COLUMN * 500.0)

    def test_an_incomplete_mechanism_gives_no_capacity(self):
        good = column((1000.0, 600.0), (1000.0, 2000.0))
        for broken in ({**good, "clear_height_in": 0.0}, {k: v for k, v in good.items() if k != "clear_height_in"},
                       {**good, "top": {}, "top_kip_in": None}, {**good, "bottom": {"own_kip_in": float("nan"), "share_kip_in": 5.0},
                                                               "bottom_kip_in": float("nan")}):
            self.assertIsNone(demands.design_story_shear_capacity(mechanism([good], [broken])))
        self.assertIsNone(demands.design_story_shear_capacity({"by_sign": {"positive": {"columns": []}}}))
        for nothing in (None, {}, {"story_strength_kip": 0.0}, "x"):
            self.assertIsNone(demands.design_story_shear_capacity(nothing))

    def test_the_story_capacities_use_the_mechanism_where_it_is_listed(self):
        one = column((1000.0, 600.0), (1000.0, 2000.0))
        strength = {"applicability": {"status": "verified", "verified": True},
                    "stories": [{"story": 1, "by_direction": {"x": mechanism([one], [one]), "y": mechanism([one, one], [one, one])}}]}
        capacities, problem = demands.story_shear_capacities(strength)
        self.assertIsNone(problem)
        self.assertAlmostEqual(capacities[1]["x"], 11.9, places=12)
        self.assertAlmostEqual(capacities[1]["y"], 23.8, places=12)


class Evaluation(unittest.TestCase):
    # drift 0.25 in, shear 100 kip, gravity 10,000 kip, height 144 in: theta_raw = 10000 * 0.25 / (100 * 144) = 0.1736,
    # theta = theta_raw / (1 + theta_raw) = 0.1479: above 0.10, below 0.5 / (0.5 * 5.5) = 0.1818.
    RAW = 10000.0 * 0.25 / (100.0 * 144.0)

    def test_the_default_basis_is_unchanged_and_carries_no_new_key(self):
        before = demands.evaluate_drift_and_stability([story(1, "x", capacity=200.0)], importance_factor=1.0,
                                                      risk_category="II", drift_limit_ratio=0.02, redundancy_factor=1.0,
                                                      seismic_design_category="D", second_order_included=True)
        for result in (before, evaluate([story(1, "x", capacity=200.0)], None), evaluate([story(1, "x", capacity=200.0)], UNITY)):
            row = result["stories"][0]
            self.assertEqual((row["beta"], row["theta_limit"]), (1.0, 0.10))
            self.assertFalse({"beta_source", "story_shear_capacity_kip", "story_shear_demand_for_beta_kip"} & set(row))
            check = next(c for c in result["checks"] if c["id"] == "demands.stability")
            self.assertEqual((check["capacity"], check["details"]), (0.10, {"second_order_included": True, "beta": 1.0}))
        self.assertEqual(before, evaluate([story(1, "x", capacity=200.0)], None))

    def test_a_story_with_overstrength_gets_the_larger_limit(self):
        result = evaluate([story(1, "x", capacity=200.0)], STRENGTH)
        row = result["stories"][0]
        theta = self.RAW / (1 + self.RAW)
        self.assertAlmostEqual(row["theta"], theta, places=15)
        self.assertEqual((row["beta"], row["beta_source"]), (0.5, "story_strength"))
        self.assertEqual((row["story_shear_capacity_kip"], row["story_shear_demand_for_beta_kip"]), (200.0, 100.0))
        self.assertAlmostEqual(row["theta_limit"], 0.5 / (0.5 * 5.5), places=15)
        check = next(c for c in result["checks"] if c["id"] == "demands.stability")
        self.assertEqual((check["status"], check["capacity"]), ("pass", row["theta_limit"]))
        self.assertEqual(check["details"]["beta"], 0.5)
        # The same story fails under beta = 1.0: theta is above 0.10.
        self.assertGreater(theta, 0.10)
        default = next(c for c in evaluate([story(1, "x", capacity=200.0)])["checks"] if c["id"] == "demands.stability")
        self.assertEqual(default["status"], "fail")

    def test_the_demand_carries_rho_of_the_strength_combinations(self):
        row = evaluate([story(1, "x", capacity=200.0)], STRENGTH, rho=1.3)["stories"][0]
        self.assertAlmostEqual(row["story_shear_demand_for_beta_kip"], 130.0, places=12)
        self.assertAlmostEqual(row["beta"], 130.0 / 200.0, places=15)

    def test_a_story_without_a_strength_keeps_beta_1_and_says_so(self):
        for stories in ([story(1, "x")], [{**story(1, "x"), "story_shear_capacity_kip": {"y": 200.0}}],
                        [{**story(1, "x"), "story_shear_capacity_kip": {"x": None}}],
                        [{**story(1, "x"), "story_shear_capacity_kip": 200.0}]):
            row = evaluate(stories, STRENGTH)["stories"][0]
            self.assertEqual((row["beta"], row["beta_source"], row["theta_limit"]), (1.0, "taken_as_1_0", 0.10))
            self.assertIsNone(row["story_shear_capacity_kip"])

    def test_beta_never_goes_below_the_code_bound_and_the_limit_never_above_0_25(self):
        row = evaluate([story(1, "x", capacity=5000.0)], STRENGTH)["stories"][0]
        self.assertEqual(row["beta"], 1.25 / OMEGA)
        self.assertAlmostEqual(row["theta_limit"], 0.5 / (1.25 / OMEGA * 5.5), places=15)
        self.assertLessEqual(row["theta_limit"], 0.25)

    def test_a_declared_beta_contradicts_the_computed_basis(self):
        with self.assertRaises(ValueError):
            evaluate([story(1, "x", capacity=200.0)], STRENGTH, beta=0.5)
        with self.assertRaises(ValueError):
            evaluate([story(1, "x", capacity=200.0)], STRENGTH, rho=0.9)


def stability_statuses(result):
    return {c["location"]: c["status"] for c in result["checks"] if c["id"] == "demands.stability"}


class Reconstruction(unittest.TestCase):
    """A row whose numbers do not support its check is rebuilt as not evaluated (it is never consumed as a pass), by
    the rule the rebuild already applies to theta; a basis that does not hold fails the integrity row."""

    def test_a_screen_under_the_basis_is_rebuilt_with_its_own_beta(self):
        saved = screen(CAPACITIES)
        result = rebuild(saved, story_strength=record_strength(CAPACITIES))
        self.assertEqual(result["integrity"]["status"], "pass", result["integrity"]["details"])
        rebuilt = {c["location"]: c for c in result["checks"] if c["id"] == "demands.stability"}
        rows = {r["location"]: r for r in saved["stories"]}
        self.assertEqual(len(rebuilt), 4)
        for location, check in rebuilt.items():
            self.assertEqual(check["capacity"], rows[location]["theta_limit"])
            self.assertEqual(check["details"]["beta"], rows[location]["beta"])
            self.assertEqual(check["details"]["beta_source"], "story_strength")
        self.assertEqual(rebuild(saved)["integrity"]["status"], "pass")                       # without the record's strength

    def test_the_declared_basis_must_agree_with_the_screen(self):
        saved = screen(CAPACITIES)
        declared = dict(saved["assumptions"])
        self.assertEqual(rebuild(saved, declared=declared, risk_category="II")["integrity"]["status"], "pass")
        for key in demands.STABILITY_BASIS_KEYS:
            other = {k: v for k, v in declared.items() if k != key}
            self.assertEqual(rebuild(saved, declared=other, risk_category="II")["integrity"]["status"], "fail", key)

    def test_a_row_that_contradicts_itself_is_not_evaluated(self):
        base = screen(CAPACITIES)
        location = "story:1/Qx/x"

        def forged(change):
            saved = copy.deepcopy(base)
            change(next(r for r in saved["stories"] if r["location"] == location))
            statuses = stability_statuses(rebuild(saved, story_strength=record_strength(CAPACITIES)))
            self.assertEqual({k: v for k, v in statuses.items() if k != location},
                             {k: "pass" for k in statuses if k != location})
            return statuses[location]

        self.assertEqual(forged(lambda row: None), "pass")
        self.assertEqual(forged(lambda row: row.update(beta=1.25 / OMEGA)), "not_evaluated")
        self.assertEqual(forged(lambda row: row.update(theta_limit=0.25)), "not_evaluated")
        self.assertEqual(forged(lambda row: row.update(story_shear_capacity_kip=4000.0)), "not_evaluated")
        self.assertEqual(forged(lambda row: row.update(story_shear_demand_for_beta_kip=10.0)), "not_evaluated")
        self.assertEqual(forged(lambda row: row.pop("beta_source")), "not_evaluated")
        self.assertEqual(forged(lambda row: row.update(beta_source="taken_as_1_0")), "not_evaluated")

    def test_a_basis_that_does_not_hold_fails_the_integrity_row(self):
        for change in ({"stability_overstrength_factor": 6.0, "stability_beta_lower_bound": 1.25 / 6.0},
                       {"stability_beta_lower_bound": 0.2}, {"stability_strength_redundancy_factor": 1.3},
                       {"stability_phi_column_lower_bound": 0.9}, {"stability_phi_beam_flexure": 1.0},
                       {"stability_beta_basis": "computed"}):
            saved = screen(CAPACITIES)
            saved["assumptions"].update(change)
            result = rebuild(saved, story_strength=record_strength(CAPACITIES))
            self.assertEqual(result["integrity"]["status"], "fail", change)
            self.assertEqual(set(stability_statuses(result).values()), {"not_evaluated"}, change)

    def test_a_consistently_inflated_capacity_is_caught_by_the_records_story_strength(self):
        # Every number of the row and its saved check agree with a capacity ten times the record's story strength.
        inflated = {k: {axis: 10.0 * v for axis, v in by.items()} for k, by in CAPACITIES.items()}
        saved = screen(inflated)
        self.assertEqual(set(stability_statuses(rebuild(saved)).values()), {"pass"})          # internally consistent
        for strength in (record_strength(CAPACITIES), record_strength(CAPACITIES, verified=False)):
            self.assertEqual(set(stability_statuses(rebuild(saved, story_strength=strength)).values()), {"not_evaluated"})

    def test_a_row_that_took_beta_as_1_is_rebuilt_as_such(self):
        saved = screen({1: {"x": 400.0}, 2: {}})
        result = rebuild(saved, story_strength=record_strength({1: {"x": 400.0, "y": 500.0}, 2: {"x": 250.0, "y": 300.0}}))
        self.assertEqual(result["integrity"]["status"], "pass", result["integrity"]["details"])
        sources = {c["location"]: c["details"]["beta_source"] for c in result["checks"] if c["id"] == "demands.stability"}
        self.assertEqual(sources, {"story:1/Qx/x": "story_strength", "story:2/Qx/x": "taken_as_1_0",
                                   "story:1/Qy/y": "taken_as_1_0", "story:2/Qy/y": "taken_as_1_0"})

    def test_a_screen_without_the_declaration_is_rebuilt_with_beta_1_as_before(self):
        saved = screen(CAPACITIES)
        for key in demands.STABILITY_BASIS_KEYS:
            saved["assumptions"].pop(key)
        # Its rows carry another beta than the 1.0 of an undeclared screen: none of them is consumed.
        self.assertEqual(set(stability_statuses(rebuild(saved)).values()), {"not_evaluated"})
        legacy = {"checks": [], "stories": [], "assumptions": dict(saved["assumptions"])}
        for axis in ("x", "y"):
            result = evaluate([story(k, axis, shear=100.0 * (3 - k), gravity=1000.0 * (3 - k)) for k in (1, 2)])
            legacy["checks"] += result["checks"]
            legacy["stories"] += result["stories"]
        self.assertEqual(rebuild(legacy)["integrity"]["status"], "pass")
        self.assertEqual(rebuild(legacy, story_strength=record_strength(CAPACITIES))["integrity"]["status"], "pass")


class DriftScreenWiring(unittest.TestCase):
    """Design_Driver._drift_screen with the analysis replaced by fixed displacements (no solve)."""

    def run_screen(self, basis, stability):
        import grouped_fixture as gf
        from Design import Design_Driver as driver
        with gf.frame():
            import Structure_Parameters as sp
            cfg = DesignConfig()
            cfg = replace(cfg, demands=replace(cfg.demands, stability_beta_basis=basis,
                                               redundancy_basis=demands.REDUNDANCY_BASIS_DEMONSTRATED))
            forces = [10.0 * k for k in range(1, sp.NUM_FLOOR + 1)]
            nodes = [f"{i},{j}" for j in range(sp.NUM_BAY_Y + 1) for i in range(sp.NUM_BAY_X + 1)]
            with mock.patch.object(driver, "_analyze_combination", return_value={"story_forces_kip": forces}), \
                    mock.patch("Design.SMRF_Elastic.floor_xy_displacements",
                               side_effect=lambda k: {n: {"x": 0.25 * k, "y": 0.25 * k} for n in nodes}), \
                    mock.patch("Design.SMRF_Elastic.gravity_weight_above_story",
                               side_effect=lambda k: 900.0 * (sp.NUM_FLOOR - k + 1)):
                return driver._drift_screen(1.0, None, cfg, stability), sum(forces)

    def test_the_default_screen_declares_nothing_new(self):
        screen_, _ = self.run_screen(UNITY, {"capacity_kip": {1: {"x": 500.0, "y": 500.0}}, "source": "m", "problem": None})
        self.assertFalse([key for key in screen_["assumptions"] if key.startswith("stability_")])
        self.assertTrue(all(row["beta"] == 1.0 and row["theta_limit"] == 0.10 and "beta_source" not in row
                            for row in screen_["stories"]))

    def test_the_basis_reads_the_supplied_strengths_story_by_story(self):
        capacities = {1: {"x": 500.0, "y": 400.0}, 2: {"x": 300.0}}
        screen_, base_shear = self.run_screen(STRENGTH, {"capacity_kip": capacities, "source": "method_v1", "problem": "p"})
        declared = screen_["assumptions"]
        self.assertEqual([declared[key] for key in demands.STABILITY_BASIS_KEYS],
                         [STRENGTH, OMEGA, 1.25 / OMEGA, 1.0, PHI_BEAM, PHI_COLUMN])
        self.assertIn("design shear capacity", declared["stability_basis"])
        self.assertEqual((declared["stability_capacity_source"], declared["stability_capacity_problem"]), ("method_v1", "p"))
        rows = {row["location"]: row for row in screen_["stories"]}
        first = rows["story:1/Qx/x"]
        self.assertEqual((first["beta_source"], first["story_shear_capacity_kip"]), ("story_strength", 500.0))
        self.assertAlmostEqual(first["story_shear_demand_for_beta_kip"], base_shear, places=12)
        self.assertAlmostEqual(first["beta"], max(1.25 / OMEGA, base_shear / 500.0), places=15)
        self.assertEqual(rows["story:1/Qy/y"]["story_shear_capacity_kip"], 400.0)
        self.assertEqual(rows["story:2/Qx/x"]["beta_source"], "story_strength")
        for location in ("story:2/Qy/y", "story:3/Qx/x", "story:4/Qy/y"):
            self.assertEqual((rows[location]["beta_source"], rows[location]["beta"], rows[location]["theta_limit"]),
                             ("taken_as_1_0", 1.0, 0.10))

    def test_no_strengths_supplied_is_beta_1_everywhere(self):
        screen_, _ = self.run_screen(STRENGTH, None)
        self.assertTrue(all(row["beta_source"] == "taken_as_1_0" and row["theta_limit"] == 0.10 for row in screen_["stories"]))
        self.assertIsNone(screen_["assumptions"]["stability_capacity_source"])


class OtherRoute(unittest.TestCase):
    def test_the_contract_inventory_is_the_same_under_both_bases(self):
        import grouped_fixture as gf
        from Design import Code_Check_Contract as contract
        with gf.frame():
            state, cfg = gf.uniform_state(), DesignConfig()
            other = replace(cfg, demands=replace(cfg.demands, stability_beta_basis=STRENGTH))
            self.assertEqual(contract.expected_inventory(state, cfg)["exact"], contract.expected_inventory(state, other)["exact"])


if __name__ == "__main__":
    unittest.main()
