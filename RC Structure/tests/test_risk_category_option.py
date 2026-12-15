"""The risk category of a run (2026-11-12): Risk Category II as a declared option beside the default III.

No solves. The module default and the V2 profile stay on Risk Category III; a run that names Risk Category II needs the
profile declared under it, carries the category in its profile identity and request identity and records it with its
overrides. Ie and the drift criterion follow the category through the existing tables.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import Structure_Parameters as sp                                                  # noqa: E402
from Design.SMRF_Demands import evaluate_drift_and_stability, story_drift_basis   # noqa: E402
from Loads.Seismic_ELF import seismic_response_coefficient                         # noqa: E402
from Model import Analysis_Profile as ap                                           # noqa: E402
from Model import Member_Groups as mg                                              # noqa: E402

V2, V2_II = ap.V2_FLEXURE, ap.V2_FLEXURE_RISK_II
CASE = {"case_id": "case_0007", "label": "lhs_007", "num_bay_x": 3, "num_bay_y": 3, "num_floor": 6, "bay_x_width_ft": 23.5,
        "bay_y_width_ft": 28.0, "story_height_ft": 15.5, "seismic_site": "sdc_d_high",
        "geometry_name": "lhs_bx3_by3_s6_sh15p5_bwx23p5_bwy28_sdc_d_high",
        "purpose": "Latin hypercube point 7 of 10, seed 20261017."}


class Restored(unittest.TestCase):
    def setUp(self):
        mg.clear()
        self.snapshot = dict(vars(sp))

    def tearDown(self):
        mg.clear()
        for key in set(vars(sp)) - set(self.snapshot):
            delattr(sp, key)
        vars(sp).update(self.snapshot)


class TheProfile(Restored):
    def test_the_default_category_and_the_v2_profile_are_unchanged(self):
        self.assertEqual((sp.ASCE_RISK_CATEGORY, sp.ASCE_IE), ("III", 1.25))
        self.assertEqual(ap.PROFILES[V2]["required_state"]["ASCE_RISK_CATEGORY"], "III")

    def test_the_risk_ii_profile_is_the_v2_model_under_another_category(self):
        self.assertEqual(V2_II, "v2_nonlinear_flexure_screening_risk_ii_v1")
        first, second = ap.PROFILES[V2], ap.PROFILES[V2_II]
        self.assertEqual(second["settings"], first["settings"])
        self.assertIsNot(second["settings"], first["settings"])
        self.assertEqual(second["required_state"], {**first["required_state"], "ASCE_RISK_CATEGORY": "II"})
        self.assertEqual((second["explicit_face_slip_interfaces"], second["joint_springs"]), (False, False))
        self.assertEqual({k: v for k, v in second["declarations"].items() if k != "risk_basis"}, first["declarations"])
        self.assertIn("Risk Category II", second["declarations"]["risk_basis"])
        self.assertNotIn("design_profile", second)                       # it is its own design profile, not a replay

    def test_each_profile_is_refused_under_the_other_category(self):
        sp.apply_risk_category("III")
        with self.assertRaisesRegex(ValueError, "requires 'II'"):
            ap.apply_profile(V2_II)
        third = ap.apply_profile(V2)
        sp.apply_risk_category("II")
        with self.assertRaisesRegex(ValueError, "requires 'III'"):
            ap.apply_profile(V2)
        second = ap.apply_profile(V2_II)
        self.assertEqual(sp.ANALYSIS_PROFILE_ID, V2_II)
        self.assertEqual((second["state"]["ASCE_RISK_CATEGORY"], second["state"]["ASCE_IE"]), ("II", 1.0))
        self.assertEqual((third["state"]["ASCE_RISK_CATEGORY"], third["state"]["ASCE_IE"]), ("III", 1.25))
        self.assertEqual(second["settings"], third["settings"])
        self.assertNotEqual(second["sha256"], third["sha256"])
        # An identity is a statement about the configured state: the profile of one category has none under the other.
        with self.assertRaises(ValueError):
            ap.profile_identity(V2)


class TheBasis(Restored):
    def test_category_two_gives_ie_1_and_the_0_020_limit(self):
        sp.apply_risk_category("II")
        basis = sp.seismic_design_basis(redundancy_factor=1.0, seismic_design_category="D")
        self.assertEqual((basis["risk_category"], basis["importance_factor"], basis["allowable_story_drift_ratio"]),
                         ("II", 1.0, 0.020))
        self.assertEqual(story_drift_basis("II", 1.0)["limit"], 0.020)
        with self.assertRaises(ValueError):
            story_drift_basis("II", 1.25)

    def test_the_design_forces_fall_to_0_8_of_category_three(self):
        sp.apply_seismic_site("sdc_d_high")
        for period in (0.4, 1.0, 2.5, 6.0):                              # plateau, 1/T branch, both lower bounds
            sp.apply_risk_category("III")
            third = seismic_response_coefficient(period)
            sp.apply_risk_category("II")
            second = seismic_response_coefficient(period)
            self.assertAlmostEqual(second["cs"] / third["cs"], 0.8, places=12)
            self.assertEqual(second["governing_bound"], third["governing_bound"])

    def test_the_same_elastic_drift_reads_three_quarters_of_the_category_three_ratio(self):
        # delta_u = Cd delta_e / Ie with delta_e proportional to Ie: the design drift does not change, the limit does.
        def ratio(category, ie, delta_e):
            story = {"id": 1, "height_in": 144.0, "node_deltas_in": {"0,0": {"x": delta_e, "y": 0.0}},
                     "expected_node_ids": ["0,0"], "directions": ["x"], "story_shear_kip": {"x": 100.0},
                     "gravity_above_kip": 500.0}
            result = evaluate_drift_and_stability([story], importance_factor=ie, risk_category=category,
                                                  redundancy_factor=1.0, seismic_design_category="D")
            check = next(c for c in result["checks"] if c["id"] == "demands.story_drift")
            return check["demand"] / check["capacity"]

        self.assertAlmostEqual(ratio("II", 1.0, 0.2) / ratio("III", 1.25, 0.25), 0.75, places=12)


class TheRunner(Restored):
    def runner(self):
        path = Path(ap.__file__).resolve().parents[1] / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_risk_category", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_the_runner_sets_the_category_and_records_it_in_the_identity(self):
        runner = self.runner()
        self.assertEqual(runner.DEFAULT_RISK_CATEGORY, "III")
        tmp = Path(tempfile.mkdtemp(prefix="ga_risk_"))
        try:
            (tmp / "case.json").write_text(json.dumps(CASE), encoding="utf-8")

            def common(profile):
                return ["--engine", "generation_v3", "--case-file", str(tmp / "case.json"), "--profile", profile,
                        "--grouping", "system_three_story_v1", "--seed-column", "30", "30", "6", "--seed-beam", "16", "30", "5"]

            _s, cfg, _c, request = runner.prepare(runner.parser().parse_args(common(V2_II) + ["--risk-category", "II"]))
            self.assertEqual((sp.ASCE_RISK_CATEGORY, sp.ASCE_IE), ("II", 1.0))
            self.assertEqual(cfg.demands.risk_category, "II")
            identity = request["evaluation_identity"]
            self.assertEqual(identity["policy"]["demands"]["risk_category"], "II")
            self.assertEqual(identity["policy"]["model_profile"]["id"], V2_II)
            self.assertEqual(identity["policy"]["model_profile"]["state"]["ASCE_RISK_CATEGORY"], "II")
            self.assertEqual(request["design_config_overrides"]["demands.risk_category"], {"value": "II", "default": "III"})
            self.assertEqual(request["profile"], V2_II)
            # The category needs the profile declared under it, in either direction.
            with self.assertRaisesRegex(ValueError, "requires 'III'"):
                runner.prepare(runner.parser().parse_args(common(V2) + ["--risk-category", "II"]))
            with self.assertRaisesRegex(ValueError, "requires 'II'"):
                runner.prepare(runner.parser().parse_args(common(V2_II)))
            # A later run without the option in the same process is back on the default category, with another identity.
            _s, default_cfg, _c, default = runner.prepare(runner.parser().parse_args(common(V2)))
            self.assertEqual((sp.ASCE_RISK_CATEGORY, sp.ASCE_IE), ("III", 1.25))
            self.assertEqual(default_cfg.demands.risk_category, "III")
            self.assertNotIn("design_config_overrides", default)
            self.assertNotEqual(default["evaluation_identity"]["sha256"], identity["sha256"])
            # Naming the default category is the run without the option.
            _s, _cfg, _c, named = runner.prepare(runner.parser().parse_args(common(V2) + ["--risk-category", "III"]))
            self.assertNotIn("design_config_overrides", named)
            self.assertEqual(named["evaluation_identity"]["sha256"], default["evaluation_identity"]["sha256"])
            # It is recorded together with the run's other overrides.
            _s, both_cfg, _c, both = runner.prepare(runner.parser().parse_args(
                common(V2_II) + ["--risk-category", "II", "--stability-beta-basis", "asce7_22_12_8_7_story_strength_v1",
                                 "--beam-min-rho-margin", "0.001"]))
            self.assertEqual(sorted(both["design_config_overrides"]),
                             ["demands.risk_category", "demands.stability_beta_basis", "rebar.rho_beam_min_margin"])
            self.assertEqual(both["design_config_overrides"]["demands.stability_beta_basis"],
                             {"value": "asce7_22_12_8_7_story_strength_v1", "default": "beta_1_0_v1"})
            self.assertEqual(both_cfg.demands.stability_beta_basis, "asce7_22_12_8_7_story_strength_v1")
            self.assertEqual(both["evaluation_identity"]["policy"]["demands"]["stability_beta_basis"],
                             "asce7_22_12_8_7_story_strength_v1")
            with self.assertRaises(SystemExit):
                runner.parser().parse_args(common(V2) + ["--risk-category", "IV"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TheExporter(unittest.TestCase):
    def test_the_hinge_exporter_follows_the_category_of_its_profile(self):
        source = (Path(ap.__file__).resolve().parents[1] / "tools" / "hinge_samples" / "export_design.py").read_text(encoding="utf-8")
        self.assertIn("sp.apply_risk_category(required_risk)", source)
        self.assertLess(source.index("sp.apply_risk_category(required_risk)"), source.index("fdd.install_record(record, design_id, profile)"))


if __name__ == "__main__":
    unittest.main()
