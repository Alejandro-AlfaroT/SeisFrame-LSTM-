"""The beam minimum flexural steel margin (2026-11-11): the 9.6.1.2 ratio plus a declared value.

No solves. With the margin at 0.0 the minimum is the code value, by the same expression as before; a run that sets
the margin requires the code ratio plus it on moment frame and gravity beams, carries it in its request identity and
records it with its overrides.
"""
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import Structure_Parameters as sp                                                  # noqa: E402
from Design import Gravity_Frame_Members as gravity                                # noqa: E402
from Design.Config import DesignConfig                                             # noqa: E402
from Design.SMRF_Beam_Steel import beam_face_steel_limits                          # noqa: E402
from Model import Member_Groups as mg                                              # noqa: E402

CASE = {"case_id": "case_0007", "label": "lhs_007", "num_bay_x": 3, "num_bay_y": 3, "num_floor": 6, "bay_x_width_ft": 23.5,
        "bay_y_width_ft": 28.0, "story_height_ft": 15.5, "seismic_site": "sdc_d_high",
        "geometry_name": "lhs_bx3_by3_s6_sh15p5_bwx23p5_bwy28_sdc_d_high",
        "purpose": "Latin hypercube point 7 of 10, seed 20261017."}


def face(count=4, area=0.79, fc=5.0, fy=60, b=16.0, h=30.0, offset=2.5):
    return beam_face_steel_limits(b_in=b, h_in=h, fc_ksi=fc, fy_ksi=fy, bar_area_in2=area, count=count,
                                  rows={"per_layer": [count], "offsets_in": [offset]})


class Restored(unittest.TestCase):
    def setUp(self):
        mg.clear()
        self.snapshot = dict(vars(sp))

    def tearDown(self):
        mg.clear()
        for key in set(vars(sp)) - set(self.snapshot):
            delattr(sp, key)
        vars(sp).update(self.snapshot)


class TheValue(Restored):
    def test_the_default_is_the_code_minimum(self):
        self.assertEqual(sp.BEAM_MIN_RHO_MARGIN, 0.0)
        self.assertEqual(DesignConfig().rebar.rho_beam_min_margin, 0.0)
        for fc, fy in ((5.0, 60), (6.0, 60), (8.0, 60), (5.0, 80), (3.0, 60)):
            code = max(3.0 * math.sqrt(1000.0 * fc) / (1000.0 * fy), 200.0 / (1000.0 * fy))
            self.assertEqual(sp.beam_rho_min_code(fc, fy), code)
            self.assertEqual(sp.beam_rho_min(fc, fy), code)
        self.assertAlmostEqual(sp.beam_rho_min_code(5.0, 60), 0.0035355, places=6)
        self.assertAlmostEqual(sp.beam_rho_min_code(3.0, 60), 200.0 / 60000.0, places=12)     # 200 / fy governs at low f'c

    def test_a_margin_outside_its_range_is_refused_and_nothing_is_changed(self):
        for bad in (-0.0001, 0.0051, float("nan"), float("inf"), True, "0.001", None):
            with self.assertRaises(ValueError):
                sp.apply_beam_min_rho_margin(bad)
            self.assertEqual(sp.BEAM_MIN_RHO_MARGIN, 0.0)
        self.assertEqual(sp.apply_beam_min_rho_margin(0.001), 0.001)
        self.assertEqual(sp.BEAM_MIN_RHO_MARGIN, 0.001)
        self.assertEqual(DesignConfig().rebar.rho_beam_min_margin, 0.001)                    # the configuration mirrors it


class TheRows(Restored):
    def test_the_frame_beam_minimum_is_the_code_ratio_plus_the_margin(self):
        code = face()
        self.assertEqual(code["as_min_in2"], sp.beam_rho_min_code(5.0, 60) * 16.0 * 27.5)
        self.assertNotIn("rho_min_margin", code)                                             # unchanged rows without a margin
        sp.apply_beam_min_rho_margin(0.001)
        with_margin = face()
        self.assertAlmostEqual(with_margin["as_min_in2"], (sp.beam_rho_min_code(5.0, 60) + 0.001) * 16.0 * 27.5, places=12)
        self.assertAlmostEqual(with_margin["as_min_in2"] - code["as_min_in2"], 0.001 * 16.0 * 27.5, places=12)
        self.assertEqual(with_margin["as_min_code_in2"], code["as_min_in2"])
        self.assertEqual((with_margin["rho_min_code"], with_margin["rho_min_margin"]), (sp.beam_rho_min_code(5.0, 60), 0.001))
        self.assertEqual({k: v for k, v in with_margin.items() if k in code and k != "as_min_in2"},
                         {k: v for k, v in code.items() if k != "as_min_in2"})

    def test_a_face_between_the_code_minimum_and_the_margin_fails_only_with_the_margin(self):
        # 2 #8 in a 16 x 30 beam: rho = 1.58 / (16 x 27.5) = 0.00359, above 0.00354 and below 0.00454.
        two = face(count=2)
        self.assertGreater(two["as_in2"], two["as_min_in2"])
        sp.apply_beam_min_rho_margin(0.001)
        two = face(count=2)
        self.assertLess(two["as_in2"], two["as_min_in2"])
        self.assertGreater(face(count=3)["as_in2"], face(count=3)["as_min_in2"])

    def test_the_gravity_beam_row_uses_the_same_minimum(self):
        section = {"b_in": 16.0, "d_in": 27.5, "ag_in2": 480.0, "fc_ksi": 5.0, "fy_ksi": 60.0, "as_top_in2": 1.58,
                   "as_bot_in2": 1.58, "pu_kip": 0.0}
        induced = {"moment_ratio": 0.5, "shear_ratio": 0.5}
        strengths = {"phi_mn_kip_in": 1000.0, "phi_vn_kip": 100.0}
        detailing = {"stirrup_spacing_in": 5.0, "smallest_bar_db_in": 1.0, "hoops": True}

        def rows():
            checks = gravity.evaluate_gravity_beam("x interior", induced, strengths, section, detailing)
            return [c for c in checks if c["id"] == "gravity.beam_minimum_steel"]

        code = rows()
        self.assertEqual([c["status"] for c in code], ["pass", "pass"])
        self.assertEqual(code[0]["capacity"], sp.beam_rho_min_code(5.0, 60.0) * 16.0 * 27.5)
        sp.apply_beam_min_rho_margin(0.001)
        with_margin = rows()
        self.assertEqual([c["status"] for c in with_margin], ["fail", "fail"])
        self.assertAlmostEqual(with_margin[0]["capacity"], (sp.beam_rho_min_code(5.0, 60.0) + 0.001) * 16.0 * 27.5, places=12)


class TheRunner(Restored):
    def test_the_runner_sets_the_margin_and_records_it_in_the_identity(self):
        path = Path(gravity.__file__).resolve().parents[1] / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_minimum_margin", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        tmp = Path(tempfile.mkdtemp(prefix="ga_minimum_"))
        try:
            (tmp / "case.json").write_text(json.dumps(CASE), encoding="utf-8")
            common = ["--engine", "generation_v3", "--case-file", str(tmp / "case.json"), "--profile",
                      "v2_nonlinear_flexure_screening_v1", "--grouping", "system_three_story_v1", "--seed-column", "30", "30",
                      "6", "--seed-beam", "16", "30", "5"]
            _s, cfg, _c, request = runner.prepare(runner.parser().parse_args(common + ["--beam-min-rho-margin", "0.001"]))
            self.assertEqual(sp.BEAM_MIN_RHO_MARGIN, 0.001)
            self.assertEqual(cfg.rebar.rho_beam_min_margin, 0.001)
            self.assertEqual(request["evaluation_identity"]["policy"]["rebar"]["rho_beam_min_margin"], 0.001)
            self.assertEqual(request["design_config_overrides"]["rebar.rho_beam_min_margin"],
                             {"value": 0.001, "default": 0.0, "authorized_max": 0.005})
            # A later run without the option in the same process is back on the code minimum, with another identity.
            _s, default_cfg, _c, default = runner.prepare(runner.parser().parse_args(common))
            self.assertEqual(sp.BEAM_MIN_RHO_MARGIN, 0.0)
            self.assertEqual(default_cfg.rebar.rho_beam_min_margin, 0.0)
            self.assertNotIn("design_config_overrides", default)
            self.assertNotEqual(default["evaluation_identity"]["sha256"], request["evaluation_identity"]["sha256"])
            self.assertNotEqual(default["sha256"], request["sha256"])
            # Both overrides of one run are recorded together.
            _s, _cfg, _c, both = runner.prepare(runner.parser().parse_args(
                common + ["--beam-min-rho-margin", "0.001", "--beam-rho-practical-max", "0.015"]))
            self.assertEqual(sorted(both["design_config_overrides"]), ["rebar.rho_beam_min_margin", "rebar.rho_beam_practical_max"])
            with self.assertRaises(ValueError):
                runner.prepare(runner.parser().parse_args(common + ["--beam-min-rho-margin", "0.006"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
