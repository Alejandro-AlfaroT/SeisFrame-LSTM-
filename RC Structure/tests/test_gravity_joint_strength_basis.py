"""The strength basis of the gravity joint directions (Design.Config.CapacityPolicy.gravity_joint_strength_basis,
owner decision 2026-11-14).

A joint direction outside the seismic force-resisting system is checked under Chapter 15: beam steel at fy, a strength
reduction factor of 0.75. Its strength coefficient is, by default and in every design saved before the decision, the
Table 18.8.4.3 row of the same joint; under ``chapter_15_table_v1`` it is the Chapter 15 table's own value for the same
classification. Checked here: the table and its identifiers; that the joint shear check recognizes both bases of the
Chapter 15 rule and neither for a frame joint; on a solved two-system frame, that the default capacity design is the
earlier one, that naming the default changes nothing, and that the declared basis re-rates the gravity directions
alone (coefficient, nominal and design strength, stated basis) with every demand, area, classification input, frame
joint and other result unchanged; that a saved record replays under the basis of its own request identity; and that
the runner option reaches the configuration, the overrides and the evaluation identity.
"""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grouped_fixture as gf
import test_system_rules as rules
import Structure_Parameters as sp
from Design import Group_Capacity as capacity_design
from Design import Group_Selection as selection
from Design import Grouped_Record as gr
from Design import Perimeter_Systems as systems
from Design import SMRF_Capacity_Design as cd
from Design.Config import CapacityPolicy, DesignConfig
from Design.SMRF_Joints import CHAPTER_15_TABLE_BASIS, JOINT_SHEAR_BASES, JOINT_SHEAR_RECOGNIZED_BASES, joint_shear_check
from Model import Member_Groups as mg

ROW, TABLE = "table_18_8_4_3_row_v1", "chapter_15_table_v1"


class TheTable(unittest.TestCase):
    def test_the_values_and_the_identifiers(self):
        self.assertEqual((cd.GRAVITY_JOINT_ROW_18_8_4_3, cd.GRAVITY_JOINT_CHAPTER_15_TABLE), (ROW, TABLE))
        self.assertEqual(cd.GRAVITY_JOINT_STRENGTH_BASES, (ROW, TABLE))
        self.assertEqual(cd.JOINT_SHEAR_GAMMA_CHAPTER_15,
                         {("continuous", "continuous", True): 24.0, ("continuous", "continuous", False): 20.0,
                          ("continuous", "other", True): 20.0, ("continuous", "other", False): 15.0,
                          ("other", "continuous", True): 20.0, ("other", "continuous", False): 15.0,
                          ("other", "other", True): 15.0, ("other", "other", False): 12.0})
        self.assertEqual(set(cd.JOINT_SHEAR_GAMMA_CHAPTER_15), set(cd.JOINT_SHEAR_GAMMA))
        for key, value in cd.JOINT_SHEAR_GAMMA_CHAPTER_15.items():          # the earlier row is never above the table
            self.assertGreater(value, cd.JOINT_SHEAR_GAMMA[key], key)
        # the special moment frame table itself is untouched
        self.assertEqual(sorted(cd.JOINT_SHEAR_GAMMA.values()), [8.0, 12.0, 12.0, 12.0, 15.0, 15.0, 15.0, 20.0])

    def test_the_default_is_the_earlier_rule_and_an_unknown_basis_is_refused(self):
        self.assertEqual(CapacityPolicy().gravity_joint_strength_basis, ROW)
        self.assertEqual(DesignConfig().capacity.gravity_joint_strength_basis, ROW)
        self.assertEqual(cd.gravity_joint_strength_basis_id(None), ROW)       # a policy or a record without the key
        self.assertEqual(cd.gravity_joint_strength_basis_id(ROW), ROW)
        self.assertEqual(cd.gravity_joint_strength_basis_id(TABLE), TABLE)
        for value in ("chapter_15", "", "Chapter_15_table_v1", 15):
            with self.subTest(value=value), self.assertRaises(ValueError):
                cd.gravity_joint_strength_basis_id(value)

    def test_the_check_recognizes_both_bases_of_the_chapter_15_rule_and_neither_for_a_frame_joint(self):
        self.assertEqual(JOINT_SHEAR_RECOGNIZED_BASES, {"18.8": (JOINT_SHEAR_BASES["18.8"],),
                                                        "chapter_15": (JOINT_SHEAR_BASES["chapter_15"], CHAPTER_15_TABLE_BASIS)})
        data = {"rule": "chapter_15", "steel_stress_factor": 1.0, "beam_moment_basis": "nominal (fy)",
                "probable_face_forces_complete": True, "column_shear_consistent_with_mpr": True,
                "beam_face_forces_kip": [120, 100], "column_shear_kip": 70, "nominal_vn_kip": 200,
                "capacity_topology_and_confinement_checked": True, "evidence_complete": True, "unevaluated_evidence": []}
        for basis in JOINT_SHEAR_RECOGNIZED_BASES["chapter_15"]:
            check = joint_shear_check({**data, "capacity_basis": basis})
            self.assertEqual((check["status"], check["capacity"], check["details"]["phi"], check["details"]["capacity_basis"]),
                             ("pass", 150, 0.75, basis))
        self.assertEqual(joint_shear_check({**data, "capacity_basis": "unsupported"})["status"], "not_evaluated")
        frame = {**data, "rule": "18.8", "steel_stress_factor": 1.25, "beam_moment_basis": "probable (1.25 fy)"}
        self.assertEqual(joint_shear_check({**frame, "capacity_basis": JOINT_SHEAR_BASES["18.8"]})["status"], "pass")
        for basis in JOINT_SHEAR_RECOGNIZED_BASES["chapter_15"]:
            self.assertEqual(joint_shear_check({**frame, "capacity_basis": basis})["status"], "not_evaluated")


class TheCapacityDesign(unittest.TestCase):
    def test_the_declared_basis_rerates_the_gravity_directions_alone(self):
        with gf.frame(**rules.RULES_SEISMIC):
            state = rules.system_state()
            mg.install(state)
            cfg = DesignConfig()
            combinations = rules.few_combinations()
            period, actions = rules.solve_actions(state, combinations)
            expected_ids = [c["id"] for c in combinations]
            compatibility = systems.compatibility_run(period, None, cfg, state)
            selected, _report = selection.select_reinforcement(state, actions, cfg)
            mg.install(selected)

            def build(basis):
                policy = cfg if basis is None else replace(cfg, capacity=replace(cfg.capacity, gravity_joint_strength_basis=basis))
                return capacity_design.build_group_capacity_design(actions, expected_ids, policy, None, selected,
                                                                   compatibility=compatibility)
            earlier, named, table = build(None), build(ROW), build(TABLE)
            # the default, and the default named, are the earlier capacity design, key for key
            self.assertEqual(gr.differences(earlier, named), [])
            self.assertNotIn("gravity_joint_strength_basis", earlier)
            self.assertEqual(table["gravity_joint_strength_basis"], TABLE)
            with self.assertRaises(ValueError):
                build("chapter_15")
            rerated = frame_directions = 0
            for type_id, kind in earlier["joint_types"].items():
                for axis, a in kind["shear"].items():
                    b = table["joint_types"][type_id]["shear"][axis]
                    self.assertNotIn("gravity_joint_strength_basis", a)
                    if a["rule"] == "18.8":
                        frame_directions += 1
                        self.assertEqual(gr.differences(a, b), [], a["id"])
                        continue
                    rerated += 1
                    inputs = a["classification"]
                    key = (inputs["column"]["state"], inputs["beam"]["state"], inputs["confinement"]["confined"])
                    self.assertEqual(a["gamma"], cd.JOINT_SHEAR_GAMMA[key])
                    self.assertEqual(a["capacity_basis"], JOINT_SHEAR_BASES["chapter_15"])
                    self.assertEqual(b["gamma"], cd.JOINT_SHEAR_GAMMA_CHAPTER_15[key])
                    self.assertEqual((b["capacity_basis"], b["gravity_joint_strength_basis"], b["table_18_8_4_3_row_gamma"]),
                                     (CHAPTER_15_TABLE_BASIS, TABLE, a["gamma"]))
                    self.assertAlmostEqual(b["nominal_vn_kip"], a["nominal_vn_kip"] * b["gamma"] / a["gamma"])
                    self.assertAlmostEqual(b["phi_vn_kip"], 0.75 * b["nominal_vn_kip"])
                    self.assertEqual(b["passes"], b["vj_kip"] <= b["phi_vn_kip"])
                    self.assertIn("Table 15.5.2.1", b["gamma_basis"])
                    self.assertEqual(b["classification"]["gamma"], b["gamma"])
                    # nothing but the coefficient: the demand, the area, the factor, the rule and the three inputs
                    for name in ("vj_kip", "aj_in2", "phi", "rule", "clause", "steel_stress_factor", "beam_moment_basis",
                                 "beam_face_forces_kip", "column_shear_kip", "joint_area_dimensions_in"):
                        self.assertEqual(a[name], b[name], (a["id"], name))
                    for name in ("column", "beam", "confinement", "evidence_complete", "unevaluated_evidence"):
                        self.assertEqual(inputs[name], b["classification"][name], (a["id"], name))
                    if b["capacity_topology_and_confinement_checked"]:
                        qualified = joint_shear_check(b)
                        self.assertAlmostEqual(qualified["capacity"], b["phi_vn_kip"])
                        self.assertEqual(qualified["status"] == "pass", b["passes"])
            self.assertGreater(rerated, 0)
            self.assertGreater(frame_directions, 0)
            # every other part of the capacity design is the same
            for name in ("beams", "columns", "beam_strengths", "transitions", "scwb", "splices", "transverse",
                         "gravity_frame", "joint_rules", "method_version", "column_shear_method"):
                self.assertEqual(gr.differences(earlier[name], table[name]), [], name)
            joint_ids = {"joint.shear_screen", "joint.classification_evidence"}

            def others(capacity):
                return [c for c in capacity["checks"] if c["id"] not in joint_ids]
            self.assertEqual(gr.differences(others(earlier), others(table)), [])
            screens = {c["location"]: c for c in table["checks"] if c["id"] == "joint.shear_screen"}
            for kind in table["joint_types"].values():
                for item in kind["shear"].values():
                    self.assertAlmostEqual(screens[item["id"]]["capacity"], item["phi_vn_kip"])


class TheRecord(unittest.TestCase):
    def test_a_saved_record_replays_under_the_basis_of_its_own_request_identity(self):
        def basis_of(capacity_policy):
            view = gr._cfg_view({"request_identity": {"policy": {"capacity": capacity_policy}}})
            return cd.gravity_joint_strength_basis_id(getattr(view.capacity, "gravity_joint_strength_basis", None))
        self.assertEqual(basis_of({"column_shear_method": "column_own_probable_envelope_v3"}), ROW)     # saved before
        self.assertEqual(basis_of({"gravity_joint_strength_basis": ROW}), ROW)
        self.assertEqual(basis_of({"gravity_joint_strength_basis": TABLE}), TABLE)
        self.assertEqual(sum("gravity_joint_strength_basis" in text for text in gr.LIMITATIONS), 1)


class TheRunner(unittest.TestCase):
    def test_the_option_reaches_the_configuration_the_overrides_and_the_identity(self):
        import test_risk_category_option as risk
        mg.clear()
        snapshot = dict(vars(sp))
        path = HERE.parent / "tools" / "genetic_design_search" / "run.py"
        spec = importlib.util.spec_from_file_location("genetic_run_gravity_joints", path)
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        action = next(a for a in runner.parser()._actions if "--gravity-joint-basis" in a.option_strings)
        self.assertEqual((tuple(action.choices), action.default), (cd.GRAVITY_JOINT_STRENGTH_BASES, None))
        tmp = Path(tempfile.mkdtemp(prefix="ga_gravity_joints_"))
        try:
            (tmp / "case.json").write_text(json.dumps(risk.CASE), encoding="utf-8")
            common = ["--engine", "generation_v3", "--case-file", str(tmp / "case.json"), "--profile", risk.V2,
                      "--grouping", "system_three_story_v1", "--seed-column", "30", "30", "6", "--seed-beam", "16", "30", "5"]
            _s, default_cfg, _c, default = runner.prepare(runner.parser().parse_args(common))
            self.assertEqual(default_cfg.capacity.gravity_joint_strength_basis, ROW)
            self.assertNotIn("design_config_overrides", default)
            self.assertEqual(default["evaluation_identity"]["policy"]["capacity"]["gravity_joint_strength_basis"], ROW)
            _s, cfg, _c, request = runner.prepare(runner.parser().parse_args(common + ["--gravity-joint-basis", TABLE]))
            self.assertEqual(cfg.capacity.gravity_joint_strength_basis, TABLE)
            self.assertEqual(request["design_config_overrides"],
                             {"capacity.gravity_joint_strength_basis": {"value": TABLE, "default": ROW}})
            identity = request["evaluation_identity"]
            self.assertEqual(identity["policy"]["capacity"]["gravity_joint_strength_basis"], TABLE)
            self.assertNotEqual(identity["sha256"], default["evaluation_identity"]["sha256"])
            self.assertNotEqual(request["basis"]["evaluation_identity_sha256"], default["basis"]["evaluation_identity_sha256"])
            # naming the default is the run without the option
            _s, _cfg, _c, named = runner.prepare(runner.parser().parse_args(common + ["--gravity-joint-basis", ROW]))
            self.assertNotIn("design_config_overrides", named)
            self.assertEqual(named["evaluation_identity"]["sha256"], default["evaluation_identity"]["sha256"])
            with self.assertRaises(SystemExit):
                runner.parser().parse_args(common + ["--gravity-joint-basis", "chapter_15"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            mg.clear()
            for key in set(vars(sp)) - set(snapshot):
                delattr(sp, key)
            vars(sp).update(snapshot)


if __name__ == "__main__":
    unittest.main()
