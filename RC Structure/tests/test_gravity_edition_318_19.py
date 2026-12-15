"""The gravity-member rules under the declared ACI 318-19 (2026-11-14 edition reconciliation): a heavy-branch
(18.14.3.3) column requires the 18.7.4.3 bond rule, the 18.7.5.5 Grade 80 spacing applies to it, the joint clause
strings name what is checked, and the gravity evidence of a column group carries the bond check every column group
already had. Synthetic rule tests: they exercise the rules, not an accepted building."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import Structure_Parameters as sp                                               # noqa: E402,F401
from Design import Gravity_Frame_Members as rules                                # noqa: E402
from Design import Perimeter_Systems as systems                                  # noqa: E402
from Design import SMRF_Capacity_Design as cd                                    # noqa: E402

DB = 1.0                       # a No. 8 bar


def _column(branch_ratio, fy, pu=200.0, spacing=5.0):
    """evaluate_gravity_column of a 22 in column with 12 No. 8 bars, the branch set by the moment ratio."""
    return rules.evaluate_gravity_column(
        "g", {"moment_ratio": branch_ratio, "shear_ratio": 0.3},
        {"ve_kip": 60.0, "phi_vn_capacity_kip": 120.0},
        {"ag_in2": 484.0, "ast_in2": 9.48, "fc_ksi": 6.0, "fy_ksi": fy, "pu_kip": pu},
        {"hoop_spacing_in": spacing, "smallest_bar_db_in": DB, "ash_ratio_provided": 0.02,
         "ash_ratio_table_18_7_5_4": 0.012, "configuration_18_7_5_2_ok": True})


def _requirements(checks):
    return next(c for c in checks if c["id"] == "gravity.column_compatibility_branch")["details"]["requirements"]


class HeavyBranchColumns(unittest.TestCase):
    def test_bond_required_on_the_heavy_branch_only(self):
        heavy = rules.column_requirements(rules.BRANCH_YIELDING, DB, 200.0, 3000.0)
        light = rules.column_requirements(rules.BRANCH_WITHIN_STRENGTH, DB, 200.0, 3000.0)
        self.assertTrue(heavy["bond_18_7_4_3_required"])
        self.assertFalse(light["bond_18_7_4_3_required"])
        self.assertIn("ACI 318-19 18.14.3.3(c)", heavy["bond_18_7_4_3_basis"])
        self.assertIn("not used", heavy["bond_18_7_4_3_basis"])                         # the 318-25 exception
        self.assertIn("18.14.3.2(b)", light["bond_18_7_4_3_basis"])
        for need in (heavy, light):
            self.assertEqual(need["bond_check"], "column.bar_bond_development")
        self.assertTrue(any("18.7.4.3 bond rule included" in p for p in heavy["provisions"]))
        self.assertFalse(any("except 18.7.4.3" in p for p in heavy["provisions"]))

    def test_grade_80_spacing_on_the_heavy_branch(self):
        for branch, fy, diameters in ((rules.BRANCH_YIELDING, 80.0, 5.0), (rules.BRANCH_YIELDING, 60.0, 6.0),
                                      (rules.BRANCH_WITHIN_STRENGTH, 80.0, 6.0), (rules.BRANCH_YIELDING, None, 6.0)):
            need = rules.column_requirements(branch, DB, 200.0, 3000.0, fy_ksi=fy)
            self.assertEqual(need["hoop_spacing_bar_diameters"], diameters)
            self.assertAlmostEqual(need["hoop_spacing_full_length_max_in"], min(diameters * DB, 6.0))

    def test_evaluated_rows_by_branch(self):
        heavy = _column(1.3, 80.0, spacing=5.5)                   # 5.5 in > 5 db: fails only under 18.7.5.5
        light = _column(0.8, 80.0, spacing=5.5)
        spacing = {name: next(c for c in rows if c["id"] == "gravity.column_hoop_spacing_full_length")
                   for name, rows in (("heavy", heavy), ("light", light))}
        self.assertEqual(spacing["heavy"]["status"], "fail")
        self.assertIn("18.7.5.5", spacing["heavy"]["clause"])
        self.assertEqual(spacing["light"]["status"], "pass")
        self.assertEqual(spacing["light"]["clause"], "ACI 318-19 18.14.3.2(b)")
        self.assertTrue(_requirements(heavy)["bond_18_7_4_3_required"])
        self.assertFalse(_requirements(light)["bond_18_7_4_3_required"])
        confinement = next(c for c in heavy if c["id"] == "gravity.column_confinement_lo")
        self.assertEqual(confinement["details"]["fraction_of_table"], 1.0)


class EarlierBasisReplays(unittest.TestCase):
    """Under the earlier design basis the rules keep the earlier strings and fields, so a record saved before the
    reconciliation replays with its own evidence; the checks themselves are the same."""

    def test_earlier_requirements_are_the_earlier_ones(self):
        heavy = rules.column_requirements(rules.BRANCH_YIELDING, DB, 200.0, 3000.0, fy_ksi=80.0, reconciled=False)
        self.assertEqual(set(heavy), {"branch", "high_axial", "axial_ratio_to_po", "hoop_spacing_full_length_max_in",
                                      "confinement_zone", "ash_fraction_of_table_18_7_5_4", "ash_ratio_required",
                                      "bond_18_7_4_3_required", "provisions", "joints"})
        self.assertFalse(heavy["bond_18_7_4_3_required"])
        self.assertIn("18.7.4 in full except 18.7.4.3 (18.14.3.3(c))", heavy["provisions"])
        self.assertEqual(heavy["joints"], rules.JOINT_RULE_EARLIER[rules.BRANCH_YIELDING])
        self.assertAlmostEqual(heavy["hoop_spacing_full_length_max_in"], 6.0 * DB)            # no 18.7.5.5 Grade 80 rule
        beam = rules.beam_requirements(rules.BRANCH_WITHIN_STRENGTH, 20.0, DB, reconciled=False)
        self.assertEqual(beam["joints"], rules.JOINT_RULE_EARLIER[rules.BRANCH_WITHIN_STRENGTH])
        rows = rules.evaluate_gravity_column(
            "g", {"moment_ratio": 1.3, "shear_ratio": 0.3}, {"ve_kip": 60.0, "phi_vn_capacity_kip": 120.0},
            {"ag_in2": 484.0, "ast_in2": 9.48, "fc_ksi": 6.0, "fy_ksi": 80.0, "pu_kip": 200.0},
            {"hoop_spacing_in": 5.5, "smallest_bar_db_in": DB, "ash_ratio_provided": 0.02,
             "ash_ratio_table_18_7_5_4": 0.012, "configuration_18_7_5_2_ok": True}, reconciled=False)
        spacing = next(c for c in rows if c["id"] == "gravity.column_hoop_spacing_full_length")
        self.assertEqual(spacing["clause"], "ACI 318-19 18.14.3.2(b)")
        self.assertEqual(spacing["details"]["basis"], "hoops per 25.7.4 over the full length, the lesser of 6 db and 6 in")
        self.assertEqual(spacing["status"], "pass")

    def test_the_basis_decides_and_the_replay_view_carries_it(self):
        from types import SimpleNamespace
        from Design import Grouped_Record as gr
        leaning = SimpleNamespace(demands=SimpleNamespace(lateral_design_basis="perimeter_leaning_gravity_v1"))
        earlier = SimpleNamespace(demands=SimpleNamespace(lateral_design_basis=None))
        self.assertTrue(systems.reconciled_gravity_rules(leaning))
        self.assertFalse(systems.reconciled_gravity_rules(earlier))
        self.assertFalse(systems.reconciled_gravity_rules(SimpleNamespace()))                 # a view without demands
        record = {"request_identity": {"policy": {"capacity": {}, "dcr": {},
                                                  "demands": {"lateral_design_basis": "perimeter_leaning_gravity_v1"}}}}
        self.assertTrue(systems.reconciled_gravity_rules(gr._cfg_view(record)))
        record["request_identity"]["policy"]["demands"] = {}
        self.assertFalse(systems.reconciled_gravity_rules(gr._cfg_view(record)))
        self.assertTrue(cd.CHAPTER_15_JOINT_TABLE.startswith("ACI CODE-318-25 Table 15.5.2.1"))     # the earlier string


class ClauseStrings(unittest.TestCase):
    def test_joint_rules_name_what_is_checked(self):
        self.assertIn("18.4.4.1", rules.JOINT_RULE[rules.BRANCH_YIELDING])
        self.assertIn("detailing", rules.JOINT_RULE[rules.BRANCH_YIELDING])
        self.assertIn("Table 15.4.2.3", rules.JOINT_RULE[rules.BRANCH_YIELDING])
        self.assertNotIn("318-25", rules.JOINT_RULE[rules.BRANCH_YIELDING])
        self.assertIn("18.14.3.2(d)", rules.JOINT_RULE[rules.BRANCH_WITHIN_STRENGTH])

    def test_chapter_15_table_cited_as_318_19_first(self):
        self.assertTrue(cd.CHAPTER_15_JOINT_TABLE_ACI_318_19.startswith("ACI 318-19 Table 15.4.2.3"))
        self.assertIn("Table 15.5.2.1", cd.CHAPTER_15_JOINT_TABLE_ACI_318_19)            # where the values were read


class BondEvidence(unittest.TestCase):
    def test_the_gravity_evidence_carries_the_bond_check(self):
        bond = {"clause": "ACI 318-19 18.7.4.3 with Eq. (25.4.2.4a), Ktr = 0", "factored_ld_in": 36.08,
                "half_clear_height_in": 88.0, "dcr": 36.08 / 88.0, "passes": True}
        heavy = rules.column_requirements(rules.BRANCH_YIELDING, DB, 200.0, 3000.0)
        row = systems.gravity_column_bond_evidence(bond, heavy)
        self.assertTrue(row["required"])
        self.assertTrue(row["evaluated"])
        self.assertTrue(row["passes"])
        self.assertEqual(row["check"], "column.bar_bond_development")
        self.assertAlmostEqual(row["factored_ld_in"], 36.08)
        missing = systems.gravity_column_bond_evidence(None, heavy)
        self.assertFalse(missing["evaluated"])
        self.assertTrue(missing["required"])


if __name__ == "__main__":
    unittest.main()
