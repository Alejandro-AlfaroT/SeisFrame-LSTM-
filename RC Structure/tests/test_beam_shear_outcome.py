"""A completed beam shear selection with a shortfall is assessed against the strength the member has as detailed;
missing or inconsistent evidence stays unevaluated (2026-11-08). No solve."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Design import Group_Capacity as gc  # noqa: E402
from Design import SMRF_Capacity_Design as cd  # noqa: E402
from Design.SMRF_Joints import (BEAM_SHEAR_NO_HOOP, BEAM_SHEAR_PHI, BEAM_SHEAR_SECTION_INADEQUATE,  # noqa: E402
                                MPR_BASIS, beam_capacity_shear_checks)

LOCATION = "g/member_1/seismic_high_gravity"


def _selection(**changes):
    # 16 x 30 in beam, d = 27 in, f'c 5 ksi, No. 9 bars 4 top and 4 bottom, Grade 60 hoops, 1.5 in clear cover.
    arguments = dict(bw=16.0, d=27.0, fc=5.0, fy=60.0, bar_size=9, clear_cover_in=1.5, top_bars=4, bot_bars=4,
                     worst_ve=150.0, worst_mechanism=100.0)
    arguments.update(changes)
    return cd.select_beam_hoops(**arguments)


def _member(fields, mpr_positive=6000.0, mpr_negative=9000.0):
    # Clear span 240 in and 40 kip gravity reactions: face demand (positive + negative) / 240 + 40.
    return {"mpr_basis": MPR_BASIS, "gravity_basis": "factored_zero_end_moment_reactions", "clear_span_in": 240.0,
            "mpr_left_positive_kip_in": mpr_positive, "mpr_left_negative_kip_in": mpr_negative,
            "mpr_right_positive_kip_in": mpr_positive, "mpr_right_negative_kip_in": mpr_negative,
            "gravity_reactions_kip": [40.0, 40.0], **fields}


class SelectionFields(unittest.TestCase):
    def test_hoops_on_an_adequate_section_are_unchanged(self):
        result = _selection()
        self.assertTrue(result["section_adequate"])
        self.assertNotIn("hoop_search", result)                       # a selection with hoops keeps its evidence
        fields = gc.beam_shear_fields(result)
        hoops = result["hoops"]
        self.assertEqual(fields, {"phi_vn_left_kip": hoops["phi_vn_kip"], "phi_vn_right_kip": hoops["phi_vn_kip"],
                                  "shear_capacity_requirements_checked": True, "hoops": hoops})
        self.assertEqual(list(fields), ["phi_vn_left_kip", "phi_vn_right_kip", "shear_capacity_requirements_checked",
                                        "hoops"])                                  # the saved record keeps its key order
        rows = beam_capacity_shear_checks(_member(fields), location=LOCATION)
        self.assertEqual([r["status"] for r in rows], ["pass", "pass"])
        self.assertNotIn("capacity_outcome", rows[0]["details"])

    def test_an_inadequate_section_is_assessed_at_the_section_limit(self):
        # Vc = 0 (mechanism above half of Ve); Vs required 533 kip against 8 sqrt(f'c) bw d = 244 kip. The hoops the
        # ladder selects for 533 kip would give phi Vn 502 kip; the section limits it.
        result = _selection(worst_ve=400.0, worst_mechanism=300.0)
        self.assertFalse(result["section_adequate"])
        fields = gc.beam_shear_fields(result)
        self.assertIs(fields["shear_capacity_requirements_checked"], False)      # the flag keeps its meaning
        outcome = fields["shear_capacity_outcome"]
        self.assertEqual(outcome["status"], BEAM_SHEAR_SECTION_INADEQUATE)
        limit = 8.0 * math.sqrt(5000.0) * 16.0 * 27.0 / 1000.0
        self.assertAlmostEqual(outcome["vs_limit_kip"], limit)
        self.assertIsNotNone(result["hoops"])
        self.assertGreater(result["hoops"]["phi_vn_kip"], 400.0)
        self.assertAlmostEqual(fields["phi_vn_left_kip"], cd.PHI_SHEAR * min(outcome["vs_provided_kip"], limit))
        self.assertLess(fields["phi_vn_left_kip"], 400.0)

    def test_constructible_hoops_below_the_minimum_spacing(self):
        # A torsion steel demand no ladder leg meets at 3 in: the arrangements are constructible, none fits.
        result = _selection(torsion_at_per_in=0.2)
        self.assertTrue(result["section_adequate"])
        self.assertIsNone(result["hoops"])
        search = result["hoop_search"]
        self.assertEqual(search["status"], "required_spacing_below_minimum")
        self.assertGreater(search["constructible_arrangements"], 0)
        self.assertEqual(search["strongest_at_minimum_spacing"]["spacing_in"], cd.SPACING_MIN_IN)
        self.assertIn("constructible hoop arrangement", result["cage"]["checks"][0]["detail"])
        self.assertIn("torsion", result["cage"]["checks"][0]["detail"])
        fields = gc.beam_shear_fields(result)
        self.assertIs(fields["shear_capacity_requirements_checked"], False)
        outcome = fields["shear_capacity_outcome"]
        self.assertEqual(outcome["status"], BEAM_SHEAR_NO_HOOP)
        self.assertEqual((outcome["vc_kip"], outcome["vs_provided_kip"], fields["phi_vn_left_kip"]), (0.0, 0.0, 0.0))

    def test_no_hoop_takes_no_concrete_credit_where_table_a_would_give_some(self):
        # The review's probe: a 36 in web with 12 No. 9 bars per face has no constructible hoop; the mechanism shear
        # (16.7 kip) is below half of Ve (96.7 kip), so a hooped section would have Vc = 2 sqrt(f'c) bw d = 137.5 kip.
        # Without transverse steel (Av = 0 < Av,min) that Vc does not apply: the strength is 0.
        result = _selection(bw=36.0, top_bars=12, bot_bars=12, worst_ve=96.7, worst_mechanism=16.7)
        self.assertFalse(result["vc_zero_hinge_zone"])
        self.assertAlmostEqual(result["vc_kip"], 2.0 * math.sqrt(5000.0) * 36.0 * 27.0 / 1000.0)
        self.assertIsNone(result["hoops"])
        fields = gc.beam_shear_fields(result)
        self.assertEqual((fields["phi_vn_left_kip"], fields["shear_capacity_outcome"]["vc_kip"]), (0.0, 0.0))
        rows = beam_capacity_shear_checks(_member(fields, 1600.0, 2400.0), location=LOCATION)
        self.assertEqual([r["status"] for r in rows], ["fail", "fail"])
        self.assertIn("9.6.3.1", fields["shear_capacity_outcome"]["basis"])

    def test_no_constructible_cage_says_so(self):
        # A 36 in web with 12 No. 9 bars per face needs 7 hoop legs; the ladder's largest arrangement has 6.
        result = _selection(bw=36.0, top_bars=12, bot_bars=12)
        self.assertIsNone(result["hoops"])
        self.assertEqual(result["hoop_search"]["status"], "no_constructible_cage")
        self.assertEqual(result["hoop_search"]["constructible_arrangements"], 0)
        self.assertIn("no hoop in the ladder is constructible", result["cage"]["checks"][0]["detail"])


class JointRows(unittest.TestCase):
    def test_the_joint_check_and_the_producer_share_the_shear_phi(self):
        self.assertEqual(BEAM_SHEAR_PHI, cd.PHI_SHEAR)

    def test_a_shortfall_fails_the_member_it_governs_with_its_cause(self):
        fields = gc.beam_shear_fields(_selection(worst_ve=400.0, worst_mechanism=300.0))
        member = _member(fields, mpr_positive=30000.0, mpr_negative=45000.0)          # demand 352.5 kip
        rows = beam_capacity_shear_checks(member, location=LOCATION)
        self.assertEqual([r["status"] for r in rows], ["fail", "fail"])
        self.assertAlmostEqual(rows[0]["demand"], 352.5)
        self.assertAlmostEqual(rows[0]["capacity"], fields["phi_vn_left_kip"])
        self.assertEqual(rows[0]["details"]["capacity_outcome"]["status"], BEAM_SHEAR_SECTION_INADEQUATE)
        # The cause survives the compact row the search saves.
        from Design import Code_Check_Contract as contract
        compact = contract.compact_row("joints", rows[0])
        self.assertEqual(compact["details"]["reason_code"], BEAM_SHEAR_SECTION_INADEQUATE)
        self.assertIn("22.5.1.2", compact["details"]["reason"])

    def test_a_lower_demand_member_is_compared_with_the_same_strength(self):
        # The group's section row carries the shortfall; a member whose own demand the strength covers passes.
        fields = gc.beam_shear_fields(_selection(worst_ve=400.0, worst_mechanism=300.0))
        rows = beam_capacity_shear_checks(_member(fields), location=LOCATION)                # demand 102.5 kip
        self.assertEqual([r["status"] for r in rows], ["pass", "pass"])
        self.assertIn("capacity_outcome", rows[0]["details"])

    def test_no_admissible_hoop_has_no_shear_strength(self):
        fields = gc.beam_shear_fields(_selection(torsion_at_per_in=0.2))
        rows = beam_capacity_shear_checks(_member(fields), location=LOCATION)
        self.assertEqual([r["status"] for r in rows], ["fail", "fail"])
        self.assertEqual(rows[0]["capacity"], 0.0)
        self.assertEqual(rows[0]["details"]["capacity_outcome"]["status"], BEAM_SHEAR_NO_HOOP)

    def test_without_the_outcome_the_false_flag_stays_unevaluated(self):
        fields = gc.beam_shear_fields(_selection(worst_ve=400.0, worst_mechanism=300.0))
        fields.pop("shear_capacity_outcome")
        rows = beam_capacity_shear_checks(_member(fields), location=LOCATION)
        self.assertEqual([r["status"] for r in rows], ["not_evaluated", "not_evaluated"])

    def test_inconsistent_shortfall_evidence_stays_unevaluated(self):
        base = gc.beam_shear_fields(_selection(worst_ve=400.0, worst_mechanism=300.0))
        variants = []
        stale = {**base, "phi_vn_left_kip": base["phi_vn_left_kip"] + 50.0}           # not the shortfall's strength
        variants.append(("left", stale))
        flagged = {**base, "shear_capacity_requirements_checked": True}                 # contradicts the shortfall
        variants.append(("both", flagged))
        uncapped = {**base, "shear_capacity_outcome": {**base["shear_capacity_outcome"],
                                                       "phi_vn_kip": base["phi_vn_left_kip"] + 50.0}}
        variants.append(("both", uncapped))
        incomplete = {**base, "shear_capacity_outcome": {k: v for k, v in base["shear_capacity_outcome"].items()
                                                         if k != "vs_limit_kip"}}
        variants.append(("both", incomplete))
        unknown = {**base, "shear_capacity_outcome": {**base["shear_capacity_outcome"], "status": "assessed"}}
        variants.append(("both", unknown))
        outcome = base["shear_capacity_outcome"]
        strength = 0.9 * (outcome["vc_kip"] + min(outcome["vs_provided_kip"], outcome["vs_limit_kip"]))
        wrong_phi = {**base, "phi_vn_left_kip": strength, "phi_vn_right_kip": strength,     # consistent, but phi 0.9
                     "shear_capacity_outcome": {**outcome, "phi": 0.9, "phi_vn_kip": strength}}
        variants.append(("both", wrong_phi))
        for ends, fields in variants:
            rows = beam_capacity_shear_checks(_member(fields, 30000.0, 45000.0), location=LOCATION)
            expected = ["not_evaluated", "fail"] if ends == "left" else ["not_evaluated", "not_evaluated"]
            self.assertEqual([r["status"] for r in rows], expected)
            self.assertAlmostEqual(rows[0]["demand"], 352.5)                           # the demand is kept

    def test_missing_inputs_stay_not_evaluated(self):
        member = _member(gc.beam_shear_fields(_selection()))
        member.pop("shear_capacity_requirements_checked")
        rows = beam_capacity_shear_checks(member, location=LOCATION)
        self.assertEqual([r["status"] for r in rows], ["not_evaluated", "not_evaluated"])
        member = _member(gc.beam_shear_fields(_selection(worst_ve=400.0, worst_mechanism=300.0)))
        member.pop("phi_vn_left_kip")
        rows = beam_capacity_shear_checks(member, location=LOCATION)
        self.assertEqual([r["status"] for r in rows], ["not_evaluated", "pass"])


if __name__ == "__main__":
    unittest.main()
