"""The beam candidate member spring calibration (seisframe_imk_v3_beam_candidate_20261126; owner authorization
2026-11-26: a new identity beside the frozen V2 calibration, which stays the default).

Golden values are the research replays of the 2026-11-26 beam component study (Ma, Bertero and Popov 1976, beams R-3
and T-3 on the working backbone with four times the Haselton web energy), written down here and never recomputed by
the code under test. The assembled-frame test checks every installed spring against hand formulas. The frozen V2
calibration has its own tests (test_imk_frozen_v2_calibration); here it is only checked to be unaffected.
"""
import contextlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openseespy.opensees as ops                                              # noqa: E402
import Structure_Parameters as sp                                              # noqa: E402
from Design import SMRF_Beam_Slab_Strength as bss                              # noqa: E402
from Model import Analysis_Profile as ap                                       # noqa: E402
from Model import IMK_Hinges as hinges                                         # noqa: E402
from Model import IMK_Materials as mm                                          # noqa: E402
from Model import IMK_Spring_Mapping as mapping                                # noqa: E402

LAMBDA_H = 95.99166420999258
THETA_PC = 0.1
# ---- golden evidence: research replays of 2026-11-26 (native commands of the 4 x web energy runs) -----------------
R3 = dict(kh=3981695.858615115, ec=3857.514743977008, fc=4.58, theta_p=0.06871955172360318,
          hogging=1478.676615858325, sagging=852.8949405856648,
          ratios=(1.2133221029831458, 1.2133221029831458), energy=7255.024252684058,
          command=[3981695.858615115, 0.06719289379311096, 0.10858266037239644, 0.1737195517236032, 1478.676615858325,
                   1.2133221029831458, 0.2, 0.06783898134671522, 0.10495044523587932, 0.1737195517236032,
                   852.8949405856648, 1.2133221029831458, 0.2, 4.906430638637473, 4.906430638637473,
                   1000000000000.0, 1000000000000.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
T3 = dict(kh=6552226.311167119, ec=3810.909340301866, fc=4.47, theta_p=0.07287228754633805,
          hogging=1958.2134316981212, sagging=1479.4139661554734,
          ratios=(1.214190271358115, 1.4047081880406351), energy=12879.277078341654,
          command=[6552226.311167119, 0.0716387532017383, 0.10691191806264275, 0.17787228754633805, 1958.2134316981212,
                   1.214190271358115, 0.2, 0.0711209977246714, 0.10604126150793876, 0.17787228754633805,
                   1479.4139661554734, 1.4047081880406351, 0.2, 6.577054814281923, 6.577054814281923,
                   1000000000000.0, 1000000000000.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
# T-3 section (9 x 16 in web, 36 x 2.25 in slab, four #6 on each face, twelve #2 slab bars), tested materials.
T3_SECTION_SAGGING = 1711.5479845146394
T3_STEEL_COUPLE = 1479.4139661554734
T3_COUPLE_LEVER = 12.833223162347965
WEB_INERTIA, SPECIMEN_LENGTH, DEPTH = 3072.0, 125.0, 16.0        # the 62.5 in cantilever is the half-member of L = 125 in
PROVENANCE = {"deformation_scope": "member_end_spring; test fixture", "backbone_source": "haselton_2008"}
CONTEXT = {"physical_member_tag": 1, "end": "i", "member_type": "beam_x", "spring_local_direction": 5}


def branch(direction, my, theta_p, ratio):
    return mapping.MemberBranch(direction, my, theta_p, THETA_PC, theta_p + THETA_PC + 0.005, ratio, 0.20)


def install(case, *, calibration=mapping.BEAM_CANDIDATE, rules=True, ratios=None):
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    ratios = ratios or case["ratios"]
    beam_rules = ({"energy_stiffness": mapping.candidate_energy_stiffness(case["ec"], WEB_INERTIA, SPECIMEN_LENGTH, DEPTH),
                   "record": {"applied": True}} if rules else None)
    return mapping.define_frozen_member_imk(
        "IMKPeakOriented", 11, case["kh"], branch("hogging", case["hogging"], case["theta_p"], ratios[0]),
        branch("sagging", case["sagging"], case["theta_p"], ratios[1]), lambda_haselton=LAMBDA_H,
        c_s=1.0, c_c=1.0, c_a=1.0, c_k=1.0, d_pos=1.0, d_neg=1.0, reverse=False,
        physical_directions=("hogging", "sagging"), provenance=dict(PROVENANCE), context=CONTEXT,
        calibration=calibration, beam_rules=beam_rules)


@contextlib.contextmanager
def restored_parameters(**values):
    snapshot = dict(vars(sp))
    try:
        for key, value in values.items():
            setattr(sp, key, value)
        yield
    finally:
        for key in set(vars(sp)) - set(snapshot):
            delattr(sp, key)
        vars(sp).update(snapshot)


def t3_family():
    beam = {"b_in": 9.0, "h_in": 16.0, "fc_ksi": 4.47, "fy_ksi": 65.5, "bar_size": 6, "top_bars": 4, "bot_bars": 4,
            "centroid_offset_in": {"top": 2.0, "bottom": 1.375}}
    layout = {"layers": {key: {"bar_area_in2": 0.05, "spacing_in": 6.0, "effective_depth_in": 1.875}
                         for key in ("x_top", "x_bottom")}}
    flange = {"clear_span_in": 125.0, "slab_sides": 2, "flange_width_in": 36.0,
              "overhangs": [{"clear_to_adjacent_web_in": 27.0, "overhang_in": 13.5}] * 2}
    return bss.composite_beam_strengths(beam, {"thickness_in": 2.25, "fy_ksi": 60.0}, layout, None, "x", "interior",
                                        flange=flange)


class Identity(unittest.TestCase):
    def test_the_candidate_is_a_separate_identity_and_not_the_default(self):
        self.assertEqual(mapping.BEAM_CANDIDATE, "seisframe_imk_v3_beam_candidate_20261126")
        self.assertIn(mapping.BEAM_CANDIDATE, mapping.CALIBRATIONS)
        self.assertEqual(sp.IMK_MEMBER_SPRING_CALIBRATION, mapping.FROZEN_V2)
        self.assertTrue(mapping.uses_half_member(mapping.BEAM_CANDIDATE))
        self.assertTrue(mapping.uses_half_member(mapping.FROZEN_V2))
        self.assertFalse(mapping.uses_half_member(mapping.LEGACY_REPLAY))
        self.assertFalse(mapping.is_frozen(mapping.BEAM_CANDIDATE))
        self.assertTrue(mapping.is_beam_candidate(mapping.BEAM_CANDIDATE))
        self.assertIs(mapping.BEAM_CANDIDATE_RECORD["production_generation_authorized"], False)
        # Revision 2 (2026-11-26): the sagging yield bound. Outputs carry the record, so revisions stay distinguishable.
        self.assertEqual(mapping.BEAM_CANDIDATE_RECORD["revision"], 2)
        self.assertEqual(sorted(mapping.BEAM_CANDIDATE_RECORD["revisions"]), ["1", "2"])

    def test_the_candidate_has_its_own_profile_on_the_risk_ii_designs(self):
        profile = ap.PROFILES[ap.V2_FLEXURE_BEAM_CANDIDATE]
        self.assertEqual(ap.BEAM_CANDIDATE_IMK, mapping.BEAM_CANDIDATE)
        self.assertEqual(profile["settings"]["IMK_MEMBER_SPRING_CALIBRATION"], mapping.BEAM_CANDIDATE)
        self.assertEqual(profile["design_profile"], ap.V2_FLEXURE_RISK_II)
        self.assertEqual(ap.PROFILES[ap.V2_FLEXURE]["required_state"]["IMK_MEMBER_SPRING_CALIBRATION"], mapping.FROZEN_V2)

    def test_the_candidate_requires_the_frozen_configuration(self):
        with restored_parameters(IMK_MEMBER_SPRING_CALIBRATION=mapping.BEAM_CANDIDATE):
            self.assertEqual(mapping.configuration_problems(), [])
        with restored_parameters(IMK_MEMBER_SPRING_CALIBRATION=mapping.BEAM_CANDIDATE, IMK_C_S=1.2):
            problems = mapping.configuration_problems()
            self.assertEqual(len(problems), 1)
            self.assertIn(mapping.BEAM_CANDIDATE, problems[0])


class Equations(unittest.TestCase):
    def test_eq_3_17_peak_ratio(self):
        self.assertAlmostEqual(mapping.haselton_peak_ratio(0.0, 4.58), 1.2133221029831458, places=14)
        self.assertAlmostEqual(mapping.haselton_peak_ratio(0.0, 4.0), 1.2179067210056846, places=14)
        self.assertAlmostEqual(mapping.haselton_peak_ratio(0.3, 4.0) / mapping.haselton_peak_ratio(0.0, 4.0), 0.89 ** 0.3)

    def test_eq_3_1_yield_stiffness_fraction_and_its_bounds(self):
        self.assertAlmostEqual(mapping.haselton_yield_stiffness_fraction(0.0, 62.5, 16.0), 0.2034375, places=14)
        self.assertEqual(mapping.haselton_yield_stiffness_fraction(0.0, 20.0, 16.0), 0.2)
        self.assertEqual(mapping.haselton_yield_stiffness_fraction(0.6, 200.0, 16.0), 0.6)

    def test_energy_stiffness_is_on_the_half_member_and_the_web(self):
        record = mapping.candidate_energy_stiffness(R3["ec"], WEB_INERTIA, SPECIMEN_LENGTH, DEPTH)
        self.assertEqual(record["shear_span_in"], 62.5)
        self.assertAlmostEqual(record["K_E_kip_in_per_rad"], 3 * 0.2034375 * R3["ec"] * WEB_INERTIA / 62.5, places=6)


class InstalledSpring(unittest.TestCase):
    """The installed native command is the research command of the same beam, argument for argument."""

    def check(self, case):
        installed = install(case)
        self.addCleanup(ops.wipe)
        command = installed["command"]
        self.assertEqual(command[0], "IMKPeakOriented")
        self.assertEqual(len(command[2:]), len(case["command"]))
        for got, want in zip(command[2:], case["command"]):
            self.assertAlmostEqual(got, want, delta=1e-12 * abs(want))
        self.assertAlmostEqual(installed["reference_energies_kip_in_rad"]["S"], case["energy"], delta=1e-12 * case["energy"])
        self.assertAlmostEqual(installed["reference_energies_kip_in_rad"]["C"], case["energy"], delta=1e-12 * case["energy"])
        record = installed["provenance"]["member_spring_calibration"]
        self.assertEqual(record["calibration_id"], mapping.BEAM_CANDIDATE)
        self.assertEqual(record["status"], mapping.BEAM_CANDIDATE_STATUS)
        self.assertIs(record["approval"]["production_generation_authorized"], False)
        self.assertEqual(record["energy"]["energy_multiple"], 4.0)
        self.assertEqual(record["beam_rules"], {"applied": True})
        return installed

    def test_rectangular_beam_r3(self):
        self.check(R3)

    def test_slab_beam_t3_with_the_steel_couple_branch(self):
        installed = self.check(T3)
        # Sagging peaks at the Eq. 3.17 ratio times the section-function strength, not at ratio times the couple.
        self.assertAlmostEqual(installed["negative"]["fy"] * installed["negative"]["fmax_fy"],
                               T3["ratios"][0] * T3_SECTION_SAGGING, delta=1e-9)

    def test_capping_rotation_of_the_reference_is_kept(self):
        installed = install(T3)
        self.addCleanup(ops.wipe)
        k0, kb = T3["kh"] / 20.0, 1.05 * T3["kh"] / 20.0
        for sign, my, ratio in (("positive", T3["hogging"], T3["ratios"][0]), ("negative", T3["sagging"], T3["ratios"][1])):
            native = installed[sign]
            self.assertAlmostEqual(my / T3["kh"] + native["dp"] + ratio * my / kb, my / k0 + T3["theta_p"], delta=1e-15)
            self.assertAlmostEqual(native["dpc"], THETA_PC + ratio * my / kb, delta=1e-15)

    def test_another_ratio_is_refused_without_the_candidate(self):
        with self.assertRaisesRegex(ValueError, "not the frozen Mc/My"):
            install(R3, calibration=mapping.FROZEN_V2, rules=False)
        with self.assertRaisesRegex(ValueError, "beam rules belong to"):
            install(R3, calibration=mapping.FROZEN_V2, rules=True, ratios=(1.10, 1.10))
        with self.assertRaisesRegex(ValueError, "not the frozen Mc/My"):
            install(R3, rules=False)                       # a spring without beam rules keeps the frozen ratio
        ops.wipe()

    def test_a_spring_without_beam_rules_is_the_frozen_spring(self):
        frozen = install(R3, calibration=mapping.FROZEN_V2, rules=False, ratios=(1.10, 1.10))
        candidate = install(R3, rules=False, ratios=(1.10, 1.10))
        self.addCleanup(ops.wipe)
        self.assertEqual(candidate["command"], frozen["command"])
        self.assertEqual(candidate["reference_energies_kip_in_rad"], frozen["reference_energies_kip_in_rad"])
        record = candidate["provenance"]["member_spring_calibration"]
        self.assertEqual(record["calibration_id"], mapping.BEAM_CANDIDATE)
        self.assertIs(record["beam_rules"]["applied"], False)
        self.assertEqual(frozen["provenance"]["member_spring_calibration"]["calibration_id"], mapping.FROZEN_V2)
        self.assertNotIn("beam_rules", frozen["provenance"]["member_spring_calibration"])


class SteelCouple(unittest.TestCase):
    def test_t3_section_strength_and_couple(self):
        family = t3_family()
        self.assertAlmostEqual(family["mn_positive_kip_in"], T3_SECTION_SAGGING, delta=1e-6)
        couple = bss.sagging_steel_couple(family, 16.0, 65.5)
        self.assertAlmostEqual(couple["moment_kip_in"], T3_STEEL_COUPLE, delta=1e-9)
        self.assertAlmostEqual(couple["lever_arm_in"], T3_COUPLE_LEVER, delta=1e-12)
        self.assertAlmostEqual(couple["bottom_yield_force_kip"], 4 * 0.44 * 65.5, places=12)
        self.assertAlmostEqual(couple["top_face_yield_force_kip"], 4 * 0.44 * 65.5 + 12 * 0.05 * 60.0, places=12)
        self.assertTrue(couple["slab_mats_counted"])

    def test_undeveloped_slab_bars_leave_the_beam_bars(self):
        couple = bss.sagging_steel_couple(t3_family(), 16.0, 65.5, slab_developed=False)
        self.assertAlmostEqual(couple["moment_kip_in"], 4 * 0.44 * 65.5 * (16.0 - 1.375 - 2.0), places=9)
        self.assertFalse(couple["slab_mats_counted"])

    def test_the_strength_record_is_not_changed(self):
        self.assertFalse([key for key in t3_family() if "couple" in key])


class BeamProperties(unittest.TestCase):
    def props(self, family):
        sagging = T3_SECTION_SAGGING
        return {"my": T3["hogging"], "my_hogging": T3["hogging"], "my_sagging": sagging,
                "my_hogging_i": T3["hogging"], "my_hogging_j": T3["hogging"], "my_sagging_i": sagging, "my_sagging_j": sagging}

    def test_slab_beam_sagging_becomes_the_couple(self):
        props = self.props(t3_family())
        with restored_parameters(FY_KSI=65.5):
            hinges._apply_beam_candidate(props, 4.47, 9.0, 16.0, t3_family())
        for end in ("i", "j"):
            self.assertAlmostEqual(props[f"my_sagging_{end}"], T3_STEEL_COUPLE, delta=1e-9)
            self.assertAlmostEqual(props[f"my_sagging_section_{end}"], T3_SECTION_SAGGING, delta=1e-6)
            self.assertAlmostEqual(props[f"fmax_sagging_{end}"], T3["ratios"][1], delta=1e-9)
            self.assertAlmostEqual(props[f"fmax_hogging_{end}"], T3["ratios"][0], places=14)
            self.assertEqual(props["beam_candidate"]["ends"][end]["sagging_rule"], "steel couple")
        self.assertAlmostEqual(props["my_sagging"], T3_STEEL_COUPLE, delta=1e-9)
        self.assertEqual(props["my_hogging"], T3["hogging"])
        self.assertEqual((props["web_iy_gross_in4"], props["depth_in"]), (3072.0, 16.0))

    def test_a_couple_below_the_tested_range_is_bounded(self):
        # A building-like beam (16 x 24 in, four #8 top, two #8 bottom, 6 in slab with #4 at 12 in both ways, 112 in
        # flange): the wide flange raises the section-function strength, not the couple, so the couple is about 0.6 of
        # it, below the test beams, and the bound takes over (owner decision 2026-11-26).
        beam = {"b_in": 16.0, "h_in": 24.0, "fc_ksi": 5.0, "fy_ksi": 60.0, "bar_size": 8, "top_bars": 4, "bot_bars": 2,
                "centroid_offset_in": {"top": 2.5, "bottom": 2.5}}
        layout = {"layers": {key: {"bar_area_in2": 0.20, "spacing_in": 12.0, "effective_depth_in": 4.75}
                             for key in ("x_top", "x_bottom")}}
        flange = {"clear_span_in": 300.0, "slab_sides": 2, "flange_width_in": 112.0,
                  "overhangs": [{"clear_to_adjacent_web_in": 96.0, "overhang_in": 48.0}] * 2}
        family = bss.composite_beam_strengths(beam, {"thickness_in": 6.0, "fy_ksi": 60.0}, layout, None, "x", "interior",
                                              flange=flange)
        section = family["mn_positive_kip_in"]
        couple = bss.sagging_steel_couple(family, 24.0, 60.0)["moment_kip_in"]
        self.assertLess(couple, 0.74 * section)                # the fixture really is below the bound
        ratio = mapping.haselton_peak_ratio(0.0, 5.0)
        props = {"my": 5000.0, "my_hogging": 5000.0, "my_sagging": section, "my_sagging_i": section, "my_sagging_j": section}
        with restored_parameters(FY_KSI=60.0):
            hinges._apply_beam_candidate(props, 5.0, 16.0, 24.0, family)
        self.assertEqual(mapping.CANDIDATE_SAGGING_YIELD_FLOOR, 0.74)
        for end in ("i", "j"):
            self.assertAlmostEqual(props[f"my_sagging_{end}"], 0.74 * section, delta=1e-9)
            self.assertAlmostEqual(props[f"fmax_sagging_{end}"], ratio / 0.74, delta=1e-12)
            self.assertEqual(props["beam_candidate"]["ends"][end]["sagging_rule"], "floor of the tested range")
            self.assertAlmostEqual(props["beam_candidate"]["ends"][end]["steel_couple"]["moment_kip_in"], couple, delta=1e-9)
        # The peak is unchanged by the bound: the Eq. 3.17 ratio times the section-function strength.
        self.assertAlmostEqual(props["my_sagging_i"] * props["fmax_sagging_i"], ratio * section, delta=1e-9)

    def test_beam_without_a_flange_keeps_its_sagging_yield(self):
        props = self.props(None)
        hinges._apply_beam_candidate(props, 4.47, 9.0, 16.0, None)
        for end in ("i", "j"):
            self.assertEqual(props[f"my_sagging_{end}"], T3_SECTION_SAGGING)
            self.assertAlmostEqual(props[f"fmax_sagging_{end}"], T3["ratios"][0], places=14)
            self.assertEqual(props["beam_candidate"]["ends"][end]["sagging_rule"], "section-function strength")
        self.assertIs(props["beam_candidate"]["compression_flange_in_sagging"], False)

    def test_vertical_inertia_by_calibration(self):
        self.assertEqual(hinges._beam_vertical_inertia(5117.0, "basis", 9.0, 16.0, 0.35), (0.35 * 5117.0, "basis"))
        with restored_parameters(IMK_MEMBER_SPRING_CALIBRATION=mapping.BEAM_CANDIDATE):
            inertia, basis = hinges._beam_vertical_inertia(5117.0, "basis", 9.0, 16.0, 0.35)
        self.assertAlmostEqual(inertia, 0.30 * 3072.0, places=9)
        self.assertIn(mapping.BEAM_CANDIDATE, basis)


class AssembledFrame(unittest.TestCase):
    """Every member-end spring of a built frame under the candidate: beam vertical bending on the candidate rules, every
    other spring on the frozen rules (hand formulas)."""

    def test_every_spring_of_the_fixture_frame(self):
        import grouped_fixture as gf
        from Model.Build_Model import build_model
        with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION,
                      IMK_MEMBER_SPRING_CALIBRATION=mapping.BEAM_CANDIDATE):
            build_model()
            registry = hinges.hinge_registry()
            self.assertEqual(len(registry), len(gf.hand_members()))
            springs = beam_springs = couples = 0
            for tag, entry in registry.items():
                self.assertEqual(entry["member_spring_calibration"], mapping.BEAM_CANDIDATE)
                beam = entry["member_type"].startswith("beam")
                # A grouped build records each member's own design; a uniform build uses the one configured beam.
                design = entry.get("installed_design") or {"b_in": sp.B_BEAM, "h_in": sp.H_BEAM, "fc_ksi": sp.FC_BEAM_KSI}
                if beam:
                    web = design["b_in"] * design["h_in"] ** 3 / 12.0
                    self.assertAlmostEqual(entry["iy_effective_in4"], 0.30 * web, delta=1e-9 * web)
                    self.assertIn(mapping.BEAM_CANDIDATE, entry["stiffness_basis"])
                for end in ("i", "j"):
                    backbone = entry["backbone_by_end"][end]
                    for axis in ("y", "z"):
                        material = entry["installed_materials"][end][axis]
                        springs += 1
                        command = material["command"]
                        kh = command[2]
                        k0, kb = kh / 20.0, 1.05 * kh / 20.0
                        record = material["provenance"]["member_spring_calibration"]
                        self.assertEqual(record["calibration_id"], mapping.BEAM_CANDIDATE)
                        mapped = material["provenance"]["energy_mapping"]
                        canonical = mapped["reference_moment_kip_in"]
                        lam = backbone["deterioration_by_axis"][axis]["lambda_haselton_dimensionless"]
                        for offset in (3, 9):
                            dp, dpc, du, fy, fmax, fres = command[offset:offset + 6]
                            self.assertEqual(fres, 0.2)
                            self.assertAlmostEqual(dp, fy / k0 + backbone["theta_p"] - fmax * fy / kb - fy / kh, delta=1e-15)
                            self.assertAlmostEqual(dpc, backbone["theta_pc"] + fmax * fy / kb, delta=1e-15)
                            self.assertEqual(du, backbone["theta_u"])
                        if beam and axis == "y":
                            beam_springs += 1
                            rules = record["beam_rules"]
                            self.assertIs(rules["applied"], True)
                            ratio = mapping.haselton_peak_ratio(0.0, design["fc_ksi"])
                            self.assertAlmostEqual(rules["peak_ratio_eq_3_17"], ratio, places=14)
                            by_direction = {mapped["positive_input_direction"]: command[3:9],
                                            mapped["negative_input_direction"]: command[9:15]}
                            self.assertAlmostEqual(by_direction["hogging"][4], ratio, places=14)
                            sagging = by_direction["sagging"]
                            section = rules["end"]["sagging_section_function_kip_in"]
                            self.assertAlmostEqual(sagging[3] * sagging[4], ratio * section, delta=1e-9 * section)
                            self.assertEqual(rules["sagging_yield_floor_fraction"], 0.74)
                            # No installed sagging yield is below the bound of the tested range, whatever the couple is.
                            self.assertGreaterEqual(sagging[3], 0.74 * section * (1 - 1e-12))
                            if rules["end"]["sagging_rule"] == "steel couple":
                                couples += 1
                                self.assertLess(sagging[3], section)
                                self.assertAlmostEqual(sagging[3], rules["end"]["steel_couple"]["moment_kip_in"], delta=1e-9)
                            elif rules["end"]["sagging_rule"] == "floor of the tested range":
                                couples += 1
                                self.assertLess(rules["end"]["steel_couple"]["moment_kip_in"], 0.74 * section)
                                self.assertAlmostEqual(sagging[3], 0.74 * section, delta=1e-9 * section)
                                self.assertAlmostEqual(sagging[4], ratio / 0.74, delta=1e-12)
                            k_e = mapping.candidate_energy_stiffness(
                                sp.concrete_ec_ksi(design["fc_ksi"]), design["b_in"] * design["h_in"] ** 3 / 12.0,
                                entry["length_in"], design["h_in"])["K_E_kip_in_per_rad"]
                            expected = 4.0 * lam * canonical * canonical / k_e
                        else:
                            self.assertIs(record["beam_rules"]["applied"], False)
                            self.assertEqual((command[7], command[13]), (1.1, 1.1))
                            expected = lam * canonical * canonical / k0
                        self.assertAlmostEqual(material["reference_energies_kip_in_rad"]["S"], expected, delta=1e-12 * expected)
                        self.assertAlmostEqual(material["reference_energies_kip_in_rad"]["C"], expected, delta=1e-12 * expected)
            self.assertEqual(springs, 4 * len(registry))
            self.assertGreater(beam_springs, 0)
            self.assertGreater(couples, 0)                 # the fixture has a slab: the couple rule is exercised
            topology = ap.installed_topology()
            self.assertEqual(topology["installed_member_spring_calibrations"], {mapping.BEAM_CANDIDATE: springs})
            ops.wipe()

    def test_the_frozen_frame_is_unchanged_by_the_candidate_code(self):
        import grouped_fixture as gf
        from Model.Build_Model import build_model
        with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION, IMK_MEMBER_SPRING_CALIBRATION=mapping.FROZEN_V2):
            build_model()
            for entry in hinges.hinge_registry().values():
                self.assertEqual(entry["member_spring_calibration"], mapping.FROZEN_V2)
                self.assertNotIn(mapping.BEAM_CANDIDATE, str(entry["stiffness_basis"]))
                for end in ("i", "j"):
                    for axis in ("y", "z"):
                        command = entry["installed_materials"][end][axis]["command"]
                        self.assertEqual((command[7], command[13]), (1.1, 1.1))
                        self.assertNotIn("beam_rules", entry["installed_materials"][end][axis]["provenance"]["member_spring_calibration"])
            ops.wipe()


if __name__ == "__main__":
    unittest.main()
