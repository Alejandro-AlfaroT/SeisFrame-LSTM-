"""The member stiffness of the response model decided on 2026-12-07 (seisframe_imk_v2_response_stiffness_20261207): columns on
the line of ACI 318-25 Table A.8.4 by gravity axial ratio, beams 0.30 Ig of the web, every other rule the frozen V2 one.

The expected inertias are hand formulas on each member's own section. The frozen calibration, which stays the default, has its
own tests; here it is only checked to be unaffected.
"""
import contextlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openseespy.opensees as ops                                              # noqa: E402
import grouped_fixture as gf                                                   # noqa: E402
import Structure_Parameters as sp                                              # noqa: E402
from Model import Analysis_Profile as ap                                       # noqa: E402
from Model import IMK_Hinges as hinges                                         # noqa: E402
from Model import IMK_Materials as mm                                          # noqa: E402
from Model import IMK_Spring_Mapping as mapping                                # noqa: E402
from Model import Member_Groups as mg                                          # noqa: E402

NEW, FROZEN = mapping.RESPONSE_STIFFNESS, mapping.FROZEN_V2


@contextlib.contextmanager
def built(calibration, grouped=True, **overrides):
    """The hinge registry and the elastic elements' properties of the fixture frame under one calibration."""
    from Model.Build_Model import build_model
    with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION, IMK_MEMBER_SPRING_CALIBRATION=calibration, **overrides):
        if grouped:
            mg.install(gf.changed_state())
        elements, stock = {}, ops.element

        def element(kind, tag, *arguments):
            if kind == "elasticBeamColumn":
                elements[tag] = dict(zip(("area", "e", "g", "j", "iy", "iz"), arguments[2:8]))
            return stock(kind, tag, *arguments)

        ops.element = element
        try:
            build_model()
            yield hinges.hinge_registry(), elements
        finally:
            ops.element = stock
            ops.wipe()


def section(entry):
    design = entry.get("installed_design")
    if design is not None:
        return design["b_in"], design["h_in"], design["fc_ksi"]
    return (sp.B_COL, sp.H_COL, sp.FC_COL_KSI) if entry["member_type"] == "column" else (sp.B_BEAM, sp.H_BEAM, sp.FC_BEAM_KSI)


class ColumnLine(unittest.TestCase):
    def test_the_points_of_the_table_and_the_line_between(self):
        for ratio, fraction in ((-0.2, 0.30), (0.0, 0.30), (0.1, 0.30), (0.2, 0.40), (0.3, 0.50), (0.4, 0.60), (0.5, 0.70), (0.8, 0.70)):
            self.assertAlmostEqual(mapping.response_column_fraction(ratio), fraction, places=14)

    def test_a_ratio_that_is_not_a_number_is_refused(self):
        with self.assertRaises(ValueError):
            mapping.response_column_fraction(float("nan"))


class Identity(unittest.TestCase):
    def test_a_separate_identity_and_not_the_default(self):
        self.assertIn(NEW, mapping.CALIBRATIONS)
        self.assertEqual(sp.IMK_MEMBER_SPRING_CALIBRATION, FROZEN)
        self.assertTrue(mapping.uses_half_member(NEW))
        self.assertTrue(mapping.is_response_stiffness(NEW))
        self.assertFalse(mapping.is_frozen(NEW))
        self.assertFalse(mapping.is_beam_candidate(NEW))
        self.assertFalse(mapping.is_response_stiffness())
        self.assertIs(mapping.RESPONSE_STIFFNESS_RECORD["production_generation_authorized"], False)

    def test_its_profile_reinstalls_the_risk_ii_designs(self):
        profile = ap.PROFILES[ap.V2_FLEXURE_RESPONSE_STIFFNESS]
        self.assertEqual(ap.RESPONSE_STIFFNESS_IMK, NEW)
        self.assertEqual(profile["design_profile"], ap.V2_FLEXURE_RISK_II)
        # Everything the profile sets is the Risk Category II model but the calibration.
        differs = {key for key, value in profile["settings"].items() if ap.PROFILES[ap.V2_FLEXURE_RISK_II]["settings"].get(key) != value}
        self.assertEqual(differs, {"IMK_MEMBER_SPRING_CALIBRATION"})

    def test_the_configuration_of_the_frozen_rules_is_required(self):
        with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION, IMK_MEMBER_SPRING_CALIBRATION=NEW):
            self.assertEqual(mapping.configuration_problems(), [])
            sp.IMK_C_S = 1.2
            self.assertEqual(len(mapping.configuration_problems()), 1)

    def test_the_build_is_recorded_as_outside_the_approved_stiffness(self):
        with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION):
            self.assertTrue(mapping.scope_record(FROZEN)["within_approved_scope"])
            record = mapping.scope_record(NEW)
        self.assertFalse(record["within_approved_scope"])
        self.assertIn(NEW, record["outside_scope"][0])


class AssembledFrame(unittest.TestCase):
    def check_members(self, grouped):
        with built(NEW, grouped) as (registry, elements):
            self.assertEqual(len(registry), len(gf.hand_members()))
            for tag, entry in registry.items():
                b, h, fc = section(entry)
                web_y, web_z = b * h ** 3 / 12.0, h * b ** 3 / 12.0
                element = elements[tag]
                if entry["member_type"] == "column":
                    ratio = entry["axial_kip"] / (b * h * fc)
                    fraction = min(0.70, max(0.30, 0.30 + (ratio - 0.10)))   # slope (0.70 - 0.30) / (0.5 - 0.1) = 1
                    wanted_y, wanted_z, torsion = fraction * web_y, fraction * web_z, 0.70
                else:
                    fraction = 0.30
                    wanted_y, wanted_z, torsion = 0.30 * web_y, 0.35 * web_z, 0.35
                self.assertAlmostEqual(entry["stiffness_modifier"], fraction, places=12)
                self.assertAlmostEqual(entry["iy_effective_in4"], wanted_y, delta=1e-9 * web_y)
                self.assertAlmostEqual(element["iy"], 1.05 * wanted_y, delta=1e-9 * web_y)
                self.assertAlmostEqual(element["iz"], 1.05 * wanted_z, delta=1e-9 * web_z)
                self.assertAlmostEqual(element["j"], torsion * sp.approx_rect_j(b, h), delta=1e-9 * web_y)
                self.assertIn(NEW, entry["stiffness_basis"])
                # The springs describe the same member as the element between them.
                self.assertAlmostEqual(entry["ke_y_kip_in_per_rad"], 20 * 6 * element["e"] * wanted_y / entry["length_in"],
                                       delta=1e-9 * entry["ke_y_kip_in_per_rad"])
                self.assertAlmostEqual(entry["ke_z_kip_in_per_rad"], 20 * 6 * element["e"] * wanted_z / entry["length_in"],
                                       delta=1e-9 * entry["ke_z_kip_in_per_rad"])

    def test_every_member_of_a_grouped_frame(self):
        self.check_members(True)

    def test_every_member_of_a_uniform_frame(self):
        self.check_members(False)

    def test_a_heavily_loaded_column_is_on_the_line(self):
        # A light concrete puts the first-story columns between the two ends of the line.
        with built(NEW, False, FC_COL_KSI=1.2) as (registry, _elements):
            between = [e["stiffness_modifier"] for e in registry.values() if 0.30 < e["stiffness_modifier"] < 0.70]
            for entry in registry.values():
                if entry["member_type"] == "column":
                    self.assertAlmostEqual(entry["stiffness_modifier"], mapping.response_column_fraction(entry["axial_ratio"]), places=12)
        self.assertTrue(between)

    def test_every_spring_keeps_the_frozen_rules(self):
        """Yield moments, intervals and ratios as in the frozen model; the energy and the native intervals from the new K0."""
        with built(FROZEN) as (registry, _elements):
            frozen = registry
        with built(NEW) as (registry, _elements):
            springs = 0
            for tag, entry in registry.items():
                old = frozen[tag]
                self.assertEqual(entry["member_spring_calibration"], NEW)
                self.assertEqual(old["member_spring_calibration"], FROZEN)
                for end in ("i", "j"):
                    backbone = entry["backbone_by_end"][end]
                    self.assertEqual((backbone["theta_p"], backbone["theta_pc"], backbone["theta_u"]),
                                     tuple(old["backbone_by_end"][end][key] for key in ("theta_p", "theta_pc", "theta_u")))
                    self.assertEqual(backbone["deterioration_calibration_id"], NEW)
                    for axis in ("y", "z"):
                        springs += 1
                        material, before = entry["installed_materials"][end][axis], old["installed_materials"][end][axis]
                        command, stock = material["command"], before["command"]
                        kh = command[2]
                        k0, kb = kh / 20.0, 1.05 * kh / 20.0
                        for offset in (3, 9):
                            dp, dpc, du, fy, fmax, fres = command[offset:offset + 6]
                            self.assertEqual([du, fy, fmax, fres], list(stock[offset + 2:offset + 6]))
                            self.assertAlmostEqual(dp, fy / k0 + backbone["theta_p"] - fmax * fy / kb - fy / kh, delta=1e-15)
                            self.assertAlmostEqual(dpc, backbone["theta_pc"] + fmax * fy / kb, delta=1e-15)
                        energy, reference = material["reference_energies_kip_in_rad"], before["reference_energies_kip_in_rad"]
                        for mode in ("S", "C"):
                            self.assertAlmostEqual(energy[mode] * kh, reference[mode] * stock[2], delta=1e-11 * energy[mode] * kh)
                        record = material["provenance"]["member_spring_calibration"]
                        self.assertEqual((record["calibration_id"], record["status"]), (NEW, mapping.RESPONSE_STIFFNESS_STATUS))
                        self.assertEqual(record["approval"]["decided_on"], "2026-12-07")
                        self.assertNotIn("beam_rules", record)
            self.assertEqual(springs, 4 * len(registry))
            self.assertEqual(ap.installed_topology()["installed_member_spring_calibrations"], {NEW: springs})

    def test_the_frozen_frame_keeps_the_configured_factors(self):
        with built(FROZEN) as (registry, _elements):
            for entry in registry.values():
                column = entry["member_type"] == "column"
                self.assertEqual(entry["stiffness_modifier"], 0.70 if column else 0.35)
                self.assertNotIn(NEW, str(entry["stiffness_basis"]))
                record = entry["installed_materials"]["i"]["y"]["provenance"]["member_spring_calibration"]
                self.assertEqual(record["approval"], mapping.APPROVAL)
                self.assertEqual(record["retained_assumptions"], mapping.RETAINED_ASSUMPTIONS)


class DesignModel(unittest.TestCase):
    def test_the_design_section_keeps_its_factors(self):
        from Model import Member_Properties as mp
        for calibration in (FROZEN, NEW):
            with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION, IMK_MEMBER_SPRING_CALIBRATION=calibration):
                mg.install(gf.changed_state())
                factors = {member.is_column: mp.elastic_section(member)["stiffness_modifier"]
                           for member in (mg.column_at(1, 0, 0), mg.beam_at("beam_x", 1, 0, 0))}
            self.assertEqual(factors, {True: 0.70, False: 0.35})


class Reports(unittest.TestCase):
    def test_the_exported_deterioration_policy_names_the_calibration(self):
        from Data_Generation.Graph_Exporter import installed_deterioration_policy
        for calibration in (FROZEN, NEW):
            with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION, IMK_MEMBER_SPRING_CALIBRATION=calibration):
                self.assertEqual(installed_deterioration_policy()["member_spring_calibration"], calibration)


if __name__ == "__main__":
    unittest.main()
