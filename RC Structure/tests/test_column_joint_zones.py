"""Rigid joint zones in the columns (seisframe_imk_v2_response_stiffness_column_zones_20261222, Model/Column_Joint_Zones).

The small fixture frame is built with the option and compared with zone lengths, clear heights and stiffnesses worked by hand,
with the same member stiffness on the centerline frame, and with equilibrium: of every column about its lower joint in the
displaced position (P-Delta over the whole story), of every joint, and of the vertical load.
"""
import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                   # noqa: E402  (puts RC Structure on the path)
import openseespy.opensees as ops                                              # noqa: E402
import Structure_Parameters as sp                                              # noqa: E402
from Model import Analysis_Profile as ap                                       # noqa: E402
from Model import Build_Model as bm                                            # noqa: E402
from Model import Column_Joint_Zones as cz                                     # noqa: E402
from Model import IMK_Hinges as hinges                                         # noqa: E402
from Model import IMK_Materials as mm                                          # noqa: E402
from Model import IMK_Spring_Mapping as mapping                                # noqa: E402
from Model import Member_Groups as mg                                          # noqa: E402

NEW, CENTERLINE, FROZEN = mapping.RESPONSE_STIFFNESS_COLUMN_ZONES, mapping.RESPONSE_STIFFNESS, mapping.FROZEN_V2
PROFILE = ap.V2_FLEXURE_RESPONSE_STIFFNESS_COLUMN_ZONES
STATE = {"IMK_ENERGY_MAPPING_MODE": mm.CANONICAL_BASELINE_VERSION, "IMK_DETERIORATION_MODE": "haselton_2008"}
MEMBERS = {row[0]: row[1:] for row in gf.hand_members()}                       # tag -> (kind, floor or story, i, j)


@contextlib.contextmanager
def configured(calibration, grouped=True, **overrides):
    with gf.frame(**{**STATE, "IMK_MEMBER_SPRING_CALIBRATION": calibration, **overrides}):
        if grouped:
            mg.install(gf.changed_state())
        yield


def hand_zone(level, i, grouped):
    """Half the deepest beam at a joint: 28 in beams everywhere, 32 in Y beams on the two edges of floors 1 and 2 when grouped."""
    if level == 0:
        return 0.0
    return 16.0 if grouped and i in (0, gf.NX) and level in (1, 2) else 14.0


def solve(steps=1):
    ops.wipeAnalysis()
    bm.apply_analysis_constraints()
    ops.numberer("RCM"); ops.system("BandGeneral"); ops.test("NormDispIncr", 1e-8, 50); ops.algorithm("Newton")
    ops.integrator("LoadControl", 1.0 / steps); ops.analysis("Static")
    if ops.analyze(steps) != 0:
        raise RuntimeError("no solution")


class Identity(unittest.TestCase):
    def test_a_separate_identity_and_not_the_default(self):
        self.assertEqual(sp.IMK_MEMBER_SPRING_CALIBRATION, FROZEN)
        self.assertEqual(len({NEW, *mapping.CALIBRATIONS}), len(mapping.CALIBRATIONS))
        self.assertTrue(mapping.uses_column_joint_zones(NEW) and mapping.is_response_stiffness(NEW) and mapping.uses_half_member(NEW))
        for other in (FROZEN, CENTERLINE, mapping.BEAM_CANDIDATE, mapping.LEGACY_REPLAY):
            self.assertFalse(mapping.uses_column_joint_zones(other))
        self.assertTrue(mapping.is_response_stiffness(CENTERLINE))
        self.assertIs(mapping.COLUMN_ZONES_RECORD["production_generation_authorized"], False)

    def test_its_profile_differs_from_the_centerline_one_only_in_the_calibration(self):
        new, old = ap.PROFILES[PROFILE], ap.PROFILES[ap.V2_FLEXURE_RESPONSE_STIFFNESS]
        self.assertEqual(new["settings"], {**old["settings"], "IMK_MEMBER_SPRING_CALIBRATION": NEW})
        self.assertEqual((new["required_state"], new["design_profile"]), (old["required_state"], ap.V2_FLEXURE_RISK_II))
        self.assertIn("clear spans", old["declarations"]["joint_idealisation"])
        self.assertIn("beam faces", new["declarations"]["joint_idealisation"])

    def test_joint_springs_are_refused(self):
        with configured(NEW):
            self.assertEqual(mapping.configuration_problems(), [])
            sp.JOINT_MODEL = "imk_pinching_scissors"
            self.assertEqual(len(mapping.configuration_problems()), 1)
        with configured(CENTERLINE):
            sp.JOINT_MODEL = "imk_pinching_scissors"
            self.assertEqual(mapping.configuration_problems(), [])

    def test_the_build_is_recorded_as_outside_the_approved_scope(self):
        with configured(NEW):
            self.assertEqual(len(mapping.scope_record(NEW)["outside_scope"]), 2)
            self.assertEqual(len(mapping.scope_record(CENTERLINE)["outside_scope"]), 1)

    def test_a_zone_tag_never_reaches_the_joint_springs(self):
        self.assertEqual(cz.zone_tag(7, "j"), 1_000_072)
        with self.assertRaises(ValueError):
            cz.zone_tag(50_000, "i")


class Geometry(unittest.TestCase):
    def check(self, grouped):
        with configured(NEW, grouped):
            bm.build_model()
            registry, tags = hinges.hinge_registry(), set(ops.getEleTags())
            self.assertEqual(set(registry), set(MEMBERS))
            zones = 0
            for tag, (kind, k, i, j) in MEMBERS.items():
                entry = registry[tag]
                if kind != "column":
                    self.assertNotIn("joint_zones", entry)
                    self.assertEqual((entry["end_node_i"], entry["end_node_j"]), (entry["node_i"], entry["node_j"]))
                    self.assertAlmostEqual(entry["length_in"], gf.BAY_X if kind == "beam_x" else gf.BAY_Y, places=9)
                    continue
                low, high = hand_zone(k - 1, i, grouped), hand_zone(k, i, grouped)
                self.assertAlmostEqual(entry["length_in"], gf.STORY_H - low - high, places=9)
                self.assertEqual((entry["node_i"], entry["node_j"]), (bm.node_tag(k - 1, i, j), bm.node_tag(k, i, j)))
                self.assertEqual(entry["joint_zones"]["length_in"], {"i": low, "j": high})
                self.assertEqual(ops.nodeCoord(entry["end_node_i"]), [i * gf.BAY_X, j * gf.BAY_Y, (k - 1) * gf.STORY_H + low])
                self.assertEqual(ops.nodeCoord(entry["end_node_j"]), [i * gf.BAY_X, j * gf.BAY_Y, k * gf.STORY_H - high])
                lower, upper = entry["joint_zones"]["elements"]["i"], entry["joint_zones"]["elements"]["j"]
                self.assertEqual(lower is None, k == 1)
                self.assertEqual(list(ops.eleNodes(upper)), [entry["end_node_j"], entry["node_j"]])
                if lower is not None:
                    self.assertEqual(list(ops.eleNodes(lower)), [entry["node_i"], entry["end_node_i"]])
                zones += (lower is not None) + 1
            columns = gf.NZ * (gf.NX + 1) * (gf.NY + 1)
            self.assertEqual(zones, 2 * columns - (gf.NX + 1) * (gf.NY + 1))
            self.assertEqual(len(tags), 3 * len(MEMBERS) + zones)               # members, two hinges each, zones
            self.assertEqual(cz.installation_problems(), [])

    def test_a_grouped_frame(self):
        self.check(True)

    def test_a_uniform_frame(self):
        self.check(False)

    def test_no_other_calibration_builds_zones(self):
        for calibration in (FROZEN, CENTERLINE):
            with configured(calibration):
                bm.build_model()
                self.assertEqual(len(ops.getEleTags()), 3 * len(MEMBERS))
                self.assertFalse(any("joint_zones" in entry for entry in hinges.hinge_registry().values()))
                self.assertEqual(cz.installed_elements(), {})
                self.assertNotIn("column_joint_zones", ap.installed_topology())


class Springs(unittest.TestCase):
    def test_beams_are_unchanged_and_columns_follow_their_clear_height(self):
        built = {}
        for calibration in (CENTERLINE, NEW):
            with configured(calibration):
                bm.build_model()
                built[calibration] = hinges.hinge_registry()
        for tag, (kind, k, i, _j) in MEMBERS.items():
            old, new = built[CENTERLINE][tag], built[NEW][tag]
            ratio = 1.0 if kind != "column" else 1.0 - (hand_zone(k - 1, i, True) + hand_zone(k, i, True)) / gf.STORY_H
            for key in ("yield_moment_y_kip_in", "yield_moment_z_kip_in", "iy_effective_in4", "stiffness_modifier", "axial_kip", "theta_p",
                        "theta_pc", "theta_u"):
                self.assertEqual(new[key], old[key])
            for axis in ("y", "z"):
                key = f"ke_{axis}_kip_in_per_rad"
                self.assertAlmostEqual(new[key] * ratio / old[key], 1.0, places=12)         # 20 x 6 EI / L
                for end in ("i", "j"):
                    a, b = new["installed_materials"][end][axis], old["installed_materials"][end][axis]
                    for mode in ("S", "C"):                                                 # lambda My^2 / K0
                        self.assertAlmostEqual(a["reference_energies_kip_in_rad"][mode] / b["reference_energies_kip_in_rad"][mode], ratio, places=12)
                    record = a["provenance"]["member_spring_calibration"]
                    self.assertEqual((record["calibration_id"], record["status"]), (NEW, mapping.COLUMN_ZONES_STATUS))
                    self.assertEqual(record["approval"]["decided_on"], "2026-12-22")
                    self.assertIn("clear height", record["retained_assumptions"]["reference_length"])

    def story_stiffness_over_hand(self, **overrides):
        """Every joint rotation held and one floor pushed: columns with rigid ends, by hand from springs and clear heights."""
        with configured(NEW, **overrides):
            elements, stock = {}, ops.element

            def element(kind, tag, *arguments):
                if kind == "elasticBeamColumn":
                    elements[tag] = arguments
                return stock(kind, tag, *arguments)

            with mock.patch.object(ops, "element", element):
                bm.build_model()
            registry, story, hand = hinges.hinge_registry(), 2, 0.0
            for level in range(1, gf.NZ + 1):
                ops.fix(bm.floor_master_node(level), 0 if level == story else 1, 1, 0, 0, 0, 1)
                for n in bm.floor_nodes(level):
                    ops.fix(n, 0, 0, 1, 1, 1, 0)
            ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
            ops.load(bm.floor_master_node(story), 100.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            solve()
            for tag, (kind, k, _i, _j) in MEMBERS.items():
                if kind == "column" and k in (story, story + 1):
                    clear, (e, iy) = registry[tag]["length_in"], (elements[tag][3], elements[tag][6])
                    # Sway of spring + beam + spring with fixed ends: 1/k = L^3 / 12EI + L^2 / 2Ks.
                    hand += 1.0 / (clear ** 3 / (12 * e * iy) + clear ** 2 / (2 * registry[tag]["ke_y_kip_in_per_rad"]))
            return 100.0 / ops.nodeDisp(bm.floor_master_node(story), 1) / hand

    def test_the_story_stiffness_with_the_joints_held(self):
        # As installed: the zones are stiff, not rigid (0.24 %), and the penalty ties of the frame give a little (the rest).
        installed = self.story_stiffness_over_hand()
        self.assertTrue(0.995 < installed < 1.0, installed)
        # With both removed only the geometry is left.
        with mock.patch.object(cz, "ZONE_STIFFNESS_FACTOR", 1.0e4):
            self.assertAlmostEqual(self.story_stiffness_over_hand(PENALTY_ALPHA_SP=1e11, PENALTY_ALPHA_MP=1e11), 1.0, delta=1e-4)


class Equilibrium(unittest.TestCase):
    def test_columns_and_joints_balance_in_the_displaced_position(self):
        """Forces at the joints only (each column 150 kip a story, a push at every floor): the forces a column and its zones exert
        on the two joints are in equilibrium with the axial load acting over the full story drift, and every joint balances."""
        from Analysis import NTHA as ntha
        with configured(NEW):
            bm.build_model()
            ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
            for level in range(1, gf.NZ + 1):
                ops.load(bm.floor_master_node(level), 20.0, 12.0, 0.0, 0.0, 0.0, 0.0)
                for n in bm.floor_nodes(level):
                    ops.load(n, 0.0, 0.0, -150.0, 0.0, 0.0, 0.0)
            solve(4)
            largest_shift, largest_in_zones = 0.0, 0.0
            for tag, (kind, _k, _i, _j) in MEMBERS.items():
                if kind != "column":
                    continue
                entry = hinges.hinge_registry()[tag]
                f = cz.forces_at_joints(tag, ops.eleForce(tag), ops.eleForce)
                self.assertEqual(len(f), 12)
                top, bottom = (np.array(ops.nodeDisp(entry[key])[:3]) for key in ("node_j", "node_i"))
                shift = top - bottom
                for axis, moment, sign in ((0, 4, 1.0), (1, 3, -1.0)):                       # about Y in X, about X in Y
                    p_delta = f[8] * shift[axis]
                    residual = f[moment] + f[6 + moment] + sign * (gf.STORY_H * f[6 + axis] - p_delta)
                    self.assertLess(abs(residual), 2e-3 * abs(p_delta) + 1e-3)
                    largest_shift = max(largest_shift, abs(p_delta))
                    zones = entry["joint_zones"]["length_in"]
                    turned = [abs(f[8] * zones[e] * ops.nodeDisp(entry[f"node_{e}"], moment + 1)) for e in ("i", "j")]
                    largest_in_zones = max(largest_in_zones, sum(turned))
            # The share a rigid link would drop is far above the tolerance, so the test would see it.
            self.assertGreater(largest_in_zones, 0.02 * largest_shift)
            joints = [n for level in range(1, gf.NZ + 1) for n in bm.floor_nodes(level)]
            forces = ntha._assemble_joint_forces(list(MEMBERS), ntha._element_node_map(list(MEMBERS)), {n: p for p, n in enumerate(joints)})
            by_joint = np.array(forces).reshape(len(joints), 6)
            np.testing.assert_allclose(by_joint[:, 2], -150.0, atol=1e-4)
            np.testing.assert_allclose(by_joint[:, 3:5], 0.0, atol=1e-3)                    # no applied joint moment

    def test_the_vertical_load_is_that_of_the_centerline_frame(self):
        from Analysis.Gravity import run_gravity_analysis
        from Loads.Gravity_Loads import apply_gravity_loads
        for grouped in (True, False):
            total = {}
            for calibration in (CENTERLINE, NEW):
                with configured(calibration, grouped):
                    bm.build_model()
                    apply_gravity_loads()
                    run_gravity_analysis()
                    total[calibration] = sum(ops.eleForce(tag, 3) for tag in range(1, (gf.NX + 1) * (gf.NY + 1) + 1))
            self.assertGreater(total[NEW], 1000.0)
            self.assertAlmostEqual(total[NEW] / total[CENTERLINE], 1.0, places=9)

    def test_another_domain_gets_no_zone_loads(self):
        """The hinge registry outlives its domain; a frame built by another builder must not be loaded through it."""
        with configured(NEW):
            bm.build_model()
            self.assertEqual(len(cz.installed_elements()), gf.NZ * (gf.NX + 1) * (gf.NY + 1))
            ops.wipe()
            self.assertEqual(cz.installed_elements(), {})


class InstalledDomain(unittest.TestCase):
    def test_the_profile_checks_the_zones(self):
        from Model.IMK_Hinges import hinge_backbone
        with configured(NEW, ASCE_RISK_CATEGORY="II"):
            ap.apply_profile(PROFILE)
            bm.build_model()
            topology = ap.verify_installed_domain(raise_on_failure=True)
            columns = gf.NZ * (gf.NX + 1) * (gf.NY + 1)
            self.assertEqual(topology["column_joint_zones"], {"columns": columns, "elements_in_domain": 2 * columns - (gf.NX + 1) * (gf.NY + 1)})
            self.assertEqual(topology["members_framing_into_a_beam_core"], 0)
            ops.remove("ele", hinge_backbone(5)["joint_zones"]["elements"]["j"])
            self.assertEqual(ap.verify_installed_domain()["problems"], ["column 5 end j: no zone element between the joint and the face"])

    def test_zones_under_another_profile_are_reported(self):
        with configured(NEW, ASCE_RISK_CATEGORY="II"):
            bm.build_model()
            ap.apply_profile(ap.V2_FLEXURE_RESPONSE_STIFFNESS)
            problems = ap.verify_installed_domain()["problems"]
            self.assertTrue(any("joint zones are installed" in p for p in problems), problems)

    def test_a_frame_without_zones_is_reported_under_the_profile(self):
        with configured(CENTERLINE, ASCE_RISK_CATEGORY="II"):
            bm.build_model()
            ap.apply_profile(PROFILE)
            problems = ap.verify_installed_domain()["problems"]
            self.assertTrue(any("no joint zone record" in p for p in problems), problems)


class DesignModel(unittest.TestCase):
    def test_the_design_section_keeps_its_factors(self):
        from Model import Member_Properties as mp
        for calibration in (FROZEN, NEW):
            with configured(calibration):
                factors = [mp.elastic_section(m)["stiffness_modifier"] for m in (mg.column_at(1, 0, 0), mg.beam_at("beam_x", 1, 0, 0))]
            self.assertEqual(factors, [0.70, 0.35])


class Analyses(unittest.TestCase):
    def test_the_damping_policy_measures_the_frame(self):
        from Analysis import Damping_Policy as damping
        with configured(NEW):
            policy = damping.measure_cap_policy()
        self.assertGreater(policy["a1"], 0.0)
        self.assertLessEqual(policy["largest_final_ratio"], policy["cap_ratio"])
        columns = gf.NZ * (gf.NX + 1) * (gf.NY + 1)
        self.assertEqual(policy["element_types"], {"ElasticBeam3d": len(MEMBERS) + 2 * columns - (gf.NX + 1) * (gf.NY + 1),
                                                   "ZeroLength": 2 * len(MEMBERS)})

    def test_the_pushover_diagnostic_balances(self):
        from Analysis import Pushover_Diagnostic as diag
        for direction in ("x", "y"):
            with configured(NEW), tempfile.TemporaryDirectory() as folder:
                settings = diag.DiagnosticSettings(direction=direction, du_in=0.05, max_steps=6, target_roof_drift_ratio=0.02)
                summary = diag.run_diagnostic(settings, Path(folder) / "out")
                step = json.loads((Path(folder) / "out" / "steps.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            self.assertTrue(summary["checks"]["all_pass"], summary["checks"])
            self.assertIn("beam faces", summary["model_audit"]["joints"])
            for row in step["columns"]:
                _kind, k, i, _j = MEMBERS[row["tag"]]
                low, high = hand_zone(k - 1, i, True), hand_zone(k, i, True)
                self.assertEqual(row["face_offsets_in"], [low, high])
                # From the face to the joint center the moment grows by the shear times the zone, but for the P-Delta part.
                change = row["increment"]
                shear = change["story_shear_local_kip"]
                for face, center, arm in (("bottom", "i", low), ("top", "j", high)):
                    grown = abs(abs(change[f"moment_center_{center}_kip_in"]) - abs(change[f"moment_face_{face}_kip_in"]))
                    if arm and abs(change[f"moment_face_{face}_kip_in"]) > abs(shear) * arm:
                        self.assertAlmostEqual(grown / abs(shear * arm), 1.0, delta=0.1)

    def test_a_short_pulse_runs_and_exports(self):
        """The small pulse of the history storage tests: the run completes, the joints balance and the sample is written with
        the clear heights."""
        import Ground_Motion_Main as gm
        from Analysis import NTHA as ntha
        from Data_Generation import Hinge_Sample as hs
        from Data_Generation import Hinge_Sample_Export as export
        from Loads.Ground_Motion import GroundMotionRecord
        t = np.arange(120) * 0.01
        pulse = 1.2 * np.sin(4.0 * np.pi * t) * np.exp(-((t - 0.6) / 0.35) ** 2)
        with configured(NEW, NTHA_HINGE_HISTORY_STRIDE=1):
            _gravity, reference_modes, modes, _check, _tangent = gm.build_gravity_modal_state()
            design, _meta = export.design_from_domain("fixture", modes)
            members = hs.member_arrays_from_registry(hinges.hinge_registry())
            motion = GroundMotionRecord("PULSE", 0.01, pulse, units="g")
            results = ntha.run_ntha(motion, record_y=motion, modal_results=reference_modes, hinge_history_stride=1,
                                    rayleigh_coefficients=(0.48, 0.0051))
        self.assertEqual(len(results["hinge_history_time"]), len(pulse))
        self.assertGreater(np.max(np.abs(np.array(results["hinge_rotation_history"], float))), 1e-3)
        lengths = dict(zip(members["member_tag"].tolist(), members["member_length_in"].tolist()))
        for tag, (kind, k, i, _j) in MEMBERS.items():
            if kind == "column":
                self.assertAlmostEqual(lengths[tag], gf.STORY_H - hand_zone(k - 1, i, True) - hand_zone(k, i, True), places=9)
        self.assertEqual(len(design["member_tag"]), len(MEMBERS))

    def test_the_exports_name_the_calibration(self):
        from Data_Generation.Graph_Exporter import installed_deterioration_policy
        with configured(NEW):
            self.assertEqual(installed_deterioration_policy()["member_spring_calibration"], NEW)


if __name__ == "__main__":
    unittest.main()
