"""A ground story taller than the typical one, and the geometry population of the next dataset (decisions 2026-12-01).

The frame is the grouped fixture with a 252 in ground story under its 168 in stories: a ratio of 1.5, the largest the
decided ranges allow and the one at which z / STORY_H rounds the first floor to the wrong level. Expected values are
worked by hand from the fixture's own dimensions.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                     # noqa: E402
sys.path.insert(0, str(gf.RC_DIR / "Data_Generation"))

import openseespy.opensees as ops                                               # noqa: E402
import Geometry_Overrides as go                                                  # noqa: E402
import Geometry_Populations as populations                                       # noqa: E402
import Structure_Parameters as sp                                               # noqa: E402
from Analysis import NTHA as ntha                                                # noqa: E402
from Analysis.Gravity import run_gravity_analysis                                # noqa: E402
from Design import Design_Driver as driver                                       # noqa: E402
from Design import Group_Capacity as gc                                          # noqa: E402
from Design.Screening_Manifest import load_manifest                              # noqa: E402
from Design.SMRF_Coupled_Analysis import analyze_coupled_gravity                 # noqa: E402
from Design.SMRF_Demands import evaluate_drift_and_stability, reconstruct_drift_checks  # noqa: E402
from Design.SMRF_Elastic import build_design_model                               # noqa: E402
from Loads.Gravity_Loads import apply_gravity_loads                              # noqa: E402
from Loads.Seismic_ELF import apply_elf_loads                                    # noqa: E402
from Model import Member_Groups as mg                                            # noqa: E402
from Model import Member_Properties as mp                                        # noqa: E402
from Model.Build_Model import build_model, floor_master_node, node_tag           # noqa: E402
from Model.Deformation_Ownership import floor_index_of_node                      # noqa: E402
from Model.IMK_Calibration import column_grid_position                           # noqa: E402
from Model.IMK_Hinges import hinge_registry                                      # noqa: E402

GROUND = 252.0
CASE = {"case_id": "case_0001", "num_bay_x": 3, "num_bay_y": 4, "num_floor": 5, "story_height_ft": 12.0,
        "bay_x_width_ft": 20.0, "bay_y_width_ft": 24.0, "seismic_site": "sdc_d_high", "geometry_name": "t"}


def two_heights(**overrides):
    return gf.frame(GROUND_STORY_H=GROUND, **overrides)


def hand_height(k):
    return GROUND if k == 1 else gf.STORY_H


def hand_level(k):
    return sum(hand_height(n) for n in range(1, k + 1))


def extra_column_weight(k, i, j):
    """What the taller ground story adds to a ground column's weight."""
    design = gf.hand_design("column", k, i, j)
    return (GROUND - gf.STORY_H) * design.b_in * design.h_in * sp.CONCRETE_UNIT_WEIGHT_KCF / 1728.0 if k == 1 else 0.0


def extra_node_weight(k, i, j):
    """The same weight as the nodes receive it. The slab-aware ledger spreads a column's concrete with linear shape
    functions, so a column c wide on a line inside the plan gives c / 8L of its weight to each neighbouring line."""
    def line(n, last, share):
        inside = 0 < n < last
        return (1.0 - 2.0 * share if inside else 1.0) + share * sum(0 < m < last for m in (n - 1, n + 1))
    return (extra_column_weight(k, i, j) * line(i, gf.NX, gf.COLUMN.h_in / (8.0 * gf.BAY_X))
            * line(j, gf.NY, gf.COLUMN.b_in / (8.0 * gf.BAY_Y)))


class Heights(unittest.TestCase):
    def test_one_story_height_gives_the_same_numbers_as_before(self):
        for typical in (120.0, 150.0, 13.5 * 12):
            for ground in (None, typical):
                with gf.frame(STORY_H=typical, GROUND_STORY_H=ground):
                    self.assertFalse(sp.has_ground_story())
                    self.assertEqual(sp.ground_story_record(), {})
                    self.assertEqual(sp.building_height_in(), sp.NUM_FLOOR * typical)
                    self.assertEqual(sp.building_height_ft(), sp.NUM_FLOOR * typical / 12.0)
                    for k in range(sp.NUM_FLOOR + 1):
                        self.assertEqual(sp.floor_elevation_in(k), k * typical)
                        self.assertEqual(sp.story_height_in(k), typical)
                    for z in range(0, 700, 7):
                        self.assertEqual(sp.level_of_elevation(z), int(round(z / typical)))

    def test_two_heights(self):
        with two_heights():
            self.assertEqual([sp.story_height_in(k) for k in range(1, 5)], [252.0, 168.0, 168.0, 168.0])
            self.assertEqual([sp.floor_elevation_in(k) for k in range(5)], [0.0, 252.0, 420.0, 588.0, 756.0])
            self.assertEqual(sp.building_height_ft(), 63.0)
            for k in range(5):
                for off in (-1e-6, 0.0, 1e-6):
                    self.assertEqual(sp.level_of_elevation(hand_level(k) + off), k)
            self.assertNotEqual(int(round(252.0 / 168.0)), 1)               # why the floor is not read from z / STORY_H
            block = {"num_floor": 4, "story_h_in": 168.0}
            self.assertEqual(sp.recorded_story_heights_in(block), 168.0)
            self.assertEqual(sp.recorded_building_height_in(block), 672.0)
            block.update(sp.ground_story_record())
            self.assertEqual(sp.recorded_story_heights_in(block), [252.0, 168.0, 168.0, 168.0])
            self.assertEqual(sp.recorded_building_height_in(block), 756.0)


class Overrides(unittest.TestCase):
    def test_a_ground_story_does_not_stay_for_the_next_building(self):
        with gf.frame():
            go.apply_geometry_overrides(go.overrides_of_case({**CASE, "ground_story_height_ft": 17.5}), emit=False)
            self.assertEqual((sp.STORY_H, sp.GROUND_STORY_H), (144.0, 210.0))
            self.assertEqual(go.current_geometry_summary()["total_height_in"], 210.0 + 4 * 144.0)
            go.apply_geometry_overrides(go.overrides_of_case(CASE), emit=False)
            self.assertIsNone(sp.GROUND_STORY_H)
            self.assertNotIn("ground_story_h_in", go.current_geometry_summary())

    def test_an_equal_ground_story_is_the_same_building(self):
        with gf.frame():
            go.apply_geometry_overrides(go.overrides_of_case(CASE), emit=False)
            plain = driver.design_request_identity()["sha256"]
            go.apply_geometry_overrides(go.overrides_of_case({**CASE, "ground_story_height_ft": 12.0}), emit=False)
            self.assertEqual(driver.design_request_identity()["sha256"], plain)
            go.apply_geometry_overrides({"STORY_H": 144.0, "GROUND_STORY_H": 144.0}, emit=False)
            self.assertIsNone(sp.GROUND_STORY_H)

    def test_the_command_line_carries_the_ground_story(self):
        parser = argparse.ArgumentParser()
        go.add_geometry_arguments(parser)
        args = parser.parse_args(["--story-h", "150", "--ground-story-h", "222"])
        self.assertEqual(go.geometry_overrides_from_args(args), {"STORY_H": 150.0, "GROUND_STORY_H": 222.0})
        self.assertEqual(vars(parser.parse_args(go.geometry_cli_args_for_command(args))), vars(args))

    def test_a_ground_story_below_the_typical_one_is_refused(self):
        with gf.frame():
            for bad in (143.0, float("nan"), float("inf"), -1.0):
                with self.assertRaises(ValueError):
                    go.apply_geometry_overrides({"STORY_H": 144.0, "GROUND_STORY_H": bad}, emit=False)


class Frame(unittest.TestCase):
    """Both frames as OpenSees holds them."""

    def base_axial(self):
        """The vertical load at the foot of the ground columns (the hinge model's base ties hide the node reactions)."""
        return sum(ops.eleResponse(tag, "localForce")[0] for tag, kind, k, _i, _j in gf.hand_members() if (kind, k) == ("column", 1))

    def test_coordinates_masses_reactions_and_elf_heights(self):
        for builder in (build_design_model, build_model):
            with gf.frame():                                   # the same frame with one story height
                mg.install(gf.changed_state())
                builder()
                plain = {node_tag(k, i, j): ops.nodeMass(node_tag(k, i, j), 1) for k in range(1, gf.NZ + 1)
                         for j in range(gf.NY + 1) for i in range(gf.NX + 1)}
                apply_gravity_loads()
                run_gravity_analysis()
                plain_axial = self.base_axial()
                self.assertGreater(plain_axial, 1000.0)
            with self.subTest(builder.__name__), two_heights():
                mg.install(gf.changed_state())
                builder()
                added = 0.0
                for k in range(gf.NZ + 1):
                    for j in range(gf.NY + 1):
                        for i in range(gf.NX + 1):
                            tag = node_tag(k, i, j)
                            self.assertEqual(ops.nodeCoord(tag), [i * gf.BAY_X, j * gf.BAY_Y, hand_level(k)])
                            if k:
                                mass = plain[tag] + extra_node_weight(k, i, j) / sp.G
                                self.assertAlmostEqual(ops.nodeMass(tag, 1), mass, delta=1e-9 * mass)
                                added += extra_column_weight(k, i, j)
                    if k:
                        self.assertEqual(ops.nodeCoord(floor_master_node(k))[2], hand_level(k))
                self.assertGreater(added, 30.0)
                apply_gravity_loads()
                run_gravity_analysis()
                self.assertAlmostEqual(self.base_axial(), plain_axial + added, delta=1e-7 * plain_axial)
                elf = apply_elf_loads("x", model_period_sec=0.8)
                self.assertEqual(elf["story_heights_ft"], [21.0, 35.0, 49.0, 63.0])

    def test_hinges_use_the_length_and_floor_of_their_own_story(self):
        with two_heights():
            mg.install(gf.changed_state())
            build_model()
            registry, factor = hinge_registry(), sp.IMK_HINGE_STIFFNESS_FACTOR
            for tag, kind, k, i, j in gf.hand_members():
                entry = registry[tag]
                self.assertEqual((entry["story_or_floor"], entry["grid_i"], entry["grid_j"]), (k, i, j))
                if kind == "column":
                    _a, e, _g, _j, iy, _iz = gf.hand_elastic_properties(kind, k, i, j)
                    stiffness = factor * 6.0 * e * iy / hand_height(k)
                    self.assertAlmostEqual(entry["ke_y_kip_in_per_rad"], stiffness, delta=1e-10 * stiffness)

    def test_a_column_is_found_from_its_lower_node(self):
        with two_heights():
            mg.install(gf.uniform_state())
            build_design_model()
            for k in range(1, gf.NZ + 1):
                self.assertEqual(column_grid_position(node_tag(k - 1, 1, 2)), (k, 1, 2))
                self.assertEqual(floor_index_of_node(node_tag(k, 1, 2)), k)

    def test_story_drift_divides_by_the_height_of_its_story(self):
        moved = {floor_master_node(k): 0.42 * k for k in range(1, gf.NZ + 1)}
        with two_heights(), mock.patch.object(ntha, "ops", SimpleNamespace(nodeDisp=lambda node, dof: moved[node])):
            drift_x, drift_y = ntha._current_story_drifts()
        for k in range(1, gf.NZ + 1):
            self.assertAlmostEqual(drift_x[k - 1], 0.42 / hand_height(k), places=12)
            self.assertAlmostEqual(drift_y[k - 1], 0.42 / hand_height(k), places=12)

    def test_the_weight_ledger_carries_the_ground_columns(self):
        with gf.frame():
            mg.install(gf.changed_state())
            plain = [mp.floor_seismic_weight_kip(k) for k in range(1, gf.NZ + 1)]
        with two_heights():
            mg.install(gf.changed_state())
            tall = [mp.floor_seismic_weight_kip(k) for k in range(1, gf.NZ + 1)]
        added = sum(extra_column_weight(1, i, j) for j in range(gf.NY + 1) for i in range(gf.NX + 1))
        self.assertAlmostEqual(tall[0] - plain[0], added, places=8)
        self.assertEqual(tall[1:], plain[1:])


class Capacity(unittest.TestCase):
    def test_clear_height_of_the_ground_column(self):
        with two_heights():
            state = mg.install(gf.uniform_state())
            clear = {m.story_or_floor: gc.column_clear_heights(m) for m in state.members() if m.is_column}
        self.assertEqual(clear[1]["physical"], 252.0 - 14.0)
        self.assertEqual(clear[1]["face"], 252.0 - 28.0)
        self.assertEqual(clear[2], {"face": 140.0, "physical": 140.0})
        with two_heights():
            state = mg.install(gf.uniform_state())
            own = {m.story_or_floor: mp.column_clear_height_in(m) for m in state.members() if m.is_column}
        self.assertEqual(own, {1: 252.0 - 28.0, 2: 140.0, 3: 140.0, 4: 140.0})

    def test_first_floor_joints_are_their_own_type_inside_a_three_story_band(self):
        from Design.Grouped_Record import seed_from_sections
        mixed = {}
        for ground in (None, GROUND):
            with gf.frame(GROUND_STORY_H=ground):
                state, _ = seed_from_sections((26, 26, 6), (16, 30, 5), policy_id="system_three_story_v1")
                mg.install(state)
                levels = {}
                for joint in gc.joint_inventory(state)["joints"]:
                    levels.setdefault(joint["type_id"], set()).add(joint["level"])
                mixed[ground] = any(1 in found and len(found) > 1 for found in levels.values())
        self.assertEqual(mixed, {None: True, GROUND: False})

    def shears(self, ground):
        """Column shear of every joint, X direction, with the same beam strengths everywhere."""
        with gf.frame(GROUND_STORY_H=ground):
            state = mg.install(gf.uniform_state())
            strength = {"tension_steel_hogging_in2": 4.0, "tension_steel_sagging_in2": 3.0, "mpr_negative_kip_in": 9000.0,
                        "mpr_positive_kip_in": 7000.0}
            strengths = {m.member_tag: strength for m in state.members() if not m.is_column}
            inventory = gc.joint_inventory(state)
            found = {(e["level"], e["grid_i"], e["grid_j"]): gc.joint_shear(e, "x", strengths, None, {})["column_shear_kip"]
                     for e in inventory["joints"]}
            return found, {kind["type_id"]: {int(joint["level"]) for joint in inventory["joints"]
                                             if joint["type_id"] == kind["type_id"]} for kind in inventory["types"].values()}

    def test_joint_shear_uses_the_mean_height_of_the_columns_at_the_joint(self):
        plain, _ = self.shears(None)
        tall, types = self.shears(GROUND)
        self.assertAlmostEqual(tall[(1, 1, 1)], 16000.0 / 210.0, places=9)             # half of 252 + 168
        self.assertAlmostEqual(tall[(2, 1, 1)], 16000.0 / 168.0, places=9)
        self.assertAlmostEqual(tall[(4, 1, 1)], 2.0 * 16000.0 / 168.0, places=9)       # one column at the roof
        for key, value in plain.items():
            self.assertAlmostEqual(tall[key], value * (168.0 / 210.0 if key[0] == 1 else 1.0), places=9)
        self.assertTrue(all(levels == {1} or 1 not in levels for levels in types.values()), types)


class Records(unittest.TestCase):
    def test_a_ground_story_on_one_side_only_is_another_building(self):
        with gf.frame():
            plain, identity = driver._frame_geometry(), driver.design_request_identity()
            self.assertNotIn("ground_story_h_in", plain)
            self.assertNotIn("GROUND_STORY_H", identity["inputs"])
        with two_heights():
            tall, other = driver._frame_geometry(), driver.design_request_identity()
            self.assertEqual((tall["story_h_in"], tall["ground_story_h_in"]), (168.0, 252.0))
            self.assertEqual(other["inputs"]["GROUND_STORY_H"], 252.0)
            self.assertNotEqual(other["sha256"], identity["sha256"])
            self.assertFalse(driver.geometry_disagrees(tall))
            self.assertTrue(driver.geometry_disagrees(plain))
        with gf.frame():
            self.assertFalse(driver.geometry_disagrees(plain))
            self.assertTrue(driver.geometry_disagrees(tall))

    def test_saved_drift_rows_are_rebuilt_on_the_height_of_each_story(self):
        nodes, heights = [f"{i},{j}" for j in range(2) for i in range(3)], [252.0, 168.0]
        checks, rows = [], []
        for axis in ("x", "y"):
            stories = [{"id": f"{k}/Q{axis}", "height_in": heights[k - 1], "node_deltas_in": {n: {"x": .2, "y": .2} for n in nodes},
                        "expected_node_ids": nodes, "directions": [axis], "story_shear_kip": {axis: 100.0 * (3 - k)},
                        "gravity_above_kip": 800.0 * (3 - k)} for k in (1, 2)]
            result = evaluate_drift_and_stability(stories, importance_factor=1.0, risk_category="II", drift_limit_ratio=0.02,
                                                  redundancy_factor=1.3, seismic_design_category="D", second_order_included=True)
            checks += result["checks"]
            rows += result["stories"]
        screen = {"checks": checks, "stories": rows,
                  "assumptions": {"cd": 5.5, "rho_for_drift_load": 1.0, "rho_for_limit": 1.3, "risk_category": "II",
                                  "importance_factor": 1.0, "base_drift_limit_ratio": 0.02,
                                  "effective_drift_limit_ratio": 0.02 / 1.3, "limit_seismic_design_category": "D"}}

        def drift_rows(story_heights):
            result = reconstruct_drift_checks(screen, 2, story_heights, 2, 1)
            return {c["location"]: (c["status"], c.get("demand")) for c in result["checks"] if c["id"] == "demands.story_drift"}, result

        rebuilt, result = drift_rows(heights)
        self.assertEqual(result["integrity"]["status"], "pass")
        for location, (status, demand) in rebuilt.items():
            self.assertEqual(status, "pass", location)
            self.assertAlmostEqual(demand, 0.2 * 5.5 / heights[int(location.split(":")[1][0]) - 1], places=12)
        # A row saved on another height is not checked at all, so it can never pass.
        self.assertEqual({l: s for l, (s, _d) in drift_rows(168.0)[0].items()},
                         {"story:1/Qx/x": "not_evaluated", "story:1/Qy/y": "not_evaluated",
                          "story:2/Qx/x": "pass", "story:2/Qy/y": "pass"})
        for wrong in (heights[::-1], [252.0]):
            self.assertEqual({s for s, _d in drift_rows(wrong)[0].values()}, {"not_evaluated"})


class SavedDesigns(unittest.TestCase):
    """A saved two-height building is installed and checked as itself, never as the building with one story height."""

    def test_the_request_and_the_record_must_name_the_same_ground_story(self):
        from Design.Config import DesignConfig
        from Design.Verification_Integrity import expected_identity, validate_record
        before = dict(vars(sp))
        with gf.frame():
            cfg = DesignConfig.from_structure_parameters()
            tall = expected_identity({**CASE, "ground_story_height_ft": 17.5}, cfg)
            self.assertEqual((tall["inputs"]["GROUND_STORY_H"], sp.GROUND_STORY_H), (210.0, None))
            self.assertNotEqual(tall["sha256"], expected_identity(CASE, cfg)["sha256"])
        self.assertEqual(sp.GROUND_STORY_H, before["GROUND_STORY_H"])
        with two_heights():
            identity = driver.design_request_identity()
            record = {"request_identity": identity, "schema_version": identity["schema"], "geometry": driver._frame_geometry()}
        validate_record(record, identity)
        del record["geometry"]["ground_story_h_in"]
        with self.assertRaisesRegex(ValueError, "ground_story_h_in"):
            validate_record(record, identity)

    def test_a_saved_record_installs_its_ground_story(self):
        from Analysis.Fixed_Design_Diagnostics import install_record
        with gf.frame(), mock.patch("Design.Grouped_Record.apply_record"):
            for ground in (GROUND, None):
                sp.apply_seismic_site("sdc_d_high")
                block = {"num_bay_x": 2, "num_bay_y": 3, "num_floor": 4, "bay_x_in": 240.0, "bay_y_in": 216.0, "story_h_in": 168.0,
                         **({} if ground is None else {"ground_story_h_in": ground})}
                install_record({"geometry": block, "seismic": {"site_label": "sdc_d_high", "sds": sp.ASCE_SDS, "sd1": sp.ASCE_SD1,
                                                               "s1": sp.ASCE_S1, "r": sp.ASCE_R}}, "t")
                self.assertEqual(sp.GROUND_STORY_H, ground)

    def test_diaphragm_inputs_and_evidence_scopes_name_it(self):
        from Design.Config import DesignConfig
        from Design.Design_Evidence_Profile import Profile
        from Design.SMRF_Diaphragm import _input_consistency_problems
        with two_heights():
            tall = driver._frame_geometry()
            plain = {k: v for k, v in tall.items() if k != "ground_story_h_in"}
            self.assertNotIn("geometry.ground_story_h_in", _input_consistency_problems({"geometry": tall}, {"geometry": tall}))
            self.assertIn("geometry.ground_story_h_in", _input_consistency_problems({"geometry": tall}, {"geometry": plain}))
            cfg = DesignConfig.from_structure_parameters()
            blocks = {"materials": {"slab_fy_ksi": 0, "concrete_unit_weight_kcf": 0},
                      "loads": {"floor_live_load_ksf": 0, "superimposed_dead_load_ksf": 0},
                      "slab_policy": dict.fromkeys(("minimum_thickness_in", "maximum_thickness_in", "thickness_increment_in",
                                                    "live_load_patterning", "transfer_mesh_per_bay"), 0)}
            for declared, differs in ((tall, False), (plain, True)):
                scope = {"case_id": "c", "case_sha256": "s", "profile": "p", "geometry": declared, **blocks}
                found = Profile.scope_problems(SimpleNamespace(data={"scope": scope}), {"case_id": "c"}, "s", "p", cfg)
                self.assertEqual(any("scope.geometry" in text for text in found), differs, found)

    def test_exported_samples_carry_the_real_elevations(self):
        import Ground_Motion_Main as gm
        from Data_Generation import Hinge_Sample_Export as export
        from Data_Generation.Calibrate_Intensity import fit_period_ratio
        from Model import IMK_Materials as materials, IMK_Spring_Mapping as mapping
        settings = {"IMK_ENERGY_MAPPING_MODE": materials.CANONICAL_BASELINE_VERSION, "IMK_MEMBER_SPRING_CALIBRATION": mapping.FROZEN_V2}
        with two_heights(**settings):
            mg.install(gf.changed_state())
            _gravity, _reference, modes, _check, _tangent = gm.build_gravity_modal_state()
            design, meta = export.design_from_domain("fixture", modes)
        self.assertEqual(design["floor_elevation_in"].tolist(), [252.0, 420.0, 588.0, 756.0])
        lengths = {int(tag): float(length) for tag, length in zip(design["member_tag"], design["member_length_in"])}
        for tag, kind, k, _i, _j in gf.hand_members():
            if kind == "column":
                self.assertEqual(lengths[tag], hand_height(k))
        self.assertIn(("GROUND_STORY_H", 252.0), [item for value in meta.values() if isinstance(value, dict) for item in value.items()])
        item = {"num_floor": 4, "story_h_in": 168.0, "ground_story_h_in": 252.0, "period_sec": 0.016 * 63.0 ** 0.9 * 1.25}
        self.assertAlmostEqual(fit_period_ratio([item])[0], 1.25, places=12)


class CoupledFloors(unittest.TestCase):
    SLAB = {"thickness_in": 5., "concrete_fc_ksi": 4., "concrete_unit_weight_kcf": .15, "superimposed_dead_load_ksf": .05}
    GEOMETRY = {"num_bay_x": 1, "num_bay_y": 1, "num_floor": 2, "bay_x_in": 240., "bay_y_in": 200., "story_h_in": 144.,
                "ground_story_h_in": 216.}
    SECTIONS = {"b_beam_in": 12., "h_beam_in": 18., "fc_beam_ksi": 4., "b_col_in": 18., "h_col_in": 18., "fc_col_ksi": 5.}
    DEAD = {"id": "D", "dead_factor": 1., "live_factor": 0., "live_load_ksf": .05, "live_pattern": "none"}

    def analyze(self, geometry=None, **kwargs):
        self.addCleanup(ops.wipe)
        return analyze_coupled_gravity(self.SLAB, geometry or self.GEOMETRY, self.SECTIONS, [self.DEAD] * 2, **kwargs)

    def test_column_shortening_and_weight_follow_each_story(self):
        result = self.analyze(include_member_weight=False)
        load, stiffness = .1125 * 240 * 200 / 144, 18. * 18. * 57. * math.sqrt(5000.)
        first = -2. * load / 4 * 216. / stiffness
        for floor, expected in zip(result["floors"], (first, first - load / 4 * 144. / stiffness)):
            for joint in floor["column_joint_displacements"]:
                self.assertAlmostEqual(joint["displacement_rotation"][2], expected, places=10)
        weighed = self.analyze()
        gamma = .15 / 1728
        column = 4. * (18 * 18 * (216 - 5) + 99 * 5 + 18 * 18 * (144 - 5) + 99 * 5) * gamma
        self.assertAlmostEqual(weighed["weight_ledger"]["column_weight_kip"], column)
        self.assertAlmostEqual(weighed["equilibrium"]["base_force_kip"][2], sum(weighed["weight_ledger"].values()), places=8)

    def test_an_equal_ground_story_gives_the_same_result(self):
        plain = {k: v for k, v in self.GEOMETRY.items() if k != "ground_story_h_in"}
        one, same = self.analyze(plain), self.analyze({**plain, "ground_story_h_in": 144.})
        self.assertEqual(one["floors"], same["floors"])
        self.assertEqual(one["weight_ledger"], same["weight_ledger"])


class Guards(unittest.TestCase):
    def test_code_with_one_story_height_refuses_a_second(self):
        from Design.SMRF_Coupled_Floor_Design import installed_definition
        with two_heights():
            for call in (lambda: sp.col_self_weight_kip_per_in(0, 0), sp.uniform_member_volume_ledger, driver.design_structure):
                with self.assertRaisesRegex(ValueError, "one story height"):
                    call()
            with self.assertRaisesRegex(ValueError, "one story height"):
                installed_definition(mg.install(gf.uniform_state()))


class SingleBuilding(unittest.TestCase):
    """Main.py compares the building with the population it is asked about, and names it."""
    ARGS = ("--bays-x", "4", "--bays-y", "3", "--floors", "12", "--story-height-ft", "13", "--bay-x-ft", "24", "--bay-y-ft", "25",
            "--site", "sdc_c")

    def test_the_notes_follow_the_named_population(self):
        import Main

        def notes(*extra, population=populations.NEXT_DATASET):
            return Main.population_notes(Main.build_case(Main.build_parser().parse_args([*self.ARGS, *extra])), population)

        self.assertEqual(notes("--ground-story-height-ft", "19.5"), [])                 # 162.5 ft over 75 ft
        self.assertEqual(notes(), [])                                                   # not given: 13 ft like the others
        self.assertEqual(len(notes("--ground-story-height-ft", "20")), 1)               # more than 1.5 x 13 ft
        five = ("--floors", "5")
        self.assertEqual(notes(*five, population=None), [])
        self.assertEqual(notes(*five, "--ground-story-height-ft", "13", population=None), [])       # the same building
        self.assertEqual(len(notes(*five, "--ground-story-height-ft", "15", population=None)), 1)

    def test_the_plan_names_the_population_and_an_unknown_name_stops(self):
        def plan(name):
            return subprocess.run([sys.executable, "-X", "utf8", "-B", str(gf.RC_DIR / "Main.py"), *self.ARGS, "--plan-only",
                                   "--ground-story-height-ft", "19.5", "--population", name],
                                  capture_output=True, text=True, encoding="utf-8")

        done = plan(populations.NEXT_DATASET)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("member of the population next_dataset_geometry_v1", done.stdout)
        self.assertIn("height 162.5 ft", done.stdout)
        done = plan("unknown")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Unknown geometry population 'unknown'", done.stderr)
        self.assertNotIn("Traceback", done.stderr)


class NextPopulation(unittest.TestCase):
    P = populations.population_named(populations.NEXT_DATASET)

    def test_the_decided_ranges(self):
        r = self.P.ranges
        self.assertEqual((r["num_bay_x"], r["num_bay_y"], r["num_floor"]), ((3, 4, 5, 6), (3, 4, 5, 6), tuple(range(3, 16))))
        self.assertEqual(r["story_height_ft"], (11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0))
        self.assertEqual((r["bay_x_width_ft"][0], r["bay_x_width_ft"][-1], len(r["bay_x_width_ft"])), (18.0, 30.0, 25))
        self.assertEqual(self.P.max_height_to_width_ratio, 2.5)
        tops = {typical: self.P.ground_story_levels(typical)[-1] for typical in r["story_height_ft"]}
        self.assertEqual(tops, {11.0: 16.5, 11.5: 17.0, 12.0: 18.0, 12.5: 18.5, 13.0: 19.5, 13.5: 20.0, 14.0: 20.0})
        for typical, top in tops.items():
            levels = self.P.ground_story_levels(typical)
            self.assertEqual(levels[0], typical)
            self.assertLessEqual(top, min(1.5 * typical, 20.0))
            self.assertGreater(top + 0.5, min(1.5 * typical, 20.0))

    def test_membership(self):
        case = {**CASE, "ground_story_height_ft": 18.0}
        self.assertTrue(self.P.admissible(case))
        self.assertFalse(self.P.admissible(CASE))                                      # the ground story is always stated
        for change in ({"ground_story_height_ft": 18.5}, {"ground_story_height_ft": 11.5}, {"ground_story_height_ft": 12.25},
                       {"story_height_ft": 14.5}, {"num_floor": 16}, {"num_bay_x": 7}):
            self.assertFalse(self.P.admissible({**case, **change}), change)
        slender = {**case, "num_floor": 11, "bay_x_width_ft": 22.0, "bay_y_width_ft": 18.0}
        self.assertAlmostEqual(self.P.height_to_width_ratio(slender), (18 + 10 * 12) / 66)
        self.assertTrue(self.P.admissible(slender))
        self.assertFalse(self.P.admissible({**slender, "num_floor": 14}))
        default = populations.default_population()
        self.assertTrue(default.admissible(CASE))
        self.assertFalse(default.admissible(case))
        with self.assertRaises(ValueError):
            populations.population_named("unknown")

    def test_a_plan_is_drawn_read_back_and_installed(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "plan"
            done = subprocess.run([sys.executable, "-X", "utf8", "-B", str(gf.RC_DIR / "tools" / "build_lhs_pilot.py"), "--count", "60",
                                   "--seed", "7", "--shards", "2", "--name", "t", "--out", str(out), "--population",
                                   populations.NEXT_DATASET], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            path = out / "screening_plan.json"
            launch, manifest = load_manifest(path), json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(launch["population_basis"], self.P.basis)
            self.assertTrue(all(self.P.admissible(case) for case in launch["cases"]))
            self.assertGreater(max(case["num_floor"] for case in launch["cases"]), 9)
            from Design.Verify_Designs import configure_case
            with gf.frame():
                for case in launch["cases"][:20]:
                    configure_case(case)
                    self.assertEqual(sp.building_height_ft(), self.P.height_ft(case))
                    self.assertEqual(sp.has_ground_story(), case["ground_story_height_ft"] != case["story_height_ft"])
            for change in ("unknown", None):                             # another name, or none: not a plan of this population
                edited = json.loads(json.dumps(manifest))
                edited["design_basis"].update({"population": change} if change else {})
                if change is None:
                    del edited["design_basis"]["population"]
                path.write_text(json.dumps(edited), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_manifest(path)


if __name__ == "__main__":
    unittest.main()
