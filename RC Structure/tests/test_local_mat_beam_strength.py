"""Bar-resolved conventional slab strength, without a frame analysis."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf
from test_group_composite_strength import slab_layout
import Structure_Parameters as sp
from Design import ACI_Edition as aci, Group_Capacity as cap, Group_Checks as checks
from Design import SMRF_Beam_Axial as axial, SMRF_Conventional_Detail as detail
from Design import SMRF_Joint_Mat_Physical as mats
from Model import Member_Groups as mg, Member_Properties as mp, Member_Bar_Layers as layers


class LocalMatBeamStrength(unittest.TestCase):
    def setUp(self):
        self.enterContext(gf.frame(BEAM_BAR_STACKING="x_over_y", DETAIL_BASIS=detail.BASIS))
        self.enterContext(aci.use("318-25"))
        self.state = mg.install(gf.uniform_state())
        self.layout = slab_layout(4, 12.)
        self.layout["placement_policy"] = aci.LOCAL_PLACEMENT
        for layer in self.layout["layers"].values():
            layer.update(minimum_clear_spacing_in=1., bar_diameter_in=.5)
        sp.SLAB_REINFORCEMENT = {"layout": self.layout, "inputs": {"slab": {"fc_ksi": 4., "fy_ksi": 60.}}}
        self.edge = mg.beam_at("beam_x", 1, 0, 0)
        self.inside = mg.beam_at("beam_x", 1, 0, 1)
        self.placement = mats.global_mat_placement(self.state)
        self.assertEqual(self.placement["status"], "pass")

    def test_same_bar_ids_in_strength_demand_and_support_hook_check(self):
        result = mp.beam_strengths(self.edge)
        family = result["family"]
        inventory = family["slab_physical_inventory"]
        ids = {b["id"] for b in inventory["bars"]}
        self.assertTrue(any(b["supplemental"] for b in inventory["bars"]))
        self.assertEqual(len(ids), len(inventory["bars"]))
        self.assertAlmostEqual(family["slab_steel_in_flange_in2"], len(ids) * sp.rebar_area(4))
        for datum in ("support_face", "joint_face"):
            hooks = result["basis"]["exterior_anchorage_by_end"]["i"][datum]["local_hooks"]
            self.assertEqual(hooks["status"], "pass")
            self.assertEqual(ids, {b["id"] for b in hooks["bars"]})
        steel = cap.beam_probable_strengths(self.edge)["tension_steel_hogging_in2"]
        self.assertAlmostEqual(steel, self.edge.design.top_bars * self.edge.design.bar_area_in2 +
                               len(ids) * sp.rebar_area(4))
        sections = axial.installed_member_sections(self.edge, layers.member_rows(self.edge))
        self.assertAlmostEqual(sum(sections["i"].layers[:, 1]),
                               steel + self.edge.design.bot_bars * self.edge.design.bar_area_in2)

    def test_removed_edge_run_changes_only_the_affected_flange(self):
        before = [cap.beam_probable_strengths(member) for member in (self.edge, self.inside)]
        copy = deepcopy(self.placement)
        mat = copy["floors"]["1"]["layers"]["x_bottom"]
        # A perturbation of physical positions alone, without changing nominal spacing.
        idx = min(mat["supplemental_indices"])
        mat["global_transverse_coordinates_in"].pop(idx)
        mat["supplemental_indices"] = [i - 1 for i in mat["supplemental_indices"] if i > idx]
        with patch.object(mats, "global_mat_placement", return_value=copy):
            after = [cap.beam_probable_strengths(member) for member in (self.edge, self.inside)]
        self.assertEqual(before[1], after[1])
        self.assertAlmostEqual(before[0]["tension_steel_hogging_in2"] - after[0]["tension_steel_hogging_in2"],
                               sp.rebar_area(4))
        for key in ("mn_negative_kip_in", "mpr_negative_kip_in"):
            self.assertGreater(before[0][key], after[0][key])

    def test_physical_locations_are_distinct(self):
        inventory = cap.joint_inventory(self.state)
        self.assertEqual(len(inventory["types"]), len(inventory["joints"]))
        other = mg.beam_at("beam_x", 1, 0, gf.NY)
        self.assertEqual(other.group_id, self.edge.group_id)
        self.assertNotEqual(checks.beam_section_context(other), checks.beam_section_context(self.edge))

    def test_unknown_placement_loses_credit_in_sizing_and_axial_sections(self):
        with patch.object(mats, "global_mat_placement", return_value={"status": "not_evaluated"}):
            rows = layers.member_rows(self.edge)
            raw = mp.beam_strengths(self.edge)["family"]
            value = checks.resolved_beam_flexural_strengths(self.edge, rows)
            nm = axial.installed_member_sections(self.edge, rows)
        self.assertIn("numerical_fallback", raw["slab_physical_inventory"])
        for location in ("i", "j", "span"):
            self.assertEqual(value["nominal_sections"][location]["negative"],
                             raw["undeveloped"]["negative"]["mn_kip_in"])
            d = self.edge.design
            self.assertAlmostEqual(sum(nm[location].layers[:, 1]), (d.top_bars + d.bot_bars) * d.bar_area_in2)

    def test_conventional_legacy_pitch_does_not_call_placement(self):
        self.layout.pop("placement_policy")
        with patch.object(mats, "global_mat_placement", side_effect=AssertionError("unexpected local mode")):
            raw = mp.beam_strengths(self.edge)["family"]
        self.assertIsNone(raw["slab_physical_inventory"])
        self.assertAlmostEqual(raw["slab_steel_in_flange_in2"], 2*sp.rebar_area(4)*raw["effective_flange_width_in"]/12.)


if __name__ == "__main__":
    unittest.main()
