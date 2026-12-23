"""Checks of the cross-section layouts (seisframe_studio.sections), added 2026-12-22.

A layout must hold the bars of the design and no others, inside the hoop and behind the clear cover; bar rows must be the
saved ones where they exist; and what cannot be placed must be said in a note or an error, never guessed. One training
building is compared with its saved record (skipped where the record is not in the copy). Nothing is built or written
outside a temporary folder.

    python -X utf8 -B -m unittest discover -s tests -v        (from the SeisFrame Studio folder)
"""

import gzip
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from seisframe_studio import buildings, paths, sections       # noqa: E402
from seisframe_studio.surrogate import load_inventory_of      # noqa: E402

paths.use_surrogate()
from rc_hybrid_surrogate import hinge_sample as hs            # noqa: E402

DESIGN = "sfp1000b_case_0413_o0030"


def column(**changes):
    return {"b_in": 30, "h_in": 30, "bar_size": 10, "top_bars": 5, "bot_bars": 5, "side_bars": 3, "stirrup_bar_size": 4,
            "stirrup_legs": 5, "stirrup_spacing_in": 3, **changes}


def beam(**changes):
    return {"b_in": 20, "h_in": 30, "bar_size": 11, "top_bars": 3, "bot_bars": 3, "side_bars": 0, "stirrup_bar_size": 4,
            "stirrup_legs": 3, "stirrup_spacing_in": 3, **changes}


def rows(top, bottom, top_at=(4.5, 8.5), bottom_at=(3.0, 9.5)):
    return {"top": {"per_layer": list(top), "offsets_in": list(top_at[:len(top)])},
            "bottom": {"per_layer": list(bottom), "offsets_in": list(bottom_at[:len(bottom)])}}


class Layouts(unittest.TestCase):
    def check(self, layout, bars):
        self.assertEqual(len(layout["bars"]), bars)
        self.assertEqual(len({tuple(b) for b in layout["bars"]}), bars, "two bars at one place")
        hoop, r = layout["hoop"], layout["bar_d"] / 2.0
        for x, y in layout["bars"]:
            self.assertGreaterEqual(x - r, hoop["x0"] + hoop["d"] - 1e-6)
            self.assertLessEqual(x + r, hoop["x1"] - hoop["d"] + 1e-6)
            self.assertGreaterEqual(y - r, hoop["y0"] + hoop["d"] - 1e-6)
            self.assertLessEqual(y + r, hoop["y1"] - hoop["d"] + 1e-6)
            self.assertIn(round(layout["b"] - x, 6), {round(q[0], 6) for q in layout["bars"]}, "not symmetric about the depth")
        self.assertGreaterEqual(min(hoop["x0"], hoop["y0"], layout["b"] - hoop["x1"], layout["h"] - hoop["y1"]), 1.5 - 1e-6)

    def test_column(self):
        layout = sections.column(column())
        self.check(layout, 16)
        self.assertEqual([t["along"] for t in layout["ties"]], ["h"] * 3 + ["b"] * 3)      # five legs each way: two are the hoop's
        self.assertEqual(sorted(k["turn"] for k in layout["ties"][0]["hooks"]), [90, 135])
        self.assertNotEqual(layout["ties"][0]["hooks"], layout["ties"][1]["hooks"])        # the 90-degree ends alternate
        self.assertEqual(layout["notes"], [])

    def test_column_legs_that_do_not_fit_are_not_drawn(self):
        for legs in (7, 2):
            layout = sections.column(column(stirrup_legs_by_direction={"across_b_face": legs, "across_h_face": 5}))
            self.assertEqual(layout["ties"], [])
            self.assertEqual(len(layout["notes"]), 1)
            self.assertIn("Crossties are not drawn", layout["notes"][0])

    def test_beam_keeps_the_saved_rows(self):
        layout = sections.beam(beam(), rows((2, 1), (2, 1)), "saved", 9.0, ("right",))
        self.check(layout, 6)
        self.assertEqual({y for _, y in layout["bars"]}, {30 - 4.5, 30 - 8.5, 3.0, 9.5})
        self.assertEqual([t["holds"] for t in layout["ties"]], ["inner"])                   # only the second row has a middle bar
        self.assertIn("only bars of the second row", layout["notes"][0])
        self.assertEqual(layout["slab"], {"t": 9.0, "sides": ["right"]})

    def test_crosstie_without_a_bar_is_said(self):
        layout = sections.beam(beam(b_in=14, bar_size=8, top_bars=4, bot_bars=4), rows((2, 2), (2, 2)), "saved")
        self.check(layout, 8)
        self.assertEqual([t["holds"] for t in layout["ties"]], [None])
        self.assertIn("meets no bar", layout["notes"][0])

    def test_one_row_needs_no_note(self):
        layout = sections.beam(beam(), rows((3,), (3,)), "saved")
        self.assertEqual([t["holds"] for t in layout["ties"]], ["outer"])
        self.assertEqual(layout["notes"], [])

    def test_typed_beam_says_its_rows_are_by_rule(self):
        layout = sections.typed({"kind": "beam", "design": beam(b_in=16, top_bars=6, bot_bars=4, stirrup_legs=2), "columns": [column()], "slab_in": 8})
        self.assertEqual(layout["rows_from"], "rule")
        self.assertEqual([sum(layout["rows"][f]["per_layer"]) for f in ("top", "bottom")], [6, 4])

    def test_typed_nonsense_gives_a_reason(self):
        for change in ({"b_in": 2}, {"h_in": 1e9}, {"b_in": float("nan")}, {"top_bars": 500}, {"b_in": 5}, {"h_in": 6}, {"bar_size": None}):
            for kind, design in (("beam", beam(**change)), ("column", column(**change))):
                if kind == "column" and change in ({"b_in": 5}, {"h_in": 6}):
                    continue
                layout = sections.typed({"kind": kind, "design": design, "columns": [column()]})
                self.assertTrue(layout.get("error"), (kind, change))
        self.assertTrue(sections.typed({"kind": "beam"})["error"])


class Written(unittest.TestCase):
    def written(self, arrangement, thickness=8.0):
        model = types.ModuleType("Model")
        model.Member_Bar_Layers = types.SimpleNamespace(arrangement=arrangement)
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, {
                "Model": model, "Structure_Parameters": types.SimpleNamespace(SLAB_THICKNESS_IN=thickness)}):
            sections.write(folder)
            return json.loads((Path(folder) / sections.FILE).read_text(encoding="utf-8"))

    def test_rows_and_slab(self):
        value = self.written(lambda: {"_basis": "x", "s01_03__beam_x__edge": rows((2, 1), (2, 1))})
        self.assertEqual(value["rows"], {"s01_03__beam_x__edge": rows((2, 1), (2, 1))})
        self.assertEqual((value["slab_in"], value["reason"]), (8.0, None))

    def test_a_failure_does_not_lose_the_build(self):
        def fails():
            raise RuntimeError("no arrangement")
        value = self.written(fails)
        self.assertIsNone(value["rows"])
        self.assertIn("no arrangement", value["reason"])


class SavedBuilding(unittest.TestCase):
    """The drawings of a training building against its stored sample and its saved design record."""

    @classmethod
    def setUpClass(cls):
        entry = next(iter(load_inventory_of().samples(DESIGN)), None)
        if entry is None or not Path(entry["design_folder"]).exists():
            raise unittest.SkipTest(f"{DESIGN} is not in this copy")
        record = buildings.record_path(DESIGN)
        if record is None or not Path(record).exists():
            raise unittest.SkipTest(f"the record of {DESIGN} is not in this copy")
        cls.design = hs.load_design(Path(entry["design_folder"]))
        saved = sections.read_record(record)
        with gzip.open(record, "rt", encoding="utf-8") as stream:
            cls.record = json.load(stream)
        cls.built = sections.of_building(cls.design, buildings.library_tie_rows(DESIGN), saved["rows"], saved["slab_in"])

    def test_every_member_has_its_own_bars(self):
        a = self.design.arrays
        for k, n in enumerate(self.built["member_section"]):
            layout = self.built["sections"][n]["layout"]
            self.assertEqual((layout["b"], layout["h"]), (a["member_b_in"][k], a["member_h_in"][k]))
            self.assertEqual(len(layout["bars"]), a["member_top_bars"][k] + a["member_bot_bars"][k] + 2 * a["member_side_bars"][k])

    def test_beam_groups_and_rows_are_the_records(self):
        group = {m["member_tag"]: m["group_id"] for m in self.record["member_groups"]["members"]}
        seen = 0
        for tag, n in zip(self.design.arrays["member_tag"], self.built["member_section"]):
            section = self.built["sections"][n]
            if section["kind"] == "beam":
                self.assertEqual(section["key"], group[int(tag)])
                stored = self.record["bar_layers"]["groups"][section["key"]]
                for face in ("top", "bottom"):
                    self.assertEqual(section["layout"]["rows"][face], {k: stored[face][k] for k in ("per_layer", "offsets_in")})
                self.assertEqual(section["layout"]["rows_from"], "saved")
                seen += 1
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
