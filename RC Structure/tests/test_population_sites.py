"""The population of the next dataset on its decided hazard sites (2026-12-01): Category D low, D high and E in equal shares.

Covers the site list of every named population, the plan drawn from it and read back, the refusals, the category of each
site and its base shear. The regularity limits of Category E are covered by test_grouped_review_repairs.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                              # noqa: E402
import Structure_Parameters as sp                                                         # noqa: E402
from Design.Screening_Manifest import load_manifest                                       # noqa: E402
from Design.SMRF_Demands import seismic_design_category                                   # noqa: E402
from Design.Verify_Designs import configure_case                                          # noqa: E402
from Loads.Seismic_ELF import elf_story_forces                                            # noqa: E402

sys.path.insert(0, str(gf.RC_DIR / "Data_Generation"))
import Generate_Parameterized_Dataset as generation                                       # noqa: E402
import Geometry_Populations as populations                                                # noqa: E402

SITES = ("sdc_d_low", "sdc_d_high", "sdc_e")
CASE = {"case_id": "case_0001", "num_bay_x": 4, "num_bay_y": 4, "num_floor": 8, "story_height_ft": 12.0, "ground_story_height_ft": 16.0,
        "bay_x_width_ft": 24.0, "bay_y_width_ft": 24.0, "geometry_name": "t"}


def draw(folder, population, count):
    """The plan folder that build_lhs_pilot writes for ``count`` buildings of ``population``."""
    out = Path(folder) / f"plan_{population}"
    done = subprocess.run([sys.executable, "-X", "utf8", "-B", str(gf.RC_DIR / "tools" / "build_lhs_pilot.py"), "--count", str(count),
                           "--seed", "11", "--shards", "2", "--name", "t", "--out", str(out), "--population", population],
                          capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr)
    return out


class Sites(unittest.TestCase):
    P = populations.population_named(populations.NEXT_DATASET_SITES)

    def test_the_decided_sites_and_their_categories(self):
        self.assertEqual(self.P.seismic_sites, SITES)
        found = {}
        for label in SITES:
            _, sds, sd1, s1 = sp.seismic_site_by_label(label)
            found[label] = (sds, sd1, seismic_design_category(sds, sd1, s1, sp.ASCE_RISK_CATEGORY))
        self.assertEqual(found, {"sdc_d_low": (0.75, 0.38, "D"), "sdc_d_high": (1.0, 0.6, "D"), "sdc_e": (1.25, 0.75, "E")})

    def test_only_the_sites_differ_from_the_geometry_population(self):
        geometry = populations.population_named(populations.NEXT_DATASET)
        for name in ("ranges", "max_height_to_width_ratio", "cap_decision", "ground_story_max_ratio", "ground_story_max_ft"):
            self.assertEqual(getattr(self.P, name), getattr(geometry, name), name)
        self.assertNotEqual(self.P.basis, geometry.basis)

    def test_the_other_populations_keep_their_sites_and_their_manifest_block(self):
        for name in (populations.DEFAULT_POPULATION, populations.NEXT_DATASET):
            self.assertEqual(populations.population_named(name).seismic_sites, ("sdc_c", "sdc_d_low", "sdc_d_high"))
        self.assertEqual(generation.SEISMIC_SITES, ("sdc_c", "sdc_d_low", "sdc_d_high"))
        self.assertEqual(populations.default_population().manifest_block(), {})
        self.assertEqual(populations.population_named(populations.NEXT_DATASET).manifest_block(), {
            "population": "next_dataset_geometry_v1", "ground_story": {"max_ratio_to_typical": 1.5, "max_ft": 20.0}})
        self.assertEqual(self.P.manifest_block()["seismic_sites"], list(SITES))


class Plans(unittest.TestCase):
    def test_equal_shares_in_a_plan_that_is_read_back(self):
        with tempfile.TemporaryDirectory() as folder:
            launch = load_manifest(draw(folder, populations.NEXT_DATASET_SITES, 60) / "screening_plan.json")
        self.assertEqual(Counter(case["seismic_site"] for case in launch["cases"]), {site: 20 for site in SITES})
        self.assertEqual(launch["population_basis"], populations.population_named(populations.NEXT_DATASET_SITES).basis)
        with gf.frame():
            for case in launch["cases"][:9]:
                configure_case(case)
                self.assertEqual((sp.SEISMIC_SITE_LABEL, sp.ASCE_SDS, sp.ASCE_SD1, sp.ASCE_S1),
                                 tuple(sp.seismic_site_by_label(case["seismic_site"])))

    def test_a_site_outside_the_population_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, outside in ((populations.NEXT_DATASET_SITES, ("sdc_c", "sdc_e_near")),
                                  (populations.NEXT_DATASET, ("sdc_e", "sdc_e_near")),
                                  (populations.DEFAULT_POPULATION, ("sdc_e", "sdc_e_near"))):
                path = draw(folder, name, 6) / "screening_plan.json"
                plan = json.loads(path.read_text(encoding="utf-8"))
                for site in outside:
                    plan["cases"][0]["seismic_site"] = site
                    path.write_text(json.dumps(plan), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, site):
                        load_manifest(path)

    def test_a_plan_that_names_other_sites_than_its_population_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = draw(folder, populations.NEXT_DATASET_SITES, 6) / "screening_plan.json"
            plan = json.loads(path.read_text(encoding="utf-8"))
            plan["design_basis"]["seismic_sites"] = ["sdc_d_low", "sdc_e"]
            path.write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seismic_sites"):
                load_manifest(path)


class SingleBuilding(unittest.TestCase):
    def test_the_notes_use_the_sites_of_the_named_population(self):
        import Main

        def notes(site, population):
            args = ["--bays-x", "4", "--bays-y", "4", "--floors", "8", "--story-height-ft", "12", "--ground-story-height-ft", "16",
                    "--bay-x-ft", "24", "--bay-y-ft", "24", "--site", site]
            return Main.population_notes(Main.build_case(Main.build_parser().parse_args(args)), population)

        self.assertEqual(notes("sdc_e", populations.NEXT_DATASET_SITES), [])
        self.assertEqual(notes("sdc_c", populations.NEXT_DATASET_SITES), ["site sdc_c is not one of sdc_d_low, sdc_d_high, sdc_e"])
        self.assertEqual(notes("sdc_e", populations.NEXT_DATASET), ["site sdc_e is not one of sdc_c, sdc_d_low, sdc_d_high"])
        self.assertEqual(notes("sdc_c", populations.NEXT_DATASET), [])


class CategoryE(unittest.TestCase):
    def test_base_shear_at_the_three_sites_by_hand(self):
        """ASCE 7-22 12.8.1.1 for Risk Category II (R = 8, Ie = 1), at the longest design period Cu Ta."""
        with gf.frame():
            for site, floors, expected in (("sdc_e", 15, 0.044 * 1.25), ("sdc_d_high", 15, 0.044 * 1.0),        # Eq. 12.8-5 governs
                                           ("sdc_e", 3, None), ("sdc_d_low", 3, None)):                       # Eq. 12.8-3 governs
                configure_case({**CASE, "num_floor": floors, "seismic_site": site})
                sp.apply_risk_category("II")
                period = sp.asce_cu() * sp.asce_approx_fundamental_period_sec()
                by_hand = max(min(sp.ASCE_SDS / 8, sp.ASCE_SD1 / (8 * period)), 0.044 * sp.ASCE_SDS, 0.01,
                              0.5 * sp.ASCE_S1 / 8 if sp.ASCE_S1 >= 0.6 else 0.0)
                found = elf_story_forces(period)["cs"]
                self.assertAlmostEqual(found, by_hand, places=12)
                self.assertAlmostEqual(found, sp.ASCE_SD1 / (8 * period) if expected is None else expected, places=12)


if __name__ == "__main__":
    unittest.main()
