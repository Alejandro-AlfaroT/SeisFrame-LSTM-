"""The response-history sample screen (Analysis.Force_Envelope.sample_screen; decision of 2026-11-15) and its use by
the sample exporter (tools/hinge_samples/export_design.py --force-screen) and the summary (screen_summary.py).

The rule: a sample is flagged when the run's absolute peak of any member shear or joint shear passes its design
strength phi Vn; it is kept and marked. Checked on a hand-written envelope (the flag is strict, member shears count,
locations follow the record's systems, missing strengths or an unfinished run never read as clear), on the exporter's
refusals and file, and on the grouped fixture frame: the observer leaves the analysis bit for bit unchanged.
"""
import contextlib
import csv
import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                   # noqa: E402  (puts RC Structure on the path)
sys.path.insert(0, str(gf.RC_DIR / "tools" / "hinge_samples"))
import export_design as ed                                                     # noqa: E402
import screen_summary                                                          # noqa: E402
import Ground_Motion_Main as gm                                                # noqa: E402
from Analysis import Force_Envelope as fe                                       # noqa: E402
from Analysis import NTHA as ntha                                               # noqa: E402
from Data_Generation import Hinge_Sample as hs                                 # noqa: E402
from Loads.Ground_Motion import GroundMotionRecord                             # noqa: E402
from Model import IMK_Materials as mm                                          # noqa: E402
from Model import IMK_Spring_Mapping as mapping                                # noqa: E402
from Model import Member_Groups as mg                                           # noqa: E402

BEAM_PHI_VN, COLUMN_PHI_VN, JOINT_PHI_VN = 100.0, 60.0, 200.0


def track(peak, design=None, nominal=None, t=1.0):
    """One envelope row as ForceEnvelope.result() writes it, with the first-exceedance times of its strengths."""
    row = {"max": peak, "t_max": t, "min": -peak, "t_min": t, "peak_abs": peak, "t_peak": t, "gravity": 0.0}
    if design is not None:
        row["first_over_design_sec"] = t if peak > design else None
        row["first_over_nominal_sec"] = t if peak > nominal else None
        row["capacity_kip"] = {"design": design, "nominal": nominal}
    return row


def beam(peak, axis="x", capacity=True):
    design = BEAM_PHI_VN if capacity else None
    return {"kind": "beam", "axis": axis, "group_id": f"s01_01__beam_{axis}", "story": 1, "grid_i": 0, "grid_j": 0,
            "components": {"vz_i": track(peak, design, BEAM_PHI_VN / 0.75), "vz_j": track(10.0, design, BEAM_PHI_VN / 0.75)}}


def column(peak):
    return {"kind": "column", "axis": None, "group_id": "s01_01__column", "story": 1, "grid_i": 0, "grid_j": 0,
            "components": {name: track(peak if name == "vx_i" else 5.0, COLUMN_PHI_VN, COLUMN_PHI_VN / 0.75)
                           for name in ("vx_i", "vx_j", "vy_i", "vy_j")}}


def joint(node, axis, minus, plus, below, peak, capacity=JOINT_PHI_VN):
    nominal = capacity / 0.75
    return {"node": node, "level": 1, "grid_i": node - 10, "grid_j": 0, "axis": axis, "minus": minus, "plus": plus,
            "above": None, "below": below, "upper": track(peak), "lower": track(peak, capacity, nominal),
            "capacity_kip": {"design": capacity, "nominal": nominal}}


def envelope(beam_peak=50.0, column_peak=20.0, joint_peaks=(100.0, 80.0, 70.0), steps=10, beam_capacity=True):
    """Members 1 (frame beam), 2 (gravity beam), 5 (gravity beam in y), 3 (frame column), 4 (gravity column); joint 10
    x between beams 1 and 2 over column 3 (a frame joint), joint 11 y with only beam 5 over column 3 (a frame joint
    loaded out of its plane), joint 12 x with beam 2 over column 4 (a gravity joint)."""
    members = {"1": beam(beam_peak), "2": beam(10.0, capacity=beam_capacity), "5": beam(10.0, "y"),
               "3": column(column_peak), "4": column(5.0)}
    joints = [joint(10, "x", 1, 2, 3, joint_peaks[0]), joint(11, "y", None, 5, 3, joint_peaks[1]),
              joint(12, "x", 2, None, 4, joint_peaks[2])]
    return {"method": fe.METHOD, "steps_observed": steps, "last_time_sec": 1.0, "jd_factor": fe.JD_FACTOR,
            "members": members, "joints": joints}


RECORD = {
    "member_groups": {"assignments": {"members": [
        {"member_tag": 1, "system": "sfrs"}, {"member_tag": 2, "system": "gravity"}, {"member_tag": 3, "system": "sfrs"},
        {"member_tag": 4, "system": "gravity"}, {"member_tag": 5, "system": "gravity"}]}},
    "capacity_design": {"joint_types": {
        "joint_10": {"joints": ["joint_10"], "shear": {"x": {"type_id": "joint_10", "clause": "ACI 318-19 18.8.4",
                                                             "beam_moment_basis": "probable (1.25 fy)", "vj_kip": 150.0}}},
        "joint_12": {"joints": ["joint_12"], "shear": {"x": {"type_id": "joint_12", "clause": "ACI 318-19 15.4.2",
                                                             "beam_moment_basis": "nominal (fy)", "vj_kip": 50.0}}}}},
}


def rows_of(screen, kind):
    return [r for r in screen["rows"] if r["kind"] == kind]


class SampleScreen(unittest.TestCase):
    def test_clear_when_every_peak_is_below_phi_vn(self):
        screen = fe.sample_screen(envelope(), RECORD)
        self.assertEqual((screen["status"], screen["flagged"], screen["rows_over_design"]), ("clear", False, 0))
        self.assertEqual(screen["reasons"], [])
        self.assertEqual({k: v["rows"] for k, v in screen["summary"].items()},
                         {"beam_shear": 6, "column_shear": 8, "joint_shear": 3})
        self.assertAlmostEqual(screen["summary"]["joint_shear"]["largest_peak_over_design"], 100.0 / JOINT_PHI_VN)
        self.assertAlmostEqual(screen["summary"]["column_shear"]["largest_peak_over_design"], 20.0 / COLUMN_PHI_VN)

    def test_a_peak_above_phi_vn_flags_and_a_peak_equal_to_it_does_not(self):
        equal = fe.sample_screen(envelope(joint_peaks=(JOINT_PHI_VN, 80.0, 70.0)), RECORD)
        self.assertEqual(equal["status"], "clear")
        above = fe.sample_screen(envelope(joint_peaks=(JOINT_PHI_VN * (1 + 1e-9), 80.0, 70.0)), RECORD)
        self.assertEqual((above["status"], above["flagged"], above["rows_over_design"]), ("flagged", True, 1))
        worst = above["summary"]["joint_shear"]["largest_at"]
        self.assertEqual((worst["node"], worst["axis"], worst["location"]), (10, "x", "frame"))
        self.assertEqual(worst["first_over_design_sec"], 1.0)

    def test_member_shears_flag_the_sample_too(self):
        for build, kind in ((lambda: envelope(beam_peak=BEAM_PHI_VN + 0.5), "beam_shear"),
                            (lambda: envelope(column_peak=COLUMN_PHI_VN + 0.5), "column_shear")):
            screen = fe.sample_screen(build(), RECORD)
            self.assertEqual(screen["status"], "flagged", kind)
            self.assertEqual(screen["summary"][kind]["rows_over_design"], 1, kind)
            self.assertEqual(screen["summary"]["joint_shear"]["rows_over_design"], 0, kind)

    def test_every_member_end_and_direction_counts(self):
        cases = (("1", "vz_j", BEAM_PHI_VN, "beam_shear"), ("3", "vx_j", COLUMN_PHI_VN, "column_shear"),
                 ("3", "vy_i", COLUMN_PHI_VN, "column_shear"), ("4", "vy_j", COLUMN_PHI_VN, "column_shear"))
        for tag, component, design, kind in cases:
            env = envelope()
            env["members"][tag]["components"][component] = track(design * 1.01, design, design / 0.75)
            screen = fe.sample_screen(env, RECORD)
            self.assertEqual(screen["status"], "flagged", (tag, component))
            at = screen["summary"][kind]["largest_at"]
            self.assertEqual((at["tag"], at["component"]), (int(tag), component))

    def test_the_absolute_peak_counts_whichever_sign_it_has(self):
        env = envelope()
        row = env["members"]["1"]["components"]["vz_i"]
        # only the negative extreme passes phi Vn
        row.update({"max": 0.5 * BEAM_PHI_VN, "min": -1.1 * BEAM_PHI_VN, "peak_abs": 1.1 * BEAM_PHI_VN,
                    "first_over_design_sec": 1.0})
        screen = fe.sample_screen(env, RECORD)
        self.assertEqual(screen["status"], "flagged")
        self.assertAlmostEqual(screen["summary"]["beam_shear"]["largest_peak_over_design"], 1.1)

    def test_the_joint_shear_is_the_lower_free_body(self):
        env = envelope()
        joint10 = env["joints"][0]
        joint10["upper"] = track(1.3 * JOINT_PHI_VN)          # the upper body passes phi Vn, the lower does not
        joint10["lower"] = track(0.5 * JOINT_PHI_VN, JOINT_PHI_VN, JOINT_PHI_VN / 0.75)
        screen = fe.sample_screen(env, RECORD)
        self.assertEqual(screen["status"], "clear")
        row = next(r for r in screen["rows"] if r.get("node") == 10)
        self.assertAlmostEqual(row["peak_over_design"], 0.5)
        joint10["lower"] = track(1.2 * JOINT_PHI_VN, JOINT_PHI_VN, JOINT_PHI_VN / 0.75)
        joint10["upper"] = track(0.4 * JOINT_PHI_VN)          # and the other way round
        self.assertEqual(fe.sample_screen(env, RECORD)["status"], "flagged")

    def test_locations_and_joint_checks_follow_the_record(self):
        screen = fe.sample_screen(envelope(), RECORD)
        joints = {(r["node"], r["axis"]): r for r in rows_of(screen, "joint_shear")}
        self.assertEqual({k: r["location"] for k, r in joints.items()},
                         {(10, "x"): "frame", (11, "y"): "frame_line_out_of_plane", (12, "x"): "gravity"})
        self.assertEqual({r["tag"]: r["location"] for r in screen["rows"] if "tag" in r},
                         {1: "frame", 2: "gravity", 5: "gravity", 3: "frame", 4: "gravity"})
        gravity = joints[(12, "x")]
        self.assertEqual((gravity["design_clause"], gravity["beam_moment_basis"]), ("ACI 318-19 15.4.2", "nominal (fy)"))
        # the 0073 situation: the history passes the nominal-moment design demand but not phi Vn -> not flagged
        self.assertAlmostEqual(gravity["peak_over_design_vu_of_type"], 70.0 / 50.0)
        self.assertEqual(screen["status"], "clear")
        self.assertIsNone(joints[(11, "y")]["joint_type"])          # no joint type in the record: no check named
        self.assertEqual(screen["summary"]["joint_shear"]["by_location"]["gravity"]["rows"], 1)

    def test_an_unknown_system_is_not_read_as_gravity(self):
        record = json.loads(json.dumps(RECORD))
        record["member_groups"]["assignments"]["members"] = record["member_groups"]["assignments"]["members"][:3]
        screen = fe.sample_screen(envelope(), record)
        joints = {(r["node"], r["axis"]): r["location"] for r in rows_of(screen, "joint_shear")}
        self.assertEqual(joints[(12, "x")], "unknown")                # column 4 has no system in this record
        self.assertEqual(joints[(10, "x")], "frame")

    def test_never_clear_without_strengths_or_steps_or_a_finished_run(self):
        missing = fe.sample_screen(envelope(beam_capacity=False), RECORD)
        self.assertEqual(missing["status"], "incomplete")
        self.assertEqual(missing["summary"]["beam_shear"]["rows_without_design_strength"], 2)
        self.assertIn("beam_shear 2", missing["reasons"][0])
        no_joint = envelope()
        no_joint["joints"][2].pop("capacity_kip")
        no_column = envelope()
        no_column["members"]["4"]["components"]["vy_j"].pop("capacity_kip")
        for env, kind in ((no_joint, "joint_shear"), (no_column, "column_shear")):
            screen = fe.sample_screen(env, RECORD)
            self.assertEqual((screen["status"], screen["summary"][kind]["rows_without_design_strength"]),
                             ("incomplete", 1), kind)
        self.assertEqual(fe.sample_screen(envelope(steps=0), RECORD)["status"], "incomplete")
        stopped = fe.sample_screen(envelope(), RECORD, completed=False)
        self.assertEqual(stopped["status"], "incomplete")
        self.assertFalse(stopped["run_completed"])
        # a peak over phi Vn flags the sample whatever else is missing
        self.assertEqual(fe.sample_screen(envelope(beam_capacity=False, joint_peaks=(250.0, 80.0, 70.0)), RECORD,
                                          completed=False)["status"], "flagged")

    def test_the_description_lists_the_worst_rows_and_counts_the_rest(self):
        screen = fe.sample_screen(envelope(joint_peaks=(210.0, 240.0, 220.0)), RECORD)
        described = fe.sample_screen_description(screen, rows_file="r.force_screen.json.gz", listed=1)
        self.assertNotIn("rows", described)
        self.assertEqual([(r["node"], r["peak_over_design"]) for r in described["rows_over_design_listed"]],
                         [(11, 240.0 / JOINT_PHI_VN)])
        self.assertEqual(described["rows_over_design_not_listed"], 2)
        self.assertEqual(described["rows_file"], "r.force_screen.json.gz")
        json.dumps(described)                                         # plain JSON
        # the cap is per action: a member row over phi Vn is listed beside the worst joint row
        both = fe.sample_screen(envelope(beam_peak=BEAM_PHI_VN * 1.05, joint_peaks=(210.0, 240.0, 220.0)), RECORD)
        listed = fe.sample_screen_description(both, listed=1)["rows_over_design_listed"]
        self.assertEqual([r["kind"] for r in listed], ["beam_shear", "joint_shear"])


class ExporterOption(unittest.TestCase):
    def _main(self, root, *extra):
        argv = ["run", str(root / "missing.json.gz"), str(root), "--design-id", "d1", "--result-id", "11", "--scale", "0.5",
                *extra]
        with mock.patch.object(ed.qualification, "GENERATION_RELEASE_READY", False):
            return ed.main(argv)

    def test_the_option_takes_the_screen_or_none_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self._main(root, "--force-screen", "peak_over_vn")
            # accepted, then refused for the release flag before anything is built
            self.assertEqual(self._main(root, "--force-screen", fe.SAMPLE_SCREEN), 2)
            self.assertEqual(self._main(root), 2)

    def test_an_existing_screen_file_is_refused_before_the_model_is_built(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runs = root / "d1" / hs.RUNS_DIR
            runs.mkdir(parents=True)
            (runs / f"peer11_s0p5000{ed.SCREEN_SUFFIX}").write_bytes(b"")
            with mock.patch.object(ed, "built_design", side_effect=AssertionError("built")):
                self.assertEqual(self._main(root, "--diagnostic", "--force-screen", fe.SAMPLE_SCREEN), 2)

    def test_the_screen_file_round_trips_and_is_never_replaced(self):
        screen = fe.sample_screen(envelope(), RECORD)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"r{ed.SCREEN_SUFFIX}"
            ed.write_screen(path, envelope(), screen)
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                back = json.load(stream)
            self.assertEqual(back["screen"]["status"], "clear")
            self.assertEqual(len(back["screen"]["rows"]), len(screen["rows"]))
            self.assertEqual(back["envelope"]["joints"][0]["node"], 10)
            with self.assertRaises(FileExistsError):
                ed.write_screen(path, envelope(), screen)


class ExporterRun(unittest.TestCase):
    """command_run end to end with the model, the motion and the analysis stubbed (the sample screen itself is real):
    what reaches the run's description, the files and the exit code, with and without --force-screen."""

    def _command(self, root, *extra, completed=True, joint_peaks=(100.0, 80.0, 70.0), digest="abc", write_screen=None):
        calls = {"from_record": []}
        motion = SimpleNamespace(dt_sec=0.02)

        def from_record(record, capacities=True, label=None):
            calls["from_record"].append({"capacities": capacities, "label": label})
            return "observer"

        def run_ntha(*args, **kwargs):
            calls["step_observer"] = kwargs.get("step_observer")
            return {"force_envelope": envelope(joint_peaks=joint_peaks)} if kwargs.get("step_observer") else {}

        def run_from_results(results, arrays, record_x, record_y, **kwargs):
            analysis = {"completed": completed, "steps_completed": 10 if completed else 6, "steps_requested": 10,
                        "recoveries": 0, "subdivided_steps": 0}
            return {}, {"analysis": analysis, **kwargs["extra"]}

        def write_run(folder, run_id, arrays, meta):
            target = Path(folder) / hs.RUNS_DIR / f"{run_id}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(meta, default=hs._plain), encoding="utf-8")
            calls["meta"] = meta
            return {"rule_check": {"passed": None}, "analysis": meta["analysis"], "counts": {"springs": 1, "rows": 10}}

        patches = [mock.patch.object(ed.qualification, "GENERATION_RELEASE_READY", False),
                   mock.patch.object(ed, "built_design", return_value=({}, {"source": {"record_sha256": "abc"}}, [], None)),
                   mock.patch.object(ed, "write_or_compare", return_value=False),
                   mock.patch.object(ed, "read_record", return_value=(RECORD, digest)),
                   mock.patch.object(ed.fe, "from_record", side_effect=from_record),
                   mock.patch.object(ed, "load_ground_motion_pair_by_result_id", return_value=("key", motion, motion)),
                   mock.patch.object(ed.damping, "legacy_record", return_value={"policy": "earlier rule"}),
                   mock.patch.object(ed.ntha, "run_ntha", side_effect=run_ntha),
                   mock.patch.object(ed.export, "run_from_results", side_effect=run_from_results),
                   mock.patch.object(ed.hs, "write_run", side_effect=write_run),
                   mock.patch("builtins.print", side_effect=lambda *a, **k: calls.setdefault("printed", []).append(a))]
        if write_screen is not None:
            patches.append(mock.patch.object(ed, "write_screen", side_effect=write_screen))
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            code = ed.main(["run", str(root / "r.json.gz"), str(root), "--design-id", "d1", "--result-id", "11",
                            "--scale", "0.5", "--diagnostic", *extra])
        return code, calls

    def test_off_by_default_nothing_is_observed_or_screened(self):
        with tempfile.TemporaryDirectory() as folder:
            code, calls = self._command(Path(folder))
            self.assertEqual(code, 0)
            self.assertEqual(calls["from_record"], [])
            self.assertIsNone(calls["step_observer"])
            self.assertNotIn("force_screen", calls["meta"])
            self.assertEqual(sorted(p.name for p in (Path(folder) / "d1" / hs.RUNS_DIR).iterdir()), ["peer11_s0p5000.json"])

    def test_screened_run_carries_the_screen_and_its_rows_file(self):
        with tempfile.TemporaryDirectory() as folder:
            code, calls = self._command(Path(folder), "--force-screen", fe.SAMPLE_SCREEN)
            self.assertEqual(code, 0)
            self.assertEqual(calls["from_record"], [{"capacities": True, "label": "d1/peer11_s0p5000"}])
            self.assertEqual(calls["step_observer"], "observer")
            screen = calls["meta"]["force_screen"]
            self.assertEqual((screen["status"], screen["rows_file"]), ("clear", f"peer11_s0p5000{ed.SCREEN_SUFFIX}"))
            with gzip.open(Path(folder) / "d1" / hs.RUNS_DIR / screen["rows_file"], "rt", encoding="utf-8") as stream:
                self.assertEqual(len(json.load(stream)["screen"]["rows"]), 17)

    def test_a_flagged_run_is_written_and_exits_as_completed(self):
        with tempfile.TemporaryDirectory() as folder:
            code, calls = self._command(Path(folder), "--force-screen", fe.SAMPLE_SCREEN, joint_peaks=(250.0, 80.0, 70.0))
            self.assertEqual(code, 0)
            self.assertEqual(calls["meta"]["force_screen"]["status"], "flagged")
            self.assertEqual(calls["meta"]["force_screen"]["rows_over_design_listed"][0]["node"], 10)

    def test_an_unfinished_run_is_never_clear(self):
        with tempfile.TemporaryDirectory() as folder:
            code, calls = self._command(Path(folder), "--force-screen", fe.SAMPLE_SCREEN, completed=False)
            self.assertEqual(code, 1)
            self.assertEqual(calls["meta"]["force_screen"]["status"], "incomplete")
            self.assertFalse(calls["meta"]["force_screen"]["run_completed"])

    def test_a_failed_rows_file_does_not_mask_the_written_run(self):
        def disk_full(*args):
            raise OSError(28, "No space left on device")
        with tempfile.TemporaryDirectory() as folder:
            code, calls = self._command(Path(folder), "--force-screen", fe.SAMPLE_SCREEN, write_screen=disk_full)
            self.assertEqual(code, 0)
            self.assertTrue((Path(folder) / "d1" / hs.RUNS_DIR / "peer11_s0p5000.json").exists())
            self.assertTrue(any("warning" in str(line[0]) for line in calls["printed"]))

    def test_a_leftover_screen_file_does_not_stop_an_unscreened_run(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = Path(folder) / "d1" / hs.RUNS_DIR
            runs.mkdir(parents=True)
            (runs / f"peer11_s0p5000{ed.SCREEN_SUFFIX}").write_bytes(b"")
            code, calls = self._command(Path(folder))
            self.assertEqual(code, 0)
            self.assertNotIn("force_screen", calls["meta"])

    def test_a_record_that_changed_while_the_model_was_built_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            code, calls = self._command(Path(folder), "--force-screen", fe.SAMPLE_SCREEN, digest="changed")
            self.assertEqual(code, 2)
            self.assertNotIn("meta", calls)

    def test_an_interrupted_rows_file_leaves_nothing_under_its_name(self):
        screen = fe.sample_screen(envelope(), RECORD)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"r{ed.SCREEN_SUFFIX}"
            with mock.patch.object(ed.json, "dump", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                ed.write_screen(path, envelope(), screen)
            self.assertFalse(path.exists())


class Summary(unittest.TestCase):
    def test_one_row_per_listed_run_with_its_status(self):
        flagged = fe.sample_screen(envelope(joint_peaks=(250.0, 80.0, 70.0)), RECORD)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for design, run_id, screen in (("d1", "r1", flagged), ("d1", "r2", None), ("d2", "r1", fe.sample_screen(envelope(), RECORD))):
                runs = root / design / hs.RUNS_DIR
                runs.mkdir(parents=True, exist_ok=True)
                (root / design / hs.DESIGN_JSON).write_text("{}", encoding="utf-8")
                (runs / f"{run_id}.npz").write_bytes(b"")
                meta = {"design_id": design, "analysis": {"completed": True}, "ground_motion": {"scale_factor": 1.0},
                        **({"force_screen": fe.sample_screen_description(screen, rows_file=f"{run_id}{ed.SCREEN_SUFFIX}")}
                           if screen else {})}
                (runs / f"{run_id}.json").write_text(json.dumps(meta), encoding="utf-8")
            # never listed as runs: a screen rows file, a full-rate file, an .npz without its .json, a folder that is
            # not a design (no design.json)
            (root / "d1" / hs.RUNS_DIR / f"r1{ed.SCREEN_SUFFIX}").write_bytes(b"")
            (root / "d1" / hs.RUNS_DIR / "r1.full_rate.npz").write_bytes(b"")
            (root / "d2" / hs.RUNS_DIR / "r9.npz").write_bytes(b"")
            (root / "loose" / hs.RUNS_DIR).mkdir(parents=True)
            (root / "loose" / hs.RUNS_DIR / "r1.npz").write_bytes(b"")
            (root / "loose" / hs.RUNS_DIR / "r1.json").write_text("{}", encoding="utf-8")
            out = root / "screen.csv"
            with mock.patch("builtins.print"):
                self.assertEqual(screen_summary.main([str(root), str(out)]), 0)
                self.assertEqual(screen_summary.main([str(root), str(out)]), 2)       # refuses an existing table
            with out.open(encoding="utf-8") as stream:
                table = list(csv.DictReader(stream))
        self.assertEqual([(r["design_id"], r["run_id"], r["screen_status"]) for r in table],
                         [("d1", "r1", "flagged"), ("d1", "r2", "not screened"), ("d2", "r1", "clear")])
        self.assertEqual(table[0]["joint_shear_rows_over_phi_vn"], "1")
        self.assertIn("joint 10 x", table[0]["joint_shear_largest_at"])
        # d1/r1 names its rows file and it is there; d1/r2 is not screened; d2/r1 names one that is missing
        self.assertEqual([r["rows_file_present"] for r in table], ["True", "", "False"])


class ObserverOnTheFixture(unittest.TestCase):
    """Two runs of the grouped fixture frame under the same short biaxial pulse, one without and one with the observer.

    Both runs get the same Rayleigh coefficients. A fit to the modes of each run would not do: two eigen analyses of
    the same model in one process return periods that differ in the tenth digit, so two runs WITHOUT the observer then
    differ by about 1e-12 rad (measured 2026-11-15); with the coefficients fixed, any difference is the observer's."""

    DT, POINTS = 0.01, 200
    RAYLEIGH = (0.48, 0.0051)
    # Every setting the frozen V2 member spring calibration requires (Model.IMK_Spring_Mapping.configuration_problems),
    # pinned so that a setting left behind by another test in the same process cannot reach this one.
    FROZEN = {"IMK_MEMBER_SPRING_CALIBRATION": mapping.FROZEN_V2, "IMK_MATERIAL_TYPE": "IMKPeakOriented",
              "IMK_USE_CALIBRATED_BACKBONE": True, "IMK_DETERIORATION_MODE": "haselton_2008",
              "IMK_ENERGY_MAPPING_MODE": mm.CANONICAL_BASELINE_VERSION, "IMK_ENERGY_CONVENTION": mm.ENERGY_CONVENTION,
              "IMK_HINGE_STIFFNESS_MODE": "member_stiffness_factor", "IMK_HINGE_STIFFNESS_FACTOR": mapping.SPLIT_N,
              "IMK_FMAXFY_POS": mapping.MC_OVER_MY, "IMK_FMAXFY_NEG": mapping.MC_OVER_MY,
              "IMK_FRESFY_POS": mapping.MR_OVER_MY, "IMK_FRESFY_NEG": mapping.MR_OVER_MY,
              "IMK_C_S": 1.0, "IMK_C_C": 1.0, "IMK_C_A": 1.0, "IMK_C_K": 1.0, "IMK_D_POS": 1.0, "IMK_D_NEG": 1.0,
              "IMK_MEMBER_ENERGY_CALIBRATIONS": None}

    def _pulse(self, scale, phase=0.0):
        t = np.arange(self.POINTS) * self.DT
        return scale * np.sin(2.0 * np.pi * t / 0.5 + phase) * np.exp(-((t - 0.8) / 0.45) ** 2)

    def _run(self, observe):
        with gf.frame(NTHA_HINGE_HISTORY_STRIDE=1, **self.FROZEN):
            self.assertEqual(mapping.configuration_problems(), [])
            state = gf.changed_state()
            mg.install(state)
            _gravity, reference_modes, _modes, _check, _tangent = gm.build_gravity_modal_state()
            record = {"capacity_design": {"beams": {}, "columns": {}, "joint_types": {}},
                      "member_groups": {"designs": {gid: mg.design_record(d) for gid, d in state.designs.items()},
                                        "assignments": state.assignments}}
            observer = fe.from_record(record, capacities=False, label="fixture") if observe else None
            record_x = GroundMotionRecord("PULSE_X", self.DT, self._pulse(0.25), units="g")
            record_y = GroundMotionRecord("PULSE_Y", self.DT, self._pulse(0.2, phase=0.7), units="g")
            results = ntha.run_ntha(record_x, record_y=record_y, modal_results=reference_modes, hinge_history_stride=1,
                                    rayleigh_coefficients=self.RAYLEIGH, step_observer=observer)
            return results, record

    def test_the_observer_leaves_the_analysis_unchanged_and_sees_every_step(self):
        plain, _ = self._run(False)
        observed, record = self._run(True)
        for name in ("time_history", "hinge_rotation_history", "hinge_moment_history", "floor_disp_history",
                     "base_shear_x", "base_shear_y"):
            self.assertTrue(np.array_equal(np.asarray(plain[name], dtype=float), np.asarray(observed[name], dtype=float)),
                            name)
        self.assertGreater(np.abs(np.asarray(observed["hinge_rotation_history"])).max(), 0.0)
        self.assertNotIn("force_envelope", plain)
        env = observed["force_envelope"]
        self.assertEqual(env["steps_observed"], len(observed["time_history"]))
        self.assertGreater(max(j["peak_abs"] for j in env["joints"]), 0.0)
        # no strengths in this record: the screen says so instead of reading clear
        screen = fe.sample_screen(env, record, completed=not observed["status"]["failed"])
        self.assertEqual(screen["status"], "incomplete")
        self.assertEqual(sum(v["rows"] for v in screen["summary"].values()), 0)
        self.assertEqual(sum(v["rows_without_design_strength"] for v in screen["summary"].values()),
                         sum(len(m["components"]) for m in env["members"].values()) + len(env["joints"]))


if __name__ == "__main__":
    unittest.main()
