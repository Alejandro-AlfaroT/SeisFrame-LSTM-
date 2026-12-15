"""Refused designs and the damping-policy preflight of the sample exporter (tools/hinge_samples/export_design.py,
2026-11-17).

A design the damping policy refuses (DampingPolicyError) or a process out of memory (MemoryError) ends the exporter
with one 'refused:' line and exit code 3, apart from a refused job (2) and an incomplete analysis (1). The design
command takes --damping-policy: with the capped policy it establishes the policy as a run does (built_design gets the
policy), writes nothing when the policy refuses, and otherwise writes the policy's record beside the design part.
Without the option the command is unchanged. The model build is replaced by stubs here; the real preflight is run on
saved designs by the NTHA package.
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

RC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RC))
sys.path.insert(0, str(RC / "tools" / "hinge_samples"))
import export_design as ed                                                       # noqa: E402
from Analysis import Damping_Policy as damping                                  # noqa: E402

RECORD = {"policy_id": damping.POLICY_CAP_025, "a0": 0.25, "a1": 0.002, "retained_modes": 12,
          "completeness": {"reference": {"spectrum_gap": 600.0}, "gravity": {"spectrum_gap": 601.0}}}


def call(argv):
    """(exit code, printed text) of export_design.main."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = ed.main(argv)
    return code, out.getvalue()


class Stubbed(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="export_refusals_"))
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def design(self, *extra, built=None):
        def fake_built(record, design_id, profile, damping_policy=None):
            self.calls.append(damping_policy)
            if built is not None:
                return built(damping_policy)
            return {}, {}, None, (RECORD if damping_policy == damping.POLICY_CAP_025 else None)

        def fake_write(folder, arrays, meta):
            Path(folder).mkdir(parents=True, exist_ok=True)
            (Path(folder) / "design.json").write_text("{}", encoding="utf-8")
            return {"counts": {"springs": 0}}
        with mock.patch.object(ed, "built_design", side_effect=fake_built), \
                mock.patch.object(ed.hs, "write_design", side_effect=fake_write):
            return call(["design", "r.json.gz", str(self.root), "--design-id", "d", *extra])

    def test_without_the_option_the_design_command_is_unchanged(self):
        code, text = self.design()
        self.assertEqual(code, 0)
        self.assertEqual(self.calls, [None])
        self.assertFalse((self.root / "d" / ed.DAMPING_JSON).exists())
        self.assertNotIn("damping", text)

    def test_the_capped_policy_is_established_and_its_record_written(self):
        code, text = self.design("--damping-policy", damping.POLICY_CAP_025)
        self.assertEqual(code, 0)
        self.assertEqual(self.calls, [damping.POLICY_CAP_025])
        written = json.loads((self.root / "d" / ed.DAMPING_JSON).read_text(encoding="utf-8"))
        self.assertEqual(written, RECORD)
        self.assertIn("established: a0 0.25, a1 0.002, 12 retained modes", text)

    def test_the_earlier_rule_has_nothing_to_establish(self):
        code, text = self.design("--damping-policy", damping.POLICY_RAYLEIGH_MODES_1_3)
        self.assertEqual(code, 0)
        self.assertEqual(self.calls, [damping.POLICY_RAYLEIGH_MODES_1_3])
        self.assertFalse((self.root / "d" / ed.DAMPING_JSON).exists())
        self.assertIn("nothing to establish", text)

    def test_a_refusal_of_the_policy_is_exit_code_3_and_writes_nothing(self):
        def refuse(policy):
            raise damping.DampingPolicyError("the retained modes are not the complete diaphragm spectrum")
        code, text = self.design("--damping-policy", damping.POLICY_CAP_025, built=refuse)
        self.assertEqual(code, 3)
        self.assertEqual(text.strip().splitlines()[-1],
                         "refused: DampingPolicyError: the retained modes are not the complete diaphragm spectrum")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_an_existing_record_is_never_replaced(self):
        (self.root / "d").mkdir()
        (self.root / "d" / ed.DAMPING_JSON).write_text("{}", encoding="utf-8")
        code, text = self.design("--damping-policy", damping.POLICY_CAP_025)
        self.assertEqual(code, 2)
        self.assertTrue(text.strip().splitlines()[-1].startswith("refused: FileExistsError"))
        self.assertEqual((self.root / "d" / ed.DAMPING_JSON).read_text(encoding="utf-8"), "{}")


class RunExitCodes(unittest.TestCase):
    COMMON = ["run", "r.json.gz", "out", "--design-id", "d", "--result-id", "11", "--scale", "0.5", "--diagnostic"]

    def run_raising(self, error):
        with mock.patch.object(ed, "command_run", side_effect=error):
            return call(self.COMMON)

    def test_a_damping_refusal_in_a_run_is_exit_code_3(self):
        code, text = self.run_raising(damping.DampingPolicyError("gap None"))
        self.assertEqual((code, text.strip()), (3, "refused: DampingPolicyError: gap None"))

    def test_running_out_of_memory_is_exit_code_3(self):
        code, text = self.run_raising(MemoryError())
        self.assertEqual(code, 3)
        self.assertTrue(text.strip().startswith("refused: MemoryError: "))

    def test_a_refused_job_is_still_exit_code_2(self):
        from Data_Generation import Hinge_Sample as hs
        code, text = self.run_raising(hs.SampleError("not the same model"))
        self.assertEqual((code, text.strip()), (2, "refused: SampleError: not the same model"))

    def test_other_errors_are_not_turned_into_refusals(self):
        with self.assertRaises(RuntimeError):
            self.run_raising(RuntimeError("a crash stays a crash"))


if __name__ == "__main__":
    unittest.main()
