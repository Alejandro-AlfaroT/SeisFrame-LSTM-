"""Early stopping of the hinge training (2026-11-24): off by default, stops after the set number of epochs without a new best
validation loss, and the stop survives a resume. The validation losses are scripted, so the rule is tested exactly.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # two OpenMP runtimes in the OpPy environment (see the trainer)

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hinge_fixture as fixture  # noqa: E402,F401  (puts the model root on the path)
import test_hinge_study as study_tests  # noqa: E402  (module import only: its test cases are not collected twice)
from rc_hybrid_surrogate import hinge_study as st  # noqa: E402
import train_hinge_study as trainer  # noqa: E402

# best at epoch 2 (0.5), then nothing better: patience 2 stops after epoch 4
WORSE_AFTER_2 = [1.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99]


class Rule(unittest.TestCase):
    def test_the_rule(self):
        self.assertFalse(trainer.early_stop_reached(100, 1, 0))             # off
        self.assertFalse(trainer.early_stop_reached(26, 2, 25))             # 24 epochs without a new best
        self.assertTrue(trainer.early_stop_reached(27, 2, 25))              # the 25th
        self.assertTrue(trainer.early_stop_reached(40, 2, 25))
        self.assertFalse(trainer.early_stop_reached(5, None, 25))


class EarlyStopping(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inventory, _ = study_tests.write_cohort(self.root, study_tests.COHORT)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *argv, losses=None):
        calls = []
        real = trainer.validation_losses

        def scripted(*args, **kwargs):
            if losses is None:
                return real(*args, **kwargs)
            calls.append(losses[len(calls)])
            return {"total": calls[-1]}, [], {}

        with mock.patch.object(trainer, "validation_losses", side_effect=scripted), contextlib.redirect_stdout(io.StringIO()) as text:
            trainer.main([str(a) for a in argv])
        return calls, text.getvalue()

    def base(self, output, epochs=10, patience=None):
        argv = ["--inventory", self.inventory, "--output", output, "--hinge-cell", "gru", "--seed", 3, "--epochs", epochs,
                "--device", "cpu", "--springs-per-step", 6, "--hidden", 16, "--graph-layers", 1, "--frame-hidden", 16,
                "--frame-out", 8, "--hinge-embed", 8, "--hinge-hidden", 8, "--checkpoint-every", 1, "--no-evaluate-train"]
        return argv + (["--early-stop-patience", patience] if patience is not None else [])

    def history(self, output):
        return json.loads((output / "history.json").read_text(encoding="utf-8"))

    def resources(self, output):
        return json.loads((output / "resources.json").read_text(encoding="utf-8"))

    def test_the_option_is_off_by_default(self):
        output = self.root / "off"
        calls, _ = self.run_main(*self.base(output, epochs=6), losses=WORSE_AFTER_2)
        self.assertEqual(len(calls), 6)
        self.assertEqual([row["epoch"] for row in self.history(output)], [1, 2, 3, 4, 5, 6])
        self.assertFalse(any("stopped_early" in row for row in self.history(output)))
        self.assertEqual(self.resources(output)["stopped_early"], False)
        self.assertEqual(json.loads((output / "config.json").read_text(encoding="utf-8"))["settings"]["early_stop_patience"], 0)

    def test_the_run_stops_after_the_patience_and_is_evaluated_on_its_best_epoch(self):
        output = self.root / "stop"
        calls, text = self.run_main(*self.base(output, patience=2), losses=WORSE_AFTER_2)
        history = self.history(output)
        self.assertEqual([row["epoch"] for row in history], [1, 2, 3, 4])
        self.assertEqual(len(calls), 4)
        self.assertEqual([bool(row.get("stopped_early")) for row in history], [False, False, False, True])
        self.assertIn("stopped early after epoch 4", text)
        resources = self.resources(output)
        self.assertEqual((resources["stopped_early"], resources["epochs"], resources["best_epoch"]), (True, 4, 2))
        self.assertEqual(resources["early_stop_patience"], 2)
        self.assertTrue((output / "evaluation" / "validation_summary.json").is_file())
        last = st.load_checkpoint(output / "last.pt")
        self.assertEqual((last["epoch"], last["best_epoch"]), (4, 2))
        self.assertIsNotNone(last["best_model"])

    def test_a_new_best_restarts_the_count(self):
        output = self.root / "restart"
        losses = [1.0, 0.9, 0.95, 0.8, 0.85, 0.86, 0.87, 0.7, 0.9, 0.9]          # new bests at 1, 2, 4 and 8; waits of 3 at most
        self.run_main(*self.base(output, patience=4), losses=losses)
        self.assertEqual(len(self.history(output)), 10)
        output = self.root / "restart_stop"
        self.run_main(*self.base(output, patience=3), losses=losses)              # epochs 5-7 give no new best after epoch 4
        self.assertEqual([row["epoch"] for row in self.history(output)], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(self.resources(output)["best_epoch"], 4)

    def test_reaching_the_patience_at_the_last_epoch_is_not_an_early_stop(self):
        output = self.root / "last"
        self.run_main(*self.base(output, epochs=4, patience=2), losses=WORSE_AFTER_2)
        self.assertEqual(len(self.history(output)), 4)
        self.assertFalse(any("stopped_early" in row for row in self.history(output)))
        self.assertFalse(self.resources(output)["stopped_early"])

    def test_a_stopped_run_that_is_resumed_trains_no_further(self):
        output = self.root / "resume"
        self.run_main(*self.base(output, patience=2), losses=WORSE_AFTER_2)
        before = self.history(output)
        state = st.load_checkpoint(output / "last.pt")["model"]
        (output / "resources.json").unlink()                                     # the evaluation was interrupted
        (output / "evaluation" / "validation_summary.json").unlink()
        calls, _ = self.run_main(*self.base(output, patience=2), "--resume", losses=WORSE_AFTER_2)
        self.assertEqual(calls, [])
        self.assertEqual(self.history(output), before)
        self.assertTrue((output / "resources.json").is_file())
        after = st.load_checkpoint(output / "last.pt")["model"]
        self.assertTrue(all(torch.equal(state[key], after[key]) for key in state))
        self.assertEqual(self.resources(output)["stopped_early"], True)

    def test_the_count_continues_through_a_resume(self):
        output = self.root / "count"
        self.run_main(*self.base(output, patience=2), losses=WORSE_AFTER_2)
        # as if stopped after epoch 3: last.pt back to that state, then resume
        epoch3 = st.load_checkpoint(output / "checkpoints" / "epoch_0003.pt")
        st.save_checkpoint(output / "last.pt", **{k: v for k, v in epoch3.items() if k != "schema"})
        (output / "resources.json").unlink()
        calls, _ = self.run_main(*self.base(output, patience=2), "--resume", losses=WORSE_AFTER_2[3:])
        self.assertEqual(calls, [0.7])
        self.assertEqual([row["epoch"] for row in self.history(output)], [1, 2, 3, 4])
        self.assertTrue(self.history(output)[-1]["stopped_early"])

    def test_the_patience_is_part_of_the_resume_check(self):
        output = self.root / "changed"
        self.run_main(*self.base(output, epochs=2, patience=3), losses=WORSE_AFTER_2)
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, epochs=2, patience=5), "--resume", losses=WORSE_AFTER_2)
        # a run started before the option existed is read as having it off
        saved = st.load_checkpoint(output / "last.pt")
        del saved["settings"]["early_stop_patience"]
        st.save_checkpoint(output / "last.pt", **{k: v for k, v in saved.items() if k != "schema"})
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, epochs=2, patience=3), "--resume", losses=WORSE_AFTER_2)

    def test_the_option_must_not_be_negative(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main(*self.base(self.root / "neg", patience=-1))


if __name__ == "__main__":
    unittest.main()
