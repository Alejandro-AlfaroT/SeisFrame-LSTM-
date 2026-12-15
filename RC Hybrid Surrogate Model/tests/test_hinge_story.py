"""Optional story-drift term of the hinge loss and the story-drift R2 of the validation report (2026-11-25)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # two OpenMP runtimes in the OpPy environment (see the trainer)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hinge_fixture as fixture  # noqa: E402,F401  (puts the model root on the path)
import test_hinge_study as study_tests  # noqa: E402  (module import only: its test cases are not collected twice)
from rc_hybrid_surrogate import hinge_training as ht  # noqa: E402
from rc_hybrid_surrogate import hinge_study as st  # noqa: E402
import train_hinge_study as trainer  # noqa: E402


def outputs(rows=30, floors=4, seed=0):
    """(output, sample) of a made-up record: floors with equal story heights, ground at zero."""
    generator = torch.Generator().manual_seed(seed)
    springs = 5
    out = {"moment_ratio": torch.randn(rows, springs, generator=generator) * 0.3,
           "plastic": torch.randn(rows, springs, generator=generator) * 0.1,
           "floor_drift": torch.randn(rows, floors, 2, generator=generator) * 0.4}
    sample = {"moment_ratio": out["moment_ratio"] + 0.02 * torch.randn(rows, springs, generator=generator),
              "plastic": out["plastic"] + 0.02 * torch.randn(rows, springs, generator=generator),
              "floor_drift": out["floor_drift"] + 0.05 * torch.randn(rows, floors, 2, generator=generator)}
    return out, sample


class StoryDrift(unittest.TestCase):
    def test_it_is_the_difference_of_neighbouring_floor_displacements_over_the_story_height(self):
        rows, floors, height = 12, 5, 144.0
        displacement = np.random.default_rng(1).normal(size=(rows, floors, 2)) * 5.0          # in
        elevation = height * np.arange(1, floors + 1)
        fd = torch.tensor(100.0 * displacement / elevation[None, :, None], dtype=torch.float64)
        below = np.concatenate([np.zeros((rows, 1, 2)), displacement[:, :-1]], axis=1)
        expected = 100.0 * (displacement - below) / height
        self.assertTrue(np.allclose(ht.story_drift(fd).numpy(), expected, atol=1e-9))

    def test_a_story_with_an_unknown_floor_or_floor_below_is_unknown(self):
        fd = torch.ones(3, 4, 2)
        fd[1, 1] = float("nan")
        unknown = torch.isnan(ht.story_drift(fd))
        expected = torch.zeros(3, 4, 2, dtype=torch.bool)
        expected[1, 1] = expected[1, 2] = True
        self.assertTrue(torch.equal(unknown, expected))

    def test_a_single_story_building_works(self):
        fd = torch.rand(6, 1, 2)
        self.assertTrue(torch.equal(ht.story_drift(fd), fd))


class StoryTerm(unittest.TestCase):
    def setUp(self):
        self.output, self.sample = outputs()

    def test_weight_zero_is_the_earlier_loss_and_reports_no_term(self):
        base, base_parts = ht.hinge_loss(self.output, self.sample)
        for weights in ({}, {"story": 0.0}):
            total, parts = ht.hinge_loss(self.output, self.sample, None, weights)
            self.assertEqual(float(total), float(base))
            self.assertEqual(parts, base_parts)
            self.assertNotIn("story", parts)

    def test_the_term_is_the_huber_of_the_story_drift_and_the_total_contains_it(self):
        base, base_parts = ht.hinge_loss(self.output, self.sample)
        total, parts = ht.hinge_loss(self.output, self.sample, None, {"story": 0.5})
        expected = F.huber_loss(ht.story_drift(self.output["floor_drift"]), ht.story_drift(self.sample["floor_drift"]),
                                delta=ht.STORY_DELTA)
        self.assertAlmostEqual(parts["story"], float(expected), places=9)
        self.assertAlmostEqual(float(total), float(base) + 0.5 * float(expected), places=6)
        self.assertAlmostEqual(parts["data_total"], float(base), places=9)
        self.assertAlmostEqual(parts["total"], float(total), places=6)
        for name in ("moment", "plastic", "peak", "floor"):
            self.assertEqual(parts[name], base_parts[name])

    def test_unknown_floors_are_left_out_and_a_record_without_floors_gives_zero(self):
        sample = {**self.sample, "floor_drift": self.sample["floor_drift"].clone()}
        sample["floor_drift"][0] = float("nan")
        total, parts = ht.hinge_loss(self.output, sample, None, {"story": 1.0})
        self.assertTrue(torch.isfinite(total))
        pred, ref = ht.story_drift(self.output["floor_drift"]), ht.story_drift(sample["floor_drift"])
        seen = torch.isfinite(ref)
        self.assertAlmostEqual(parts["story"], float(F.huber_loss(pred[seen], ref[seen], delta=ht.STORY_DELTA)), places=9)
        sample["floor_drift"][:] = float("nan")
        total, parts = ht.hinge_loss(self.output, sample, None, {"story": 1.0})
        self.assertEqual(parts["story"], 0.0)
        self.assertTrue(torch.isfinite(total))

    def test_the_gradient_reaches_the_floor_prediction_and_only_it(self):
        output = {k: v.clone().requires_grad_(True) for k, v in self.output.items()}
        total, parts = ht.hinge_loss(output, self.sample, None, {"story": 1.0})
        total.backward()
        base_out = {k: v.clone().requires_grad_(True) for k, v in self.output.items()}
        base, _ = ht.hinge_loss(base_out, self.sample)
        base.backward()
        self.assertGreater(float((output["floor_drift"].grad - base_out["floor_drift"].grad).abs().sum()), 0.0)
        self.assertTrue(torch.equal(output["plastic"].grad, base_out["plastic"].grad))
        self.assertTrue(torch.equal(output["moment_ratio"].grad, base_out["moment_ratio"].grad))
        self.assertTrue(torch.isfinite(output["floor_drift"].grad).all())

    def test_a_perfect_prediction_scores_zero(self):
        output = {**self.output, "floor_drift": self.sample["floor_drift"].clone()}
        _total, parts = ht.hinge_loss(output, self.sample, None, {"story": 1.0})
        self.assertEqual(parts["story"], 0.0)

    def test_it_works_with_the_imk_terms_on(self):
        imk = {"weights": {"imk_preyield": 0.1}, "indicator": "both"}
        sample = {**self.sample, "spring_class": torch.zeros(5, dtype=torch.long),
                  "backbone": torch.zeros(5)}
        base, _ = ht.hinge_loss(self.output, self.sample)
        try:
            total, parts = ht.hinge_loss(self.output, sample, None, {"story": 0.5}, imk)
        except KeyError:
            self.skipTest("the fixture has no inputs for the IMK terms")
        self.assertAlmostEqual(parts["data_total"], float(base), places=6)


class StoryScore(unittest.TestCase):
    def test_the_r2_is_one_minus_summed_mse_over_summed_variance_of_the_histories(self):
        total_se, total_var, n, score = 0.0, 0.0, 0, ht.StoryScore()
        for seed in range(3):
            output, sample = outputs(rows=20 + seed, floors=3, seed=seed)
            sample["floor_drift"][0] = float("nan")
            score.add(output, sample)
            pred, ref = ht.story_drift(output["floor_drift"]).double(), ht.story_drift(sample["floor_drift"]).double()
            for f in range(3):
                for d in range(2):
                    rows = torch.isfinite(ref[:, f, d])
                    total_se += float(((pred[rows, f, d] - ref[rows, f, d]) ** 2).mean())
                    total_var += float(ref[rows, f, d].var(unbiased=False))
                    n += 1
        report = score.summary()
        self.assertEqual(report["histories"], n)
        self.assertAlmostEqual(report["r2"], 1.0 - total_se / total_var, places=10)

    def test_without_data_the_r2_is_unknown(self):
        output, sample = outputs(floors=2)
        sample["floor_drift"][:] = float("nan")
        score = ht.StoryScore()
        score.add(output, sample)
        self.assertEqual(score.summary(), {"histories": 0, "r2": None})


class Trainer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inventory, _ = study_tests.write_cohort(self.root, study_tests.COHORT)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            trainer.main([str(a) for a in argv])
        return text.getvalue()

    def base(self, output, epochs=2, *more):
        return ["--inventory", self.inventory, "--output", output, "--hinge-cell", "gru", "--seed", 3, "--epochs", epochs,
                "--device", "cpu", "--springs-per-step", 6, "--hidden", 16, "--graph-layers", 1, "--frame-hidden", 16,
                "--frame-out", 8, "--hinge-embed", 8, "--hinge-hidden", 8, "--checkpoint-every", 1, "--no-evaluate-train", *more]

    def history(self, output):
        return json.loads((output / "history.json").read_text(encoding="utf-8"))

    def test_the_run_reports_the_story_r2_and_the_default_has_no_term(self):
        output = self.root / "off"
        self.run_main(*self.base(output))
        row = self.history(output)[-1]
        self.assertNotIn("story", row["validation"])
        self.assertIn("r2", row["validation_accuracy"]["story"])
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))["settings"]
        self.assertEqual(config["story_weight"], 0.0)

    def test_a_weight_adds_the_term_and_selects_without_it(self):
        output = self.root / "on"
        text = self.run_main(*self.base(output, 2, "--story-weight", "0.5"))
        row = self.history(output)[-1]
        self.assertIn("story", row["train"])
        self.assertAlmostEqual(row["validation"]["total"],
                               row["validation"]["data_total"] + 0.5 * row["validation"]["story"], places=5)
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))["settings"]
        self.assertEqual(config["selection_rule"], trainer.STORY_SELECTION_RULE)
        self.assertIn("story", text)
        self.assertTrue((output / "evaluation" / "validation_summary.json").is_file())

    def test_the_weight_is_part_of_the_resume_check_and_an_older_run_reads_as_off(self):
        output = self.root / "resume"
        self.run_main(*self.base(output, 1))
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(output, 1, "--story-weight", "0.5"), "--resume")
        saved = st.load_checkpoint(output / "last.pt")
        del saved["settings"]["story_weight"]
        st.save_checkpoint(output / "last.pt", **{k: v for k, v in saved.items() if k != "schema"})
        (output / "resources.json").unlink()
        (output / "evaluation").rename(output / "evaluation_first")
        self.run_main(*self.base(output, 1), "--resume")
        self.assertTrue((output / "resources.json").is_file())

    def test_a_negative_weight_is_refused(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main(*self.base(self.root / "neg", 1, "--story-weight", "-0.1"))


if __name__ == "__main__":
    unittest.main()
