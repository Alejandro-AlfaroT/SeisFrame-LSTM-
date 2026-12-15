"""The per-epoch accuracy measures of the hinge trainer (hinge_training.Accuracy)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rc_hybrid_surrogate.hinge_data import SPRING_CLASSES  # noqa: E402
from rc_hybrid_surrogate.hinge_training import ACCURACY_LEVEL, Accuracy  # noqa: E402


def sample_of(rows=50, springs=8):
    generator = torch.Generator().manual_seed(3)
    moment = torch.randn(rows, springs, generator=generator)
    plastic = torch.zeros(rows, springs)
    plastic[rows // 2:, ::2] = 4.0 * ACCURACY_LEVEL                # every second spring yields
    return {"moment_ratio": moment, "plastic": plastic,
            "spring_class": torch.arange(springs) % len(SPRING_CLASSES)}


class AccuracyTest(unittest.TestCase):
    def test_perfect_prediction_scores_one(self):
        sample, accuracy = sample_of(), Accuracy()
        accuracy.add({"moment_ratio": sample["moment_ratio"].clone(), "plastic": sample["plastic"].clone()}, sample)
        row = accuracy.summary()["all"]
        self.assertEqual(row["hinges"], 8)
        for key in ("moment_r2", "plastic_r2", "yield_recall", "yield_precision"):
            self.assertAlmostEqual(row[key], 1.0, places=12)

    def test_time_mean_prediction_scores_zero_and_misses_yield(self):
        sample, accuracy = sample_of(), Accuracy()
        output = {"moment_ratio": sample["moment_ratio"].mean(dim=0, keepdim=True).expand_as(sample["moment_ratio"]),
                  "plastic": torch.zeros_like(sample["plastic"])}
        accuracy.add(output, sample)
        row = accuracy.summary()["all"]
        self.assertAlmostEqual(row["moment_r2"], 0.0, places=12)
        self.assertEqual(row["yield_recall"], 0.0)
        self.assertIsNone(row["yield_precision"])                   # nothing was predicted to yield

    def test_index_selects_the_springs_and_classes_are_separate(self):
        sample, accuracy = sample_of(), Accuracy()
        index = torch.tensor([0, 4])                                # both of the first class, both yielding
        output = {"moment_ratio": sample["moment_ratio"][:, index], "plastic": sample["plastic"][:, index]}
        accuracy.add(output, sample, index)
        summary = accuracy.summary()
        self.assertEqual(set(summary), {"all", SPRING_CLASSES[0]})
        self.assertEqual(summary[SPRING_CLASSES[0]]["hinges"], 2)
        self.assertAlmostEqual(summary[SPRING_CLASSES[0]]["yield_recall"], 1.0)

    def test_sums_add_over_samples(self):
        sample, accuracy = sample_of(), Accuracy()
        output = {"moment_ratio": sample["moment_ratio"] + 0.1, "plastic": sample["plastic"].clone()}
        accuracy.add(output, sample)
        once = accuracy.summary()["all"]["moment_r2"]
        accuracy.add(output, sample)
        twice = accuracy.summary()["all"]
        self.assertAlmostEqual(twice["moment_r2"], once, places=12)
        self.assertEqual(twice["hinges"], 16)


if __name__ == "__main__":
    unittest.main()
