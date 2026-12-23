"""Hinge ablation settings, parameter accounting and paired validation summaries."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_hinge_study as trainer  # noqa: E402
import compare_hinge_study as compare  # noqa: E402


def settings(*flags, cell="gru"):
    args = trainer.parse(["--inventory", "inventory.json", "--output", "out", "--hinge-cell", cell,
                          "--seed", "1", "--device", "cpu", *flags])
    return trainer.settings(args, SimpleNamespace(sha256="example", modal_slots=11))


class HingeAblationCLI(unittest.TestCase):
    def test_flags_default_off_and_change_resume_identity_individually(self):
        baseline = settings()
        for key in ("role_split", "film", "story_context"):
            self.assertIs(baseline[key], False)
            enabled = settings("--" + key.replace("_", "-"))
            self.assertEqual(trainer.st.incompatibilities(baseline, enabled, trainer.RESUME_KEYS), [key])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            settings("--role-split", cell="lstm")

    def test_split_hinge_subtotal_includes_each_gru_and_one_initializer(self):
        model = trainer.HingeModel(11, 21, 64, 11, 8, graph_layers=3, hinge_hidden=80,
                                   role_split=True, film=True, story_context=True)
        counts = trainer.parameter_counts(model)
        subtotal = counts["beam_gru"] + counts["col_gru"] + counts["hinge_start"]
        self.assertEqual(counts["hinge_cell_and_its_initializers"], subtotal)
        self.assertLessEqual(counts["total"], 1_000_000)

    def test_comparison_never_pairs_a_split_gru_with_the_baseline_lstm(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            runs = []
            for name, config in (("split", settings("--role-split")), ("lstm", settings(cell="lstm")),
                                 ("baseline", settings())):
                folder = root / name
                (folder / "evaluation").mkdir(parents=True)
                if name == "baseline":  # config written before the ablation switches existed
                    for key in trainer.ABLATION_DEFAULTS:
                        config.pop(key)
                params = {"total": 100, "hinge_cell_and_its_initializers": 20}
                resources = {"best_epoch": 1, "epochs": 1, "train_seconds_per_epoch_median": 1}
                scores = {"moment_rmse": 1.0, "plastic_rmse": 0.5}
                summary = {"buildings": 1, "records": 1, "overall_buildings_weighted_equally": {"all": scores}}
                for path, data in (("config.json", {"settings": config, "parameters": params}),
                                   ("resources.json", resources), ("evaluation/validation_summary.json", summary)):
                    (folder / path).write_text(json.dumps(data), encoding="utf-8")
                runs.append(str(folder))
            compare.main([str(root / "mixed"), *runs[:2]])
            self.assertNotIn("1 pair(s)", (root / "mixed.md").read_text(encoding="utf-8"))
            compare.main([str(root / "paired"), *runs])
            self.assertIn("1 pair(s)", (root / "paired.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
