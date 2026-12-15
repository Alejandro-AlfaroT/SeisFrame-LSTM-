"""IMK-derived hysteresis of the evaluation figures (2026-11-24): the replay of a rotation history through a spring's
installed material, and the figure that uses it beside the unchanged plot_example."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

MODEL_ROOT = Path(__file__).resolve().parents[1]
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from rc_hybrid_surrogate import hinge_evaluation as he  # noqa: E402
from rc_hybrid_surrogate import hinge_sample as hs  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hinge_fixture  # noqa: E402

HAS_OPENSEES = importlib.util.find_spec("openseespy") is not None
KE, FY = 5.0e7, 12000.0


def command_row():
    values = {"ke": KE, "dp_pos": 0.05, "dpc_pos": 0.10, "du_pos": 0.20, "fy_pos": FY, "fmax_fy_pos": 1.10,
              "fres_fy_pos": 0.2, "dp_neg": 0.05, "dpc_neg": 0.10, "du_neg": 0.20, "fy_neg": FY, "fmax_fy_neg": 1.10,
              "fres_fy_neg": 0.2, "lamda_s": 100.0, "lamda_c": 100.0, "lamda_a": 100.0, "lamda_k": 100.0,
              "c_s": 1.0, "c_c": 1.0, "c_a": 1.0, "c_k": 1.0, "d_pos": 1.0, "d_neg": 1.0}
    out = np.zeros(len(hs.COMMAND_FIELDS))
    for name, value in values.items():
        out[hs.COMMAND_FIELDS.index(name)] = value
    return out


@unittest.skipUnless(HAS_OPENSEES, "openseespy is not installed")
class ImkMomentTest(unittest.TestCase):
    def test_elastic_branch_is_ke_times_rotation(self):
        rotation = np.linspace(0.0, 0.5 * FY / KE, 20)
        moment = he.imk_moment(9001, command_row(), rotation)
        np.testing.assert_allclose(moment, KE * rotation, rtol=1e-9, atol=1e-6)

    def test_cycles_past_yield_stay_under_the_capping_strength(self):
        rotation = 0.03 * np.sin(np.linspace(0.0, 6.0 * np.pi, 400))
        moment = he.imk_moment(9002, command_row(), rotation)
        self.assertLessEqual(float(np.max(np.abs(moment))), 1.10 * FY * (1.0 + 1e-6))
        self.assertGreater(float(np.max(np.abs(moment))), 0.99 * FY)


class ImkExampleFigureTest(unittest.TestCase):
    def test_figure_is_written_beside_the_plain_one(self):
        with tempfile.TemporaryDirectory() as root:
            folder = hinge_fixture.write_design(root, "d_imk_example")
            design = hs.load_design(folder)
            run = hs.load_run(design, "r1")
            tm, tp = (np.asarray(a, dtype=float) for a in hs.targets(design, run))
            metrics = {"plastic_peak_pos_true": np.clip(tp.max(axis=0), 0.0, None),
                       "plastic_peak_neg_true": np.clip(-tp.min(axis=0), 0.0, None)}
            example = {"design": design, "prediction": (0.9 * tm, 0.9 * tp), "reference": (tm, tp),
                       "spring_class": np.zeros(design.springs, dtype=int), "metrics": metrics}
            calls = []

            def elastic(tag, command, rotation):
                calls.append(int(tag))
                return np.asarray(rotation) * float(command[hs.KE])

            path = Path(root) / "example_imk.png"
            chosen = he.plot_example_imk(path, example, "fixture", moment_from_rotation=elastic)
            self.assertTrue(path.exists() and path.stat().st_size > 0)
            self.assertEqual(len(chosen), 1)
            self.assertEqual(calls, [int(design.arrays["spring_material_tag"][chosen[0]])])
            plain = Path(root) / "example.png"
            self.assertEqual(he.plot_example(plain, example, "fixture"), chosen)


if __name__ == "__main__":
    unittest.main()
