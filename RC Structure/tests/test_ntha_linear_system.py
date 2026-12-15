"""The linear system of the response-history analysis (Analysis.NTHA linear_system, 2026-11-16).

The grouped fixture frame is analysed under the same yielding biaxial pulse without the argument, with
"band_general" and with "umfpack". The default must be the earlier analysis bit for bit; UmfPack must give the same
convergence path and agree with it within TOLERANCE of the peaks (a measured property of this frame, not a proof for
every building). Unknown systems are refused; the exporter's default is band_general, and only a run made with another
system names it in its description.

All analyses get the same Rayleigh coefficients (RAYLEIGH): the eigen analysis is not repeatable to the last bit
within one process (its periods move by about 1e-9 between successive builds, measured 2026-11-16), and coefficients
from each build's own modes would make the histories differ for that reason alone.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                   # noqa: E402  (puts RC Structure on the path)
import Ground_Motion_Main as gm                                                # noqa: E402
from Analysis import NTHA as ntha                                               # noqa: E402
from Loads.Ground_Motion import GroundMotionRecord                             # noqa: E402
from Model import IMK_Materials as mm                                          # noqa: E402
from Model import IMK_Spring_Mapping as mapping                                # noqa: E402
from Model import Member_Groups as mg                                           # noqa: E402

RC = Path(__file__).resolve().parents[1]
DT, POINTS = 0.01, 240
HISTORIES = ("hinge_rotation_history", "hinge_moment_history", "floor_disp_history")
TOLERANCE = 1e-7          # largest difference over the peak magnitude of the history (measured 2.7e-9 rotation and
                          # 4.9e-9 moment on this frame, 2026-11-16; round-off amplified by the penalty constraints)
RAYLEIGH = (0.48213780647869015, 0.005139311596762881)       # 5 % at modes 1 and 3 of the fixture frame
# The frozen spring calibration requires this mode. It is set explicitly because a test run earlier in the same
# process can leave Structure_Parameters on another mode (seen in the whole suite, 2026-11-16).
DETERIORATION = "haselton_2008"


def pulse(scale, phase=0.0):
    t = np.arange(POINTS) * DT
    return scale * np.sin(2.0 * np.pi * t / 0.5 + phase) * np.exp(-((t - 0.8) / 0.45) ** 2)


def analysed(**system):
    with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION, IMK_MEMBER_SPRING_CALIBRATION=mapping.FROZEN_V2,
                  NTHA_HINGE_HISTORY_STRIDE=1, IMK_DETERIORATION_MODE=DETERIORATION):
        mg.install(gf.changed_state())
        _gravity, reference_modes, _modes, _check, _tangent = gm.build_gravity_modal_state()
        record_x = GroundMotionRecord("PULSE_X", DT, pulse(1.4), units="g")
        record_y = GroundMotionRecord("PULSE_Y", DT, pulse(1.0, phase=0.7), units="g")
        results = ntha.run_ntha(record_x, record_y=record_y, modal_results=reference_modes, hinge_history_stride=1,
                                rayleigh_coefficients=RAYLEIGH, **system)
    return {name: np.array(results[name], dtype=float) for name in HISTORIES}, results["status"], \
        list(results["hinge_history_strategy"])


class Systems(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.none = analysed()
        cls.band = analysed(linear_system="band_general")
        cls.umf = analysed(linear_system="umfpack")

    def test_the_default_is_the_banded_solver_bit_for_bit(self):
        for name in HISTORIES:
            with self.subTest(name=name):
                self.assertEqual(self.none[0][name].tobytes(), self.band[0][name].tobytes())
        self.assertEqual(self.none[2], self.band[2])

    def test_umfpack_follows_the_banded_solver(self):
        self.assertEqual(self.umf[2], self.band[2])                    # the same strategy at every step
        self.assertEqual(self.umf[1]["completed_steps"], self.band[1]["completed_steps"])
        for name in HISTORIES:
            with self.subTest(name=name):
                band, umf = self.band[0][name], self.umf[0][name]
                self.assertEqual(band.shape, umf.shape)
                scale = float(np.max(np.abs(band)))
                self.assertGreater(scale, 0.0)
                self.assertLess(float(np.max(np.abs(umf - band))) / scale, TOLERANCE)


class Refusals(unittest.TestCase):
    def test_an_unknown_system_is_refused_before_the_analysis(self):
        with self.assertRaises(ValueError):
            ntha.run_ntha(None, linear_system="Mumps")

    def test_only_a_non_default_system_is_described(self):
        self.assertEqual(ntha.linear_system_record("band_general"), {})
        self.assertEqual(ntha.linear_system_record("umfpack")["linear_system"]["system"], ["UmfPack"])

    def test_the_exporter_defaults_to_the_banded_solver(self):
        sys.path.insert(0, str(RC / "tools" / "hinge_samples"))
        import export_design as ed
        captured = []
        common = ["run", "r.json.gz", "out", "--design-id", "d", "--result-id", "11", "--scale", "0.5", "--diagnostic"]
        with mock.patch.object(ed, "command_run", side_effect=lambda args: captured.append(args) or 0):
            ed.main(common)
            ed.main(common + ["--solver", "umfpack"])
        self.assertEqual([args.solver for args in captured], ["band_general", "umfpack"])


if __name__ == "__main__":
    unittest.main()
