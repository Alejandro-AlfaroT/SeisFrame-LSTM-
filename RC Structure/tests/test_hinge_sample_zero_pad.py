"""The stored ground motion of a run whose two components differ in length (2026-11-17).

The analysis runs until the longer component ends and applies zero ground acceleration along the shorter one after its
last sample (an OpenSees Path series without -useLast). The run part therefore stores the shorter component with
zeros appended up to the length of the longer one (Data_Generation.Hinge_Sample_Export._applied_motion), and says so
in its description; a pair of equal lengths is stored as before. Checked here on synthetic records, and on the grouped
fixture frame: a run under a pair of unequal lengths is written, passes Hinge_Sample.validate_run (which still
requires equal lengths) and reads back with the padded tail zero and the recorded samples unchanged.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grouped_fixture as gf                                                   # noqa: E402  (puts RC Structure on the path)
import Ground_Motion_Main as gm                                                # noqa: E402
from Analysis import NTHA as ntha                                               # noqa: E402
from Data_Generation import Hinge_Sample as hs                                 # noqa: E402
from Data_Generation import Hinge_Sample_Export as export                      # noqa: E402
from Loads.Ground_Motion import GroundMotionRecord, to_in_per_sec2             # noqa: E402
from Model import IMK_Materials as mm                                          # noqa: E402
from Model import IMK_Spring_Mapping as mapping                                # noqa: E402
from Model import Member_Groups as mg                                           # noqa: E402

DT, POINTS, SHORTER_BY = 0.01, 240, 3
RAYLEIGH = (0.48213780647869015, 0.005139311596762881)       # 5 % at modes 1 and 3 of the fixture frame
DETERIORATION = "haselton_2008"                               # see test_ntha_history_storage.py


def pulse(points, scale, phase=0.0):
    t = np.arange(points) * DT
    return scale * np.sin(2.0 * np.pi * t / 0.5 + phase) * np.exp(-((t - 0.8) / 0.45) ** 2)


def stored(record):
    """The component as the run part stored it before 2026-11-17 (no padding)."""
    return to_in_per_sec2(record.scaled_acceleration, record.units).astype(np.float32)


def same_bits(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


class Padding(unittest.TestCase):
    def setUp(self):
        self.long = GroundMotionRecord("LONG", DT, pulse(POINTS, 1.2), units="g", scale_factor=0.8)
        self.short = GroundMotionRecord("SHORT", DT, pulse(POINTS - SHORTER_BY, 0.9, 0.4), units="g", scale_factor=0.8)

    def test_a_pair_of_equal_lengths_is_stored_as_before(self):
        other = GroundMotionRecord("OTHER", DT, pulse(POINTS, 0.9, 0.4), units="g", scale_factor=0.8)
        applied, padding = export._applied_motion(self.long, other)
        self.assertIsNone(padding)
        self.assertTrue(same_bits(applied[0], stored(self.long)))
        self.assertTrue(same_bits(applied[1], stored(other)))

    def test_the_shorter_component_gets_zeros_up_to_the_longer_length(self):
        for x, y, which in ((self.short, self.long, "x"), (self.long, self.short, "y")):
            with self.subTest(shorter=which):
                applied, padding = export._applied_motion(x, y)
                self.assertEqual([len(a) for a in applied], [POINTS, POINTS])
                index = "xy".index(which)
                short, long_ = applied[index], applied[1 - index]
                self.assertEqual(short.dtype, np.float32)
                self.assertTrue(same_bits(short[:POINTS - SHORTER_BY], stored(self.short)))
                self.assertTrue(same_bits(short[POINTS - SHORTER_BY:], np.zeros(SHORTER_BY, dtype=np.float32)))
                self.assertTrue(same_bits(long_, stored(self.long)))
                self.assertEqual({k: padding[k] for k in ("component", "record_samples", "zeros_appended", "stored_samples")},
                                 {"component": which, "record_samples": POINTS - SHORTER_BY,
                                  "zeros_appended": SHORTER_BY, "stored_samples": POINTS})

    def test_unequal_lengths_on_different_steps_are_refused(self):
        coarse = GroundMotionRecord("COARSE", 2 * DT, pulse(POINTS // 2, 0.9), units="g")
        with self.assertRaises(hs.SampleError):
            export._applied_motion(self.long, coarse)


class FixtureRun(unittest.TestCase):
    """The fixture frame under a pair whose Y component is SHORTER_BY samples shorter: written, valid, read back."""

    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp(prefix="zero_pad_"))
        with gf.frame(IMK_ENERGY_MAPPING_MODE=mm.CANONICAL_BASELINE_VERSION,
                      IMK_MEMBER_SPRING_CALIBRATION=mapping.FROZEN_V2, NTHA_HINGE_HISTORY_STRIDE=1,
                      IMK_DETERIORATION_MODE=DETERIORATION):
            mg.install(gf.changed_state())
            _gravity, reference_modes, modes, _check, _tangent = gm.build_gravity_modal_state()
            design, design_meta = export.design_from_domain("fixture", modes)
            cls.record_x = GroundMotionRecord("PULSE_X", DT, pulse(POINTS, 1.0), units="g")
            cls.record_y = GroundMotionRecord("PULSE_Y", DT, pulse(POINTS - SHORTER_BY, 0.8, phase=0.7), units="g")
            cls.results = ntha.run_ntha(cls.record_x, record_y=cls.record_y, modal_results=reference_modes,
                                        hinge_history_stride=1, rayleigh_coefficients=RAYLEIGH)
            run, meta = export.run_from_results(cls.results, design, cls.record_x, cls.record_y, dt_sec=DT, event="pulse")
        hs.write_design(cls.folder / "fixture", design, design_meta)
        hs.write_run(cls.folder / "fixture", "pulse_unequal", run, meta)
        cls.arrays, cls.meta = hs.read_run(cls.folder / "fixture", "pulse_unequal", springs=len(design["spring_material_tag"]))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)

    def test_the_analysis_ran_to_the_end_of_the_longer_component(self):
        self.assertEqual(self.results["status"]["npts_requested"], POINTS)
        self.assertTrue(self.meta["analysis"]["completed"])

    def test_the_run_reads_back_with_equal_components_and_a_zero_tail(self):
        x, y = self.arrays["gm_acc_x_in_s2"], self.arrays["gm_acc_y_in_s2"]
        self.assertEqual((len(x), len(y)), (POINTS, POINTS))
        self.assertTrue(same_bits(x, stored(self.record_x)))
        self.assertTrue(same_bits(y[:POINTS - SHORTER_BY], stored(self.record_y)))
        self.assertTrue(np.all(y[POINTS - SHORTER_BY:] == 0.0))

    def test_the_description_says_what_was_padded(self):
        padded = self.meta["ground_motion"]["zero_padded"]
        self.assertEqual((padded["component"], padded["zeros_appended"], padded["record_samples"]),
                         ("y", SHORTER_BY, POINTS - SHORTER_BY))
        self.assertIn("useLast", padded["rule"])
        json.dumps(self.meta, default=hs._plain)

    def test_validate_run_still_refuses_components_of_different_lengths(self):
        arrays = dict(self.arrays)
        arrays["gm_acc_y_in_s2"] = arrays["gm_acc_y_in_s2"][:POINTS - SHORTER_BY]
        with self.assertRaises(hs.SampleError):
            hs.validate_run(arrays, self.meta, self.arrays["moment_kip_in"].shape[1])


if __name__ == "__main__":
    unittest.main()
