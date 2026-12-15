"""The recorded OpenSees response history of a training, validation or test building, for comparison with a prediction.

The sample folders already hold, for every recorded run of every training, validation and test building, the
OpenSees moment and rotation of every hinge spring and the floor displacements on the same 0.02 s clock as the model
(the training target; for a test building, the scored target). Nothing is analysed here and nothing is written: the stored run is read as it is.

A prediction has a recorded case when all of these hold:
  1. its project is an accepted design opened as designed (not edited, not typed);
  2. the design is a training or validation building of the checkpoint's inventory, or a held-out test building of
     the scored test inventory (surrogate.attach_test), and the run is one of that inventory's records;
  3. one of the building's stored runs used the same two records with the same scale factors;
  4. the scaled accelerations the prediction was given are bit-identical to the ones stored with that run;
  5. the stored run has the prediction's number of 0.02 s steps, and its design lists the springs and floors in the
     project's order (member tag, end, bending axis);
  6. the stored run's history file is on this computer (a portable copy may leave the histories out).
Otherwise the reason is reported and no comparison is shown.

Of the stored arrays, the floor displacement is recorded from the first step after gravity: the gravity row (t = 0) is
blank (NaN) in every stored run, and floor rotation about Z was not recorded (NaN throughout).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import paths

paths.use_surrogate()
from rc_hybrid_surrogate import hinge_sample as hs          # noqa: E402  (numpy only)

SPLITS = ("train", "validation", "test")
SCALE_TOLERANCE = 1e-9                 # relative: a stored scale factor is matched to round-off only
SPRING_KEYS = ("spring_member_tag", "spring_end_id", "spring_axis_direction")


@dataclass(frozen=True)
class Recorded:
    """One stored OpenSees run: its inventory entry, its json, and per spring the moment ratio M / My and plastic
    rotation (in hs.ROTATION_UNIT) by the exact transform of hinge_sample.targets, the moment and rotation as stored,
    and the floor displacement X, Y (rows, floors, 2) in inches."""
    entry: dict
    meta: dict
    ratio: np.ndarray
    plastic: np.ndarray
    moment: np.ndarray
    rotation: np.ndarray
    floor_disp_in: np.ndarray

    def describe(self):
        gm = self.meta["ground_motion"]
        e = self.entry
        return {"run_id": e["run_id"], "event": e["event"], "intensity": e.get("intensity"), "split": e["split"],
                "campaign": e.get("campaign"), "device": e.get("device"), "rows": int(e["rows"]),
                "record_x": gm["record_x"], "record_y": gm["record_y"],
                "scale_x": float(gm["scale_factor"]), "scale_y": float(gm.get("scale_factor_y", gm["scale_factor"])),
                "rule_check_passed": e.get("rule_check_passed"), "not_finite": e.get("not_finite"),
                "review_flags": e.get("review_flags") or [],
                "source": "the stored OpenSees response history of this building and motion (the model's training "
                          "or validation sample, or a held-out test record), read as stored"}


def _run_files(entry):
    folder = Path(entry["design_folder"])
    return folder, folder / hs.RUNS_DIR / f"{entry['run_id']}.npz", folder / hs.RUNS_DIR / f"{entry['run_id']}.json"


def _entries(inventory, design_id):
    inventory.require_allowed(design_id)
    return [e for e in inventory.samples(design_id) if e.get("split") in SPLITS]


def cases(inventory, design_id):
    """The recorded runs of an allowed building: record pair, exact scale factors and length, for the motion dialog."""
    out = []
    for entry in _entries(inventory, design_id):
        _folder, _npz, run_json = _run_files(entry)
        gm = json.loads(run_json.read_text(encoding="utf-8"))["ground_motion"]
        out.append({"run_id": entry["run_id"], "event": entry["event"], "intensity": entry.get("intensity"),
                    "split": entry["split"], "campaign": entry.get("campaign"), "rows": int(entry["rows"]),
                    "duration_sec": (int(entry["rows"]) - 1) * hs.CLOCK_DT,
                    "record_x": gm["record_x"], "record_y": gm["record_y"], "scale_x": float(gm["scale_factor"]),
                    "scale_y": float(gm.get("scale_factor_y", gm["scale_factor"]))})
    return out


def _same(a, b):
    a, b = float(a), float(b)
    return abs(a - b) <= SCALE_TOLERANCE * max(1.0, abs(a), abs(b))


def base_design_of(project_meta):
    """The accepted design a project opens as designed, or (None, reason) for an edited or typed one."""
    if project_meta.get("spec"):
        return None, "typed building: OpenSees never analysed it, so there is no recorded response history"
    if project_meta.get("edits"):
        return None, ("edited design: the recorded OpenSees response histories belong to the accepted design, not "
                      "to this edit")
    return project_meta.get("base_design_id") or project_meta["design_id"], None


def find(inventory, project_meta, run_meta, prediction, design):
    """(Recorded, None) for the stored run this prediction reproduces, else (None, reason)."""
    design_id, reason = base_design_of(project_meta)
    if design_id is None:
        return None, reason
    if design_id not in inventory.allowed:
        return None, "not a training, validation or test building of this model"
    motion = run_meta["motion"]
    pair = [c for c in cases(inventory, design_id)
            if c["record_x"] == motion["record_x"] and c["record_y"] == motion["record_y"]]
    match = [c for c in pair if _same(c["scale_x"], motion["scale_x"]) and _same(c["scale_y"], motion["scale_y"])]
    if not match:
        if pair:
            return None, ("this building was recorded under this record pair at scale "
                          + ", ".join(f"{c['scale_x']:.4f}" for c in pair)
                          + "; this prediction used another scale (choose the recorded case in the ground-motion dialog)")
        return None, ("this building was not analysed under this record pair; its recorded cases are listed in the "
                      "ground-motion dialog")
    entry = next(e for e in _entries(inventory, design_id) if e["run_id"] == match[0]["run_id"])
    folder, npz, _json = _run_files(entry)
    if not npz.exists():
        return None, (f"the stored OpenSees response history of {entry['run_id']} is not on this computer (a portable "
                      "copy without the OpenSees histories); not compared")
    stored = hs.load_design(folder)
    run = hs.load_run(stored, entry["run_id"])
    for key, mine in (("gm_acc_x_in_s2", prediction.get("acc_x_in_s2")), ("gm_acc_y_in_s2", prediction.get("acc_y_in_s2"))):
        if mine is None or not np.array_equal(np.asarray(run.arrays[key]), np.asarray(mine)):
            return None, (f"the stored run {entry['run_id']} used the same records and scales, but its applied "
                          f"acceleration ({key}) is not bit-identical to this prediction's; not compared")
    rows = int(prediction["moment_ratio"].shape[0])
    if len(run.arrays["time_sec"]) != rows:
        return None, f"the stored run has {len(run.arrays['time_sec'])} steps and the prediction {rows}; not compared"
    for key in SPRING_KEYS:
        if not np.array_equal(np.asarray(stored.arrays[key]), np.asarray(design.arrays[key])):
            return None, f"the stored design lists its springs in another order ({key}); not compared"
    if not np.array_equal(np.asarray(stored.arrays["floor_elevation_in"]), np.asarray(design.arrays["floor_elevation_in"])):
        return None, "the stored design has other floors; not compared"
    ratio, plastic = hs.targets(stored, run)
    floor = np.asarray(run.arrays["floor_disp_in"], dtype=np.float32)[:, :, :2]
    return Recorded(entry=entry, meta=run.meta, ratio=ratio, plastic=plastic,
                    moment=np.asarray(run.arrays["moment_kip_in"]), rotation=np.asarray(run.arrays["rotation_rad"]),
                    floor_disp_in=floor), None


def nrmse_peak(predicted, recorded):
    """RMSE of a history over the largest |recorded| value (Andro, 2026-11-24): the plastic rotation error measure of
    the figures (research/model_status_20261124/hysteresis/draw_imk_hysteresis.nrmse_peak)."""
    peak = float(np.max(np.abs(recorded)))
    return float(np.sqrt(np.mean((np.asarray(predicted, dtype=float) - np.asarray(recorded, dtype=float)) ** 2))) / peak \
        if peak > 0 else None


def r2(predicted, recorded):
    """Coefficient of determination of a history against the recorded one."""
    recorded = np.asarray(recorded, dtype=float)
    total = float(np.sum((recorded - recorded.mean()) ** 2))
    return 1.0 - float(np.sum((np.asarray(predicted, dtype=float) - recorded) ** 2)) / total if total > 0 else None
