"""What the interface shows of a prediction (numpy only; no model is loaded here).

Predicted by SeisFrame-LSTM: the moment ratio M / My and the plastic rotation of every hinge spring at every 0.02 s
step, and the floor displacement in X and Y (story drift follows from it). Derived here: the total spring rotation
(M / Ke + plastic rotation) and the IMK hysteresis, which is the predicted total rotation run through the hinge's own
installed IMKPeakOriented material (Andro's rule of 2026-11-24); the time histories stay as predicted.

When the prediction reproduces a recorded run of a training or validation building (recorded.find), the stored OpenSees
response history is given beside it on the same clock and scales: the same arrays for the 3D view, the recorded story
drift and roof displacement, and the errors (plastic rotation NRMSE = RMSE / recorded peak, Andro 2026-11-24).
"""

from __future__ import annotations

import base64
import threading

import numpy as np

from . import paths
from .recorded import nrmse_peak, r2

paths.use_surrogate()
from rc_hybrid_surrogate import hinge_sample as hs          # noqa: E402  (numpy only)

FRAME_ROWS = 5                       # clock rows (0.02 s) per animation frame: 0.1 s
MOMENT_BOUND = 1.15                  # the model's bound on |M / My|
IMK_MATERIAL = "IMKPeakOriented"     # the material of every training spring (Hinge_Sample.MATERIAL)
_OPENSEES = threading.Lock()


def floor_displacement_in(floor_drift_percent, floor_elevation_in):
    """Floor displacement (rows, floors, 2) in inches from the model's floor output (percent of floor elevation)."""
    return np.asarray(floor_drift_percent, dtype=float) / 100.0 * np.asarray(floor_elevation_in, dtype=float)[None, :, None]


def story_drift_percent(floor_disp_in, floor_elevation_in):
    """Story drift ratio (rows, stories, 2) in percent: the difference of neighbouring floors over the story height."""
    disp = np.asarray(floor_disp_in, dtype=float)
    elevation = np.asarray(floor_elevation_in, dtype=float)
    below = np.concatenate([np.zeros_like(disp[:, :1]), disp[:, :-1]], axis=1)
    heights = np.diff(np.concatenate([[0.0], elevation]))
    return 100.0 * (disp - below) / heights[None, :, None]


def ground_displacement_in(acc_in_s2, dt, times, corner_hz=0.1):
    """Ground displacement (in) at ``times`` from the applied acceleration, for drawing the moving ground only: the
    record is high-pass filtered at ``corner_hz`` (4th-order Butterworth, zero phase), integrated twice, and the
    displacement filtered again so no baseline drift remains. Not a model output; the model never reads it."""
    from scipy.signal import butter, filtfilt
    from scipy.integrate import cumulative_trapezoid
    acc = np.asarray(acc_in_s2, dtype=float)
    if len(acc) < 32:
        return np.zeros(len(times))
    b, a = butter(4, corner_hz, btype="highpass", fs=1.0 / float(dt))
    acc = filtfilt(b, a, acc)
    vel = cumulative_trapezoid(acc, dx=dt, initial=0.0)
    disp = filtfilt(b, a, cumulative_trapezoid(vel, dx=dt, initial=0.0))
    return np.interp(times, np.arange(len(disp)) * float(dt), disp, right=0.0)


def _bytes(values):
    return base64.b64encode(np.ascontiguousarray(values, dtype=np.uint8).tobytes()).decode("ascii")


def member_ends(design):
    """(end keys [(member index, end id)], spring -> end index): a column end holds two springs (two bending axes)."""
    a = design.arrays
    member_index = {int(t): i for i, t in enumerate(a["member_tag"])}
    keys, index_of, spring_end = [], {}, np.zeros(len(a["spring_member_tag"]), dtype=np.int64)
    for s, (tag, end) in enumerate(zip(a["spring_member_tag"], a["spring_end_id"])):
        key = (member_index[int(tag)], int(end))
        if key not in index_of:
            index_of[key] = len(keys)
            keys.append(key)
        spring_end[s] = index_of[key]
    return keys, spring_end


def _per_end(values, frames, spring_end, ends):
    """Per member end and frame the largest of ``values`` (rows, springs) over the end's springs."""
    out = np.zeros((len(frames), ends), dtype=np.float32)
    picked = values[frames]
    for s in range(values.shape[1]):
        np.maximum(out[:, spring_end[s]], picked[:, s], out=out[:, spring_end[s]])
    return out


def spring_roles(design):
    """Role of every spring: frame_beam, frame_column, gravity_beam or gravity_column."""
    a = design.arrays
    member_index = {int(t): i for i, t in enumerate(a["member_tag"])}
    member = np.array([member_index[int(t)] for t in a["spring_member_tag"]])
    system, kind = np.asarray(a["member_system"])[member], np.asarray(a["member_type"])[member]
    return np.array([("frame_" if sy == 0 else "gravity_") + ("column" if k == 0 else "beam") for sy, k in zip(system, kind)])


def scene(design, prediction, recorded=None):
    """The animation and the summaries of one run for the interface.

    frames: every FRAME_ROWS clock rows; floor displacement per frame (inches, X and Y); per member end and frame the
    largest |plastic rotation| of its springs (one byte, of ``plastic_scale_mrad``) and the largest |M / My| (one
    byte, of MOMENT_BOUND); story drift histories and peaks; the ground motion at 0.02 s."""
    a = design.arrays
    ratio, plastic, drift = prediction["moment_ratio"], prediction["plastic"], prediction["floor_drift"]
    rows = ratio.shape[0]
    frames = np.arange(0, rows, FRAME_ROWS)
    elevation = a["floor_elevation_in"]
    disp = floor_displacement_in(drift, elevation)
    story = story_drift_percent(disp, elevation)
    keys, spring_end = member_ends(design)
    ends = len(keys)
    p_mrad = np.abs(plastic[frames]) * 10.0                        # (frames, springs), 0.01 rad -> mrad
    m_abs = np.abs(ratio[frames])
    end_p = np.zeros((len(frames), ends), dtype=np.float32)
    end_m = np.zeros((len(frames), ends), dtype=np.float32)
    for s in range(ratio.shape[1]):
        e = spring_end[s]
        np.maximum(end_p[:, e], p_mrad[:, s], out=end_p[:, e])
        np.maximum(end_m[:, e], m_abs[:, s], out=end_m[:, e])
    p_peak_spring = np.abs(plastic).max(axis=0) * 10.0
    p_scale = float(max(p_peak_spring.max(), 1e-6))
    if recorded is not None:             # one colour scale for the prediction and OpenSees, so their colours compare
        p_scale = float(max(p_scale, np.abs(recorded.plastic).max() * 10.0))
    member_types = np.asarray(a["member_type"])
    member_system = np.asarray(a["member_system"])
    end_info = []
    for e, (member, end) in enumerate(keys):
        springs = np.flatnonzero(spring_end == e)
        governing = int(springs[np.argmax(p_peak_spring[springs])])
        end_info.append({"member": member, "end": end, "springs": springs.tolist(), "governing": governing,
                         "peak_plastic_mrad": round(float(p_peak_spring[springs].max()), 4),
                         "peak_moment_ratio": round(float(np.abs(ratio[:, springs]).max()), 4)})
    stride = 1                       # every 0.02 s step is sent: nothing thinned for the page
    acc_x, acc_y = prediction.get("acc_x_in_s2"), prediction.get("acc_y_in_s2")
    step_times = np.arange(rows) * hs.CLOCK_DT
    ground = None
    if acc_x is not None:
        dt = float(prediction["dt_sec"])
        ground = np.stack([ground_displacement_in(acc_x, dt, step_times), ground_displacement_in(acc_y, dt, step_times)], axis=1)
    roles = {"frame_beam": 0, "gravity_beam": 0, "frame_column": 0, "gravity_column": 0}
    yielded = {k: 0 for k in roles}
    for info in end_info:
        m = info["member"]
        role = ("frame_" if member_system[m] == 0 else "gravity_") + ("column" if member_types[m] == 0 else "beam")
        roles[role] += 1
        yielded[role] += info["peak_plastic_mrad"] > 1.0
    out = {
        "clock_dt": hs.CLOCK_DT, "rows": int(rows), "frame_rows": FRAME_ROWS, "frames": int(len(frames)),
        "ends": end_info, "plastic_scale_mrad": p_scale, "moment_bound": MOMENT_BOUND,
        "floor_disp_in": np.round(disp[frames], 4).tolist(),
        # Every 0.02 s step of the model, for the motion of the building: no thinning and no interpolation.
        "floor_disp_step_in": np.round(disp, 4).tolist(),
        "ground_disp_in": None if ground is None else np.round(ground, 3).tolist(),
        "ground_basis": "ground displacement for drawing only: the applied acceleration high-pass filtered at 0.1 Hz and "
                        "integrated twice (not a model output)",
        "end_plastic": _bytes(np.clip(np.round(end_p / p_scale * 255.0), 0, 255)),
        "end_moment": _bytes(np.clip(np.round(end_m / MOMENT_BOUND * 255.0), 0, 255)),
        "story_drift": {"time_stride": stride, "x": np.round(story[::stride, :, 0], 4).T.tolist(),
                        "y": np.round(story[::stride, :, 1], 4).T.tolist(),
                        "peak_x": np.round(np.abs(story[..., 0]).max(axis=0), 4).tolist(),
                        "peak_y": np.round(np.abs(story[..., 1]).max(axis=0), 4).tolist(),
                        "residual_x": np.round(story[-1, :, 0], 4).tolist(), "residual_y": np.round(story[-1, :, 1], 4).tolist()},
        "roof_disp_in": {"x": np.round(disp[::stride, -1, 0], 3).tolist(), "y": np.round(disp[::stride, -1, 1], 3).tolist()},
        "ground_motion": None if acc_x is None else {
            "dt": float(prediction["dt_sec"]), "stride": 1,              # every recorded sample of the applied motion
            "x_g": np.round(np.asarray(acc_x) / 386.4, 5).tolist(), "y_g": np.round(np.asarray(acc_y) / 386.4, 5).tolist()},
        "hinge_counts": {"member_ends": roles, "past_1_mrad": yielded},
    }
    if recorded is not None:
        out["opensees"] = recorded_block(design, prediction, recorded, frames, keys, spring_end, end_info, p_scale, disp, story)
    return out


def recorded_block(design, prediction, recorded, frames, keys, spring_end, end_info, p_scale, disp_pred, story_pred):
    """The stored OpenSees run in the scene's own format and scales, with the errors of the prediction against it."""
    a = design.arrays
    elevation = a["floor_elevation_in"]
    ratio, plastic = recorded.ratio, recorded.plastic
    ends = len(keys)
    disp = np.asarray(recorded.floor_disp_in, dtype=float)                    # (rows, floors, 2)
    known = np.isfinite(disp).all(axis=(1, 2))                                 # the gravity row is blank in the stored run
    story = story_drift_percent(disp, elevation)
    end_p = _per_end(np.abs(plastic) * 10.0, frames, spring_end, ends)
    end_m = _per_end(np.abs(ratio), frames, spring_end, ends)
    p_peak_spring = np.abs(plastic).max(axis=0) * 10.0
    end_peaks = [{"peak_plastic_mrad": round(float(p_peak_spring[i["springs"]].max()), 4),
                  "peak_moment_ratio": round(float(np.abs(ratio[:, i["springs"]]).max()), 4)} for i in end_info]
    roles = spring_roles(design)
    pred_p, pred_m = prediction["plastic"].astype(float), prediction["moment_ratio"].astype(float)
    rec_p, rec_m = plastic.astype(float), ratio.astype(float)
    rms = np.sqrt(np.mean((pred_p - rec_p) ** 2, axis=0))
    peak = np.abs(rec_p).max(axis=0)
    past = peak * 10.0 > 1.0
    nrmse = np.where(past, rms / np.where(peak > 0, peak, 1.0), np.nan)
    pred_past = np.abs(pred_p).max(axis=0) * 10.0 > 1.0
    classes = []
    for name in ("frame_beam", "frame_column", "gravity_beam", "gravity_column"):
        mine = roles == name
        values = nrmse[mine & past]
        m_res = float(np.sum((pred_m[:, mine] - rec_m[:, mine]) ** 2))
        m_tot = float(np.sum((rec_m[:, mine] - rec_m[:, mine].mean(axis=0)) ** 2))
        sel = mine & past
        p_res = float(np.sum((pred_p[:, sel] - rec_p[:, sel]) ** 2))
        p_tot = float(np.sum((rec_p[:, sel] - rec_p[:, sel].mean(axis=0)) ** 2))
        classes.append({"role": name, "springs": int(mine.sum()), "past_1_mrad": int(values.size),
                        "past_1_mrad_predicted": int((mine & pred_past).sum()),
                        "plastic_nrmse_median": float(np.median(values)) if values.size else None,
                        "plastic_nrmse_mean": float(np.mean(values)) if values.size else None,
                        "plastic_nrmse_p90": float(np.percentile(values, 90)) if values.size else None,
                        "plastic_r2_pooled": 1.0 - p_res / p_tot if p_tot > 0 else None,
                        "moment_r2_pooled": 1.0 - m_res / m_tot if m_tot > 0 else None})
    peak_story = np.nanmax(np.abs(story), axis=0)                             # (stories, 2)
    roof, roof_pred = disp[known, -1, :], disp_pred[known, -1, :]
    member_types, member_system = np.asarray(a["member_type"]), np.asarray(a["member_system"])
    yielded = {"frame_beam": 0, "gravity_beam": 0, "frame_column": 0, "gravity_column": 0}
    for info, ep in zip(end_info, end_peaks):
        m = info["member"]
        role = ("frame_" if member_system[m] == 0 else "gravity_") + ("column" if member_types[m] == 0 else "beam")
        yielded[role] += ep["peak_plastic_mrad"] > 1.0
    drawn = np.where(np.isfinite(disp), disp, 0.0)
    return {
        **recorded.describe(),
        "blank_steps": int((~known).sum()),
        "blank_basis": "the stored floor displacement is blank at the gravity row (t = 0); the OpenSees building is "
                       "drawn at rest at that step only. Floor rotation about Z was not recorded.",
        "floor_disp_in": np.round(drawn[frames], 4).tolist(),
        "floor_disp_step_in": np.round(drawn, 4).tolist(),
        "end_plastic": _bytes(np.clip(np.round(end_p / p_scale * 255.0), 0, 255)),
        "end_moment": _bytes(np.clip(np.round(end_m / MOMENT_BOUND * 255.0), 0, 255)),
        "ends": end_peaks,
        "story_drift": {"peak_x": np.round(peak_story[:, 0], 4).tolist(), "peak_y": np.round(peak_story[:, 1], 4).tolist(),
                        "residual_x": np.round(story[-1, :, 0], 4).tolist(), "residual_y": np.round(story[-1, :, 1], 4).tolist()},
        "roof_disp_in": {"x": np.round(drawn[:, -1, 0], 3).tolist(), "y": np.round(drawn[:, -1, 1], 3).tolist()},
        "summary": {"largest_plastic_rotation_mrad": float(p_peak_spring.max()),
                    "springs_past_1_mrad": int((p_peak_spring > 1.0).sum()),
                    "largest_story_drift_percent": [float(peak_story[:, 0].max()), float(peak_story[:, 1].max())],
                    "governing_story": [int(peak_story[:, 0].argmax()) + 1, int(peak_story[:, 1].argmax()) + 1],
                    "largest_roof_displacement_in": [float(np.abs(roof[:, 0]).max()), float(np.abs(roof[:, 1]).max())],
                    "largest_roof_displacement_in_predicted": [float(np.abs(roof_pred[:, 0]).max()), float(np.abs(roof_pred[:, 1]).max())]},
        "errors": {"classes": classes,
                   "roof_nrmse": [nrmse_peak(roof_pred[:, 0], roof[:, 0]), nrmse_peak(roof_pred[:, 1], roof[:, 1])],
                   "roof_r2": [r2(roof_pred[:, 0], roof[:, 0]), r2(roof_pred[:, 1], roof[:, 1])],
                   "story_drift_r2": [r2(story_pred[known, :, 0], story[known, :, 0]),
                                      r2(story_pred[known, :, 1], story[known, :, 1])],
                   "basis": "plastic rotation NRMSE = RMSE of the predicted plastic rotation history over the largest "
                            "|recorded| plastic rotation of the spring, over the springs past 1 mrad in OpenSees; R2 "
                            "pooled over the springs of the class; roof and story drift over the recorded steps"},
        "hinge_counts": {"past_1_mrad": yielded},
    }


def imk_moment(material_tag, command, rotation):
    """Moment of the spring's installed IMKPeakOriented material driven with ``rotation`` from the virgin state."""
    paths.use_structure()
    import openseespy.opensees as ops
    with _OPENSEES:
        ops.wipe()
        ops.uniaxialMaterial(IMK_MATERIAL, int(material_tag), *[float(v) for v in command])
        ops.testUniaxialMaterial(int(material_tag))
        out = np.empty(len(rotation))
        for row, value in enumerate(np.asarray(rotation, dtype=float).tolist()):
            ops.setStrain(value)
            out[row] = ops.getStress()
        ops.wipe()
    return out


def hinge_detail(design, prediction, spring, recorded=None):
    """Histories of one spring: the predicted moment ratio and plastic rotation (as predicted), the total rotation,
    and the IMK hysteresis of the predicted rotation; with a recorded run, the OpenSees histories and loop as stored
    and the errors of the prediction against them."""
    a = design.arrays
    s = int(spring)
    ratio = prediction["moment_ratio"][:, s].astype(float)
    plastic = prediction["plastic"][:, s].astype(float)
    moment, rotation = hs.recompose(ratio, plastic, _OneSpring(design, s))
    imk = imk_moment(a["spring_material_tag"][s], a["spring_command"][s], rotation)
    my_pos, my_neg, ke = float(design.my_pos[s]), float(design.my_neg[s]), float(design.ke[s])
    m_imk = imk / np.where(imk >= 0.0, my_pos, my_neg)
    p_imk = (rotation - imk / ke) * 1000.0
    stride = 1                       # every 0.02 s step of the prediction and of its IMK replay
    keep = slice(None, None, stride)
    member_index = {int(t): i for i, t in enumerate(a["member_tag"])}
    out = {"spring": s, "member": member_index[int(a["spring_member_tag"][s])], "end": int(a["spring_end_id"][s]),
            "axis": "local z" if int(a["spring_axis_direction"][s]) == 6 else "local y",
            "level": int(a["spring_level"][s]), "dt": hs.CLOCK_DT * stride,
            "my_pos_kip_in": my_pos, "my_neg_kip_in": my_neg, "ke_kip_in_per_rad": ke,
            "theta_y_mrad": [my_pos / ke * 1000.0, my_neg / ke * 1000.0],
            "theta_p_mrad": float(a["spring_theta_p"][s]) * 1000.0, "theta_pc_mrad": float(a["spring_theta_pc"][s]) * 1000.0,
            "gravity_moment_ratio": float(hs.gravity_ratio(design)[s]),
            "m_pred": np.round(ratio[keep], 5).tolist(), "p_pred_mrad": np.round(plastic[keep] * 10.0, 5).tolist(),
            "rotation_mrad": np.round(rotation[keep] * 1000.0, 5).tolist(),
            "m_imk": np.round(m_imk[keep], 5).tolist(), "p_imk_mrad": np.round(p_imk[keep], 5).tolist(),
            "peak_plastic_mrad": float(np.abs(plastic).max() * 10.0), "residual_plastic_mrad": float(plastic[-1] * 10.0)}
    if recorded is not None:
        rm, rp = recorded.ratio[:, s].astype(float), recorded.plastic[:, s].astype(float)
        peak = float(np.abs(rp).max() * 10.0)
        out["opensees"] = {
            "run_id": recorded.entry["run_id"], "m": np.round(rm, 5).tolist(), "p_mrad": np.round(rp * 10.0, 5).tolist(),
            "rotation_mrad": np.round(recorded.rotation[:, s].astype(float) * 1000.0, 5).tolist(),
            "peak_plastic_mrad": peak, "residual_plastic_mrad": float(rp[-1] * 10.0),
            "peak_moment_ratio": float(np.abs(rm).max()),
            "plastic_nrmse": nrmse_peak(plastic, rp), "past_1_mrad": peak > 1.0,
            "plastic_r2": r2(plastic, rp), "moment_r2": r2(ratio, rm), "imk_moment_r2": r2(m_imk, rm)}
    return out


class _OneSpring:
    """The three per-spring values hinge_sample.recompose reads, for one spring."""

    def __init__(self, design, s):
        self.my_pos, self.my_neg, self.ke = design.my_pos[s], design.my_neg[s], design.ke[s]
