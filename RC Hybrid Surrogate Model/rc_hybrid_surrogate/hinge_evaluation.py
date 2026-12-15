"""Evaluation of the hinge model by record and by building (2026-11-16).

Per spring and record (reference = the stored analysis, prediction = the model; plastic rotation in units of 0.01 rad):

  history errors        RMSE of the moment ratio and of the plastic rotation, pooled over the springs (of a class)
                        and the time steps of the record (every spring has the same steps, so this is the root of the
                        mean of the per-spring mean squares), as hinge_training.Scores reports it
  peaks                 the largest positive and the largest negative plastic rotation and moment ratio, each compared
                        separately: median absolute error, median signed error, and for springs that yield in that
                        direction the median relative error and median relative bias
  yielding              whether the spring yields (|plastic rotation| above the training threshold at any step) in the
                        reference and in the prediction, and for springs that yield in both, the error of the first
                        yield time in seconds
  end of record         the plastic rotation at the last stored step. The record is finite and the structure may still
                        be moving: this is the end-of-record value, not a settled residual
  work                  W = integral of M d(theta) over the record, and Wp = integral of M d(theta_p) with the plastic
                        rotation theta_p = theta - M / Ke on the installed initial stiffness. Both are accumulated
                        moment-rotation work, reconstructed from the moment ratio and the plastic rotation with
                        hinge_sample.recompose; neither is called dissipated energy (unloading stiffness changes are
                        not separated out). They are reported over min(My+, My-) x 0.01 rad of the spring.

  physical yield        yield precision, recall and F1 with a spring counted as yielding when its largest |plastic
                        rotation| passes 5e-4 rad or 1e-3 rad (PHYSICAL_YIELD_RAD; 2026-11-17)
  IMK consistency       each history judged against its own moment (hinge_training's rules; 2026-11-17): the share of
                        the work sum |m d| done by plastic increments against the moment (sign), the share of the
                        plastic path sum |d| taken while the moment unloads (unload), the mean |plastic rotation| before
                        the largest |moment ratio| first reaches 0.97 (preyield), the mean excess of |moment ratio| over
                        the monotonic backbone (backbone), and the plastic path of the springs that stay below 5e-4 rad in
                        the reference (elastic path); for the prediction (_pred) and the reference (_true). The sign and
                        unloading shares are also given over increments above FLOW_TOL only (_flow_share), which float
                        rounding cannot reach
  gate conflict         the share of the reference plastic path taken on steps where the predicted moment unloads
                        (gate_conflict_share) or points against the reference increment (sign_conflict_share): reference
                        flow that a gated plastic head driven by that moment cannot reproduce (2026-11-17)

A record is summarised per spring class (frame beams, gravity beams, frame columns, gravity columns) and over all of
its springs; a building is the mean of its records; the study figure is the mean over buildings, each building
weighted equally (records are not independent samples, and hinges and time steps even less so). Each overall figure
comes with the sample standard deviation across buildings (<field>_sd) and the number of buildings with a value
(<field>_n).

Figures: plot_example draws the reference against the prediction for the most strongly yielding spring of each class;
plot_example_imk (2026-11-24) draws the same time histories with the hysteresis derived through the hinge rule: the
predicted total rotation drives the spring's installed material (imk_moment, openseespy) and the moment it returns is
plotted against that rotation.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import hinge_sample as hs
from .hinge_data import SPRING_CLASSES, YIELD_THRESHOLD
from .hinge_training import IMK_FALL, IMK_YIELD_LEVEL, to_device

PHYSICAL_YIELD_RAD = (5e-4, 1e-3)
ELASTIC_LIMIT_RAD = 5e-4
FLOW_TOL = 1e-6           # a plastic increment counts as flow above this (0.01 rad, i.e. 1e-8 rad); rounding is ~1e-9


def _first_yield(plastic):
    """Index of the first step where |plastic| passes the threshold, per spring (-1 when it never does)."""
    passed = np.abs(plastic) > YIELD_THRESHOLD
    first = passed.argmax(axis=0)
    return np.where(passed.any(axis=0), first, -1)


def _work(moment, rotation):
    return 0.5 * ((moment[1:] + moment[:-1]) * np.diff(rotation, axis=0)).sum(axis=0)


def unloading_steps(ratio):
    """(rows - 1, springs): |ratio| falls by more than IMK_FALL at the same sign, tested in float32 as the gated head,
    the IMK loss and the stored histories compute it (a float64 test differs on steps that fall by almost exactly
    IMK_FALL)."""
    m = np.asarray(ratio, dtype=np.float32)
    return (m[1:] * m[:-1] > 0) & (np.abs(m[1:]) < np.abs(m[:-1]) - np.float32(IMK_FALL))


def imk_amounts(ratio, plastic, backbone):
    """Per spring, over one record, a history judged against its own moment ratio (see the module text): sums of
    negative work relu(-m d), work |m d|, unloading path, plastic path, and the means over the steps of the pre-yield
    |plastic rotation| and of the backbone excess."""
    m, p = np.asarray(ratio, dtype=float), np.asarray(plastic, dtype=float)
    d = np.diff(p, axis=0)
    unloading = unloading_steps(ratio)
    before = np.maximum.accumulate(np.abs(m), axis=0) < IMK_YIELD_LEVEL
    bound = hs.backbone_bound(m, p, backbone)
    flow = np.abs(d) > FLOW_TOL
    return {"negative_work": np.maximum(-m[1:] * d, 0.0).sum(axis=0), "work": np.abs(m[1:] * d).sum(axis=0),
            "unload_path": (np.abs(d) * unloading).sum(axis=0), "path": np.abs(d).sum(axis=0),
            "negative_flow_work": (np.maximum(-m[1:] * d, 0.0) * flow).sum(axis=0),
            "flow_work": (np.abs(m[1:] * d) * flow).sum(axis=0),
            "unload_flow_path": (np.abs(d) * unloading * flow).sum(axis=0), "flow_path": (np.abs(d) * flow).sum(axis=0),
            "preyield_mean": (np.abs(p) * before).mean(axis=0),
            "backbone_excess_mean": np.maximum(np.abs(m) - bound, 0.0).mean(axis=0)}


def spring_metrics(prediction, reference, design):
    """Per-spring metrics of one record. ``prediction``/``reference``: (moment ratio, plastic) arrays (rows, springs)."""
    m, p = (np.asarray(x, dtype=float) for x in prediction)
    tm, tp = (np.asarray(x, dtype=float) for x in reference)
    unit = hs.ROTATION_UNIT
    my_ref = np.minimum(design.my_pos, design.my_neg)
    out = {"moment_rmse": np.sqrt(((m - tm) ** 2).mean(axis=0)), "plastic_rmse": np.sqrt(((p - tp) ** 2).mean(axis=0))}
    for name, true, pred in (("plastic_peak_pos", tp.max(axis=0), p.max(axis=0)),
                             ("plastic_peak_neg", tp.min(axis=0), p.min(axis=0)),
                             ("moment_peak_pos", tm.max(axis=0), m.max(axis=0)),
                             ("moment_peak_neg", tm.min(axis=0), m.min(axis=0))):
        out[f"{name}_true"], out[f"{name}_pred"] = true, pred
    out["yielded_true"] = np.abs(tp).max(axis=0) > YIELD_THRESHOLD
    out["yielded_pred"] = np.abs(p).max(axis=0) > YIELD_THRESHOLD
    first_true, first_pred = _first_yield(tp), _first_yield(p)
    both = (first_true >= 0) & (first_pred >= 0)
    out["first_yield_error_sec"] = np.where(both, (first_pred - first_true) * hs.CLOCK_DT, np.nan)
    out["end_plastic_true"], out["end_plastic_pred"] = tp[-1], p[-1]
    moment_t, rotation_t = hs.recompose(tm, tp, design)
    moment_p, rotation_p = hs.recompose(m, p, design)
    scale = my_ref * unit
    out["work_true"], out["work_pred"] = _work(moment_t, rotation_t) / scale, _work(moment_p, rotation_p) / scale
    out["plastic_work_true"] = _work(moment_t, tp * unit) / scale
    out["plastic_work_pred"] = _work(moment_p, p * unit) / scale
    backbone = hs.spring_backbone(design)
    for who, (ratio, plastic) in (("pred", (m, p)), ("true", (tm, tp))):
        for key, value in imk_amounts(ratio, plastic, backbone).items():
            out[f"imk_{key}_{who}"] = value
    d_true = np.diff(tp, axis=0)
    flow_true = np.abs(d_true) * (np.abs(d_true) > FLOW_TOL)
    predicted_unloading = unloading_steps(m)
    out["gate_conflict_path"] = (flow_true * predicted_unloading).sum(axis=0)
    out["sign_conflict_path"] = (flow_true * (m[1:] * d_true < 0)).sum(axis=0)
    out["conflict_reference_path"] = flow_true.sum(axis=0)
    return out


def _share(numerator, denominator):
    total = float(np.sum(denominator))
    return float(np.sum(numerator)) / total if total > 0 else None


def _median(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else None


def record_summary(metrics, spring_class):
    """Summary of one record per spring class and over all springs."""
    groups = [("all", np.ones(len(spring_class), dtype=bool))]
    groups += [(name, spring_class == code) for code, name in enumerate(SPRING_CLASSES)]
    out = {}
    for name, mask in groups:
        if not mask.any():
            continue
        v = {key: value[mask] for key, value in metrics.items()}
        yt, yp = v["yielded_true"], v["yielded_pred"]
        both = int((yt & yp).sum())
        row = {"springs": int(mask.sum()), "yielded": int(yt.sum()),
               "moment_rmse": float(np.sqrt((v["moment_rmse"] ** 2).mean())),
               "plastic_rmse": float(np.sqrt((v["plastic_rmse"] ** 2).mean())),
               "plastic_rmse_yielded": float(np.sqrt((v["plastic_rmse"][yt] ** 2).mean())) if yt.any() else None,
               "yield_precision": both / int(yp.sum()) if yp.any() else None,
               "yield_recall": both / int(yt.sum()) if yt.any() else None,
               "first_yield_abs_error_sec_median": _median(np.abs(v["first_yield_error_sec"]))}
        for sign in ("pos", "neg"):
            true, pred = v[f"plastic_peak_{sign}_true"], v[f"plastic_peak_{sign}_pred"]
            yielded = np.abs(true) > YIELD_THRESHOLD
            row[f"plastic_peak_{sign}_abs_error_median"] = _median(np.abs(pred - true))
            row[f"plastic_peak_{sign}_signed_error_median"] = _median(pred - true)
            row[f"plastic_peak_{sign}_relative_error_median"] = (_median(np.abs(pred[yielded] - true[yielded]) / np.abs(true[yielded]))
                                                                 if yielded.any() else None)
            row[f"plastic_peak_{sign}_relative_bias_median"] = (_median((pred[yielded] - true[yielded]) / np.abs(true[yielded]))
                                                                if yielded.any() else None)
            moment_error = v[f"moment_peak_{sign}_pred"] - v[f"moment_peak_{sign}_true"]
            row[f"moment_peak_{sign}_abs_error_median"] = _median(np.abs(moment_error))
            row[f"moment_peak_{sign}_signed_error_median"] = _median(moment_error)
        peak_true = np.maximum(np.abs(v["plastic_peak_pos_true"]), np.abs(v["plastic_peak_neg_true"]))
        peak_pred = np.maximum(np.abs(v["plastic_peak_pos_pred"]), np.abs(v["plastic_peak_neg_pred"]))
        for limit in PHYSICAL_YIELD_RAD:
            true_y, pred_y = peak_true > limit / hs.ROTATION_UNIT, peak_pred > limit / hs.ROTATION_UNIT
            hits = int((true_y & pred_y).sum())
            precision = hits / int(pred_y.sum()) if pred_y.any() else None
            recall = hits / int(true_y.sum()) if true_y.any() else None
            row[f"yield_precision_{limit:g}rad"], row[f"yield_recall_{limit:g}rad"] = precision, recall
            row[f"yield_f1_{limit:g}rad"] = (2 * precision * recall / (precision + recall)
                                             if precision is not None and recall is not None and precision + recall > 0
                                             else None)
        elastic = peak_true <= ELASTIC_LIMIT_RAD / hs.ROTATION_UNIT
        for who in ("pred", "true"):
            row[f"imk_sign_share_{who}"] = _share(v[f"imk_negative_work_{who}"], v[f"imk_work_{who}"])
            row[f"imk_unload_share_{who}"] = _share(v[f"imk_unload_path_{who}"], v[f"imk_path_{who}"])
            row[f"imk_preyield_mean_{who}"] = float(np.mean(v[f"imk_preyield_mean_{who}"]))
            row[f"imk_backbone_excess_mean_{who}"] = float(np.mean(v[f"imk_backbone_excess_mean_{who}"]))
            row[f"imk_elastic_path_median_{who}"] = _median(v[f"imk_path_{who}"][elastic]) if elastic.any() else None
            row[f"imk_sign_flow_share_{who}"] = _share(v[f"imk_negative_flow_work_{who}"], v[f"imk_flow_work_{who}"])
            row[f"imk_unload_flow_share_{who}"] = _share(v[f"imk_unload_flow_path_{who}"], v[f"imk_flow_path_{who}"])
        row["gate_conflict_share"] = _share(v["gate_conflict_path"], v["conflict_reference_path"])
        row["sign_conflict_share"] = _share(v["sign_conflict_path"], v["conflict_reference_path"])
        row["end_plastic_abs_error_median"] = _median(np.abs(v["end_plastic_pred"] - v["end_plastic_true"]))
        row["end_plastic_abs_error_median_yielded"] = (_median(np.abs(v["end_plastic_pred"][yt] - v["end_plastic_true"][yt]))
                                                       if yt.any() else None)
        for work in ("work", "plastic_work"):
            true, pred = v[f"{work}_true"], v[f"{work}_pred"]
            row[f"{work}_abs_error_median"] = _median(np.abs(pred - true))
            row[f"{work}_relative_error_median_yielded"] = (_median(np.abs(pred[yt] - true[yt]) / np.maximum(np.abs(true[yt]), 1e-12))
                                                            if yt.any() else None)
        out[name] = row
    return out


def _is_spread(field):
    return field.endswith("_sd") or field.endswith("_n")


def _mean_rows(rows):
    """Field-wise mean of a list of summaries, with the sample standard deviation over the rows (<field>_sd) and the
    number of rows with a value (<field>_n); None where no row has a value. Spread fields of the input are not averaged
    again (a building's spread over its records is not a spread over buildings)."""
    out = {}
    for group in sorted({g for row in rows for g in row}):
        fields = sorted({k for row in rows if group in row for k in row[group] if not _is_spread(k)})
        entry = {}
        for field in fields:
            values = [row[group][field] for row in rows if group in row and row[group].get(field) is not None]
            entry[field] = float(np.mean(values)) if values else None
            if field not in ("springs", "yielded"):
                entry[field + "_n"] = len(values)
                entry[field + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        out[group] = entry
    return out


def aggregate(records):
    """records: [{design_id, run_id, event, intensity, summary}] -> per building (the mean of its records), per event x
    intensity, and overall: the mean over buildings, each weighted equally, with the spread across buildings."""
    by_building = {}
    for record in records:
        by_building.setdefault(record["design_id"], []).append(record["summary"])
    building_means = {design: _mean_rows(rows) for design, rows in sorted(by_building.items())}
    by_event = {}
    for record in records:
        by_event.setdefault(f"{record['event']} | {record['intensity']}", []).append(record["summary"])
    return {"buildings": len(building_means), "records": len(records),
            "overall_buildings_weighted_equally": _mean_rows(list(building_means.values())),
            "by_event_and_intensity": {key: _mean_rows(rows) for key, rows in sorted(by_event.items())},
            "by_building": building_means}


@torch.no_grad()
def evaluate_records(model, dataset, device, info, chunk=512, keep_examples=()):
    """Every record of ``dataset`` scored spring by spring. ``info``: (design folder, run id) -> {design_id, event,
    intensity}. Returns (records, examples): examples hold full histories of the records named in ``keep_examples``."""
    model.eval()
    records, examples = [], {}
    for item in range(len(dataset)):
        folder, run_id = dataset.samples[item]
        design, _graph = dataset.design(folder)
        sample = to_device(dataset[item], device)
        output = model.predict(sample, chunk=chunk)
        prediction = (output["moment_ratio"].cpu().numpy(), output["plastic"].cpu().numpy())
        reference = (sample["moment_ratio"].cpu().numpy(), sample["plastic"].cpu().numpy())
        metrics = spring_metrics(prediction, reference, design)
        meta = info[(folder, run_id)]
        records.append({"design_id": meta["design_id"], "run_id": run_id, "event": meta["event"],
                        "intensity": meta["intensity"],
                        "summary": record_summary(metrics, sample["spring_class"].cpu().numpy())})
        if (meta["design_id"], run_id) in keep_examples:
            examples[(meta["design_id"], run_id)] = {"design": design, "prediction": prediction, "reference": reference,
                                                     "spring_class": sample["spring_class"].cpu().numpy(),
                                                     "metrics": metrics}
    return records, examples


def plot_example(path, example, title, springs_per_class=1):
    """Reference against prediction for the most strongly yielding spring of each beam and column class of a record:
    the moment ratio history (M over the yield moment of its own sign, the learning target), the plastic rotation
    history, and the reconstructed moment-rotation loop with M over min(My+, My-) so the loop is not distorted. Black
    solid = reference, grey dashed = prediction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    design, metrics, classes = example["design"], example["metrics"], example["spring_class"]
    peak = np.maximum(np.abs(metrics["plastic_peak_pos_true"]), np.abs(metrics["plastic_peak_neg_true"]))
    chosen = []
    for code, name in enumerate(SPRING_CLASSES):
        members = np.nonzero(classes == code)[0]
        if len(members):
            chosen += [(name, int(i)) for i in members[np.argsort(-peak[members])][:springs_per_class]]
    if not chosen:
        return None
    m, p = example["prediction"]
    tm, tp = example["reference"]
    moment_t, rotation_t = hs.recompose(tm, tp, design)
    moment_p, rotation_p = hs.recompose(m, p, design)
    time = np.arange(len(tm)) * hs.CLOCK_DT
    fig, axes = plt.subplots(len(chosen), 3, figsize=(13, 2.6 * len(chosen)), squeeze=False)
    for row, (name, spring) in enumerate(chosen):
        ax = axes[row]
        ax[0].plot(time, tm[:, spring], color="black", lw=0.8, label="reference")
        ax[0].plot(time, m[:, spring], color="0.5", lw=0.8, ls="--", label="prediction")
        ax[0].set_ylabel(f"{name}\nmoment / My")
        ax[1].plot(time, tp[:, spring], color="black", lw=0.8)
        ax[1].plot(time, p[:, spring], color="0.5", lw=0.8, ls="--")
        ax[1].set_ylabel("plastic rotation (0.01 rad)")
        scale = float(np.minimum(design.my_pos, design.my_neg)[spring])
        ax[2].plot(rotation_t[:, spring] * 100, moment_t[:, spring] / scale, color="black", lw=0.6)
        ax[2].plot(rotation_p[:, spring] * 100, moment_p[:, spring] / scale, color="0.5", lw=0.6, ls="--")
        ax[2].set_ylabel("moment / min(My+, My-)")
        for axis in ax:
            axis.grid(True, color="0.9", lw=0.5)
    axes[-1][0].set_xlabel("time (s)")
    axes[-1][1].set_xlabel("time (s)")
    axes[-1][2].set_xlabel("rotation (0.01 rad)")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return [spring for _name, spring in chosen]


IMK_MATERIAL = "IMKPeakOriented"


def imk_moment(material_tag, command, rotation, material=IMK_MATERIAL):
    """Moment returned by one spring's installed material driven with the rotation history ``rotation`` (rad) from the
    virgin state: the replay that RC Structure/Data_Generation/Hinge_Sample.rule_errors applies to the recorded
    rotation (IMK-derived hysteresis, 2026-11-24). Needs openseespy; the OpenSees domain is wiped before and after."""
    import openseespy.opensees as ops

    ops.wipe()
    ops.uniaxialMaterial(material, int(material_tag), *[float(v) for v in np.asarray(command, dtype=float)])
    ops.testUniaxialMaterial(int(material_tag))
    out = np.empty(len(rotation))
    for row, value in enumerate(np.asarray(rotation, dtype=float).tolist()):
        ops.setStrain(value)
        out[row] = ops.getStress()
    ops.wipe()
    return out


def plot_example_imk(path, example, title, springs_per_class=1, moment_from_rotation=None):
    """As plot_example, with the hysteresis derived through the hinge rule (2026-11-24). The moment ratio and plastic
    rotation histories are the model output unchanged. The loop of the prediction is the moment that the spring's
    installed material (design spring_command, spring_material_tag) returns when it is driven by the predicted total
    rotation (hinge_sample.recompose), against the reference loop. ``moment_from_rotation(tag, command, rotation)``
    defaults to imk_moment. The plastic panel also gives the normalised RMSE: RMSE over the largest |reference plastic
    rotation|. Black solid = reference, grey = prediction (dashed for the time histories)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    replay = moment_from_rotation or imk_moment
    design, metrics, classes = example["design"], example["metrics"], example["spring_class"]
    peak = np.maximum(np.abs(metrics["plastic_peak_pos_true"]), np.abs(metrics["plastic_peak_neg_true"]))
    chosen = []
    for code, name in enumerate(SPRING_CLASSES):
        members = np.nonzero(classes == code)[0]
        if len(members):
            chosen += [(name, int(i)) for i in members[np.argsort(-peak[members])][:springs_per_class]]
    if not chosen:
        return None
    m, p = example["prediction"]
    tm, tp = example["reference"]
    moment_t, rotation_t = hs.recompose(tm, tp, design)
    _moment_p, rotation_p = hs.recompose(m, p, design)
    command = np.asarray(design.arrays["spring_command"], dtype=float)
    tags = np.asarray(design.arrays["spring_material_tag"])
    time = np.arange(len(tm)) * hs.CLOCK_DT
    fig, axes = plt.subplots(len(chosen), 3, figsize=(13, 2.6 * len(chosen)), squeeze=False)
    for row, (name, spring) in enumerate(chosen):
        ax = axes[row]
        ax[0].plot(time, tm[:, spring], color="black", lw=0.8, label="reference")
        ax[0].plot(time, m[:, spring], color="0.5", lw=0.8, ls="--", label="prediction")
        ax[0].set_ylabel(f"{name}\nmoment / My")
        ax[1].plot(time, tp[:, spring], color="black", lw=0.8)
        ax[1].plot(time, p[:, spring], color="0.5", lw=0.8, ls="--")
        ax[1].set_ylabel("plastic rotation (0.01 rad)")
        reference_peak = float(np.max(np.abs(tp[:, spring])))
        if reference_peak > 0.0:
            nrmse = float(np.sqrt(np.mean((p[:, spring] - tp[:, spring]) ** 2))) / reference_peak
            ax[1].text(0.99, 0.95, f"NRMSE {100 * nrmse:.0f} % of peak", transform=ax[1].transAxes, ha="right",
                       va="top", fontsize=7)
        scale = float(np.minimum(design.my_pos, design.my_neg)[spring])
        moment_imk = np.asarray(replay(tags[spring], command[spring], rotation_p[:, spring]), dtype=float)
        ax[2].plot(rotation_t[:, spring] * 100, moment_t[:, spring] / scale, color="black", lw=0.6)
        ax[2].plot(rotation_p[:, spring] * 100, moment_imk / scale, color="0.5", lw=0.6)
        ax[2].set_ylabel("moment / min(My+, My-)")
        ax[2].set_title("hysteresis: hinge rule driven by the predicted rotation", fontsize=7, loc="left")
        for axis in ax:
            axis.grid(True, color="0.9", lw=0.5)
    axes[-1][0].set_xlabel("time (s)")
    axes[-1][1].set_xlabel("time (s)")
    axes[-1][2].set_xlabel("rotation (0.01 rad)")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return [spring for _name, spring in chosen]


def flatten(summary, prefix=""):
    """A nested summary as flat columns, for CSV."""
    out = {}
    for key, value in summary.items():
        if isinstance(value, dict):
            out.update(flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def finite_or_none(value):
    return value if value is None or (isinstance(value, float) and math.isfinite(value)) or not isinstance(value, float) else None
