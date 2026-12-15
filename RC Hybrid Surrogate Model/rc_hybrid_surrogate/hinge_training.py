"""Loss and scores of the hinge model.

Loss of one sample, over the springs given to the model:

  moment     Huber on the moment ratio, averaged over time, then over springs with a larger weight on springs that
             yield in the reference run (they are the minority and carry the plastic rotation);
  plastic    the same on the plastic rotation (unit 0.01 rad);
  peaks      Huber on the largest and the smallest plastic rotation of each spring over the run. New extremes are set
             in about one percent of the time steps, so a loss over time alone barely sees them;
  floors     Huber on the floor displacements (percent of the floor's elevation), where they were recorded.

Optional story term (off by default; 2026-11-25), weight "story": Huber on the story drift (percent of the story height,
from the floor displacements with the ground at zero, see story_drift). With a weight above zero the term is reported as
"story", "data_total" is the loss without it, and the total includes it.

Optional IMK consistency terms (off by default; design approved 2026-11-17). Four rules that the reference histories
of the installed IMKPeakOriented springs obey exactly, as L1 terms (m = moment ratio, p = plastic rotation,
d = p[t] - p[t-1] over one clock step, a hat marks the prediction):

  sign       relu(-m_hat d_hat)                  a plastic increment never opposes the moment (m_hat held fixed)
  unload     relu(|d_hat| - |d|) while |m| falls  no plastic increment on elastic unloading (unloading runs at Ke)
  preyield   |p_hat| until max |m| so far reaches IMK_YIELD_LEVEL   no plastic rotation before first yield
  backbone   relu(|m_hat| - max(bound, |m|))     no moment above the monotonic backbone (hinge_sample.backbone_bound,
                                                 the predicted rotation held fixed in the bound)

With the indicator "both" (the default) the first three act only where the predicted AND the reference moment are on
the branch the rule names, and the pull of every term on an output stops at the reference value of that output: they
never pull a prediction past the data (the sign and pre-yield amounts are then taken beyond the reference's own,
relu(-m_hat d_hat - relu(-m_hat d)) and relu(|p_hat| - |p|), so a reference with rounding-level plastic rotation scores
exactly zero). "predicted" takes the branch from the predicted moment alone and drops the
reference from the amounts (pure self-consistency; it pulls against the data wherever the predicted moment is on the
wrong branch). Each term is a spring-weighted mean over the clock steps, with the weights of the data terms. The
flow rule "p changes only at the yield surface" is NOT among them: the peak-oriented spring reloads plastically below
the surface (about 90 % of the plastic path of the reference).

Scores are kept per spring and summarised by spring class (frame beams, gravity beams, frame columns, gravity
columns) and over all springs: errors of the two histories, the peak and the residual plastic rotation of the springs
that yield in the reference run, and whether yielding is detected.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .hinge_data import SPRING_CLASSES, YIELD_THRESHOLD

LOSS_WEIGHTS = {"plastic": 1.0, "peak": 0.5, "floor": 0.5, "yielded": 4.0}
MOMENT_DELTA, PLASTIC_DELTA, FLOOR_DELTA, STORY_DELTA = 0.1, 0.05, 0.1, 0.1
IMK_WEIGHTS = {"imk_sign": 0.0, "imk_unload": 0.0, "imk_preyield": 0.0, "imk_backbone": 0.0}
IMK_INDICATORS = ("both", "predicted")
IMK_YIELD_LEVEL = 0.97          # first yield: the largest |moment ratio| so far reaches this
IMK_FALL = 1e-3                 # unloading: |moment ratio| falls by more than this over one clock step, at the same sign
ACCURACY_LEVEL = 0.1            # yield hit rate of the epoch accuracy: peak plastic rotation above this (0.001 rad)


def to_device(sample, device):
    return {key: (value.to(device) if torch.is_tensor(value) else value) for key, value in sample.items()}


def spring_weights(target_p, weights=None):
    """Weights of the springs in every loss term (they sum to 1): 1 + weights["yielded"] for a spring whose reference
    plastic rotation passes YIELD_THRESHOLD, 1 for the others."""
    weights = {**LOSS_WEIGHTS, **(weights or {})}
    yielded = (target_p.abs().amax(dim=0) > YIELD_THRESHOLD).to(target_p.dtype)
    spring_weight = 1.0 + weights["yielded"] * yielded
    return spring_weight / spring_weight.sum()


def story_drift(floor_drift):
    """Story drift in percent of the story height, (rows, floors, 2), from ``floor_drift`` (rows, floors, 2) in percent of
    the floor's elevation, for equal story heights h: floor i is at elevation i h, so its displacement is i h f_i / 100
    and story i drifts (u_i - u_(i-1)) / h = i f_i - (i - 1) f_(i-1), with the ground (floor 0) at zero. A story whose
    floor, or whose floor below, is NaN is NaN."""
    step = torch.arange(1, floor_drift.shape[1] + 1, device=floor_drift.device, dtype=floor_drift.dtype).view(1, -1, 1)
    displacement = floor_drift * step
    below = torch.cat([torch.zeros_like(displacement[:, :1]), displacement[:, :-1]], dim=1)
    return displacement - below


def falling(ratio):
    """(rows - 1, n): elastic unloading over each clock step, |ratio| falling by more than IMK_FALL at the same sign."""
    return (ratio[1:] * ratio[:-1] > 0) & (ratio[1:].abs() < ratio[:-1].abs() - IMK_FALL)


def before_yield(ratio):
    """(rows, n): the largest |ratio| up to and including each step is below IMK_YIELD_LEVEL."""
    return torch.cummax(ratio.abs(), dim=0).values < IMK_YIELD_LEVEL


def backbone_bound(ratio, plastic, backbone):
    """hinge_sample.backbone_bound on tensors: ratio and plastic (rows, n), backbone (n, 6)."""
    positive = ratio >= 0.0
    theta = plastic + ratio * torch.where(positive, backbone[:, 0], backbone[:, 1])
    upper = torch.minimum(backbone[:, 2], 1.0 + (backbone[:, 2] - 1.0) * (theta - backbone[:, 0]) / backbone[:, 4])
    lower = torch.minimum(backbone[:, 3], 1.0 + (backbone[:, 3] - 1.0) * (-theta - backbone[:, 1]) / backbone[:, 5])
    return torch.where(positive, upper, lower)


def imk_penalties(output, sample, index=None, indicator="both", spring_weight=None):
    """The four IMK consistency terms (see the module text) for the springs ``index`` of one sample, each a
    spring-weighted mean over the clock steps. ``spring_weight``: the weights of hinge_loss (spring_weights of the
    reference when None). The sign, unloading and pre-yield terms move only the plastic rotation; the backbone term
    moves only the moment ratio."""
    if indicator not in IMK_INDICATORS:
        raise ValueError(f"indicator must be one of {IMK_INDICATORS}, got {indicator!r}")
    m_hat, p_hat = output["moment_ratio"], output["plastic"]
    m, p, backbone = sample["moment_ratio"], sample["plastic"], sample["spring_backbone"]
    if index is not None:
        m, p, backbone = m[:, index], p[:, index], backbone[index]
    if spring_weight is None:
        spring_weight = spring_weights(p)
    rows = m_hat.shape[0]
    m_fixed = m_hat.detach()
    d_hat, d = p_hat[1:] - p_hat[:-1], p[1:] - p[:-1]
    sign = torch.relu(-m_fixed[1:] * d_hat)
    bound = backbone_bound(m_fixed, p_hat.detach(), backbone)
    if indicator == "both":
        sign = torch.relu(-m_fixed[1:] * d_hat - torch.relu(-m_fixed[1:] * d)) * (torch.sign(m_fixed[1:]) == torch.sign(m[1:]))
        unload = torch.relu(d_hat.abs() - d.abs()) * (falling(m_fixed) & falling(m))
        preyield = torch.relu(p_hat.abs() - p.abs()) * (before_yield(m_fixed) & before_yield(m))
        excess = torch.relu(m_hat.abs() - torch.maximum(bound, m.abs()))
    else:
        unload = d_hat.abs() * falling(m_fixed)
        preyield = p_hat.abs() * before_yield(m_fixed)
        excess = torch.relu(m_hat.abs() - bound)
    terms = {"imk_sign": sign, "imk_unload": unload, "imk_preyield": preyield, "imk_backbone": excess}
    return {name: (value.sum(dim=0) / rows * spring_weight).sum() for name, value in terms.items()}


def hinge_loss(output, sample, index=None, weights=None, imk=None):
    """(total, parts) for the springs ``index`` of one sample (all springs when None).

    ``imk``: None (no consistency term: the loss of 2026-11-12, unchanged), or {"weights": {name: weight} over the
    names of IMK_WEIGHTS, "indicator": one of IMK_INDICATORS, "scale": a factor on every weight (the ramp; 1 when
    absent)}. With a weight above zero the four terms are computed and reported with "data_total", the loss without
    them, and the total is data_total + scale x sum(weight x term); otherwise the parts are those of 2026-11-12.
    """
    weights = {**LOSS_WEIGHTS, **(weights or {})}
    target_m, target_p = sample["moment_ratio"], sample["plastic"]
    if index is not None:
        target_m, target_p = target_m[:, index], target_p[:, index]
    spring_weight = spring_weights(target_p, weights)
    moment = (F.huber_loss(output["moment_ratio"], target_m, delta=MOMENT_DELTA, reduction="none").mean(dim=0) * spring_weight).sum()
    plastic = (F.huber_loss(output["plastic"], target_p, delta=PLASTIC_DELTA, reduction="none").mean(dim=0) * spring_weight).sum()
    peak = 0.5 * (F.huber_loss(output["plastic"].amax(dim=0), target_p.amax(dim=0), delta=PLASTIC_DELTA, reduction="none")
                  + F.huber_loss(output["plastic"].amin(dim=0), target_p.amin(dim=0), delta=PLASTIC_DELTA, reduction="none"))
    peak = (peak * spring_weight).sum()
    known = torch.isfinite(sample["floor_drift"])
    if known.any():
        floor = F.huber_loss(output["floor_drift"][known], sample["floor_drift"][known], delta=FLOOR_DELTA)
    else:
        floor = output["floor_drift"].sum() * 0.0
    total = moment + weights["plastic"] * plastic + weights["peak"] * peak + weights["floor"] * floor
    parts = {"moment": moment, "plastic": plastic, "peak": peak, "floor": floor, "total": total}
    if float(weights.get("story", 0.0)) > 0.0:
        predicted, reference = story_drift(output["floor_drift"]), story_drift(sample["floor_drift"])
        seen = torch.isfinite(predicted) & torch.isfinite(reference)
        story = (F.huber_loss(predicted[seen], reference[seen], delta=STORY_DELTA) if seen.any()
                 else output["floor_drift"].sum() * 0.0)
        parts["data_total"] = total
        total = total + float(weights["story"]) * story
        parts.update({"story": story, "total": total})
    imk_weights = dict((imk or {}).get("weights") or {})
    unknown = sorted(set(imk_weights) - set(IMK_WEIGHTS))
    if unknown:
        raise ValueError(f"unknown IMK term(s) {unknown}; the terms are {sorted(IMK_WEIGHTS)}")
    active = {name: float(value) for name, value in imk_weights.items() if float(value) > 0.0}
    if active:
        scale = float(imk.get("scale", 1.0))
        terms = imk_penalties(output, sample, index, imk.get("indicator", "both"), spring_weight)
        for name in IMK_WEIGHTS:
            if name in active:
                total = total + scale * active[name] * terms[name]
        parts.update(terms)
        parts.setdefault("data_total", parts["total"])
        parts["total"] = total
    return total, {name: float(value.detach()) for name, value in parts.items()}


class StoryScore:
    """Story-drift R2 over every record, floor and direction added: 1 - (sum over the histories of the mean squared error) /
    (sum of the variance of the recorded history about its own time mean). A history without data adds nothing."""

    def __init__(self):
        self.se, self.var, self.histories = 0.0, 0.0, 0

    @torch.no_grad()
    def add(self, output, sample):
        predicted, reference = story_drift(output["floor_drift"]), story_drift(sample["floor_drift"])
        seen = torch.isfinite(predicted) & torch.isfinite(reference)
        for floor in range(seen.shape[1]):
            for direction in range(seen.shape[2]):
                rows = seen[:, floor, direction]
                if int(rows.sum()) < 2:
                    continue
                p = predicted[rows, floor, direction].double()
                t = reference[rows, floor, direction].double()
                self.se += float(((p - t) ** 2).mean())
                self.var += float(t.var(unbiased=False))
                self.histories += 1

    def summary(self):
        return {"histories": self.histories, "r2": (1.0 - self.se / self.var if self.var > 0 else None)}


class Scores:
    """Per-spring scores gathered over samples; ``summary`` gives them by spring class and over all springs."""

    FIELDS = ("spring_class", "yielded", "predicted_yielded", "moment_sq", "plastic_sq", "plastic_r2", "peak_true",
              "peak_predicted", "residual_error")

    def __init__(self):
        self.parts = {name: [] for name in self.FIELDS}
        self.floor_sq, self.floor_count, self.samples = 0.0, 0, 0

    @torch.no_grad()
    def add(self, output, sample):
        m, p = output["moment_ratio"].double(), output["plastic"].double()
        tm, tp = sample["moment_ratio"].double(), sample["plastic"].double()
        peak_true, peak_predicted = tp.abs().amax(dim=0), p.abs().amax(dim=0)
        variance = ((tp - tp.mean(dim=0)) ** 2).sum(dim=0)
        r2 = 1.0 - ((p - tp) ** 2).sum(dim=0) / variance.clamp(min=1e-30)
        values = {"spring_class": sample["spring_class"], "yielded": peak_true > YIELD_THRESHOLD,
                  "predicted_yielded": peak_predicted > YIELD_THRESHOLD, "moment_sq": ((m - tm) ** 2).mean(dim=0),
                  "plastic_sq": ((p - tp) ** 2).mean(dim=0), "plastic_r2": r2, "peak_true": peak_true,
                  "peak_predicted": peak_predicted, "residual_error": (p[-1] - tp[-1]).abs()}
        for name in self.FIELDS:
            self.parts[name].append(values[name].detach().cpu().numpy())
        known = torch.isfinite(sample["floor_drift"])
        if known.any():
            self.floor_sq += float(((output["floor_drift"][known] - sample["floor_drift"][known]).double() ** 2).sum())
            self.floor_count += int(known.sum())
        self.samples += 1

    def summary(self):
        if not self.samples:
            return {"samples": 0}
        v = {name: np.concatenate(parts) for name, parts in self.parts.items()}
        out = {"samples": self.samples,
               "floor_drift_rmse_percent": float(np.sqrt(self.floor_sq / self.floor_count)) if self.floor_count else None}
        groups = [("all", np.ones(len(v["spring_class"]), dtype=bool))]
        groups += [(name, v["spring_class"] == code) for code, name in enumerate(SPRING_CLASSES)]
        for name, mask in groups:
            if not mask.any():
                continue
            yielded, predicted = v["yielded"][mask], v["predicted_yielded"][mask]
            both = int((yielded & predicted).sum())
            row = {"springs": int(mask.sum()), "yielded": int(yielded.sum()),
                   "moment_ratio_rmse": float(np.sqrt(v["moment_sq"][mask].mean())),
                   "plastic_rmse": float(np.sqrt(v["plastic_sq"][mask].mean())),
                   "yield_precision": both / int(predicted.sum()) if predicted.any() else None,
                   "yield_recall": both / int(yielded.sum()) if yielded.any() else None}
            if yielded.any():
                true, pred = v["peak_true"][mask][yielded], v["peak_predicted"][mask][yielded]
                relative = (pred - true) / true
                row.update({"plastic_rmse_yielded": float(np.sqrt(v["plastic_sq"][mask][yielded].mean())),
                            "plastic_r2_yielded_median": float(np.median(v["plastic_r2"][mask][yielded])),
                            "peak_relative_error_median": float(np.median(np.abs(relative))),
                            "peak_relative_bias_median": float(np.median(relative)),
                            "peak_true_median": float(np.median(true)),
                            "residual_error_median": float(np.median(v["residual_error"][mask][yielded]))})
            out[name] = row
        return out


class Accuracy:
    """Accuracy of the two histories, summed over hinges and summarised by spring class and over all springs.

    moment_r2, plastic_r2: 1 - (mean squared error) / (variance of the reference history about its own time mean),
    both averaged over the hinges of the group: 1 is a perfect model, 0 a model that returns each hinge's time mean.
    A hinge that never moves adds nothing to either side. yield_recall: of the hinges whose reference peak plastic
    rotation passes ACCURACY_LEVEL, the share predicted to pass it; yield_precision: of the hinges predicted to pass
    it, the share that do in the reference. ``add`` takes the springs ``index`` of one sample (all when None)."""

    FIELDS = ("moment_se", "moment_var", "plastic_se", "plastic_var", "count", "true", "predicted", "both")

    def __init__(self):
        self.sums = np.zeros((len(SPRING_CLASSES), len(self.FIELDS)))

    @torch.no_grad()
    def add(self, output, sample, index=None):
        m, p = output["moment_ratio"].detach().double(), output["plastic"].detach().double()
        tm, tp, spring_class = sample["moment_ratio"].double(), sample["plastic"].double(), sample["spring_class"]
        if index is not None:
            tm, tp, spring_class = tm[:, index], tp[:, index], spring_class[index]
        true, predicted = tp.abs().amax(dim=0) > ACCURACY_LEVEL, p.abs().amax(dim=0) > ACCURACY_LEVEL
        values = torch.stack([((m - tm) ** 2).mean(dim=0), tm.var(dim=0, unbiased=False),
                              ((p - tp) ** 2).mean(dim=0), tp.var(dim=0, unbiased=False),
                              torch.ones_like(tm[0]), true.double(), predicted.double(), (true & predicted).double()], dim=1)
        sums = torch.zeros(len(SPRING_CLASSES), len(self.FIELDS), dtype=torch.float64, device=values.device)
        sums.index_add_(0, spring_class, values)
        self.sums += sums.cpu().numpy()

    def summary(self):
        out = {}
        for name, row in [("all", self.sums.sum(axis=0))] + list(zip(SPRING_CLASSES, self.sums)):
            v = dict(zip(self.FIELDS, (float(x) for x in row)))
            if not v["count"]:
                continue
            out[name] = {"hinges": int(v["count"]),
                         "moment_r2": 1.0 - v["moment_se"] / v["moment_var"] if v["moment_var"] > 0 else None,
                         "plastic_r2": 1.0 - v["plastic_se"] / v["plastic_var"] if v["plastic_var"] > 0 else None,
                         "yield_recall": v["both"] / v["true"] if v["true"] else None,
                         "yield_precision": v["both"] / v["predicted"] if v["predicted"] else None}
        return out


@torch.no_grad()
def evaluate(model, dataset, device, weights=None, chunk=512):
    """(mean loss parts, Scores summary) of a model over a dataset, every spring of every sample."""
    model.eval()
    scores, totals = Scores(), {}
    for item in range(len(dataset)):
        sample = to_device(dataset[item], device)
        output = model.predict(sample, chunk=chunk)
        _total, parts = hinge_loss(output, sample, None, weights)
        for key, value in parts.items():
            totals[key] = totals.get(key, 0.0) + value
        scores.add(output, sample)
    count = max(len(dataset), 1)
    return {key: value / count for key, value in totals.items()}, scores.summary()
