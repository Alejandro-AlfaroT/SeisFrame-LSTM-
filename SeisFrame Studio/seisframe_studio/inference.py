"""SeisFrame-LSTM inputs for a building that has no recorded response, and its prediction.

The training reader (hinge_data.HingeDataset / run_arrays) needs a recorded run because it also makes the learning
target. The model reads only the building's graph, the motion folded on the 0.02 s clock and the two peak ground
accelerations, so the program builds exactly those, with the training code's own functions:

  graph       hinge_data.build_graph with the checkpoint's feature blocks and mode slots, standardised with the
              checkpoint's statistics (hinge_data.standardise)
  motion      the two applied components in in/s2 at their record step, the shorter one zero-padded to the longer
              (as the response-history analysis applies and stores them), folded by hinge_sample.fold_ground_motion
              onto rows = floor(samples x dt / 0.02) + 1 clock rows and divided by hinge_data.G_IN_S2
  intensity   the peak absolute acceleration of each component over hinge_data.G_IN_S2
"""

from __future__ import annotations

import time

import numpy as np

from . import paths

paths.use_surrogate()
from rc_hybrid_surrogate import hinge_data as hd          # noqa: E402
from rc_hybrid_surrogate import hinge_sample as hs        # noqa: E402

CLOCK_DT = hs.CLOCK_DT
# Mode-share inputs that are eigen-solver rounding in every training building (training standard deviation 1e-8 to
# 2e-8; mode 3 is the torsional mode of these doubly symmetric plans). They differ from build to build of the same
# building; the acceptance check reports their effect (finding of 2026-11-25).
NOISE_INPUTS = ("mode_3_share_x_over_my", "mode_3_share_y_over_my", "mode_9_share_x_over_my")


def clock_rows(samples, dt_sec):
    """Clock rows of a motion of ``samples`` points at ``dt_sec``: row 0 is the gravity state."""
    return int(np.floor(int(samples) * float(dt_sec) / CLOCK_DT + 1e-6)) + 1


def padded_pair(acc_x, acc_y):
    """The two components as float32 of one length, the shorter zero-padded (Hinge_Sample_Export._applied_motion)."""
    x, y = np.asarray(acc_x, dtype=np.float32), np.asarray(acc_y, dtype=np.float32)
    n = max(len(x), len(y))
    return (np.concatenate([x, np.zeros(n - len(x), np.float32)]), np.concatenate([y, np.zeros(n - len(y), np.float32)]))


def motion_inputs(acc_x_in_s2, acc_y_in_s2, dt_sec, samples=4):
    """(folded motion (rows, 2 * samples) in g, peak accelerations (2,) in g, rows) as the training reader makes them."""
    x, y = padded_pair(acc_x_in_s2, acc_y_in_s2)
    rows = clock_rows(len(x), dt_sec)
    folded = hs.fold_ground_motion(x, y, float(dt_sec), rows, samples=samples, dtype=np.float64) / hd.G_IN_S2
    peak = np.array([np.abs(x).max(), np.abs(y).max()]) / hd.G_IN_S2
    return folded.astype(np.float32), peak.astype(np.float32), rows


def load_design(folder):
    return hs.load_design(folder)


def graph_of(design, surrogate):
    return hd.build_graph(design, surrogate.blocks, surrogate.modal_slots)


def model_sample(graph, statistics, folded, peak):
    """The tensors HingeModel.predict reads, for one building and one motion."""
    import torch
    spring, edge, global_x = hd.standardise(graph, statistics)
    t = torch.from_numpy
    return {"node_x": t(graph.node_x), "edge_index": t(graph.edge_index), "edge_attr": t(edge), "spring_x": t(spring),
            "spring_joint": t(graph.spring_joint), "spring_far": t(graph.spring_far),
            "spring_gravity_ratio": t(graph.spring_gravity_ratio), "floor_node": t(graph.floor_node),
            "global_x": t(global_x), "ground_motion": t(np.ascontiguousarray(folded)), "intensity": t(peak)}


def predict(surrogate, design, graph, acc_x_in_s2, acc_y_in_s2, dt_sec, chunk=96):
    """Prediction of one building under one motion: moment ratio and plastic rotation (rows, springs) in the model's
    units, floor drift (rows, floors, 2) in percent of floor elevation, with the time it took."""
    import torch
    folded, peak, rows = motion_inputs(acc_x_in_s2, acc_y_in_s2, dt_sec)
    sample = model_sample(graph, surrogate.statistics, folded, peak)
    started = time.perf_counter()
    with torch.no_grad():
        out = surrogate.model.predict(sample, chunk=chunk)
    seconds = time.perf_counter() - started
    return {"moment_ratio": out["moment_ratio"].numpy().astype(np.float32),
            "plastic": out["plastic"].numpy().astype(np.float32),
            "floor_drift": out["floor_drift"].numpy().astype(np.float32),
            "rows": rows, "peak_g": peak, "seconds": seconds}
