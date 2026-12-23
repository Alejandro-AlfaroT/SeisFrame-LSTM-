"""Graphs and tensors of hinge training samples for the hinge model (schema seisframe_hinge_sample_v1).

One design becomes one graph, built once and shared by all of its runs:

  nodes   the grid nodes of the frame (base and joints) and one node per floor;
  edges   every member in both directions, and every joint tied to its floor node in both directions;
  springs each active member-end spring, attached to its joint node and knowing the node at the member's far end.

Node positions are worked out from the members (a column of story k at plan position (i, j) runs from level k - 1 to
level k), so a design needs only its ``members`` block and its geometry, not a node table. Per-spring inputs are the
table of hinge_sample.spring_features; which blocks they use (base, members, modal) is chosen once for a data set and
every design must have them.

One run adds the ground motion folded onto the clock, the learning target (moment ratio, plastic rotation) and the
floor displacements as an auxiliary target for the frame-level part. Features with free scale are standardised with
the statistics of the training designs only (``fit_statistics``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import hinge_sample as hs

G_IN_S2 = 386.088                                 # in/s^2: the ground motion is given to the model in g
FEATURE_BLOCKS = ("base", "members", "modal")
SPRING_CLASSES = ("frame_beam", "gravity_beam", "frame_column", "gravity_column")
YIELD_THRESHOLD = 0.005                           # plastic rotation in the target unit (5e-5 rad) that counts as yielded
NODE_FEATURES = ("x_over_plan", "y_over_plan", "z_over_height", "is_base", "is_joint", "is_floor_node", "is_corner",
                 "is_edge", "is_interior", "floor_weight_share", "has_floor_weight")
EDGE_FEATURES = ("is_column", "is_beam_x", "is_beam_y", "is_floor_tie", "is_gravity_system", "is_reversed",
                 "length_in", "b_in", "h_in", "fc_ksi", "log10_i_eff_in4", "axial_ratio", "bar_size", "top_bars",
                 "bot_bars", "side_bars", "tie_bar_size", "tie_legs", "tie_spacing_in", "has_flange", "flange_width_in")
EDGE_FLAGS = 6                                    # the leading yes/no columns of EDGE_FEATURES are not standardised
GLOBAL_FEATURES = ("stories", "bays_x", "bays_y", "height_in", "bay_x_in", "bay_y_in", "story_height_in", "sds", "sd1",
                   "period_x_sec", "period_y_sec")
BASE_SPRING_COLUMNS = 16                          # hinge_sample.spring_features: the columns every design has


class DataError(ValueError):
    """A design or a run that cannot be turned into model inputs."""


@dataclass(frozen=True)
class Graph:
    design_id: str
    node_x: np.ndarray            # (nodes, len(NODE_FEATURES))
    edge_index: np.ndarray        # (2, edges) source, destination
    edge_attr: np.ndarray         # (edges, len(EDGE_FEATURES))
    spring_x: np.ndarray          # (springs, n)
    spring_names: tuple
    spring_joint: np.ndarray      # (springs,) node index of the spring's joint
    spring_far: np.ndarray        # (springs,) node index of the far end of the spring's member
    spring_class: np.ndarray      # (springs,) index into SPRING_CLASSES
    spring_story: np.ndarray      # (springs,) zero-based story of a column or floor of a beam
    spring_gravity_ratio: np.ndarray
    floor_node: np.ndarray        # (floors,) node index of each floor node
    floor_elevation: np.ndarray   # (floors,) in
    global_x: np.ndarray          # (len(GLOBAL_FEATURES),)
    spring_present: np.ndarray = None   # (n,) False for an input column the design does not have (an absent mode slot)
    spring_backbone: np.ndarray = None  # (springs, 6) hinge_sample.spring_backbone: the loss's IMK terms, not an input

    @property
    def springs(self):
        return len(self.spring_joint)


def _periods(design):
    """(period of the mode with most X mass, same for Y), from the modal block or the description; NaN if unknown."""
    if design.has("modal"):
        ratio, period = design.arrays["modal_mass_ratio"], design.arrays["modal_period_sec"]
        return float(period[int(np.argmax(ratio[:, 0]))]), float(period[int(np.argmax(ratio[:, 1]))])
    stated = design.meta.get("periods_sec") or {}
    return float(stated.get("tx") or np.nan), float(stated.get("ty") or np.nan)


MEMBER_SPRING_COLUMNS = frozenset(hs.MEMBER_FEATURES) | {"member_has_flange", "member_flange_width_in"}


def _spring_columns(names, blocks):
    keep = []
    for index, name in enumerate(names):
        block = "modal" if name.startswith("mode_") else ("members" if name in MEMBER_SPRING_COLUMNS else "base")
        if block in blocks:
            keep.append(index)
    return keep


def _column_present(name, modes):
    """Whether a spring input column holds a value of the design: the shares of mode slot k exist when k <= modes."""
    if name.startswith("mode_") and "_share_" in name:
        return int(name.split("_")[1]) <= modes
    return True


def build_graph(design, blocks=("base", "members"), modal_slots=None):
    """The graph of one design. ``blocks``: which groups of per-spring inputs to use; ``modal_slots``: the fixed
    number of mode slots of the modal block (hinge_sample.spring_features), needed when designs differ in modes."""
    blocks = tuple(blocks)
    if not set(blocks) <= set(FEATURE_BLOCKS) or "base" not in blocks:
        raise DataError(f"feature blocks must include 'base' and come from {FEATURE_BLOCKS}, got {blocks}")
    if not design.has("members"):
        raise DataError(f"{design.design_id}: the graph needs the members block")
    if "modal" in blocks and not design.has("modal"):
        raise DataError(f"{design.design_id}: the modal block was asked for and this design has none")
    a, geometry = design.arrays, design.meta.get("geometry") or {}
    try:
        nx, ny, nz = int(geometry["NUM_BAY_X"]), int(geometry["NUM_BAY_Y"]), int(geometry["NUM_FLOOR"])
        bay_x, bay_y, story = float(geometry["BAY_X"]), float(geometry["BAY_Y"]), float(geometry["STORY_H"])
    except KeyError as error:
        raise DataError(f"{design.design_id}: the description has no geometry entry {error}") from None

    column = a["member_type"] == hs.MEMBER_TYPES.index("column")
    position = {}
    for tag_i, tag_j, level, gi, gj in zip(a["member_node_i"][column], a["member_node_j"][column], a["member_level"][column],
                                           a["member_grid_i"][column], a["member_grid_j"][column]):
        position[int(tag_i)] = (int(level) - 1, int(gi), int(gj))
        position[int(tag_j)] = (int(level), int(gi), int(gj))
    used = set(int(t) for t in a["member_node_i"]) | set(int(t) for t in a["member_node_j"])
    if not used <= set(position):
        raise DataError(f"{design.design_id}: a member end is not the end of any column")
    tags = sorted(used)
    index = {tag: n for n, tag in enumerate(tags)}
    grid_nodes, floors = len(tags), nz
    weight = np.asarray(a["floor_weight_kip"], dtype=float) if design.has("floors") else np.full(floors, np.nan)
    has_weight = bool(np.all(np.isfinite(weight))) and len(weight) == floors
    node_x = np.zeros((grid_nodes + floors, len(NODE_FEATURES)), dtype=np.float32)
    for tag, n in index.items():
        level, gi, gj = position[tag]
        on_x, on_y = gi in (0, nx), gj in (0, ny)
        node_x[n] = [gi / nx, gj / ny, level / nz, level == 0, level > 0, 0.0, on_x and on_y, on_x != on_y,
                     not (on_x or on_y), 0.0, 0.0]
    for floor in range(floors):
        share = float(weight[floor] / weight.mean()) if has_weight else 0.0
        node_x[grid_nodes + floor] = [0.5, 0.5, (floor + 1) / nz, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, share, float(has_weight)]

    member_i = np.array([index[int(t)] for t in a["member_node_i"]])
    member_j = np.array([index[int(t)] for t in a["member_node_j"]])
    flange = np.asarray(a["member_flange_width_in"], dtype=float)
    static = np.stack([
        a["member_length_in"], a["member_b_in"], a["member_h_in"], a["member_fc_ksi"], np.log10(a["member_i_eff_in4"]),
        a["member_axial_ratio"], a["member_bar_size"], a["member_top_bars"], a["member_bot_bars"], a["member_side_bars"],
        a["member_tie_bar_size"], a["member_tie_legs"], a["member_tie_spacing_in"], np.isfinite(flange),
        np.nan_to_num(flange)], axis=1).astype(float)
    kinds = np.stack([a["member_type"] == k for k in range(3)], axis=1).astype(float)
    gravity = (a["member_system"] == hs.SYSTEMS.index("gravity")).astype(float)[:, None]
    zero, one = np.zeros((len(member_i), 1)), np.ones((len(member_i), 1))
    forward = np.hstack([kinds, zero, gravity, zero, static])
    backward = np.hstack([kinds, zero, gravity, one, static])
    joints = np.array([n for tag, n in index.items() if position[tag][0] > 0])
    floor_of = np.array([grid_nodes + position[tags[n]][0] - 1 for n in joints])
    tie = np.zeros((len(joints), len(EDGE_FEATURES)))
    tie[:, EDGE_FEATURES.index("is_floor_tie")] = 1.0
    tie_back = tie.copy()
    tie_back[:, EDGE_FEATURES.index("is_reversed")] = 1.0
    edge_index = np.hstack([np.stack([member_i, member_j]), np.stack([member_j, member_i]),
                            np.stack([joints, floor_of]), np.stack([floor_of, joints])])
    edge_attr = np.vstack([forward, backward, tie, tie_back]).astype(np.float32)
    if not np.all(np.isfinite(edge_attr)):
        raise DataError(f"{design.design_id}: a member property is not finite")

    table, names = hs.spring_features(design, modal_slots)
    keep = _spring_columns(names, blocks)
    modes = int(np.asarray(a["spring_modal_share"]).shape[1]) if design.has("modal") else 0
    present = np.array([_column_present(names[k], modes) for k in keep], dtype=bool)
    row = np.searchsorted(a["member_tag"], a["spring_member_tag"])
    joint = np.array([index[int(t)] for t in a["spring_joint_node"]])
    far = np.where(joint == member_i[row], member_j[row], member_i[row])
    if np.any((joint != member_i[row]) & (joint != member_j[row])):
        raise DataError(f"{design.design_id}: a spring's joint is not an end of its member")
    # Both ends of a column use the story it spans, even when the lower joint is at the base.
    level = a["spring_level"]
    if not np.array_equal(level, a["member_level"][row]) or not np.isin(level, np.arange(1, floors + 1)).all():
        raise DataError(f"{design.design_id}: spring_level must match the member's level in 1..{floors}")
    is_column = a["spring_member_type"] == hs.MEMBER_TYPES.index("column")
    is_gravity = a["spring_system"] == hs.SYSTEMS.index("gravity")
    period_x, period_y = _periods(design)
    site = design.meta.get("site") or {}
    global_x = np.array([nz, nx, ny, nz * story, bay_x, bay_y, story, float(site.get("sds") or np.nan),
                         float(site.get("sd1") or np.nan), period_x, period_y], dtype=np.float32)
    if not np.all(np.isfinite(global_x)):
        raise DataError(f"{design.design_id}: a building-level input is missing: {dict(zip(GLOBAL_FEATURES, global_x))}")
    return Graph(
        design_id=design.design_id, node_x=node_x, edge_index=edge_index.astype(np.int64), edge_attr=edge_attr,
        spring_x=table[:, keep], spring_names=tuple(names[k] for k in keep), spring_joint=joint.astype(np.int64),
        spring_far=far.astype(np.int64), spring_class=(2 * is_column + is_gravity).astype(np.int64),
        spring_story=level.astype(np.int64) - 1,
        spring_gravity_ratio=hs.gravity_ratio(design).astype(np.float32),
        floor_node=np.arange(grid_nodes, grid_nodes + floors, dtype=np.int64),
        floor_elevation=story * np.arange(1, floors + 1, dtype=np.float64), global_x=global_x, spring_present=present,
        spring_backbone=hs.spring_backbone(design))


def run_arrays(design, run, graph, samples=4, max_rows=None):
    """Model inputs and targets of one run as numpy arrays (see ``HingeDataset`` for the meaning of each)."""
    rows = run.rows if max_rows is None else min(run.rows, int(max_rows))
    motion = run.meta["ground_motion"]
    folded = hs.fold_ground_motion(run.arrays["gm_acc_x_in_s2"], run.arrays["gm_acc_y_in_s2"], float(motion["dt_sec"]),
                                   run.rows, samples=samples, dtype=np.float64)[:rows] / G_IN_S2
    ratio, plastic = hs.targets(design, run)
    peak = np.array([np.abs(run.arrays["gm_acc_x_in_s2"]).max(), np.abs(run.arrays["gm_acc_y_in_s2"]).max()]) / G_IN_S2
    floors = len(graph.floor_node)
    if "floor_disp_in" in run.arrays and run.arrays["floor_disp_in"].shape[1] == floors:
        drift = 100.0 * run.arrays["floor_disp_in"][:rows, :, :2].astype(np.float64) / graph.floor_elevation[None, :, None]
    else:
        drift = np.full((rows, floors, 2), np.nan)
    return {"ground_motion": folded.astype(np.float32), "intensity": peak.astype(np.float32),
            "moment_ratio": ratio[:rows], "plastic": plastic[:rows], "floor_drift": drift.astype(np.float32)}


def fit_statistics(graphs):
    """Mean and standard deviation of the free-scale inputs over the given (training) graphs."""
    def moments(values, flags=0):
        mean, std = values.mean(axis=0), values.std(axis=0)
        mean[:flags], std[:flags] = 0.0, 1.0
        return mean.astype(np.float32), np.where(std > 1e-8, std, 1.0).astype(np.float32)

    graphs = list(graphs)
    if not graphs:
        raise DataError("no training design to take statistics from")
    widths = {g.spring_x.shape[1] for g in graphs}
    if len(widths) != 1:
        raise DataError(f"spring inputs differ in width across designs ({sorted(widths)}): give modal_slots")
    # Spring statistics over the values the designs have: an absent mode slot is left out, not counted as zero.
    spring = np.vstack([np.where(g.spring_present[None, :], g.spring_x, np.nan) if g.spring_present is not None
                        else g.spring_x for g in graphs]).astype(np.float64)
    members = np.vstack([g.edge_attr[g.edge_attr[:, EDGE_FEATURES.index("is_floor_tie")] == 0] for g in graphs]).astype(np.float64)
    globals_ = np.stack([g.global_x for g in graphs]).astype(np.float64)
    out = {}
    present = np.isfinite(spring)
    counts = present.sum(axis=0)
    filled = np.where(present, spring, 0.0)
    mean = np.divide(filled.sum(axis=0), counts, out=np.zeros(spring.shape[1]), where=counts > 0)
    var = np.divide((np.where(present, spring - mean, 0.0) ** 2).sum(axis=0), counts, out=np.zeros(spring.shape[1]),
                    where=counts > 0)
    std = np.sqrt(var)
    out["spring_mean"] = mean.astype(np.float32)
    out["spring_std"] = np.where(std > 1e-8, std, 1.0).astype(np.float32)
    out["edge_mean"], out["edge_std"] = moments(members, flags=EDGE_FLAGS)
    out["global_mean"], out["global_std"] = moments(globals_)
    return out


def standardise(graph, statistics):
    """(spring_x, edge_attr, global_x) of a graph with the given statistics applied; floor ties keep zero attributes."""
    spring = (graph.spring_x - statistics["spring_mean"]) / statistics["spring_std"]
    if graph.spring_present is not None:
        spring[:, ~graph.spring_present] = 0.0          # an absent mode slot: zero, and its presence flag says so
    edge = (graph.edge_attr - statistics["edge_mean"]) / statistics["edge_std"]
    tie = graph.edge_attr[:, EDGE_FEATURES.index("is_floor_tie")] == 1
    edge[tie] = graph.edge_attr[tie]
    global_x = (graph.global_x - statistics["global_mean"]) / statistics["global_std"]
    return spring.astype(np.float32), edge.astype(np.float32), global_x.astype(np.float32)


def graph_tensors(graph, statistics):
    """Static model inputs shared by training and inference. Routing indices stay unstandardised."""
    spring, edge, global_x = standardise(graph, statistics)
    t = torch.from_numpy
    return {"node_x": t(graph.node_x), "edge_index": t(graph.edge_index), "edge_attr": t(edge), "spring_x": t(spring),
            "spring_joint": t(graph.spring_joint), "spring_far": t(graph.spring_far),
            "spring_class": t(graph.spring_class), "spring_story": t(graph.spring_story),
            "spring_gravity_ratio": t(graph.spring_gravity_ratio), "floor_node": t(graph.floor_node),
            "global_x": t(global_x)}


class HingeDataset(torch.utils.data.Dataset):
    """One item per (design folder, run id): the design's graph and the run's sequences, as tensors.

    Keys of an item: design_id, run_id, event; node_x, edge_index, edge_attr, spring_x, spring_joint, spring_far,
    spring_class, spring_story, spring_gravity_ratio, spring_backbone (springs, 6; hinge_sample.BACKBONE_FIELDS,
    read by the loss's IMK terms only), floor_node, global_x; ground_motion (rows, 2 * samples) in g; intensity (2,)
    peak ground acceleration in g; moment_ratio and plastic (rows, springs); floor_drift (rows, floors, 2) in percent
    of the floor's elevation, NaN where not recorded.
    """

    def __init__(self, samples, statistics, blocks=("base", "members"), max_rows=None, cache_runs=True, modal_slots=None):
        """``cache_runs``: True keeps every loaded run (unbounded, the earlier behaviour); False or 0 keeps none; an
        integer N > 0 keeps the N most recently used runs. Designs, graphs and their static tensors are always kept."""
        from collections import OrderedDict
        self.samples = [(Path(folder), str(run_id)) for folder, run_id in samples]
        self.statistics, self.blocks, self.max_rows, self.cache_runs = statistics, tuple(blocks), max_rows, cache_runs
        self.modal_slots = modal_slots
        self._designs, self._graphs, self._static, self._runs = {}, {}, {}, OrderedDict()

    def __len__(self):
        return len(self.samples)

    def design(self, folder):
        if folder not in self._designs:
            self._designs[folder] = hs.load_design(folder)
            self._graphs[folder] = build_graph(self._designs[folder], self.blocks, self.modal_slots)
        return self._designs[folder], self._graphs[folder]

    def _static_tensors(self, folder):
        if folder not in self._static:
            _design, graph = self.design(folder)
            self._static[folder] = {**graph_tensors(graph, self.statistics),
                                    "spring_backbone": torch.from_numpy(graph.spring_backbone)}
        return self._static[folder]

    def __getitem__(self, item):
        folder, run_id = self.samples[item]
        design, graph = self.design(folder)
        key = (folder, run_id)
        if key in self._runs:
            sequences, event = self._runs[key]
            self._runs.move_to_end(key)
        else:
            run = hs.load_run(design, run_id)
            sequences = {k: torch.from_numpy(v) for k, v in run_arrays(design, run, graph, max_rows=self.max_rows).items()}
            event = run.event
            if self.cache_runs:
                self._runs[key] = (sequences, event)
                limit = None if self.cache_runs is True else int(self.cache_runs)
                while limit is not None and len(self._runs) > limit:
                    self._runs.popitem(last=False)
        return {"design_id": design.design_id, "run_id": run_id, "event": event, **self._static_tensors(folder), **sequences}


def graphs_of(samples, blocks=("base", "members"), modal_slots=None):
    """design folder -> Graph for the distinct designs of ``samples`` (used to fit the statistics)."""
    out = {}
    for folder, _run_id in samples:
        folder = Path(folder)
        if folder not in out:
            out[folder] = build_graph(hs.load_design(folder), blocks, modal_slots)
    return out
