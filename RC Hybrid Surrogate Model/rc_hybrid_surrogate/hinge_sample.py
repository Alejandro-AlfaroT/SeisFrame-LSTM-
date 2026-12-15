"""Reader of hinge training samples (schema seisframe_hinge_sample_v1) and the exact transform to the learning target.

A sample is one design folder (design.npz, design.json) and one run of it (runs/<run_id>.npz, .json); the format is
written by Data_Generation.Hinge_Sample of the structural code and is restated here so that the reader depends on
nothing but numpy.

The learning target (decision record of 2026-11-12) is, per active spring and clock step,

    moment ratio      m  = M / My(sign of M)                      bounded by the capping ratio, about 1.1
    plastic rotation  p  = (theta - M / Ke) / ROTATION_UNIT       zero for a spring that never leaves its elastic branch

and it is an exact, invertible transform of the stored moment and rotation: ``recompose`` returns them from (m, p).
Springs differ in number from design to design, so everything per spring is ragged across a batch.

The ground motion is given on the same 0.02 s clock: each clock step carries the ``samples`` acceleration values of
the interval that ends at it, so no content of a finer record is discarded and no step sees the future.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

SCHEMA = "seisframe_hinge_sample_v1"
CLOCK_DT = 0.02
ROTATION_UNIT = 0.01                              # rad: the fixed unit of the plastic rotation target
DESIGN_NPZ, DESIGN_JSON, RUNS_DIR = "design.npz", "design.json", "runs"
MEMBER_TYPES = ("column", "beam_x", "beam_y")
SYSTEMS = ("frame", "gravity")
COMMAND_FIELDS = ("ke", "dp_pos", "dpc_pos", "du_pos", "fy_pos", "fmax_fy_pos", "fres_fy_pos",
                  "dp_neg", "dpc_neg", "du_neg", "fy_neg", "fmax_fy_neg", "fres_fy_neg",
                  "lamda_s", "lamda_c", "lamda_a", "lamda_k", "c_s", "c_c", "c_a", "c_k", "d_pos", "d_neg")
KE, FY_POS, FY_NEG = (COMMAND_FIELDS.index(name) for name in ("ke", "fy_pos", "fy_neg"))
REQUIRED_DESIGN = ("spring_material_tag", "spring_member_tag", "spring_end_id", "spring_axis_direction",
                   "spring_member_type", "spring_system", "spring_level", "spring_command", "spring_k0",
                   "spring_theta_p", "spring_theta_pc", "spring_lambda", "spring_gravity_moment_kip_in",
                   "spring_gravity_rotation_rad")
REQUIRED_RUN = ("time_sec", "moment_kip_in", "rotation_rad", "gm_acc_x_in_s2", "gm_acc_y_in_s2")
MEMBER_FEATURES = ("member_length_in", "member_b_in", "member_h_in", "member_fc_ksi", "member_i_eff_in4",
                   "member_axial_ratio", "member_bar_size", "member_top_bars", "member_bot_bars", "member_side_bars",
                   "member_tie_bar_size", "member_tie_legs", "member_tie_spacing_in")
SPLIT_CELLS = ("train", "validation", "test_seen_design_new_event", "test_new_design_seen_event",
               "test_new_design_new_event")


class SampleError(ValueError):
    """A file that does not meet the sample format."""


@dataclass(frozen=True)
class Design:
    folder: Path
    meta: dict
    arrays: dict

    @property
    def design_id(self):
        return self.meta["design_id"]

    @property
    def springs(self):
        return len(self.arrays["spring_material_tag"])

    @property
    def ke(self):
        return self.arrays["spring_command"][:, KE]

    @property
    def my_pos(self):
        return self.arrays["spring_command"][:, FY_POS]

    @property
    def my_neg(self):
        return self.arrays["spring_command"][:, FY_NEG]

    def has(self, block):
        return block in self.meta["blocks"]


@dataclass(frozen=True)
class Run:
    design: Design
    run_id: str
    meta: dict
    arrays: dict

    @property
    def event(self):
        return str(self.meta["ground_motion"]["event"])

    @property
    def rows(self):
        return len(self.arrays["time_sec"])


def load_design(folder):
    folder = Path(folder)
    meta = json.loads((folder / DESIGN_JSON).read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA:
        raise SampleError(f"{folder}: schema {meta.get('schema')!r}, expected {SCHEMA!r}")
    if tuple(meta.get("command_fields", ())) != COMMAND_FIELDS or tuple(meta.get("member_types", ())) != MEMBER_TYPES:
        raise SampleError(f"{folder}: command_fields or member_types differ from this reader")
    with np.load(folder / DESIGN_NPZ) as data:
        arrays = {name: data[name] for name in data.files}
    missing = [name for name in REQUIRED_DESIGN if name not in arrays]
    if missing:
        raise SampleError(f"{folder}: design.npz lacks {missing}")
    springs = len(arrays["spring_material_tag"])
    command = np.asarray(arrays["spring_command"], dtype=float)
    if command.shape != (springs, len(COMMAND_FIELDS)) or not np.all(np.isfinite(command)):
        raise SampleError(f"{folder}: spring_command is not (springs, {len(COMMAND_FIELDS)}) and finite")
    if np.any(command[:, [KE, FY_POS, FY_NEG]] <= 0.0):
        raise SampleError(f"{folder}: stiffness and yield moments must be positive")
    for name in REQUIRED_DESIGN:
        if len(arrays[name]) != springs:
            raise SampleError(f"{folder}: {name} has {len(arrays[name])} rows for {springs} springs")
    return Design(folder, meta, arrays)


def load_run(design, run_id):
    target = design.folder / RUNS_DIR / f"{run_id}.npz"
    meta = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA or meta.get("design_id") != design.design_id:
        raise SampleError(f"{target}: not a run of design {design.design_id!r} in schema {SCHEMA!r}")
    with np.load(target) as data:
        arrays = {name: data[name] for name in data.files}
    missing = [name for name in REQUIRED_RUN if name not in arrays]
    if missing:
        raise SampleError(f"{target}: lacks {missing}")
    time = np.asarray(arrays["time_sec"], dtype=float)
    if not np.allclose(time, np.arange(len(time)) * CLOCK_DT, rtol=0.0, atol=1e-9):
        raise SampleError(f"{target}: time_sec is not the {CLOCK_DT} s clock")
    for name in ("moment_kip_in", "rotation_rad"):
        if arrays[name].shape != (len(time), design.springs):
            raise SampleError(f"{target}: {name} is {arrays[name].shape}, expected {(len(time), design.springs)}")
    return Run(design, str(run_id), meta, arrays)


def discover(root):
    """(design folder, run id) of every complete sample under ``root``, sorted."""
    out = []
    for design_json in sorted(Path(root).glob(f"*/{DESIGN_JSON}")):
        runs = design_json.parent / RUNS_DIR
        for npz in sorted(runs.glob("*.npz")) if runs.is_dir() else ():
            if npz.with_suffix(".json").exists():
                out.append((design_json.parent, npz.stem))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The learning target
# ---------------------------------------------------------------------------------------------------------------------
def acting_yield_moment(signed, my_pos, my_neg):
    """The yield moment of the sign of ``signed`` (rows x springs): My+ where it is not negative, My- elsewhere."""
    return np.where(np.asarray(signed) >= 0.0, my_pos, my_neg)


def targets(design, run, rotation_unit=ROTATION_UNIT, dtype=np.float32):
    """(moment ratio, plastic rotation in ``rotation_unit``), each (rows, springs)."""
    moment = np.asarray(run.arrays["moment_kip_in"], dtype=float)
    rotation = np.asarray(run.arrays["rotation_rad"], dtype=float)
    ratio = moment / acting_yield_moment(moment, design.my_pos, design.my_neg)
    plastic = (rotation - moment / design.ke) / rotation_unit
    return ratio.astype(dtype), plastic.astype(dtype)


def recompose(ratio, plastic, design, rotation_unit=ROTATION_UNIT):
    """(moment in kip-in, rotation in rad) from the learning target: the inverse of ``targets``."""
    ratio, plastic = np.asarray(ratio, dtype=float), np.asarray(plastic, dtype=float)
    moment = ratio * acting_yield_moment(ratio, design.my_pos, design.my_neg)
    return moment, moment / design.ke + plastic * rotation_unit


def gravity_ratio(design):
    """Moment at the gravity state over the yield moment of its sign, per spring."""
    moment = np.asarray(design.arrays["spring_gravity_moment_kip_in"], dtype=float)
    return moment / acting_yield_moment(moment, design.my_pos, design.my_neg)


# ---------------------------------------------------------------------------------------------------------------------
# The monotonic IMK backbone of each spring (consistency terms of the training loss, 2026-11-17)
# ---------------------------------------------------------------------------------------------------------------------
BACKBONE_FIELDS = ("theta_y_pos", "theta_y_neg", "fmax_fy_pos", "fmax_fy_neg", "theta_p_cap_pos", "theta_p_cap_neg")


def spring_backbone(design, rotation_unit=ROTATION_UNIT, dtype=np.float32):
    """(springs, 6) in the order of BACKBONE_FIELDS, from the installed IMK command: the yield rotation My / Ke of each
    sign and the pre-capping plastic rotation of each sign, both in ``rotation_unit``, and the capping strength ratio
    Fmax / Fy of each sign."""
    command = np.asarray(design.arrays["spring_command"], dtype=float)
    field = {name: command[:, k] for k, name in enumerate(COMMAND_FIELDS)}
    ke = field["ke"]
    table = np.stack([field["fy_pos"] / ke / rotation_unit, field["fy_neg"] / ke / rotation_unit,
                      field["fmax_fy_pos"], field["fmax_fy_neg"],
                      field["dp_pos"] / rotation_unit, field["dp_neg"] / rotation_unit], axis=1)
    return table.astype(dtype)


def backbone_bound(ratio, plastic, backbone):
    """The largest moment ratio the monotonic IMK backbone allows in the moment's own direction (rows x springs).

    With the total rotation theta = plastic + ratio x theta_y of the moment's sign (in the unit of ``plastic``), the
    bound is min(Fmax/Fy, 1 + (Fmax/Fy - 1) (theta - theta_y) / theta_p,cap) for a moment that is not negative, and the
    same with -theta and the negative-sign values otherwise. Cyclic deterioration only lowers the strength, so no
    moment of an IMK spring exceeds it before capping; the post-capping branch is not included.
    """
    ratio, plastic, b = (np.asarray(x, dtype=float) for x in (ratio, plastic, backbone))
    positive = ratio >= 0.0
    theta = plastic + ratio * np.where(positive, b[:, 0], b[:, 1])
    upper = np.minimum(b[:, 2], 1.0 + (b[:, 2] - 1.0) * (theta - b[:, 0]) / b[:, 4])
    lower = np.minimum(b[:, 3], 1.0 + (b[:, 3] - 1.0) * (-theta - b[:, 1]) / b[:, 5])
    return np.where(positive, upper, lower)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------
def fold_ground_motion(acc_x, acc_y, gm_dt, rows, clock_dt=CLOCK_DT, samples=4, dtype=np.float32):
    """Both components on the clock: (rows, 2 * samples), X samples then Y samples.

    Each component is read on the fine grid clock_dt / samples by linear interpolation between its recorded points
    (zero after its end). Clock row r > 0 carries the fine values at t_r - clock_dt + clock_dt/samples, ..., t_r, in
    time order; row 0, the gravity state, is zero.
    """
    fine_dt = clock_dt / samples
    fine_time = np.arange(1, (rows - 1) * samples + 1) * fine_dt
    out = np.zeros((rows, 2 * samples))
    for k, acc in enumerate((acc_x, acc_y)):
        acc = np.asarray(acc, dtype=float)
        fine = np.interp(fine_time, np.arange(len(acc)) * gm_dt, acc, right=0.0)
        out[1:, k * samples:(k + 1) * samples] = fine.reshape(rows - 1, samples)
    return out.astype(dtype)


def spring_features(design, modal_slots=None):
    """A (springs, n) table of static inputs per spring and its column names.

    Always: the six numbers of the spring in scaled form, its gravity moment ratio and its identity. With the
    ``members`` block: the member's size, concrete strength, stiffness, axial ratio and reinforcement details. With
    the ``modal`` block: the spring's elastic share of each mode over its yield moment. Values are physical or
    logarithmic, not standardised: the statistics of the training split are applied by the trainer.

    ``modal_slots`` (2026-11-16): designs of different heights save different numbers of modes. With a slot count the
    modal block has that many mode slots, each with its X and Y share and a presence flag (mode_k_present); a slot
    beyond the design's modes holds zeros and flag 0, and the trainer leaves such values out of its statistics. A design
    with more modes than slots is refused, never truncated. Without it the block has 2 columns per saved mode.
    """
    a = design.arrays
    ke, my_pos, my_neg = design.ke, design.my_pos, design.my_neg
    k0 = np.where(np.isfinite(a["spring_k0"]), a["spring_k0"], ke / 20.0)
    my = np.minimum(my_pos, my_neg)
    levels = max(int(np.max(a["spring_level"])), 1)
    columns = {
        "log10_my_kip_in": np.log10(my),
        "log10_my_neg_over_pos": np.log10(my_neg / my_pos),
        "log10_k0_kip_in_per_rad": np.log10(k0),
        "member_yield_rotation_unit": my / k0 / ROTATION_UNIT,
        "theta_p_unit": a["spring_theta_p"] / ROTATION_UNIT,
        "theta_pc_unit": a["spring_theta_pc"] / ROTATION_UNIT,
        "log10_lambda": np.log10(a["spring_lambda"]),
        "gravity_moment_ratio": gravity_ratio(design),
        "is_column": a["spring_member_type"] == MEMBER_TYPES.index("column"),
        "is_beam_x": a["spring_member_type"] == MEMBER_TYPES.index("beam_x"),
        "is_beam_y": a["spring_member_type"] == MEMBER_TYPES.index("beam_y"),
        "is_gravity_system": a["spring_system"] == SYSTEMS.index("gravity"),
        "is_end_j": a["spring_end_id"] == 2,
        "is_local_z": a["spring_axis_direction"] == 6,
        "level_over_levels": a["spring_level"] / levels,
        "is_top_level": a["spring_level"] == levels,
    }
    if design.has("members"):
        row = np.searchsorted(a["member_tag"], a["spring_member_tag"])
        if not np.array_equal(a["member_tag"][row], a["spring_member_tag"]):
            raise SampleError(f"{design.folder}: member tags are not sorted or a spring's member is missing")
        for name in MEMBER_FEATURES:
            columns[name] = np.asarray(a[name], dtype=float)[row]
        columns["member_has_flange"] = np.isfinite(np.asarray(a["member_flange_width_in"], dtype=float)[row])
        columns["member_flange_width_in"] = np.nan_to_num(np.asarray(a["member_flange_width_in"], dtype=float)[row])
    if design.has("modal"):
        share = np.asarray(a["spring_modal_share"], dtype=float) / my[:, None, None]
        modes = share.shape[1]
        if modal_slots is not None and modes > int(modal_slots):
            raise SampleError(f"{design.folder}: {modes} saved modes do not fit {int(modal_slots)} modal slots")
        for mode in range(modes if modal_slots is None else int(modal_slots)):
            present = mode < modes
            columns[f"mode_{mode + 1}_share_x_over_my"] = share[:, mode, 0] if present else np.zeros(len(my))
            columns[f"mode_{mode + 1}_share_y_over_my"] = share[:, mode, 1] if present else np.zeros(len(my))
            if modal_slots is not None:
                columns[f"mode_{mode + 1}_present"] = np.full(len(my), float(present))
    names = list(columns)
    table = np.stack([np.asarray(columns[name], dtype=float) for name in names], axis=1)
    return table.astype(np.float32), names


# ---------------------------------------------------------------------------------------------------------------------
# Split by earthquake event and by building
# ---------------------------------------------------------------------------------------------------------------------
def split(samples, *, test_events=(), validation_events=(), test_designs=(), validation_designs=()):
    """Assigns (design id, event, anything...) tuples to the cells of SPLIT_CELLS.

    A test event never reaches training or validation, and neither does a test design. A sample of a validation event
    or a validation design that is not a test sample is a validation sample. Everything else trains.
    """
    test_events, validation_events = set(test_events), set(validation_events)
    test_designs, validation_designs = set(test_designs), set(validation_designs)
    if test_events & validation_events or test_designs & validation_designs:
        raise SampleError("an event or a design is named for both validation and test")
    cells = {name: [] for name in SPLIT_CELLS}
    for sample in samples:
        design_id, event = sample[0], sample[1]
        new_design, new_event = design_id in test_designs, event in test_events
        if new_design and new_event:
            cells["test_new_design_new_event"].append(sample)
        elif new_design:
            cells["test_new_design_seen_event"].append(sample)
        elif new_event:
            cells["test_seen_design_new_event"].append(sample)
        elif design_id in validation_designs or event in validation_events:
            cells["validation"].append(sample)
        else:
            cells["train"].append(sample)
    return cells
