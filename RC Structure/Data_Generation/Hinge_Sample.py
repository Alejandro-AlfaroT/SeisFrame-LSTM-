"""Hinge training samples: the file format of the hinge-history learning target and the exact transforms on it (2026-11-12).

One sample is one DESIGN (a built model: springs, members, floors, modes) and one RUN of it (a response-history analysis
under one ground-motion pair). The static part is written once per design, every run beside it:

  <root>/<design_id>/design.npz            arrays of the design (SPRING_ARRAYS, plus the blocks listed in design.json)
  <root>/<design_id>/design.json           identity, units, code lists, which optional blocks are present
  <root>/<design_id>/runs/<run_id>.npz     histories on the common clock, full-rate scalars, the applied motion
  <root>/<design_id>/runs/<run_id>.json    earthquake event, record pair, scale, analysis status, the checks

What is stored, and why (decision record of 2026-11-12):
  * every ACTIVE spring: the beam local-z springs are identically zero under the rigid floor diaphragm and are dropped,
    after it has been checked that they are zero (``check_dropped_are_zero``); gravity-system members are kept;
  * moment and total spring rotation on a 0.02 s clock (``CLOCK_DT``), float32, row 0 being the gravity state. The pair
    the model is trained on, moment over the yield moment and plastic rotation (rotation minus moment over the spring
    stiffness), is an exact transform of those two arrays and of the spring table; it is made by the reader;
  * per spring, from the FULL-RATE histories before thinning: peak rotation and moment of each sign, residual rotation,
    work, first-yield time, peak plastic rotation (``run_scalars``);
  * the installed material command of every spring, so that the moment can be recomputed from the rotation with the
    material on its own (``rule_errors``): the data check of a run.

Units: kip, inch, second, radian. Nothing is filled with zero: a missing value is NaN and is counted.
This module holds no model and starts no analysis. ``rule_errors`` evaluates one uniaxial material at a time with the
OpenSees material tester and WIPES the OpenSees domain: call it only when the analysis model is no longer needed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

SCHEMA = "seisframe_hinge_sample_v1"
CLOCK_DT = 0.02                                   # s, the common clock of every stored history
DESIGN_NPZ, DESIGN_JSON, RUNS_DIR = "design.npz", "design.json", "runs"
MATERIAL = "IMKPeakOriented"
MEMBER_TYPES = ("column", "beam_x", "beam_y")      # codes 0, 1, 2
SYSTEMS = ("frame", "gravity")                    # codes 0, 1; -1 where the design does not say
AXIS_DIRECTIONS = (5, 6)                          # local y, local z
NODE_KINDS = ("base", "joint", "floor_master")    # codes 0, 1, 2
DROPPED_ROTATION_LIMIT = 1e-8                     # rad: a dropped spring must stay below this at every stored row
TIME_TOLERANCE = 1e-9                             # s

# The arguments of the installed uniaxial material after its name and tag, in the order OpenSees takes them.
COMMAND_FIELDS = ("ke", "dp_pos", "dpc_pos", "du_pos", "fy_pos", "fmax_fy_pos", "fres_fy_pos",
                  "dp_neg", "dpc_neg", "du_neg", "fy_neg", "fmax_fy_neg", "fres_fy_neg",
                  "lamda_s", "lamda_c", "lamda_a", "lamda_k", "c_s", "c_c", "c_a", "c_k", "d_pos", "d_neg")
KE, FY_POS, FY_NEG = COMMAND_FIELDS.index("ke"), COMMAND_FIELDS.index("fy_pos"), COMMAND_FIELDS.index("fy_neg")

SPRING_ARRAYS = {
    "spring_material_tag": "(n_springs,) uniaxial material tag of the spring",
    "spring_member_tag": "(n_springs,) physical member tag",
    "spring_end_id": "(n_springs,) 1 = member end i, 2 = member end j",
    "spring_axis_direction": "(n_springs,) local spring direction, 5 (local y) or 6 (local z)",
    "spring_member_type": "(n_springs,) index into member_types",
    "spring_system": "(n_springs,) index into systems (frame, gravity); -1 where unknown",
    "spring_level": "(n_springs,) story of a column, floor of a beam (1-based)",
    "spring_grid_i": "(n_springs,) plan grid index along X of the member",
    "spring_grid_j": "(n_springs,) plan grid index along Y of the member",
    "spring_joint_node": "(n_springs,) node tag of the joint the spring is attached to",
    "spring_command": f"(n_springs, {len(COMMAND_FIELDS)}) installed material arguments, see command_fields",
    "spring_k0": "(n_springs,) half-member reference stiffness, kip-in/rad (NaN where the calibration has none)",
    "spring_kb": "(n_springs,) elastic element stiffness of the reference, kip-in/rad (NaN where none)",
    "spring_theta_p": "(n_springs,) member plastic rotation interval, rad",
    "spring_theta_pc": "(n_springs,) member post-capping rotation interval, rad",
    "spring_lambda": "(n_springs,) dimensionless cyclic deterioration parameter of the spring's axis",
    "spring_gravity_moment_kip_in": "(n_springs,) moment at the gravity state",
    "spring_gravity_rotation_rad": "(n_springs,) rotation at the gravity state",
}
BLOCKS = {
    "members": {
        "member_tag": "(n_members,)", "member_type": "(n_members,) index into member_types",
        "member_system": "(n_members,) index into systems; -1 where unknown",
        "member_node_i": "(n_members,)", "member_node_j": "(n_members,)", "member_length_in": "(n_members,)",
        "member_level": "(n_members,)", "member_grid_i": "(n_members,)", "member_grid_j": "(n_members,)",
        "member_b_in": "(n_members,)", "member_h_in": "(n_members,)", "member_fc_ksi": "(n_members,)",
        "member_i_eff_in4": "(n_members,) effective moment of inertia about the strong axis",
        "member_flange_width_in": "(n_members,) NaN without a flange",
        "member_axial_kip": "(n_members,) gravity axial load used for the hinge", "member_axial_ratio": "(n_members,)",
        "member_bar_size": "(n_members,) longitudinal bar number", "member_top_bars": "(n_members,)",
        "member_bot_bars": "(n_members,)", "member_side_bars": "(n_members,)",
        "member_tie_bar_size": "(n_members,) stirrup or hoop bar number", "member_tie_legs": "(n_members,)",
        "member_tie_spacing_in": "(n_members,)",
    },
    "nodes": {
        "node_tag": "(n_nodes,)", "node_xyz_in": "(n_nodes, 3)", "node_kind": "(n_nodes,) index into node_kinds",
        "node_level": "(n_nodes,) 0 at the base",
    },
    "floors": {
        "floor_level": "(n_floors,) 1-based", "floor_elevation_in": "(n_floors,)",
        "floor_weight_kip": "(n_floors,) seismic weight", "floor_master_node": "(n_floors,) -1 where none",
    },
    "modal": {
        "modal_period_sec": "(n_modes,)", "modal_mass_ratio": "(n_modes, 3) effective mass ratio in X, Y, rotation Z",
        "modal_gamma": "(n_modes, 2) participation factor for X and Y excitation",
        "modal_floor_shape": "(n_modes, n_floors, 3) ux, uy, rz of the floor",
        "spring_modal_share": ("(n_springs, n_modes, 2) spring moment per unit spectral displacement of the mode under "
                               "X and Y excitation, kip-in/in: participation factor times spring stiffness times the "
                               "difference of the mode's rotation across the spring (independent of the scaling and "
                               "the sign of the eigenvector)"),
    },
}
RUN_ARRAYS = {
    "time_sec": "(n_rows,) the common clock, 0 at the gravity state",
    "moment_kip_in": "(n_rows, n_springs) float32 spring moment",
    "rotation_rad": "(n_rows, n_springs) float32 total relative spring rotation",
    "peak_rotation_pos_rad": "(n_springs,) largest positive rotation at full rate (0 if never positive)",
    "peak_rotation_neg_rad": "(n_springs,) largest negative rotation at full rate, as a magnitude",
    "peak_moment_pos_kip_in": "(n_springs,)", "peak_moment_neg_kip_in": "(n_springs,) as a magnitude",
    "peak_plastic_rotation_pos_rad": "(n_springs,) of rotation minus moment over spring stiffness",
    "peak_plastic_rotation_neg_rad": "(n_springs,) as a magnitude",
    "residual_rotation_rad": "(n_springs,) rotation at the last full-rate row",
    "work_kip_in_rad": "(n_springs,) trapezoidal sum of moment times rotation increment, recoverable part included",
    "dissipated_kip_in_rad": "(n_springs,) work less the recoverable part (M_end^2 - M_0^2) / (2 Ke)",
    "first_yield_time_pos_sec": "(n_springs,) first time the rotation exceeds My+/Ke; NaN if never",
    "first_yield_time_neg_sec": "(n_springs,) first time it falls below -My-/Ke; NaN if never",
    "rule_error_over_my": "(n_springs,) largest |moment recomputed from the rotation - moment| over My; NaN if not checked",
    "gm_acc_x_in_s2": "(n_gm,) applied (scaled) acceleration along X at gm dt", "gm_acc_y_in_s2": "(n_gm,) along Y",
}
OPTIONAL_RUN_ARRAYS = {
    "floor_disp_in": "(n_rows, n_floors, 3) float32 ux, uy, rz of each floor on the clock; NaN where not recorded",
    "base_shear_kip": "(n_rows, 2) float32",
    "floor_vel_in_s": ("(n_rows, n_floors, 2) float32 velocity of each floor master along X and Y relative to the "
                       "ground, on the clock; NaN on the gravity row (2026-11-17)"),
    "floor_acc_in_s2": ("(n_rows, n_floors, 2) float32 acceleration of each floor master along X and Y relative to "
                        "the ground, on the clock; NaN on the gravity row; the total acceleration is this plus the "
                        "ground acceleration at the same time (2026-11-17)"),
}
SCALAR_NAMES = tuple(name for name in RUN_ARRAYS
                     if name not in ("time_sec", "moment_kip_in", "rotation_rad", "rule_error_over_my",
                                     "gm_acc_x_in_s2", "gm_acc_y_in_s2"))


class SampleError(ValueError):
    """A sample that does not meet the format, or a run that fails one of its checks."""


# ---------------------------------------------------------------------------------------------------------------------
# Transforms (pure numpy)
# ---------------------------------------------------------------------------------------------------------------------
def active_mask(member_type, axis_direction):
    """True for the springs that are kept: everything except the local-z springs of beams."""
    member_type, axis_direction = np.asarray(member_type), np.asarray(axis_direction)
    return ~((member_type != MEMBER_TYPES.index("column")) & (axis_direction == 6))


def check_dropped_are_zero(rotation, keep, limit=DROPPED_ROTATION_LIMIT):
    """Refuses a run in which a spring that is about to be dropped is not zero."""
    dropped = ~np.asarray(keep, dtype=bool)
    if not dropped.any():
        return 0.0
    worst = float(np.max(np.abs(np.asarray(rotation)[:, dropped])))          # a missing value is not a zero
    if not worst < limit:
        raise SampleError(f"a spring that would be dropped reaches {worst:.3e} rad (limit {limit:.1e}): not dropped")
    return worst


def plastic_rotation(rotation, moment, ke):
    """Rotation minus moment over the spring stiffness: zero for a spring that never leaves its elastic branch."""
    return np.asarray(rotation, dtype=float) - np.asarray(moment, dtype=float) / np.asarray(ke, dtype=float)


def thin(time, values, clock_dt=CLOCK_DT, tolerance=TIME_TOLERANCE):
    """Rows of ``values`` (n_rows, ...) on the clock 0, clock_dt, 2 clock_dt, ... up to the last stored time.

    Where every clock instant is a stored row those rows are taken as they are (method "rows"); otherwise the values
    are interpolated linearly between the stored rows (method "interpolated"). Returns (clock_time, thinned, info).
    """
    time = np.asarray(time, dtype=float)
    values = np.asarray(values)
    if time.ndim != 1 or len(time) != len(values) or len(time) < 2:
        raise SampleError("time must be one-dimensional, as long as values, with at least two rows")
    if np.any(np.diff(time) <= 0.0):
        raise SampleError("time must increase strictly")
    if abs(time[0]) > tolerance:
        raise SampleError(f"the first stored row must be the state at time zero, found {time[0]!r}")
    count = int(np.floor((time[-1] + tolerance) / clock_dt)) + 1
    clock = np.arange(count) * clock_dt
    right = np.clip(np.searchsorted(time, clock, side="left"), 0, len(time) - 1)
    left = np.clip(right - 1, 0, len(time) - 1)
    nearest = np.where(np.abs(time[right] - clock) <= np.abs(time[left] - clock), right, left)
    info = {"clock_dt_sec": float(clock_dt), "source_dt_sec": float(np.median(np.diff(time))), "rows": count,
            "source_rows": int(len(time))}
    if np.all(np.abs(time[nearest] - clock) <= tolerance):
        info["method"] = "rows"
        return clock, values[nearest], info
    hi = np.clip(np.searchsorted(time, clock, side="right"), 1, len(time) - 1)
    lo = hi - 1
    weight = ((clock - time[lo]) / (time[hi] - time[lo])).reshape((-1,) + (1,) * (values.ndim - 1))
    info["method"] = "interpolated"
    return clock, values[lo] * (1.0 - weight) + values[hi] * weight, info


def run_scalars(time, rotation, moment, command):
    """The per-spring scalars of a run, from its full-rate histories (rows x springs) and the spring commands."""
    time = np.asarray(time, dtype=float)
    rotation, moment = np.asarray(rotation, dtype=float), np.asarray(moment, dtype=float)
    command = np.asarray(command, dtype=float)
    ke, fy_pos, fy_neg = command[:, KE], command[:, FY_POS], command[:, FY_NEG]
    plastic = plastic_rotation(rotation, moment, ke)
    beyond_pos, beyond_neg = rotation > fy_pos / ke, -rotation > fy_neg / ke

    def first_time(flags):
        return np.where(flags.any(axis=0), time[flags.argmax(axis=0)], np.nan)

    work = np.sum(0.5 * (moment[1:] + moment[:-1]) * np.diff(rotation, axis=0), axis=0)
    return {
        "peak_rotation_pos_rad": np.maximum(rotation.max(axis=0), 0.0),
        "peak_rotation_neg_rad": np.maximum(-rotation.min(axis=0), 0.0),
        "peak_moment_pos_kip_in": np.maximum(moment.max(axis=0), 0.0),
        "peak_moment_neg_kip_in": np.maximum(-moment.min(axis=0), 0.0),
        "peak_plastic_rotation_pos_rad": np.maximum(plastic.max(axis=0), 0.0),
        "peak_plastic_rotation_neg_rad": np.maximum(-plastic.min(axis=0), 0.0),
        "residual_rotation_rad": rotation[-1].copy(),
        "work_kip_in_rad": work,
        "dissipated_kip_in_rad": work - (moment[-1] ** 2 - moment[0] ** 2) / (2.0 * ke),
        "first_yield_time_pos_sec": first_time(beyond_pos),
        "first_yield_time_neg_sec": first_time(beyond_neg),
    }


def rule_errors(material_tag, command, rotation, moment, material=MATERIAL):
    """Largest |moment recomputed from the rotation - stored moment| over the smaller yield moment, per spring.

    Every spring's material is built alone from its installed command and driven with the stored FULL-RATE rotation
    history from the virgin state (row 0 is the gravity state). With every committed state stored the result is zero
    to the last bit. The OpenSees domain is wiped before and after: no analysis model survives this call.
    """
    import openseespy.opensees as ops

    rotation, moment = np.asarray(rotation, dtype=float), np.asarray(moment, dtype=float)
    command = np.asarray(command, dtype=float)
    yield_moment = np.minimum(command[:, FY_POS], command[:, FY_NEG])
    out = np.empty(rotation.shape[1])
    for spring in range(rotation.shape[1]):
        tag = int(material_tag[spring])
        ops.wipe()
        ops.uniaxialMaterial(material, tag, *[float(v) for v in command[spring]])
        ops.testUniaxialMaterial(tag)
        set_strain, get_stress = ops.setStrain, ops.getStress
        got = np.empty(len(rotation))
        for row, value in enumerate(rotation[:, spring].tolist()):
            set_strain(value)
            got[row] = get_stress()
        out[spring] = np.max(np.abs(got - moment[:, spring])) / yield_moment[spring]
    ops.wipe()
    return out


# ---------------------------------------------------------------------------------------------------------------------
# From the spring table and the hinge registry to arrays (pure: the same code serves a live model and saved files)
# ---------------------------------------------------------------------------------------------------------------------
LOCATION_SYSTEM_RULE = "location_class: interior beams and interior columns are gravity members, the rest is the frame"


def _number(value, default=np.nan):
    return default if value in (None, "") else float(value)


def location_system(location_class):
    """The frame / gravity code of a member from its location class alone (LOCATION_SYSTEM_RULE)."""
    return SYSTEMS.index("gravity" if str(location_class) == "interior" else "frame")


def _registry_by_tag(registry):
    return {int(tag): entry for tag, entry in registry.items()}


def _member_system(entry, tag, system_of):
    if system_of is None:
        return location_system(entry.get("location_class"))
    return int(system_of[int(tag)])


def spring_arrays_from_table(rows, registry, system_of=None):
    """SPRING_ARRAYS (less the gravity state) of ALL springs of a spring table, and the mask of the kept ones.

    ``rows``: the spring table, one mapping per spring in column order (Analysis.Hinge_Moment_Rotation.spring_table, or
    a saved spring_table.json). ``registry``: the hinge registry (member tag -> entry; a saved registry.json has text
    keys). ``system_of``: member tag -> index into SYSTEMS; without it the location class decides.
    """
    registry = _registry_by_tag(registry)
    n = len(rows)
    out = {name: np.zeros(n, dtype=np.int64) for name in (
        "spring_material_tag", "spring_member_tag", "spring_end_id", "spring_axis_direction", "spring_member_type",
        "spring_system", "spring_level", "spring_grid_i", "spring_grid_j", "spring_joint_node")}
    out["spring_command"] = np.zeros((n, len(COMMAND_FIELDS)))
    for name in ("spring_k0", "spring_kb", "spring_theta_p", "spring_theta_pc", "spring_lambda"):
        out[name] = np.full(n, np.nan)
    for i, row in enumerate(rows):
        member_tag, end, axis = int(row["physical_member_tag"]), str(row["end"]), str(row["local_axis"])
        entry = registry[member_tag]
        item = entry["installed_materials"][end][axis]
        command = item.get("command")
        if not command or command[0] != MATERIAL or len(command) != 2 + len(COMMAND_FIELDS):
            raise SampleError(f"member {member_tag} end {end} axis {axis}: no {MATERIAL} command "
                              f"(a released or differently modelled end is not a training spring)")
        if int(command[1]) != int(row["material_tag"]):
            raise SampleError(f"member {member_tag} end {end} axis {axis}: the table and the registry name different materials")
        mapping = (item.get("provenance") or {}).get("research_mapping") or {}
        by_axis = (entry.get("deterioration_by_axis") or {}).get(axis) or {}
        out["spring_material_tag"][i] = int(row["material_tag"])
        out["spring_member_tag"][i] = member_tag
        out["spring_end_id"][i] = int(row["end_id"])
        out["spring_axis_direction"][i] = int(row["spring_local_direction"])
        out["spring_member_type"][i] = MEMBER_TYPES.index(str(row["member_type"]))
        out["spring_system"][i] = _member_system(entry, member_tag, system_of)
        out["spring_level"][i] = int(entry["story_or_floor"])
        out["spring_grid_i"][i], out["spring_grid_j"][i] = int(entry["grid_i"]), int(entry["grid_j"])
        out["spring_joint_node"][i] = int(row["joint_node"])
        out["spring_command"][i] = [float(v) for v in command[2:]]
        out["spring_k0"][i] = _number(row.get("K0_kip_in_per_rad"), _number(mapping.get("K0")))
        out["spring_kb"][i] = _number(row.get("Kb_kip_in_per_rad"), _number(mapping.get("Kb")))
        out["spring_theta_p"][i], out["spring_theta_pc"][i] = _number(row.get("theta_p")), _number(row.get("theta_pc"))
        out["spring_lambda"][i] = _number(row.get("lambda_haselton"), _number(by_axis.get("lambda_haselton_dimensionless")))
    return out, active_mask(out["spring_member_type"], out["spring_axis_direction"])


def member_arrays_from_registry(registry, system_of=None):
    """The ``members`` block from the hinge registry of a model built from a grouped design, sorted by member tag."""
    registry = _registry_by_tag(registry)
    tags = sorted(registry)
    entries = [registry[t] for t in tags]
    if any(not entry.get("installed_design") for entry in entries):
        raise SampleError("the registry carries no installed design per member (not a grouped design?)")
    out = {"member_tag": np.array(tags, dtype=np.int64),
           "member_type": np.array([MEMBER_TYPES.index(e["member_type"]) for e in entries], dtype=np.int64),
           "member_system": np.array([_member_system(e, t, system_of) for t, e in zip(tags, entries)], dtype=np.int64)}
    for name, key in (("member_node_i", "node_i"), ("member_node_j", "node_j"), ("member_level", "story_or_floor"),
                      ("member_grid_i", "grid_i"), ("member_grid_j", "grid_j")):
        out[name] = np.array([int(e[key]) for e in entries], dtype=np.int64)
    for name, key in (("member_bar_size", "bar_size"), ("member_top_bars", "top_bars"), ("member_bot_bars", "bot_bars"),
                      ("member_side_bars", "side_bars"), ("member_tie_bar_size", "stirrup_bar_size"),
                      ("member_tie_legs", "stirrup_legs")):
        out[name] = np.array([int(e["installed_design"][key]) for e in entries], dtype=np.int64)
    for name, key in (("member_b_in", "b_in"), ("member_h_in", "h_in"), ("member_fc_ksi", "fc_ksi"),
                      ("member_tie_spacing_in", "stirrup_spacing_in")):
        out[name] = np.array([float(e["installed_design"][key]) for e in entries])
    for name, key in (("member_length_in", "length_in"), ("member_i_eff_in4", "iy_effective_in4"),
                      ("member_flange_width_in", "flange_width_in"), ("member_axial_kip", "axial_kip"),
                      ("member_axial_ratio", "axial_ratio")):
        out[name] = np.array([_number(e.get(key)) for e in entries])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------------
def _save(path, writer, replace):
    path = Path(path)
    if path.exists() and not replace:
        raise FileExistsError(f"refused: {path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    writer(partial)
    os.replace(partial, path)


def _save_npz(path, arrays, replace):
    def writer(target):
        with open(target, "wb") as handle:
            np.savez_compressed(handle, **arrays)
    _save(path, writer, replace)


def _save_json(path, meta, replace):
    _save(path, lambda target: Path(target).write_text(json.dumps(meta, indent=1, default=_plain), encoding="utf-8"), replace)


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not written to a sample")


def _lengths(arrays, names, what):
    sizes = {name: len(arrays[name]) for name in names}
    if len(set(sizes.values())) > 1:
        raise SampleError(f"{what} arrays differ in length: {sizes}")
    return next(iter(sizes.values()))


def validate_design(arrays, meta):
    """Raises SampleError unless the design part is complete and consistent; returns the number of springs."""
    if meta.get("schema") != SCHEMA:
        raise SampleError(f"schema {meta.get('schema')!r}, expected {SCHEMA!r}")
    for key in ("design_id", "blocks", "member_types", "systems", "command_fields", "material"):
        if key not in meta:
            raise SampleError(f"design.json has no {key!r}")
    if tuple(meta["command_fields"]) != COMMAND_FIELDS or tuple(meta["member_types"]) != MEMBER_TYPES:
        raise SampleError("command_fields or member_types differ from this version of the format")
    missing = [name for name in SPRING_ARRAYS if name not in arrays]
    if missing:
        raise SampleError(f"design.npz lacks {missing}")
    springs = _lengths(arrays, SPRING_ARRAYS, "spring")
    command = np.asarray(arrays["spring_command"], dtype=float)
    if command.shape != (springs, len(COMMAND_FIELDS)) or not np.all(np.isfinite(command)):
        raise SampleError("spring_command must be finite with one row of installed arguments per spring")
    if np.any(command[:, [KE, FY_POS, FY_NEG]] <= 0.0):
        raise SampleError("spring stiffness and yield moments must be positive")
    if len(np.unique(arrays["spring_material_tag"])) != springs:
        raise SampleError("spring material tags are not unique")
    if not np.all(active_mask(arrays["spring_member_type"], arrays["spring_axis_direction"])):
        raise SampleError("the design holds a beam local-z spring; those are dropped before writing")
    for block in meta["blocks"]:
        if block not in BLOCKS:
            raise SampleError(f"unknown block {block!r}")
        lacking = [name for name in BLOCKS[block] if name not in arrays]
        if lacking:
            raise SampleError(f"block {block!r} is declared but {lacking} are missing")
    if "members" in meta["blocks"]:
        _lengths(arrays, BLOCKS["members"], "member")
        if not np.all(np.isin(arrays["spring_member_tag"], arrays["member_tag"])):
            raise SampleError("a spring belongs to a member that is not in the members block")
    if "nodes" in meta["blocks"]:
        _lengths(arrays, BLOCKS["nodes"], "node")
    if "floors" in meta["blocks"]:
        _lengths(arrays, BLOCKS["floors"], "floor")
    if "modal" in meta["blocks"]:
        modes = len(arrays["modal_period_sec"])
        if np.asarray(arrays["spring_modal_share"]).shape != (springs, modes, 2):
            raise SampleError("spring_modal_share must be (springs, modes, 2)")
    return springs


def validate_run(arrays, meta, springs):
    """Raises SampleError unless the run part is complete and consistent with a design of ``springs`` springs."""
    if meta.get("schema") != SCHEMA:
        raise SampleError(f"schema {meta.get('schema')!r}, expected {SCHEMA!r}")
    for key in ("design_id", "run_id", "ground_motion", "analysis", "thinning", "rule_check"):
        if key not in meta:
            raise SampleError(f"the run description has no {key!r}")
    for key in ("event", "record_x", "record_y", "scale_factor", "dt_sec"):
        if key not in meta["ground_motion"]:
            raise SampleError(f"ground_motion has no {key!r}")
    missing = [name for name in RUN_ARRAYS if name not in arrays]
    if missing:
        raise SampleError(f"the run lacks {missing}")
    time = np.asarray(arrays["time_sec"], dtype=float)
    if time.ndim != 1 or len(time) < 2 or not np.allclose(time, np.arange(len(time)) * CLOCK_DT, rtol=0.0, atol=TIME_TOLERANCE):
        raise SampleError(f"time_sec is not the {CLOCK_DT} s clock starting at zero")
    for name in ("moment_kip_in", "rotation_rad"):
        if np.asarray(arrays[name]).shape != (len(time), springs):
            raise SampleError(f"{name} has shape {np.asarray(arrays[name]).shape}, expected {(len(time), springs)}")
    for name in SCALAR_NAMES + ("rule_error_over_my",):
        if np.asarray(arrays[name]).shape != (springs,):
            raise SampleError(f"{name} must have one value per spring")
    if len(arrays["gm_acc_x_in_s2"]) != len(arrays["gm_acc_y_in_s2"]):
        raise SampleError("the two ground-motion components differ in length")
    if "floor_disp_in" in arrays and (np.asarray(arrays["floor_disp_in"]).ndim != 3
                                      or len(arrays["floor_disp_in"]) != len(time)):
        raise SampleError("floor_disp_in must be (rows, floors, 3)")
    if "base_shear_kip" in arrays and np.asarray(arrays["base_shear_kip"]).shape != (len(time), 2):
        raise SampleError("base_shear_kip must be (rows, 2)")
    for name in ("floor_vel_in_s", "floor_acc_in_s2"):
        if name in arrays and (np.asarray(arrays[name]).ndim != 3 or len(arrays[name]) != len(time)
                               or np.asarray(arrays[name]).shape[2] != 2):
            raise SampleError(f"{name} must be (rows, floors, 2)")
    return len(time)


def write_design(folder, arrays, meta, replace=False):
    """Validates and writes design.npz and design.json into ``folder`` (the design's own folder)."""
    meta = {"schema": SCHEMA, "material": MATERIAL, "member_types": list(MEMBER_TYPES), "systems": list(SYSTEMS),
            "node_kinds": list(NODE_KINDS), "command_fields": list(COMMAND_FIELDS), "clock_dt_sec": CLOCK_DT,
            "units": {"force": "kip", "length": "in", "time": "s", "rotation": "rad"},
            "arrays": {**SPRING_ARRAYS, **{k: v for b in meta.get("blocks", ()) for k, v in BLOCKS[b].items()}},
            **meta}
    springs = validate_design(arrays, meta)
    meta["counts"] = {"springs": springs, **{block: int(len(arrays[next(iter(BLOCKS[block]))])) for block in meta["blocks"]}}
    folder = Path(folder)
    if not replace and ((folder / DESIGN_NPZ).exists() or (folder / DESIGN_JSON).exists()):
        raise FileExistsError(f"refused: {folder} already holds a design")
    _save_npz(folder / DESIGN_NPZ, arrays, replace)
    _save_json(folder / DESIGN_JSON, meta, replace)
    return meta


def write_run(folder, run_id, arrays, meta, replace=False):
    """Validates and writes one run of the design in ``folder``; the design must have been written first."""
    folder = Path(folder)
    design_arrays, design_meta = read_design(folder)
    meta = {"schema": SCHEMA, "design_id": design_meta["design_id"], "run_id": str(run_id),
            "arrays": {**RUN_ARRAYS, **{k: v for k, v in OPTIONAL_RUN_ARRAYS.items() if k in arrays}}, **meta}
    rows = validate_run(arrays, meta, len(design_arrays["spring_material_tag"]))
    meta["counts"] = {"rows": rows, "springs": int(len(design_arrays["spring_material_tag"])),
                      "not_finite": int(sum(np.size(arrays[n]) - np.count_nonzero(np.isfinite(arrays[n]))
                                            for n in ("moment_kip_in", "rotation_rad")))}
    target = folder / RUNS_DIR / f"{run_id}.npz"
    if not replace and (target.exists() or target.with_suffix(".json").exists()):
        raise FileExistsError(f"refused: run {run_id} exists in {folder}")
    _save_npz(target, arrays, replace)
    _save_json(target.with_suffix(".json"), meta, replace)
    return meta


def read_design(folder):
    folder = Path(folder)
    meta = json.loads((folder / DESIGN_JSON).read_text(encoding="utf-8"))
    with np.load(folder / DESIGN_NPZ) as data:
        arrays = {name: data[name] for name in data.files}
    validate_design(arrays, meta)
    return arrays, meta


def read_run(folder, run_id, springs=None):
    target = Path(folder) / RUNS_DIR / f"{run_id}.npz"
    meta = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(target) as data:
        arrays = {name: data[name] for name in data.files}
    if springs is not None:
        validate_run(arrays, meta, springs)
    return arrays, meta


def list_runs(folder):
    """Run identifiers of a design folder that have both of their files, sorted."""
    runs = Path(folder) / RUNS_DIR
    return sorted(p.stem for p in runs.glob("*.npz") if p.with_suffix(".json").exists()) if runs.is_dir() else []


def building_response_on_clock(time, floor_xy, base_shear, floor_rz=None, clock_dt=CLOCK_DT):
    """(floor_disp_in, base_shear_kip) on the clock from a building response that has no row for the gravity state.

    ``time``: the full-rate hinge time, row 0 being the gravity state. ``floor_xy``: (len(time) - 1, 2 * floors),
    floor1_x, floor1_y, floor2_x, ... ``base_shear``: (len(time) - 1, 2). ``floor_rz``: (len(time) - 1, floors) or None.
    The gravity row, and the rotation where it was not recorded, are NaN.
    """
    floor_xy, base_shear = np.asarray(floor_xy, dtype=float), np.asarray(base_shear, dtype=float)
    if len(floor_xy) != len(time) - 1 or base_shear.shape != (len(time) - 1, 2) or floor_xy.shape[1] % 2:
        raise SampleError("the building response must have one row per analysis step after the gravity state")
    floors = floor_xy.shape[1] // 2
    full = np.full((len(time), floors, 3), np.nan)
    full[1:, :, 0], full[1:, :, 1] = floor_xy[:, 0::2], floor_xy[:, 1::2]
    if floor_rz is not None:
        full[1:, :, 2] = np.asarray(floor_rz, dtype=float)
    shear = np.vstack([np.full((1, 2), np.nan), base_shear])
    return thin(time, full, clock_dt)[1].astype(np.float32), thin(time, shear, clock_dt)[1].astype(np.float32)


def floor_history_on_clock(time, floor_xy, clock_dt=CLOCK_DT):
    """A floor history along X and Y (the velocity or the acceleration of the floor masters) on the clock, from a
    history that has no row for the gravity state (2026-11-17).

    ``time``: the full-rate hinge time, row 0 being the gravity state. ``floor_xy``: (len(time) - 1, 2 * floors),
    floor1_x, floor1_y, floor2_x, ... Returns (n_rows, floors, 2) float32 on the rows building_response_on_clock
    takes for the displacement; the gravity row is NaN.
    """
    floor_xy = np.asarray(floor_xy, dtype=float)
    if floor_xy.ndim != 2 or len(floor_xy) != len(time) - 1 or floor_xy.shape[1] % 2:
        raise SampleError("a floor history must have one row per analysis step after the gravity state and an X and a "
                          "Y column per floor")
    floors = floor_xy.shape[1] // 2
    full = np.full((len(time), floors, 2), np.nan)
    full[1:, :, 0], full[1:, :, 1] = floor_xy[:, 0::2], floor_xy[:, 1::2]
    return thin(time, full, clock_dt)[1].astype(np.float32)


def make_run(time, rotation, moment, design_arrays, *, check_rule=True, clock_dt=CLOCK_DT):
    """The history and scalar arrays of a run from full-rate histories of the design's (active) springs.

    Returns (arrays, thinning info, rule-check summary). ``check_rule`` evaluates every spring's material (and wipes
    the OpenSees domain); without it the per-spring errors are NaN and the summary says the check was not made.
    """
    command = np.asarray(design_arrays["spring_command"], dtype=float)
    rotation, moment = np.asarray(rotation, dtype=float), np.asarray(moment, dtype=float)
    if rotation.shape != moment.shape or rotation.shape[1] != len(command):
        raise SampleError(f"histories {rotation.shape} / {moment.shape} do not match {len(command)} springs")
    arrays = dict(run_scalars(time, rotation, moment, command))
    clock, thinned, info = thin(time, np.stack([moment, rotation], axis=-1), clock_dt)
    arrays["time_sec"] = clock
    arrays["moment_kip_in"], arrays["rotation_rad"] = thinned[..., 0].astype(np.float32), thinned[..., 1].astype(np.float32)
    if check_rule:
        errors = rule_errors(design_arrays["spring_material_tag"], command, rotation, moment)
        summary = {"checked": int(len(errors)), "exact": int(np.count_nonzero(errors == 0.0)),
                   "worst_error_over_my": float(errors.max()) if len(errors) else 0.0}
    else:
        errors = np.full(len(command), np.nan)
        summary = {"checked": 0, "exact": 0, "worst_error_over_my": None}
    arrays["rule_error_over_my"] = errors
    return arrays, info, summary
