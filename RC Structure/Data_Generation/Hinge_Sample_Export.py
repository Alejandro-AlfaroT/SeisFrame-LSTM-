"""Hinge training samples from a built model: the design part and the runs of it (2026-11-12).

``design_from_domain`` reads the LIVE OpenSees domain of a grouped design after the model has been built, gravity
has been applied and the eigen analysis has been run on that state (Ground_Motion_Main.build_gravity_modal_state):
the spring table and the installed material commands, the gravity state of every spring, members with their
reinforcement, nodes, floors, and the modes with each spring's elastic share of each mode.

``run_from_results`` turns the result of Analysis.NTHA.run_ntha for that same model into the run part: histories on
the 0.02 s clock, the full-rate scalars, the applied motion, the floor response, the solver status and the data check
of the run (every spring's moment recomputed from its rotation with the material on its own).

Neither function starts an analysis. The writer of the response-history driver (save_ntha_outputs) is not used: for
a grouped design with a slab it stops before the hinge histories are written. ``run_from_results`` WIPES the domain
when it makes the data check, so it is the last thing done with a model.

A spring's elastic share of mode j under excitation along d is  Gamma_jd * Ke * a . (phi_j(hinge node) - phi_j(joint
node)),  a being the spring's global rotation axis: the spring moment per unit spectral displacement of the mode.
It does not depend on the scaling or the sign of the eigenvector. The eigenvectors are the ones the domain holds,
so the modal results passed in must come from the LAST eigen analysis made.
"""
from __future__ import annotations

import json

import numpy as np
import openseespy.opensees as ops

import Structure_Parameters as sp
from Analysis import Hinge_Moment_Rotation as hmr
from Analysis import NTHA as ntha
from Data_Generation import Hinge_Sample as hs
from Loads.Ground_Motion import find_manifest_row, to_in_per_sec2
from Model.Build_Model import floor_master_node, floor_nodes
from Model.IMK_Hinges import hinge_registry, imk_material_tag

RECORD_SYSTEMS = {"sfrs": "frame", "gravity": "gravity"}
STRATEGY_SUBDIVIDED = "KrylovNewton+subdivide"


def systems_from_record(record):
    """member tag -> index into Hinge_Sample.SYSTEMS, from the system assignment of a grouped design record."""
    members = record["member_groups"]["assignments"]["members"]
    return {int(m["member_tag"]): hs.SYSTEMS.index(RECORD_SYSTEMS[m["system"]]) for m in members}


def _material_tags(hinge_tag_order):
    """The material tag of every history column: two per hinge element, local y then local z."""
    tags = []
    for hinge_tag in hinge_tag_order:
        member, end = divmod(int(hinge_tag) - sp.IMK_HINGE_ELEMENT_TAG_BASE, 10)
        tags.extend(imk_material_tag(member, end, direction) for direction in hs.AXIS_DIRECTIONS)
    return np.array(tags, dtype=np.int64)


def _vector(value):
    """Three numbers from a spring-table cell, which holds them as a list or as its JSON text."""
    values = json.loads(value) if isinstance(value, str) else value
    if len(values) != 3:
        raise hs.SampleError(f"a rotation axis must have three components, found {value!r}")
    return [float(v) for v in values]


def _node_arrays():
    tags, xyz, kind, level = [], [], [], []
    for k in range(sp.NUM_FLOOR + 1):
        for tag in floor_nodes(k):
            tags.append(tag), xyz.append(ops.nodeCoord(tag)), level.append(k)
            kind.append(hs.NODE_KINDS.index("base" if k == 0 else "joint"))
    for k in range(1, sp.NUM_FLOOR + 1):
        master = floor_master_node(k)
        tags.append(master), xyz.append(ops.nodeCoord(master)), level.append(k)
        kind.append(hs.NODE_KINDS.index("floor_master"))
    return {"node_tag": np.array(tags, dtype=np.int64), "node_xyz_in": np.array(xyz, dtype=float),
            "node_kind": np.array(kind, dtype=np.int64), "node_level": np.array(level, dtype=np.int64)}


def _floor_arrays():
    """Floors of the built model. The weight is the translational mass the model's nodes of that floor carry, times
    g: the seismic weight the analysis actually uses."""
    levels = np.arange(1, sp.NUM_FLOOR + 1)
    weight = [float(sp.G) * sum(float(ops.nodeMass(tag, 1)) for tag in floor_nodes(int(k))) for k in levels]
    return {"floor_level": levels, "floor_elevation_in": np.array([float(sp.floor_elevation_in(int(k))) for k in levels]),
            "floor_weight_kip": np.array(weight),
            "floor_master_node": np.array([floor_master_node(int(k)) for k in levels], dtype=np.int64)}


def _modal_arrays(rows, keep, command, modal_results):
    modes = [m for m in modal_results if m.get("valid") and m.get("participation")]
    if not modes:
        raise hs.SampleError("no valid mode with participation factors: the modal block cannot be written")
    kept = [row for row, flag in zip(rows, keep) if flag]
    axis = np.array([_vector(row["global_rotation_axis"]) for row in kept])
    hinge = [int(row["member_hinge_node"]) for row in kept]
    joint = [int(row["retained_joint_node"]) for row in kept]
    ke = np.asarray(command, dtype=float)[:, hs.KE]
    share = np.zeros((len(kept), len(modes), 2))
    floor_shape = np.zeros((len(modes), sp.NUM_FLOOR, 3))
    for j, mode in enumerate(modes):
        number = int(mode["mode"])
        rotation = {}
        for node in set(hinge) | set(joint):
            rotation[node] = np.array([ops.nodeEigenvector(node, number, dof) for dof in (4, 5, 6)])
        across = np.array([axis[s] @ (rotation[hinge[s]] - rotation[joint[s]]) for s in range(len(kept))])
        gamma = (mode["participation"]["participation_factor_x"], mode["participation"]["participation_factor_y"])
        share[:, j, 0], share[:, j, 1] = gamma[0] * ke * across, gamma[1] * ke * across
        for k in range(1, sp.NUM_FLOOR + 1):
            floor_shape[j, k - 1] = [ops.nodeEigenvector(floor_master_node(k), number, dof) for dof in (1, 2, 6)]
    return {
        "modal_period_sec": np.array([float(m["period"]) for m in modes]),
        "modal_mass_ratio": np.array([[m["participation"]["modal_mass_ratio_x"], m["participation"]["modal_mass_ratio_y"], np.nan]
                                      for m in modes], dtype=float),
        "modal_gamma": np.array([[m["participation"]["participation_factor_x"], m["participation"]["participation_factor_y"]]
                                 for m in modes], dtype=float),
        "modal_floor_shape": floor_shape,
        "spring_modal_share": share,
    }


def design_from_domain(design_id, modal_results, *, record=None, source=None):
    """(arrays, description) of the design part, from the live domain at its gravity state.

    ``modal_results``: Analysis.Modal.run_modal_analysis of the LAST eigen analysis made on this domain.
    ``record``: the grouped design record the model was built from; it names each member's system (frame or gravity).
    Without it the system follows from the location class (Hinge_Sample.LOCATION_SYSTEM_RULE), which is said in the
    description.
    """
    hinge_tags = ntha._imk_hinge_element_tags()
    if not hinge_tags:
        raise hs.SampleError("the domain holds no member hinge: build the model under a hinge profile first")
    registry = hinge_registry()
    rows = hmr.spring_table(hinge_tags, registry)
    rotation, moment, missing = ntha._hinge_history_rows(hinge_tags, ntha._query_hinge_states(hinge_tags))
    if missing:
        raise hs.SampleError(f"{missing} spring values could not be read at the gravity state")
    system_of = systems_from_record(record) if record is not None else None
    springs, keep = hs.spring_arrays_from_table(rows, registry, system_of)
    if not np.array_equal(springs["spring_material_tag"], _material_tags(hinge_tags)):
        raise hs.SampleError("the spring table is not in the column order of the hinge histories")
    rotation, moment = np.array(rotation), np.array(moment)
    dropped_peak = hs.check_dropped_are_zero(rotation[None, :], keep)
    arrays = {name: value[keep] for name, value in springs.items()}
    arrays["spring_gravity_moment_kip_in"], arrays["spring_gravity_rotation_rad"] = moment[keep], rotation[keep]
    arrays.update(hs.member_arrays_from_registry(registry, system_of))
    arrays.update(_node_arrays())
    arrays.update(_floor_arrays())
    arrays.update(_modal_arrays(rows, keep, arrays["spring_command"], modal_results))
    calibrations = sorted({str(entry.get("member_spring_calibration")) for entry in registry.values()})
    meta = {
        "design_id": str(design_id), "blocks": ["members", "nodes", "floors", "modal"],
        "system_rule": "system assignment of the design record" if record is not None else hs.LOCATION_SYSTEM_RULE,
        "dropped_springs": {"count": int((~keep).sum()), "rule": "beam local z", "largest_rotation_rad": dropped_peak,
                            "material_tags": [int(t) for t in springs["spring_material_tag"][~keep]]},
        "geometry": {"NUM_BAY_X": int(sp.NUM_BAY_X), "NUM_BAY_Y": int(sp.NUM_BAY_Y), "NUM_FLOOR": int(sp.NUM_FLOOR),
                     "STORY_H": float(sp.STORY_H), "BAY_X": float(sp.BAY_X), "BAY_Y": float(sp.BAY_Y),
                     **({"GROUND_STORY_H": float(sp.GROUND_STORY_H)} if sp.has_ground_story() else {})},
        "site": {"sds": float(sp.ASCE_SDS), "sd1": float(sp.ASCE_SD1), "r": float(sp.ASCE_R),
                 "risk_category": sp.ASCE_RISK_CATEGORY, "importance_factor": float(sp.ASCE_IE)},
        "analysis_profile": getattr(sp, "ANALYSIS_PROFILE_ID", None), "calibration": calibrations,
        "modes": {"count": int(len(arrays["modal_period_sec"])), "state": "eigen analysis at the gravity state",
                  "floor_rotation_mass_ratio": "not computed (NaN)"},
        "source": {"kind": "built model", **(source or {})},
    }
    return arrays, meta


PADDING_RULE = ("zero ground acceleration after the shorter component's last sample, as the analysis applies it: "
                "the run lasts until the longer component ends and an OpenSees Path series without -useLast is zero "
                "after its last value (2026-11-17)")


def _applied_motion(record_x, record_y):
    """([x, y], padding) of a run: the two applied components (in/s^2, scale applied, float32) at the record step,
    of one length, and None or what was padded (2026-11-17).

    Analysis.NTHA runs until the longer component ends, and the Path series of the shorter one gives zero ground
    acceleration after its last sample (measured on the six pairs of peer_strong_63 whose components differ by one
    to five samples: every analysis step after that sample applied exactly zero). The shorter component is therefore
    stored with zeros appended up to the length of the longer one, so the stored pair is the applied pair. A pair of
    equal lengths is returned as it was always stored. Components of different lengths on different time steps are
    refused: they cannot be stored as one pair."""
    applied = [to_in_per_sec2(r.scaled_acceleration, r.units).astype(np.float32) for r in (record_x, record_y)]
    lengths = [len(component) for component in applied]
    if lengths[0] == lengths[1]:
        return applied, None
    if float(record_x.dt_sec) != float(record_y.dt_sec):
        raise hs.SampleError(f"the two components differ in length ({lengths[0]} and {lengths[1]} samples) and in time "
                             f"step ({record_x.dt_sec} and {record_y.dt_sec} s); they cannot be stored as one pair")
    shorter, longer = (0, 1) if lengths[0] < lengths[1] else (1, 0)
    zeros = lengths[longer] - lengths[shorter]
    applied[shorter] = np.concatenate([applied[shorter], np.zeros(zeros, dtype=np.float32)])
    return applied, {"component": "xy"[shorter], "record_samples": int(lengths[shorter]), "zeros_appended": int(zeros),
                     "stored_samples": int(lengths[longer]), "rule": PADDING_RULE}


def _subdivided_steps(strategies):
    """Steps recovered by subdivision: the recorded strategy is STRATEGY_SUBDIVIDED followed by its sub-step count
    (Analysis.NTHA records "KrylovNewton+subdivide(10x)"), so it is matched on the prefix (2026-11-14)."""
    return sum(1 for strategy in strategies if str(strategy).startswith(STRATEGY_SUBDIVIDED))


def _histories_with_gravity(results, gravity):
    """(rotation, moment) at full rate with the gravity state as row 0.

    Histories the analysis held in arrays (Analysis.NTHA history_storage "arrays", 2026-11-16) carry that row in front
    of the same buffer and are used as they are, without a copy; they must start from the gravity state and have one
    row per stored time. Lists are stacked under the gravity row as before. Both give the same values."""
    full_rotation, full_moment = results.get("hinge_rotation_with_gravity"), results.get("hinge_moment_with_gravity")
    if full_rotation is None or full_moment is None:
        rotation = np.vstack([np.asarray(gravity["rotation"], dtype=float), np.asarray(results["hinge_rotation_history"], dtype=float)])
        moment = np.vstack([np.asarray(gravity["moment"], dtype=float), np.asarray(results["hinge_moment_history"], dtype=float)])
        return rotation, moment
    rotation, moment = np.asarray(full_rotation, dtype=float), np.asarray(full_moment, dtype=float)
    if not (rotation.shape == moment.shape and len(rotation) == len(results["hinge_history_time"]) + 1
            and np.array_equal(rotation[0], np.asarray(gravity["rotation"], dtype=float), equal_nan=True)
            and np.array_equal(moment[0], np.asarray(gravity["moment"], dtype=float), equal_nan=True)):
        raise hs.SampleError("the stored histories do not start from the gravity state of the run")
    return rotation, moment


def run_from_results(results, design_arrays, record_x, record_y, *, dt_sec, event=None, check_rule=True, extra=None):
    """(arrays, description) of one run from the result of run_ntha on the model ``design_arrays`` was read from.

    ``record_x`` / ``record_y``: the GroundMotionRecord pair as it was applied (its scale factor included). Of two
    components of different lengths the shorter is stored zero-padded to the longer (_applied_motion).
    ``dt_sec``: the analysis time step. ``event``: the earthquake event name; without it the record manifest is asked.
    The hinge histories must have been stored at every scheduled step (stride 1). With ``check_rule`` the OpenSees
    domain is wiped.
    """
    if int(results.get("hinge_history_stride") or 0) != 1:
        raise hs.SampleError(f"hinge histories were stored at stride {results.get('hinge_history_stride')!r}; "
                             "a training run needs every scheduled step (stride 1)")
    status, gravity = results["status"], results["hinge_gravity_state"]
    if not results["hinge_history_time"]:
        raise hs.SampleError("the analysis completed no step: there is no run to write")
    columns = _material_tags(results["hinge_tag_order"])
    position = {int(tag): index for index, tag in enumerate(columns)}
    try:
        pick = np.array([position[int(tag)] for tag in design_arrays["spring_material_tag"]])
    except KeyError as error:
        raise hs.SampleError(f"spring {error} of the design is not in the run: not the same model") from None
    time = np.r_[float(gravity["time"]), np.asarray(results["hinge_history_time"], dtype=float)]
    rotation, moment = _histories_with_gravity(results, gravity)
    keep = np.zeros(rotation.shape[1], dtype=bool)
    keep[pick] = True
    dropped_peak = hs.check_dropped_are_zero(rotation, keep)
    if not (np.array_equal(moment[0, pick], design_arrays["spring_gravity_moment_kip_in"])
            and np.array_equal(rotation[0, pick], design_arrays["spring_gravity_rotation_rad"])):
        raise hs.SampleError("the gravity state of the run is not the one of the design: not the same model state")
    floor_xy = np.asarray(results["floor_disp_history"], dtype=float)
    shear = np.stack([np.asarray(results["base_shear_x"], dtype=float), np.asarray(results["base_shear_y"], dtype=float)], axis=1)
    if not np.allclose(np.asarray(results["time_history"], dtype=float), time[1:], rtol=0.0, atol=hs.TIME_TOLERANCE):
        raise hs.SampleError("the building response is not on the rows of the hinge histories")
    floor_disp, base_shear = hs.building_response_on_clock(time, floor_xy, shear)
    # The floor velocity and acceleration of the analysis itself, on the rows of the displacement (2026-11-17): the
    # floor equation of motion closes with them; differences of the 0.02 s displacement do not recover them.
    if results.get("floor_vel_history") is None or results.get("floor_accel_history") is None:
        raise hs.SampleError("the analysis returned no floor velocity or acceleration history")
    floor_vel = hs.floor_history_on_clock(time, results["floor_vel_history"])
    floor_acc = hs.floor_history_on_clock(time, results["floor_accel_history"])
    applied, padding = _applied_motion(record_x, record_y)
    manifest = _manifest_rows(record_x, record_y)
    strategies = list(results.get("hinge_history_strategy") or [])
    completed = (not status["failed"]) and status["completed_steps"] == status["npts_requested"]
    # The data check last: it wipes the domain.
    arrays, thinning, rule = hs.make_run(time, rotation[:, pick], moment[:, pick], design_arrays, check_rule=check_rule)
    arrays["floor_disp_in"], arrays["base_shear_kip"] = floor_disp, base_shear
    arrays["floor_vel_in_s"], arrays["floor_acc_in_s2"] = floor_vel, floor_acc
    arrays["gm_acc_x_in_s2"], arrays["gm_acc_y_in_s2"] = applied
    rule["passed"] = bool(rule["exact"] == rule["checked"]) if check_rule else None
    rule["tolerance"] = 0.0
    rule["note"] = ("a step recovered by subdivision commits states that are not stored; the recomputed moment can then "
                    "differ after that step") if _subdivided_steps(strategies) else None
    meta = {
        "ground_motion": {
            "event": event or manifest[0].get("event_name") or "unknown", "event_year": manifest[0].get("event_year"),
            "magnitude": hs._number(manifest[0].get("magnitude")), "rrup_km": hs._number(manifest[0].get("rrup_km")),
            "station": manifest[0].get("station_name"), "record_x": record_x.record_id, "record_y": record_y.record_id,
            "scale_factor": float(record_x.scale_factor), "scale_factor_y": float(record_y.scale_factor),
            "dt_sec": float(record_x.dt_sec), "units": "in/s^2, scale applied",
            **({"zero_padded": padding} if padding is not None else {}),
            "intensity": {"pga_x_g": float(record_x.pga_g), "pga_y_g": float(record_y.pga_g),
                          "catalog_unscaled": {r.record_id: {k: hs._number(m.get(k)) for k in (
                              "pga_g", "pgv_cm_s", "arias_intensity", "significant_duration_5_95_sec")}
                              for r, m in zip((record_x, record_y), manifest)}},
        },
        "analysis": {"dt_sec": float(dt_sec), "steps_requested": int(status["npts_requested"]),
                     "steps_completed": int(status["completed_steps"]), "completed": bool(completed),
                     "recoveries": int(status["convergence_summary"]["num_recovery_steps"]),
                     "recovery_strategies": status["convergence_summary"].get("recovery_strategy_counts"),
                     "subdivided_steps": int(_subdivided_steps(strategies)),
                     "damping_ratio": results.get("damping_ratio"), "rayleigh_a0": results.get("rayleigh_a0"),
                     "rayleigh_a1": results.get("rayleigh_a1"),
                     **({"damping_policy": results["damping_policy"]} if results.get("damping_policy") is not None else {}),
                     "missing_hinge_values": int(results.get("hinge_history_missing_values") or 0)},
        "thinning": thinning, "rule_check": rule,
        "floor_motion": {"reference": "floor_disp_in, floor_vel_in_s and floor_acc_in_s2 are relative to the ground "
                                      "(uniform base excitation)",
                         "total_acceleration": "floor_acc_in_s2 plus the ground acceleration at the same time"},
        "absent": {"floor_rz": "floor rotation about Z is not returned by the analysis (NaN)",
                   "row_0_of_floor_disp_and_base_shear": "no building response is returned for the gravity state (NaN)"},
        "dropped_springs_largest_rotation_rad": dropped_peak,
        **(extra or {}),
    }
    return arrays, meta


def _manifest_rows(*records):
    rows = []
    for record in records:
        try:
            rows.append(dict(find_manifest_row(record.record_id) or {}))
        except Exception:                                   # a synthetic record has no manifest row
            rows.append({})
    return rows
