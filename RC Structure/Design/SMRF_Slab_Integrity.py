"""ACI 318-25 8.7.4.2 for the conventional, continuous four-mat layout.

The strip selector knows a core width and pitches. Only the installed floor
has phases, bar paths and support faces. No lap, tie or group breakout credit
is inferred from a pitch or from satisfactory nominal beam development.
"""
import hashlib
import json
import math

import Structure_Parameters as sp
from Design import ACI_Edition as aci
from Design.SMRF_Actual_Bar_Development import hook_tension
from Design.SMRF_Common import make_check, not_evaluated
from Design.SMRF_Transitions import bar_coordinates


ROW_ID = "slab.installed_integrity_bars"
CLAUSE = "ACI 318-25 8.7.4.2.1-.2, 25.4.3.1-.3"
TOL = 1e-8


def _placement_summary(placement, layout):
    """Bind every continuous run to the selector without hashing the parent layout recursively."""
    from Design.SMRF_Joint_Mat_Physical import mat_quantities
    floors = placement["floors"]
    if set(floors) != {str(i) for i in range(1, sp.NUM_FLOOR + 1)}:
        raise ValueError("Incomplete slab placement floors.")
    paths, counts, extras = {}, {}, {}
    for level, floor in floors.items():
        paths[level] = {}
        for name, layer in layout["layers"].items():
            mat = floor["layers"][name]
            coords = mat["global_transverse_coordinates_in"]
            indices = mat["supplemental_indices"]
            lower, upper = mat["transverse_interval_in"]
            pitch = layer["spacing_in"]
            minimum = max(mat["db_in"] + layer["minimum_clear_spacing_in"], min(pitch, 6 * mat["db_in"]))
            if (mat.get("placement_policy") != aci.LOCAL_PLACEMENT or not mat["hook_tail_fits"]
                    or mat["bar_size"] != layer["bar_size"] or mat["spacing_in"] != pitch
                    or not coords or not all(math.isfinite(x) and lower-TOL <= x <= upper+TOL for x in coords)
                    or any(not minimum-TOL <= b-a <= pitch+TOL for a,b in zip(coords, coords[1:]))
                    or len(set(indices)) != len(indices)
                    or any(type(i) is not int or i < 0 or i >= len(coords) for i in indices)):
                raise ValueError(f"Invalid combined slab inventory on floor {level}, {name}.")
            paths[level][name] = [coords, indices, mat["straight_run_interval_in"], mat["hook_vertical_axes_in"],
                                  mat["centroid_from_top_in"], mat["bar_cut_length_in"]]
            counts[name] = counts.get(name, 0) + len(coords)
            extras[name] = extras.get(name, 0) + len(indices)
    return {"paths_sha256": hashlib.sha256(json.dumps(paths, sort_keys=True, allow_nan=False).encode()).hexdigest(),
            "bars": counts, "supplemental_bars": extras,
            "steel_volume_in3": mat_quantities(placement)["steel_volume_in3"]}


def _cage_interval(joint, axis, db):
    """Clear interval between the outer longitudinal bars, including transitions.

    bar_coordinates uses local x along b (= global Y), y along h (= global X).
    Where bars bend, use the intersection of the two cage envelopes and
    the larger diameter. The placement provider checks swept paths.
    """
    from Model import Member_Bar_Layers as layers
    core = joint["core"].design
    cages = [core]
    inventory = layers.joint_inventory(joint["level"], joint["grid_i"], joint["grid_j"])
    if inventory is not None:
        if not inventory.get("established"):
            raise ValueError("Column transition paths are unavailable.")
        cages.append(joint["above"].design)
    inset = (db + max(sp.rebar_diameter(c.bar_size) for c in cages)) / 2
    coords = [[p[axis + "_in"] for p in bar_coordinates(c, sp.COL_CLEAR_COVER_IN)] for c in cages]
    return max(min(v) for v in coords) + inset, min(max(v) for v in coords) - inset


def _axis_evidence(joint, axis, floor, slab_fc, fy):
    """Count distinct bars of the actual continuous mat at one support."""
    cross = "y" if axis == "x" else "x"
    transverse = joint["grid_j"] * sp.BAY_Y if axis == "x" else joint["grid_i"] * sp.BAY_X
    index, bays, bay = ((joint["grid_i"], sp.NUM_BAY_X, sp.BAY_X) if axis == "x" else
                        (joint["grid_j"], sp.NUM_BAY_Y, sp.BAY_Y))
    exterior = index in (0, bays)
    mat = floor["layers"][axis + "_bottom"]
    if mat.get("phase_in") is None or mat["runs_along"] != axis:
        raise ValueError("A bottom mat has no established global phase.")
    db = mat["db_in"]
    lo, hi = _cage_interval(joint, axis, db)
    coords = mat["global_transverse_coordinates_in"]
    local = mat.get("placement_policy") == aci.LOCAL_PLACEMENT
    if (not math.isfinite(mat["spacing_in"]) or mat["spacing_in"] <= 0
            or not all(math.isfinite(v) for v in coords)
            or any(b <= a or b-a > mat["spacing_in"] + TOL or (not local and b-a < mat["spacing_in"] - TOL)
                   for a, b in zip(coords, coords[1:]))):
        raise ValueError("Invalid bottom bar spacing or duplicate installed coordinates.")
    through = [(i, s) for i, s in enumerate(coords) if lo - TOL <= s - transverse <= hi + TOL]
    run_start, run_end = mat["straight_run_interval_in"]
    if not run_start <= index * bay <= run_end:
        raise ValueError("Continuity through the support centerline has not been established.")
    row = {"joint_id": joint["id"], "axis": axis, "exterior": exterior,
           "clear_interval_in": [transverse + lo, transverse + hi], "bars_in_cage": len(through)}
    if exterior:
        # Use the shorter available embedment at the beam and column faces.
        # Each end is checked with its own footprint, hook axis and concrete.
        support = [m.design for m in joint["beams"][cross]]
        if not support:
            raise ValueError("No transverse exterior support face.")
        core = joint["core"].design
        half_width = min([core.h_in if axis == "x" else core.b_in] + [d.b_in for d in support]) / 2
        end = int(index == bays)
        far = mat["hook_vertical_axes_in"][end]
        available = half_width + (far - index * bay) * (1 if end else -1) + db / 2
        footprint = floor["footprint"]
        fc = min([slab_fc, core.fc_ksi] + [d.fc_ksi for d in support])
        cover = min(mat["centroid_from_top_in"] - db / 2,
                    min(d.h_in for d in support) - mat["hook_tail_depth_in"] - db / 2)
        row.update(available_in=available, stress_ksi=1.25 * fy, fc_ksi=fc)
    accepted, uncertain = [], 0
    for i, s in through:
        if exterior:
            side = min(s - footprint[cross + "_min_in"], footprint[cross + "_max_in"] - s) - db / 2
            spacing = mat["spacing_in"]
            if local:
                # Include adjacent supplemental hooks, even those outside the cage.
                if i: spacing = min(spacing, s - coords[i-1])
                if i+1 < len(coords): spacing = min(spacing, coords[i+1] - s)
            proof = hook_tension(db_in=db, bar_size=mat["bar_size"], fy_ksi=fy, fc_ksi=fc,
                                 minimum_hook_spacing_in=spacing, side_cover_in=side,
                                 top_bottom_cover_in=cover, radius_in=mat["hook_radius_in"],
                                 extension_in=mat["hook_extension_in"], tail_fits=mat["hook_tail_fits"],
                                 available_in=available, exterior_integrity=True)
            row["ldh_required_in"] = proof.get("ldh_required_in")
            if proof["status"] != "pass":
                uncertain += int(proof["status"] == "unknown")
                continue
        accepted.append(f"floor_{joint['level']}/slab/{axis}_bottom/{i}")
    row.update(count=len(accepted), designated_bar_ids=accepted[:2], unverified_hooks=uncertain,
               status="pass" if len(accepted) >= 2 else "unknown" if len(accepted) + uncertain >= 2 else "fail")
    return row


def installed_integrity_row(state, layout, *, selecting=False):
    """Only a complete, matching installed inventory can establish a pass."""
    from Design.Group_Capacity import joint_inventory
    from Design.SMRF_Joint_Mat_Physical import global_mat_placement
    from Model import Member_Groups as mg
    if not aci.is_2025():
        raise ValueError("Installed integrity evidence requires the 318-25 context.")
    record = sp.SLAB_REINFORCEMENT or {}
    if state is None or not layout or record.get("layout") != layout:
        return not_evaluated(ROW_ID, CLAUSE, "The proposed mat layout is missing or differs from the installation.")
    try:
        slab = record["inputs"]["slab"]
        if slab["thickness_in"] != sp.SLAB_THICKNESS_IN or slab["fy_ksi"] != sp.SLAB_FY_KSI:
            raise ValueError("Installed slab material or thickness differs.")
        if slab["concrete_type"] != "normalweight" or slab["steel_specification"] != "ASTM A706":
            raise ValueError("The installed check requires the supported normalweight, uncoated mat layout.")
        layout_id = hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":"),
                                              allow_nan=False).encode()).hexdigest()
        with mg.installed(state):
            placement = global_mat_placement(state)
            if placement.get("state_identity") != state.identity() or placement.get("layout_sha256") != layout_id:
                return not_evaluated(ROW_ID, CLAUSE, placement.get("reason") or
                                     "The placed mats do not match the proposed layout and cages.")
            if placement.get("status") != "pass":
                row = not_evaluated(ROW_ID, CLAUSE, placement.get("reason") or
                                    "A complete phased inventory with feasible hook tails is unavailable.")
                # Only a missing phase can be retried by changing a pitch.
                # Tighter spacing cannot make a hook tail fit a shallow beam.
                if (placement.get("status") == "fail" and placement.get("floors")
                        and all(mat["hook_tail_fits"] for f in placement["floors"].values()
                                for mat in f["layers"].values())):
                    row["details"]["retry_layers"] = sorted(name for name, mat in placement["layers"].items()
                                                            if mat["status"] == "fail")
                return row
            summary = None
            if layout.get("placement_policy") == aci.LOCAL_PLACEMENT:
                summary = _placement_summary(placement, layout)
                if not selecting and summary != layout.get("installed_paths"):
                    raise ValueError("The actual bar paths differ from the selected inventory.")
            joints = joint_inventory(state)["joints"]
            if not joints or len(joints) != sp.NUM_FLOOR * (sp.NUM_BAY_X + 1) * (sp.NUM_BAY_Y + 1):
                raise ValueError("Incomplete floor joint inventory.")
            proofs = [_axis_evidence(joint, axis, placement["floors"][str(joint["level"])],
                                     slab["fc_ksi"], slab["fy_ksi"]) for joint in joints for axis in ("x", "y")]
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        return not_evaluated(ROW_ID, CLAUSE, f"Installed bar evidence unavailable ({exc}).")
    failures = [r for r in proofs if r["status"] == "fail"]
    unknown = [r for r in proofs if r["status"] == "unknown"]
    if unknown and not failures:
        row = not_evaluated(ROW_ID, CLAUSE, "Exterior integrity hooks require unproved enclosing ties or geometry.")
    else:
        count = min(r["count"] for r in (failures or proofs))
        row = make_check(ROW_ID, CLAUSE, count, 2, ">=", "bars")
    row["details"].update(layout_sha256=layout_id, joint_axis_count=len(proofs),
                          failed_count=len(failures), unverified_count=len(unknown),
                          retry_layers=sorted({r["axis"] + "_bottom" for r in failures + unknown}),
                          governing=min(failures or unknown or proofs, key=lambda r: (r["count"], not r["exterior"])),
                          basis="Continuous unspliced mats at installed phases. Both directions at each support.")
    if summary is not None:
        row["details"].update(installed_paths=summary,
                              basis="Continuous base and supplemental runs through actual cages, with adjacent hook spacing.")
    return row


def trial_integrity(state, layout, inputs):
    """Use the same phase and hook rules as the floor gate without installing a design."""
    previous = sp.SLAB_REINFORCEMENT
    try:
        sp.SLAB_REINFORCEMENT = {"layout": layout, "inputs": {"slab": inputs}}
        row = (installed_integrity_row(state, layout, selecting=True)
               if layout.get("placement_policy") == aci.LOCAL_PLACEMENT else installed_integrity_row(state, layout))
    finally:
        sp.SLAB_REINFORCEMENT = previous
    details = row["details"]
    governing = details.get("governing", {})
    return {"status": row["status"], "spacing_in": {k: v["spacing_in"] for k, v in layout["layers"].items()},
            "retry_layers": details.get("retry_layers", []), "reason": details.get("reason"),
            "joint_id": governing.get("joint_id"), "axis": governing.get("axis"),
            "developed_bars": governing.get("count"),
            **({"installed_paths": details["installed_paths"]} if "installed_paths" in details else {})}
