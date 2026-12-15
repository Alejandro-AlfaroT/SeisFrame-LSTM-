"""A small, consistent hinge training sample written with numpy and json, for the tests of the hinge model.

One bay in X and one in Y, ``stories`` stories: four columns per story, two X beams and two Y beams per floor, in the
layout of seisframe_hinge_sample_v1 (design.npz / design.json and runs/<run_id>.npz / .json). Node tags are
4 * level + 2 * j + i + 1. The Y beams and the column at plan position (1, 1) are gravity members. The histories are
smooth and deterministic: every spring follows one common motion scaled by its own factor, and the springs whose
scaled motion passes yield accumulate plastic rotation.
"""

import json
from pathlib import Path
import sys

import numpy as np

MODEL_ROOT = Path(__file__).resolve().parents[1]
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from rc_hybrid_surrogate import hinge_sample as hs  # noqa: E402

BAY_X, BAY_Y, STORY = 240.0, 216.0, 150.0


def node(level, i, j):
    return 4 * level + 2 * j + i + 1


def members(stories):
    """(tag, type code, system code, node_i, node_j, level, grid_i, grid_j, length) in tag order."""
    rows, tag = [], 0
    for level in range(1, stories + 1):
        for j in (0, 1):
            for i in (0, 1):
                tag += 1
                rows.append((tag, 0, int(i == 1 and j == 1), node(level - 1, i, j), node(level, i, j), level, i, j, STORY))
    for level in range(1, stories + 1):
        for j in (0, 1):
            tag += 1
            rows.append((tag, 1, 0, node(level, 0, j), node(level, 1, j), level, 0, j, BAY_X))
    for level in range(1, stories + 1):
        for i in (0, 1):
            tag += 1
            rows.append((tag, 2, 1, node(level, i, 0), node(level, i, 1), level, i, 0, BAY_Y))
    return rows


def write_design(root, design_id, stories=2, runs=(("r1", "Landers"),), rows=40, seed=0, floor_weight=True,
                 modal=False, intensity=1.0):
    """Writes one design with its runs under ``root`` and returns the design folder."""
    rng = np.random.default_rng(seed)
    folder = Path(root) / design_id
    (folder / hs.RUNS_DIR).mkdir(parents=True)
    table = members(stories)
    spring = []
    for tag, kind, system, node_i, node_j, level, gi, gj, _length in table:
        for end, joint in ((1, node_i), (2, node_j)):
            for direction in ((5, 6) if kind == 0 else (5,)):
                spring.append((3000000 + 100 * tag + 10 * end + direction, tag, end, direction, kind, system, level, gi, gj, joint))
    spring = np.array(spring, dtype=np.int64)
    n = len(spring)
    command = np.ones((n, len(hs.COMMAND_FIELDS)))
    command[:, hs.KE] = np.where(spring[:, 4] == 0, 5.0e7, 4.0e7) * rng.uniform(0.8, 1.2, n)
    command[:, hs.FY_POS] = np.where(spring[:, 4] == 0, 12000.0, 5000.0) * rng.uniform(0.8, 1.2, n)
    command[:, hs.FY_NEG] = command[:, hs.FY_POS] * np.where(spring[:, 4] == 0, 1.0, 1.4)
    gravity = command[:, hs.FY_POS] * np.where(spring[:, 4] == 0, 0.02, 0.2) * rng.uniform(-1.0, 1.0, n)
    arrays = {
        "spring_material_tag": spring[:, 0], "spring_member_tag": spring[:, 1], "spring_end_id": spring[:, 2],
        "spring_axis_direction": spring[:, 3], "spring_member_type": spring[:, 4], "spring_system": spring[:, 5],
        "spring_level": spring[:, 6], "spring_grid_i": spring[:, 7], "spring_grid_j": spring[:, 8],
        "spring_joint_node": spring[:, 9], "spring_command": command, "spring_k0": command[:, hs.KE] / 20.0,
        "spring_kb": 1.05 * command[:, hs.KE] / 20.0, "spring_theta_p": rng.uniform(0.05, 0.08, n),
        "spring_theta_pc": np.full(n, 0.10), "spring_lambda": rng.uniform(90.0, 130.0, n),
        "spring_gravity_moment_kip_in": gravity, "spring_gravity_rotation_rad": gravity / command[:, hs.KE],
    }
    m = np.array(table, dtype=float)
    count = len(table)
    arrays.update({
        "member_tag": m[:, 0].astype(np.int64), "member_type": m[:, 1].astype(np.int64), "member_system": m[:, 2].astype(np.int64),
        "member_node_i": m[:, 3].astype(np.int64), "member_node_j": m[:, 4].astype(np.int64),
        "member_level": m[:, 5].astype(np.int64), "member_grid_i": m[:, 6].astype(np.int64),
        "member_grid_j": m[:, 7].astype(np.int64), "member_length_in": m[:, 8],
        "member_b_in": np.where(m[:, 1] == 0, 24.0, 16.0), "member_h_in": np.where(m[:, 1] == 0, 24.0, 26.0),
        "member_fc_ksi": np.where(m[:, 1] == 0, 8.0, 5.0), "member_i_eff_in4": np.where(m[:, 1] == 0, 19000.0, 9000.0),
        "member_flange_width_in": np.where(m[:, 1] == 0, np.nan, 40.0),
        "member_axial_kip": np.where(m[:, 1] == 0, 150.0, 0.0), "member_axial_ratio": np.where(m[:, 1] == 0, 0.03, 0.0),
        "member_bar_size": np.full(count, 8), "member_top_bars": np.full(count, 4), "member_bot_bars": np.full(count, 3),
        "member_side_bars": np.where(m[:, 1] == 0, 2, 0), "member_tie_bar_size": np.full(count, 4),
        "member_tie_legs": np.where(m[:, 1] == 0, 4, 2), "member_tie_spacing_in": np.where(m[:, 1] == 0, 4.0, 5.0),
        "floor_level": np.arange(1, stories + 1), "floor_elevation_in": STORY * np.arange(1, stories + 1),
        "floor_weight_kip": np.linspace(500.0, 450.0, stories) if floor_weight else np.full(stories, np.nan),
        "floor_master_node": np.full(stories, -1),
    })
    blocks = ["members", "floors"]
    if modal:
        blocks.append("modal")
        arrays.update({"modal_period_sec": np.array([0.9, 0.8, 0.3]), "modal_mass_ratio": np.array([[0.8, 0, np.nan], [0, 0.8, np.nan], [0.1, 0, np.nan]]),
                       "modal_gamma": np.ones((3, 2)), "modal_floor_shape": np.zeros((3, stories, 3)),
                       "spring_modal_share": rng.normal(size=(n, 3, 2)) * command[:, hs.FY_POS][:, None, None]})
    meta = {"schema": hs.SCHEMA, "design_id": design_id, "blocks": blocks, "member_types": list(hs.MEMBER_TYPES),
            "systems": list(hs.SYSTEMS), "command_fields": list(hs.COMMAND_FIELDS),
            "geometry": {"NUM_BAY_X": 1, "NUM_BAY_Y": 1, "NUM_FLOOR": stories, "STORY_H": STORY, "BAY_X": BAY_X, "BAY_Y": BAY_Y},
            "site": {"sds": 0.4 + 0.1 * seed, "sd1": 0.19}, "periods_sec": {"tx": 0.3 * stories, "ty": 0.28 * stories}}
    np.savez(folder / hs.DESIGN_NPZ, **arrays)
    (folder / hs.DESIGN_JSON).write_text(json.dumps(meta), encoding="utf-8")

    time = np.arange(rows) * hs.CLOCK_DT
    factor = np.where(spring[:, 4] == 0, 0.5, 1.6) * rng.uniform(0.7, 1.3, n) * intensity
    for number, (run_id, event) in enumerate(runs):
        shape = np.sin(2 * np.pi * time / 0.3 + number) * np.sin(np.pi * time / time[-1]) ** 2
        demand = shape[:, None] * factor[None, :] * (1.0 + 0.3 * number)
        ratio = np.clip(demand + (gravity / command[:, hs.FY_POS])[None, :] * (1 - np.abs(np.clip(demand, -1, 1))), -1.0, 1.0)
        moment = ratio * np.where(ratio >= 0, command[:, hs.FY_POS], command[:, hs.FY_NEG])
        moment[0] = gravity
        excess = np.sign(demand) * np.maximum(np.abs(demand) - 1.0, 0.0)
        plastic = 2.0e-3 * np.cumsum(excess, axis=0)
        rotation = moment / command[:, hs.KE] + plastic
        acc = (60.0 * intensity * shape).astype(np.float32)
        floor = np.full((rows, stories, 3), np.nan, dtype=np.float32)
        floor[1:, :, :2] = (shape[1:, None, None] * (np.arange(1, stories + 1)[None, :, None] * 0.4)).astype(np.float32)
        run = {"time_sec": time, "moment_kip_in": moment.astype(np.float32), "rotation_rad": rotation.astype(np.float32),
               "gm_acc_x_in_s2": acc, "gm_acc_y_in_s2": (0.7 * acc).astype(np.float32), "floor_disp_in": floor,
               "first_yield_time_pos_sec": np.full(n, np.nan), "first_yield_time_neg_sec": np.full(n, np.nan)}
        np.savez(folder / hs.RUNS_DIR / f"{run_id}.npz", **run)
        (folder / hs.RUNS_DIR / f"{run_id}.json").write_text(json.dumps({
            "schema": hs.SCHEMA, "design_id": design_id, "run_id": run_id,
            "ground_motion": {"event": event, "dt_sec": hs.CLOCK_DT, "scale_factor": 1.0}}), encoding="utf-8")
    return folder
