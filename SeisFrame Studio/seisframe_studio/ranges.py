"""The ranges of the model's TRAINING buildings and motions, and the warnings of a building or motion outside them.

A value outside a range is predicted all the same and flagged: the model has not seen such a value, so its result is
an extrapolation. A building with more modes than the model's mode slots is refused by the model itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROLES = {"frame_column": (0, 0), "gravity_column": (0, 1), "frame_beam": (None, 0), "gravity_beam": (None, 1)}
MEMBER_FIELDS = ("b_in", "h_in", "fc_ksi", "bar_size", "top_bars", "bot_bars", "side_bars", "tie_bar_size", "tie_legs",
                 "tie_spacing_in", "axial_ratio")
GEOMETRY = (("bays_x", "NUM_BAY_X", 1.0), ("bays_y", "NUM_BAY_Y", 1.0), ("stories", "NUM_FLOOR", 1.0),
            ("story_height_ft", "STORY_H", 12.0), ("bay_x_ft", "BAY_X", 12.0), ("bay_y_ft", "BAY_Y", 12.0))
LABELS = {"bays_x": "bays along X", "bays_y": "bays along Y", "stories": "stories", "story_height_ft": "story height (ft)",
          "bay_x_ft": "bay length along X (ft)", "bay_y_ft": "bay length along Y (ft)", "b_in": "width b (in)",
          "h_in": "depth h (in)", "fc_ksi": "f'c (ksi)", "bar_size": "longitudinal bar size", "top_bars": "top bars",
          "bot_bars": "bottom bars", "side_bars": "side bars", "tie_bar_size": "tie bar size", "tie_legs": "tie legs",
          "tie_spacing_in": "tie spacing (in)", "axial_ratio": "gravity axial ratio"}


def _role_mask(arrays, role):
    member_type, system = ROLES[role]
    types, systems = arrays["member_type"], arrays["member_system"]
    kind = types == 0 if member_type == 0 else types > 0
    return kind & (systems == system)


def training_ranges(inventory):
    """Ranges over the training buildings (validation buildings are not part of the training envelope)."""
    folders = {}
    for entry in inventory.data["samples"]:
        if entry["split"] == "train":
            folders.setdefault(entry["design_id"], Path(entry["design_folder"]))
    geometry = {name: [] for name, _, _ in GEOMETRY}
    sites, profiles, modes, springs = set(), set(), [], []
    members = {role: {f: [np.inf, -np.inf] for f in MEMBER_FIELDS} for role in ROLES}
    for design_id, folder in folders.items():
        meta = json.loads((folder / "design.json").read_text(encoding="utf-8"))
        for name, key, unit in GEOMETRY:
            geometry[name].append(float(meta["geometry"][key]) / unit)
        sites.add((float(meta["site"]["sds"]), float(meta["site"]["sd1"]), meta["site"].get("risk_category")))
        profiles.add(meta.get("analysis_profile"))
        modes.append(int(meta["counts"].get("modal", 0)))
        springs.append(int(meta["counts"]["springs"]))
        with np.load(folder / "design.npz") as z:
            arrays = {k: z[k] for k in ("member_type", "member_system", *[f"member_{f}" for f in MEMBER_FIELDS])}
        for role in ROLES:
            mask = _role_mask(arrays, role)
            if not mask.any():
                continue
            for f in MEMBER_FIELDS:
                values = arrays[f"member_{f}"][mask].astype(float)
                values = values[np.isfinite(values)]
                if values.size:
                    members[role][f][0] = min(members[role][f][0], float(values.min()))
                    members[role][f][1] = max(members[role][f][1], float(values.max()))
    motion = {"pga_g": [np.inf, -np.inf], "rows": [np.inf, -np.inf], "scale": [np.inf, -np.inf]}
    for entry in inventory.data["samples"]:
        if entry["split"] != "train":
            continue
        meta = json.loads((Path(entry["design_folder"]) / "runs" / f"{entry['run_id']}.json").read_text(encoding="utf-8"))
        intensity = meta["ground_motion"]["intensity"]
        for value in (intensity["pga_x_g"], intensity["pga_y_g"]):
            motion["pga_g"] = [min(motion["pga_g"][0], value), max(motion["pga_g"][1], value)]
        rows = int(meta["counts"]["rows"])
        motion["rows"] = [min(motion["rows"][0], rows), max(motion["rows"][1], rows)]
        scale = float(meta["ground_motion"]["scale_factor"])
        motion["scale"] = [min(motion["scale"][0], scale), max(motion["scale"][1], scale)]
    return {
        "basis": f"{len(folders)} training buildings of inventory {inventory.path.name} (sha256 {inventory.sha256[:12]})",
        "geometry": {name: {"min": min(v), "max": max(v), "levels": sorted(set(v))} for name, v in geometry.items()},
        "sites": [{"sds": s, "sd1": d, "risk_category": r} for s, d, r in sorted(sites)],
        "analysis_profiles": sorted(p for p in profiles if p), "modes": {"min": min(modes), "max": max(modes)},
        "springs": {"min": min(springs), "max": max(springs)},
        "members": {role: {f: {"min": v[0], "max": v[1]} for f, v in fields.items() if np.isfinite(v[0])}
                    for role, fields in members.items()},
        "motion": motion,
    }


def _outside(value, low, high, tolerance=1e-9):
    return value < low - tolerance or value > high + tolerance


def check_building(design, ranges, modal_slots=None):
    """Warnings for one built design: [{item, value, range, level}] with level 'outside' or 'refused'."""
    warnings = []
    meta, a = design.meta, design.arrays
    for name, key, unit in GEOMETRY:
        value = float(meta["geometry"][key]) / unit
        span = ranges["geometry"][name]
        if _outside(value, span["min"], span["max"]):
            warnings.append({"item": LABELS[name], "value": value, "range": [span["min"], span["max"]], "level": "outside"})
    site = (float(meta["site"]["sds"]), float(meta["site"]["sd1"]))
    if not any(abs(site[0] - s["sds"]) < 1e-9 and abs(site[1] - s["sd1"]) < 1e-9 for s in ranges["sites"]):
        warnings.append({"item": "site SDS / SD1", "value": list(site),
                         "range": [[s["sds"], s["sd1"]] for s in ranges["sites"]], "level": "outside"})
    modes = len(a["modal_period_sec"]) if "modal_period_sec" in a else 0
    if modal_slots is not None and modes > int(modal_slots):
        warnings.append({"item": "saved modes", "value": modes, "range": [1, int(modal_slots)], "level": "refused"})
    for role in ROLES:
        mask = _role_mask(a, role)
        for f in MEMBER_FIELDS:
            span = ranges["members"].get(role, {}).get(f)
            if span is None or not mask.any():
                continue
            values = a[f"member_{f}"][mask].astype(float)
            values = values[np.isfinite(values)]
            if values.size and (values.min() < span["min"] - 1e-9 or values.max() > span["max"] + 1e-9):
                warnings.append({"item": f"{role.replace('_', ' ')} {LABELS[f]}",
                                 "value": [float(values.min()), float(values.max())],
                                 "range": [span["min"], span["max"]], "level": "outside"})
    return warnings


def check_spec(spec, ranges, sds, sd1):
    """Warnings for a typed geometry and site, before anything is built."""
    warnings = []
    for name, _key, _unit in GEOMETRY:
        span = ranges["geometry"][name]
        if _outside(float(spec[name]), span["min"], span["max"]):
            warnings.append({"item": LABELS[name], "value": spec[name], "range": [span["min"], span["max"]], "level": "outside"})
    if not any(abs(sds - s["sds"]) < 1e-9 and abs(sd1 - s["sd1"]) < 1e-9 for s in ranges["sites"]):
        warnings.append({"item": "site SDS / SD1", "value": [sds, sd1], "range": [[s["sds"], s["sd1"]] for s in ranges["sites"]],
                         "level": "outside"})
    return warnings


def check_motion(peak_g, rows, scale, ranges):
    span, warnings = ranges["motion"], []
    for label, value, key in (("peak ground acceleration X (g)", float(peak_g[0]), "pga_g"),
                              ("peak ground acceleration Y (g)", float(peak_g[1]), "pga_g"),
                              ("record length (0.02 s steps)", int(rows), "rows"), ("scale factor", float(scale), "scale")):
        low, high = span[key]
        if _outside(value, low, high):
            warnings.append({"item": label, "value": value, "range": [low, high], "level": "outside"})
    return warnings
