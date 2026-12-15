"""Ground motions the program offers, and the applied pair of one.

The list holds the two-component record pairs of the model's own training and validation runs and of the scored
test runs (their earthquakes only; the test buildings were run under the validation earthquakes, so they add no
pair). A record is found in the record catalogs of
paths.MOTION_CATALOGS (the checkout's RC Structure/Ground_Motions, then the extension campaign's own runtime catalog,
which holds the peer_extension_v1 records), read with the structural code's file readers, scaled, converted to in/s2
and stored as float32 exactly as the response-history analysis applies it (Hinge_Sample_Export._applied_motion).
Catalogs are only read.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import paths


def catalog_rows(inventory):
    """One row per record pair of the inventory's runs: the earthquake, station, record ids, time step, its split and
    the scale factors the dataset applied to it."""
    pairs, splits = {}, {}
    for entry in inventory.samples():
        meta = json.loads((Path(entry["design_folder"]) / "runs" / f"{entry['run_id']}.json").read_text(encoding="utf-8"))
        gm = meta["ground_motion"]
        key = f"{gm['record_x']}|{gm['record_y']}"
        row = pairs.get(key)
        if row is None:
            unscaled = (gm.get("intensity") or {}).get("catalog_unscaled") or {}
            row = pairs[key] = {
                "key": key, "record_x": gm["record_x"], "record_y": gm["record_y"], "event": gm["event"],
                "event_year": gm.get("event_year"), "magnitude": gm.get("magnitude"), "rrup_km": gm.get("rrup_km"),
                "station": gm.get("station"), "dt_sec": float(gm["dt_sec"]), "split": entry["split"],
                "set_name": meta.get("set_name"), "peer_result_id": meta.get("peer_result_id"),
                "pga_unscaled_g": [(unscaled.get(gm["record_x"]) or {}).get("pga_g"), (unscaled.get(gm["record_y"]) or {}).get("pga_g")],
                "significant_duration_sec": (unscaled.get(gm["record_x"]) or {}).get("significant_duration_5_95_sec"),
                "scales": [], "runs": 0}
        splits.setdefault(key, set()).add(entry["split"])
        row["scales"].append(round(float(gm["scale_factor"]), 6))
        row["runs"] += 1
    for key, row in pairs.items():
        row["split"] = " and ".join(s for s in ("train", "validation", "test") if s in splits[key])
        scales = np.array(row["scales"])
        row["scale_range"] = [float(scales.min()), float(scales.max())]
        row["scale_median"] = float(np.median(scales))
        del row["scales"]
    return sorted(pairs.values(), key=lambda r: (r["split"] != "train", r["event"], r["record_x"]))


_MANIFESTS = {}


def _manifest(folder):
    """record id -> manifest row of one record catalog (a Ground_Motions folder), read once."""
    folder = Path(folder)
    if folder not in _MANIFESTS:
        path = folder / "metadata" / "record_manifest.csv"
        with open(path, newline="", encoding="utf-8") as stream:
            _MANIFESTS[folder] = {row["record_id"]: row for row in csv.DictReader(stream)}
    return _MANIFESTS[folder]


def find_record(record_id):
    """(manifest row, catalog folder) of a record: the first catalog of paths.MOTION_CATALOGS that lists it."""
    for folder in paths.MOTION_CATALOGS:
        if (Path(folder) / "metadata" / "record_manifest.csv").exists():
            row = _manifest(folder).get(record_id)
            if row is not None:
                return row, Path(folder)
    raise KeyError(f"record {record_id} is in none of the record catalogs {[str(f) for f in paths.MOTION_CATALOGS]}")


def load_record(record_id, scale_factor):
    """A GroundMotionRecord read as Loads.Ground_Motion.load_ground_motion_record reads it (the processed file when it
    exists, else the PEER file), with the file paths of the manifest taken relative to the catalog that lists it."""
    paths.use_structure()
    from Loads.Ground_Motion import read_peer_at2, read_plain_acceleration
    row, folder = find_record(record_id)

    def path_of(key):
        value = (row.get(key) or "").strip()
        return None if not value else (Path(value) if Path(value).is_absolute() else folder / value)

    processed, raw = path_of("processed_file"), path_of("raw_file")
    if processed is not None and processed.exists():
        return read_plain_acceleration(processed, dt_sec=float(row["dt_sec"]), units=row.get("processed_units") or "in/sec^2",
                                       record_id=record_id, scale_factor=float(scale_factor))
    if raw is not None and raw.exists():
        return read_peer_at2(raw, record_id=record_id, scale_factor=float(scale_factor))
    raise FileNotFoundError(f"no file of {record_id} in {folder}")


def load_pair(record_x, record_y, scale_x, scale_y=None):
    """(acc_x, acc_y) in in/s2 as float32 at the record step, scale applied, the shorter zero-padded; and dt."""
    paths.use_structure()
    from Loads.Ground_Motion import to_in_per_sec2
    scale_y = scale_x if scale_y is None else scale_y
    rx = load_record(record_x, scale_x)
    ry = load_record(record_y, scale_y)
    if float(rx.dt_sec) != float(ry.dt_sec):
        raise ValueError(f"the two components have different time steps ({rx.dt_sec} and {ry.dt_sec} s)")
    x = to_in_per_sec2(rx.scaled_acceleration, rx.units).astype(np.float32)
    y = to_in_per_sec2(ry.scaled_acceleration, ry.units).astype(np.float32)
    n = max(len(x), len(y))
    x = np.concatenate([x, np.zeros(n - len(x), np.float32)])
    y = np.concatenate([y, np.zeros(n - len(y), np.float32)])
    return x, y, float(rx.dt_sec)
