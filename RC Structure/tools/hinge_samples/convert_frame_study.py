"""Converts the saved runs of a fixed-record frame study into hinge training samples (2026-11-12).

A study level folder (for example ``.../imk-updated-earthquakes/dbe_average``) holds, per building,

    cases/<case>/registry.json                       installed members and the material command of every spring
    cases/<case>/preflight.json                      geometry, site, analysis profile
    cases/<case>/earthquake/full_hinge_histories.npz time_sec, rotation_rad, moment_kip_in, material_tag (full rate)
    cases/<case>/earthquake/spring_table.json        one row per spring, in column order
    cases/<case>/earthquake/building_response.npz    floor displacements and base shear (no row for the gravity state)
    cases/<case>/earthquake/summary.json             scale factor, solver status
    scaling.json                                     the record pair

and this script writes one design folder per building and one run per level into the sample root, in the format of
Data_Generation.Hinge_Sample. It reads only; it builds no model and runs no analysis. Every spring's moment is
recomputed from its rotation with the material on its own (the run's data check) unless --no-rule-check is given.

What a study does not hold is absent from the sample and said so in design.json: node coordinates, floor weights,
mode shapes and the springs' elastic share of each mode (the ``nodes`` and ``modal`` blocks). The frame / gravity
split is taken from the member's location class (Hinge_Sample.LOCATION_SYSTEM_RULE), which holds for a perimeter
frame with an interior gravity system.

    python convert_frame_study.py LEVEL_DIR SAMPLE_ROOT [--cases case_0018 ...] [--prefix study] [--no-rule-check]

Existing designs are reused only if their springs are identical; existing runs are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

RC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RC_ROOT))
from Data_Generation import Hinge_Sample as hs                                 # noqa: E402

GROUND_MOTIONS = RC_ROOT / "Ground_Motions"
ABSENT = {"nodes": "node coordinates are not saved by the study",
          "modal": "mode shapes and the springs' modal shares need the built model",
          "floor_weight_kip": "floor weights are not saved by the study (NaN)",
          "floor_rz": "floor rotation about Z is not saved by the study (NaN)",
          "row_0_of_floor_disp_and_base_shear": "the study stores no building response at the gravity state (NaN)"}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def number(value, default=np.nan):
    return default if value in (None, "") else float(value)


def floor_arrays(preflight):
    floors, height = int(preflight["geometry"]["NUM_FLOOR"]), float(preflight["geometry"]["STORY_H"])
    levels = np.arange(1, floors + 1)
    return {"floor_level": levels, "floor_elevation_in": levels * height, "floor_weight_kip": np.full(floors, np.nan),
            "floor_master_node": np.full(floors, -1, dtype=np.int64)}


def applied_motion(component, scale):
    path = GROUND_MOTIONS / component["source_path"]
    values = np.loadtxt(path)
    if len(values) != int(component["npts"]):
        raise hs.SampleError(f"{path.name}: {len(values)} points, the study names {component['npts']}")
    return (scale * values).astype(np.float32)


def run_identifier(scaling):
    event = re.sub(r"[^a-z0-9]+", "", str(scaling["components"][0]["metadata"]["event_name"]).lower())
    station = str(scaling["components"][0]["metadata"]["station_id"]).lower()
    return f"{event}_{station}_{scaling['level']}"


def convert_case(level_dir, case_id, sample_root, prefix="study", check_rule=True):
    """Writes the design of one study building (unless it is there already) and this level's run. Returns a summary."""
    level_dir, case = Path(level_dir), Path(level_dir) / "cases" / case_id
    run_dir = case / "earthquake"
    scaling, summary, preflight = load_json(level_dir / "scaling.json"), load_json(run_dir / "summary.json"), load_json(case / "preflight.json")
    rows, registry = load_json(run_dir / "spring_table.json"), load_json(case / "registry.json")
    with np.load(run_dir / "full_hinge_histories.npz") as data:
        time, rotation, moment, tags = data["time_sec"], data["rotation_rad"], data["moment_kip_in"], data["material_tag"]
    if [int(r["material_tag"]) for r in rows] != [int(t) for t in tags]:
        raise hs.SampleError(f"{case_id}: the spring table is not in the column order of the histories")
    springs, keep = hs.spring_arrays_from_table(rows, registry)
    dropped_peak = hs.check_dropped_are_zero(rotation, keep)
    design = {name: value[keep] for name, value in springs.items()}
    design["spring_gravity_moment_kip_in"], design["spring_gravity_rotation_rad"] = moment[0, keep].copy(), rotation[0, keep].copy()
    design.update(hs.member_arrays_from_registry(registry))
    design.update(floor_arrays(preflight))

    design_id = f"{prefix}_{case_id}"
    folder = Path(sample_root) / design_id
    if (folder / hs.DESIGN_JSON).exists():
        existing, _ = hs.read_design(folder)
        for name in ("spring_material_tag", "spring_command", "spring_gravity_moment_kip_in", "spring_gravity_rotation_rad"):
            if not np.array_equal(existing[name], design[name]):
                raise hs.SampleError(f"{design_id}: {name} differs from the design already written; not mixed")
        design_written = False
    else:
        hs.write_design(folder, design, {
            "design_id": design_id, "blocks": ["members", "floors"], "absent": ABSENT,
            "system_rule": hs.LOCATION_SYSTEM_RULE,
            "dropped_springs": {"count": int((~keep).sum()), "rule": "beam local z", "largest_rotation_rad": dropped_peak,
                                "material_tags": [int(t) for t in tags[~keep]]},
            "geometry": preflight.get("geometry"), "site": {k: v.get("installed") for k, v in (preflight.get("site") or {}).items()},
            "analysis_profile": (preflight.get("current_profile") or {}).get("id"),
            "calibration": rows[0].get("calibration_id"),
            "periods_sec": {"tx": summary["scaling"].get("tx"), "ty": summary["scaling"].get("ty")},
            "source": {"kind": "frame study", "case": str(case), "record_sha256": preflight.get("record_sha256"),
                       "git_head": preflight.get("git_head")},
        })
        design_written = True

    arrays, thinning, rule = hs.make_run(time, rotation[:, keep], moment[:, keep], design, check_rule=check_rule)
    with np.load(run_dir / "building_response.npz") as data:
        floors_xy, shear = data["floor_disp_history"], np.stack([data["base_shear_x"], data["base_shear_y"]], axis=1)
        if not np.allclose(data["time_history"], time[1:], rtol=0.0, atol=hs.TIME_TOLERANCE):
            raise hs.SampleError(f"{case_id}: the building response is not on the rows of the hinge histories")
    arrays["floor_disp_in"], arrays["base_shear_kip"] = hs.building_response_on_clock(time, floors_xy, shear)

    scale = float(summary["scaling"]["scale_factor"])
    component_x, component_y = scaling["components"]
    arrays["gm_acc_x_in_s2"], arrays["gm_acc_y_in_s2"] = applied_motion(component_x, scale), applied_motion(component_y, scale)
    solver, info = summary["solver"], component_x["metadata"]
    completed = (not solver["failed"]) and solver["completed_steps"] == solver["npts_requested"]
    rule["tolerance"] = 0.0
    rule["passed"] = bool(rule["checked"] and rule["exact"] == rule["checked"]) if check_rule else None
    run_id = run_identifier(scaling)
    meta = hs.write_run(folder, run_id, arrays, {
        "ground_motion": {
            "event": info["event_name"], "event_year": info.get("event_year"), "magnitude": number(info.get("magnitude")),
            "rrup_km": number(info.get("rrup_km")), "station": info.get("station_name"),
            "record_x": component_x["record_id"], "record_y": component_y["record_id"], "scale_factor": scale,
            "dt_sec": float(component_x["dt_sec"]), "units": "in/s^2, scale applied",
            "set_name": scaling.get("set_name"), "level": scaling.get("level"),
            "intensity": {"pga_x_g": summary["scaling"].get("pga_x_g"), "pga_y_g": summary["scaling"].get("pga_y_g"),
                          "catalog_unscaled": {c["record_id"]: {k: number(c["metadata"].get(k)) for k in (
                              "pga_g", "pgv_cm_s", "arias_intensity", "significant_duration_5_95_sec")}
                              for c in (component_x, component_y)}},
        },
        "analysis": {"dt_sec": float(summary["time_step"]), "steps_requested": int(solver["npts_requested"]),
                     "steps_completed": int(solver["completed_steps"]), "completed": bool(completed),
                     "recoveries": int(solver["convergence_summary"]["num_recovery_steps"]),
                     "recovery_strategies": solver["convergence_summary"].get("recovery_strategy_counts"),
                     "elapsed_sec": summary.get("elapsed_sec"), "damping": summary.get("damping")},
        "thinning": thinning, "rule_check": rule,
        "source": {"kind": "frame study", "run": str(run_dir), "research_profile": summary.get("research_profile")},
    })
    return {"design_id": design_id, "run_id": run_id, "design_written": design_written, "springs": int(keep.sum()),
            "dropped": int((~keep).sum()), "rows": meta["counts"]["rows"], "thinning": thinning["method"],
            "rule": rule, "completed": bool(completed)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("level_dir", type=Path)
    parser.add_argument("sample_root", type=Path)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--prefix", default="study")
    parser.add_argument("--no-rule-check", action="store_true")
    args = parser.parse_args(argv)
    cases = args.cases or sorted(p.name for p in (args.level_dir / "cases").iterdir()
                                 if (p / "earthquake" / "full_hinge_histories.npz").exists())
    failures = 0
    for case_id in cases:
        try:
            r = convert_case(args.level_dir, case_id, args.sample_root, args.prefix, not args.no_rule_check)
        except (hs.SampleError, FileExistsError, KeyError) as error:
            failures += 1
            print(f"{case_id}: NOT converted: {type(error).__name__}: {error}", flush=True)
            continue
        rule = r["rule"]
        check = "rule check not made" if rule["passed"] is None else (
            f"rule {rule['exact']}/{rule['checked']} exact, worst {rule['worst_error_over_my']:.1e}")
        print(f"{r['design_id']} / {r['run_id']}: {r['springs']} springs ({r['dropped']} dropped), {r['rows']} rows "
              f"({r['thinning']}), {check}, {'completed' if r['completed'] else 'CUT SHORT'}"
              f"{', design written' if r['design_written'] else ''}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
