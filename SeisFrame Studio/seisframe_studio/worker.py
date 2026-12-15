"""Worker process of SeisFrame Studio: one building build or one prediction per process.

    python -m seisframe_studio.worker build   --design ID [--edits JSON] [--parent ID] [--project ID] [--checkpoint PATH]
    python -m seisframe_studio.worker build-new --spec JSON [--parent ID] [--checkpoint PATH]
    python -m seisframe_studio.worker predict --project ID --record-x RX --record-y RY --scale S [--scale-y S]
                                              [--checkpoint PATH] [--threads N]

The structural code keeps the model in module-level state (Structure_Parameters, the OpenSees domain), so a building
is built in a process of its own. Every line printed is one JSON event: {"event": "stage" | "done" | "error", ...}.
The process runs on the processor only, at below-normal priority, with a fixed number of threads.
Exit codes: 0 done, 2 refused or failed (the error line says why).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from . import paths


def emit(event, **values):
    sys.stdout.write(json.dumps({"event": event, **values}) + "\n")
    sys.stdout.flush()


def command_build(args):
    from . import buildings, projects
    from .surrogate import load_inventory_of
    inventory = load_inventory_of(args.checkpoint)
    split = inventory.require_allowed(args.design)
    edits = buildings.normalise_edits(json.loads(args.edits), buildings.library_tie_rows(args.design)) if args.edits else {}
    project_id = args.project or projects.new_project_id(args.design + ("__edited" if edits else ""))
    design_id = project_id if edits else args.design
    folder = projects.project_folder(project_id)
    meta_path = folder / "project.json"
    created = not folder.exists()
    if not meta_path.exists():
        projects.write_json_new(meta_path, {
            "schema": projects.SCHEMA, "project_id": project_id, "design_id": design_id, "base_design_id": args.design,
            "split": split, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "edits": edits, "parent": args.parent,
            "source": ("accepted design from the design library, edited in SeisFrame Studio (not checked against ACI 318 "
                       "or ASCE 7)" if edits else "accepted design from the design library")})
    what = f"{len(edits)} edited design ties" if edits else "saved record"
    emit("stage", text=f"building {args.design} ({split}, {what}): OpenSees model, gravity, modes", project=project_id)
    try:
        summary = buildings.build(args.design, folder / "design", inventory, edits=edits, new_design_id=design_id)
    except Exception:
        # A refused build leaves no project behind: only what this process created in this new folder is removed.
        if created and not (folder / "design" / "design.npz").exists():
            meta_path.unlink(missing_ok=True)
            for leftover in (folder / "design", folder):
                if leftover.is_dir() and not any(leftover.iterdir()):
                    leftover.rmdir()
        raise
    projects.write_json_new(folder / "build.json", summary)
    emit("done", project=project_id, summary=summary)
    return 0


def command_build_new(args):
    """A building typed on a grid: geometry, site and full tie designs (starting from an accepted template design with
    the same stories), built by the generator's own setup and slab stage."""
    from . import buildings, projects
    from .surrogate import load_inventory_of
    given = json.loads(args.spec)
    spec = buildings.check_spec(given)
    template = given["template"]
    inventory = load_inventory_of(args.checkpoint)
    inventory.require_allowed(template)
    ties = buildings.typed_ties(given["ties"], buildings.library_tie_rows(template))
    parent_meta = {}
    if args.parent:
        parent_meta = json.loads((projects.project_folder(args.parent) / "project.json").read_text(encoding="utf-8"))
    name = f"typed_bx{spec['bays_x']}_by{spec['bays_y']}_s{spec['stories']}"
    project_id = projects.new_project_id(name)
    folder = projects.project_folder(project_id)
    meta_path = folder / "project.json"
    projects.write_json_new(meta_path, {
        "schema": projects.SCHEMA, "project_id": project_id, "design_id": project_id, "base_design_id": None,
        "split": "typed", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "parent": args.parent,
        "root": parent_meta.get("root") or project_id, "spec": {**spec, "template": template, "ties": ties},
        "edits": {}, "source": "typed in SeisFrame Studio: the generator's own setup and slab stage; sections not checked "
                               "against ACI 318 or ASCE 7"})
    emit("stage", text=f"setting up {name} as the generator does, then its slab stage (slab, floor transfer, slab bars)",
         project=project_id)
    try:
        summary = buildings.build_new(spec, ties, folder / "design", folder / "generator", template, project_id)
    except Exception:
        if not (folder / "design" / "design.npz").exists():
            import shutil
            shutil.rmtree(folder, ignore_errors=True)        # only this process's new folder
        raise
    projects.write_json_new(folder / "build.json", summary)
    emit("done", project=project_id, summary=summary)
    return 0


def command_predict(args):
    import numpy as np
    from . import catalog, inference, motions, projects, ranges, results
    from .surrogate import load
    folder = projects.project_folder(args.project)
    project = json.loads((folder / "project.json").read_text(encoding="utf-8"))
    emit("stage", text="loading the model")
    surrogate = load(args.checkpoint, threads=args.threads)
    if not project.get("spec"):                       # a building from the design library: only an allowed one
        surrogate.inventory.require_allowed(project.get("base_design_id") or project["design_id"])
    design = inference.load_design(folder / "design")
    graph = inference.graph_of(design, surrogate)
    emit("stage", text=f"loading the motion {args.record_x} + {args.record_y}")
    scale_y = args.scale if args.scale_y is None else args.scale_y
    ax, ay, dt = motions.load_pair(args.record_x, args.record_y, args.scale, scale_y)
    emit("stage", text=f"predicting {design.springs} hinges over {inference.clock_rows(len(ax), dt)} steps")
    out = inference.predict(surrogate, design, graph, ax, ay, dt)
    warnings = []
    try:
        limits = catalog.load(surrogate.inventory)["ranges"]
        warnings = ranges.check_building(design, limits, surrogate.modal_slots) + ranges.check_motion(
            out["peak_g"], out["rows"], max(args.scale, scale_y), limits)
    except FileNotFoundError:
        warnings = [{"item": "training ranges", "value": None, "range": None, "level": "not checked (no catalog)"}]
    if project.get("spec"):
        warnings.append({"item": "typed building", "value": None, "range": None, "level": "edited",
                         "note": "typed in SeisFrame Studio: set up and given its slab by the generator's own code, but its "
                                 "sections were not checked against ACI 318 or ASCE 7; every training building passed the "
                                 "design checks of the generator"})
    if project.get("edits"):
        warnings.append({"item": "edited design", "value": sorted(project["edits"]), "range": None, "level": "edited",
                         "note": "edited in SeisFrame Studio and not checked against ACI 318 or ASCE 7; every training "
                                 "building passed the design checks of the generator"})
    run_id = projects.new_run_id(args.record_x, args.scale)
    run_folder = folder / "runs" / run_id
    run_folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(run_folder / "prediction.npz", moment_ratio=out["moment_ratio"], plastic=out["plastic"],
                        floor_drift=out["floor_drift"], acc_x_in_s2=ax, acc_y_in_s2=ay, dt_sec=np.float64(dt))
    plastic_mrad = np.abs(out["plastic"]).max(axis=0) * 10.0
    elevation = design.arrays["floor_elevation_in"]
    story = results.story_drift_percent(results.floor_displacement_in(out["floor_drift"], elevation), elevation)
    peak_story = np.abs(story).max(axis=0)                                  # (stories, 2)
    run = {"schema": projects.RUN_SCHEMA, "project_id": args.project, "run_id": run_id, "design_id": project["design_id"],
           "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "motion": {"record_x": args.record_x, "record_y": args.record_y, "scale_x": args.scale, "scale_y": scale_y,
                      "dt_sec": dt, "samples": int(len(ax)), "peak_g": [float(v) for v in out["peak_g"]]},
           "model": surrogate.describe(), "rows": int(out["rows"]), "springs": int(design.springs),
           "seconds": {"prediction": round(out["seconds"], 2)}, "warnings": warnings,
           "summary": {"largest_plastic_rotation_mrad": float(plastic_mrad.max()),
                       "springs_past_1_mrad": int((plastic_mrad > 1.0).sum()),
                       "largest_story_drift_percent": [float(peak_story[:, 0].max()), float(peak_story[:, 1].max())],
                       "governing_story": [int(peak_story[:, 0].argmax()) + 1, int(peak_story[:, 1].argmax()) + 1]},
           "predicted": ["hinge moment (moment ratio M / My)", "hinge plastic rotation", "floor displacement X and Y",
                         "story drift (from the floor displacements)"],
           "derived": ["hinge total rotation (moment / Ke + plastic rotation)",
                       "IMK hysteresis: the predicted total rotation through the hinge's installed IMK material"],
           "not_given": ["base shear", "member axial force", "member shear force", "joint shear",
                         "floor velocity and acceleration", "floor rotation about Z (torsion)"]}
    projects.write_json_new(run_folder / "run.json", run)
    emit("done", project=args.project, run=run_id, summary=run["summary"], warnings=len(warnings),
         seconds=run["seconds"])
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--design", required=True, help="the accepted (base) design")
    build.add_argument("--project")
    build.add_argument("--edits", help="JSON {tie: {field: value}}: all edits relative to the base design")
    build.add_argument("--parent", help="the project the edits were made from")
    build_new = sub.add_parser("build-new")
    build_new.add_argument("--spec", required=True, help="JSON: geometry, site, template design and full tie designs")
    build_new.add_argument("--parent", help="the project the typed building was edited from")
    predict = sub.add_parser("predict")
    predict.add_argument("--project", required=True)
    predict.add_argument("--record-x", required=True)
    predict.add_argument("--record-y", required=True)
    predict.add_argument("--scale", type=float, required=True)
    predict.add_argument("--scale-y", type=float)
    predict.add_argument("--threads", type=int)
    for p in (build, build_new, predict):
        p.add_argument("--checkpoint", type=Path, default=paths.DEFAULT_CHECKPOINT)
    args = parser.parse_args(argv)
    paths.quiet_process(getattr(args, "threads", None))
    try:
        return {"build": command_build, "build-new": command_build_new, "predict": command_predict}[args.command](args)
    except Exception as error:                          # reported to the interface, never swallowed
        emit("error", text=f"{type(error).__name__}: {error}", trace=traceback.format_exc(limit=6))
        return 2


if __name__ == "__main__":
    sys.exit(main())
