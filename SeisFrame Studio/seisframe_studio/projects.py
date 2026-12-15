"""Project folders: one building, its built design part and its prediction runs. Nothing in a project is replaced.

    projects/<project id>/project.json          what the project is (building, created, the build's summary)
    projects/<project id>/design/design.npz     the design part of the built building (Hinge_Sample format)
    projects/<project id>/design/design.json
    projects/<project id>/runs/<run id>/run.json         the motion, the model, timings, warnings, summary
    projects/<project id>/runs/<run id>/prediction.npz   moment ratio and plastic rotation (rows, springs), floor
                                                          drift (rows, floors, 2) as the model gives them
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import paths

SCHEMA = "seisframe_studio_project_v1"
RUN_SCHEMA = "seisframe_studio_run_v1"


def safe(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_") or "x"


def write_json_new(path, value):
    """Writes JSON to a NEW file through a temporary name; refuses an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refused: {path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=1), encoding="utf-8")
    partial.replace(path)
    return path


def new_project_id(design_id):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = f"{safe(design_id)}__{stamp}"
    for attempt in range(100):
        candidate = base + (f"_{attempt}" if attempt else "")
        if not (paths.PROJECTS / candidate).exists():
            return candidate
    raise FileExistsError("no free project name")


def new_run_id(record_x, scale):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{stamp}__{safe(record_x)}_x{float(scale):.3f}".replace(".", "p")


def project_folder(project_id):
    folder = (paths.PROJECTS / safe(project_id)).resolve()
    if folder.parent != paths.PROJECTS.resolve():
        raise ValueError(f"not a project name: {project_id!r}")
    return folder


def list_projects():
    out = []
    if not paths.PROJECTS.exists():
        return out
    for meta in sorted(paths.PROJECTS.glob("*/project.json")):
        try:
            value = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        value["built"] = (meta.parent / "design" / "design.npz").exists()
        value["runs"] = sorted(p.parent.name for p in (meta.parent / "runs").glob("*/run.json"))
        out.append(value)
    return sorted(out, key=lambda v: (v.get("created") or "", v["project_id"]))


def read_run(project_id, run_id):
    folder = project_folder(project_id) / "runs" / safe(run_id)
    return json.loads((folder / "run.json").read_text(encoding="utf-8")), folder
