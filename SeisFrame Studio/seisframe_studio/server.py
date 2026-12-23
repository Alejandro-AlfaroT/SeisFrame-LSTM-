"""The local server of SeisFrame Studio: serves the page and a small JSON interface on 127.0.0.1 only.

Builds and predictions run as worker processes (worker.py), one at a time, in the order they were asked for, so the
machine is never asked for more than one OpenSeesPy build or one prediction at once. The server itself holds no
model: it reads the catalogs, the projects and the saved predictions, and replays one hinge through its IMK material
when the page asks for that hinge. When a prediction reproduces a recorded run of a training, validation or test building,
the stored OpenSees response history is read from the sample folder (recorded.py) and given beside it.
"""

from __future__ import annotations

import functools
import http.server
import json
import queue
import subprocess
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import __version__, buildings, catalog, paths, projects, ranges, recorded, results, sections
from .buildings import model_geometry

paths.use_surrogate()
from rc_hybrid_surrogate import hinge_sample as hs        # noqa: E402


class State:
    def __init__(self, checkpoint):
        from .surrogate import load_inventory_of
        self.checkpoint = Path(checkpoint)
        self.inventory = load_inventory_of(self.checkpoint)
        catalog.build(self.inventory, log=lambda text: print(f"[catalog] {text}", flush=True))
        self.catalog = catalog.load(self.inventory)
        self.jobs, self.order = {}, queue.Queue()
        self.designs, self.predictions = OrderedDict(), OrderedDict()
        self.recorded_runs, self.recorded_lock = OrderedDict(), threading.Lock()
        self.record_rows, self.rows_lock = OrderedDict(), threading.Lock()
        self.videos = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._run_jobs, name="studio-jobs", daemon=True).start()

    # ---- jobs ------------------------------------------------------------------------------------------------------
    def submit(self, kind, arguments, label):
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "kind": kind, "label": label, "status": "queued", "events": [], "log": [], "result": None,
               "submitted": time.strftime("%H:%M:%S"), "arguments": arguments}
        self.jobs[job_id] = job
        self.order.put(job_id)
        return job

    def _run_jobs(self):
        while True:
            job = self.jobs[self.order.get()]
            job["status"], started = "running", time.perf_counter()
            command = [paths.PYTHON, "-X", "utf8", "-B", "-m", "seisframe_studio.worker", job["kind"],
                       *job["arguments"], "--checkpoint", str(self.checkpoint)]
            try:
                process = subprocess.Popen(command, cwd=str(paths.STUDIO), env=paths.child_environment(),
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                           errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                for line in process.stdout:
                    line = line.rstrip()
                    event = None
                    if line.startswith("{"):
                        try:
                            event = json.loads(line)
                        except ValueError:
                            event = None
                    if event is None:
                        job["log"].append(line)
                        continue
                    job["events"].append(event)
                    if event["event"] == "done":
                        job["result"] = event
                    elif event["event"] == "error":
                        job["error"] = event.get("text")
                code = process.wait()
                job["status"] = "done" if code == 0 and job["result"] else "failed"
                if job["status"] == "failed" and not job.get("error"):
                    job["error"] = f"worker exit code {code}: " + " | ".join(job["log"][-5:])
            except Exception as error:                   # reported to the page
                job["status"], job["error"] = "failed", f"{type(error).__name__}: {error}"
            job["seconds"] = round(time.perf_counter() - started, 1)

    # ---- projects --------------------------------------------------------------------------------------------------
    def design(self, project_id):
        folder = projects.project_folder(project_id) / "design"
        key = str(folder)
        if key not in self.designs:
            self.designs[key] = hs.load_design(folder)
            while len(self.designs) > 4:
                self.designs.popitem(last=False)
        return self.designs[key]

    def prediction(self, project_id, run_id):
        _meta, folder = projects.read_run(project_id, run_id)
        key = str(folder)
        if key not in self.predictions:
            with np.load(folder / "prediction.npz") as z:
                self.predictions[key] = {k: z[k] for k in z.files}
            while len(self.predictions) > 2:
                self.predictions.popitem(last=False)
        return self.predictions[key]

    def recorded(self, project_id, run_id):
        """(Recorded or None, reason or None) for a prediction: the stored OpenSees run it reproduces (recorded.find).
        At most two are held in memory."""
        meta, folder = projects.read_run(project_id, run_id)
        key = str(folder)
        with self.recorded_lock:
            if key not in self.recorded_runs:
                project_meta = json.loads((projects.project_folder(project_id) / "project.json").read_text(encoding="utf-8"))
                self.recorded_runs[key] = recorded.find(self.inventory, project_meta, meta, self.prediction(project_id, run_id),
                                                        self.design(project_id))
                while len(self.recorded_runs) > 2:
                    self.recorded_runs.popitem(last=False)
            return self.recorded_runs[key]

    def recorded_cases(self, project_id):
        """The recorded OpenSees runs of a project's building (record pair and exact scales), or the reason it has none."""
        meta = json.loads((projects.project_folder(project_id) / "project.json").read_text(encoding="utf-8"))
        design_id, reason = recorded.base_design_of(meta)
        if design_id is None or design_id not in self.inventory.allowed:
            return {"design_id": design_id, "cases": [], "reason": reason or "not a training, validation or test building"}
        return {"design_id": design_id, "cases": recorded.cases(self.inventory, design_id), "reason": None}

    def project(self, project_id):
        folder = projects.project_folder(project_id)
        meta = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        out = {"project": meta, "built": (folder / "design" / "design.npz").exists(), "runs": []}
        if (folder / "build.json").exists():
            out["build"] = json.loads((folder / "build.json").read_text(encoding="utf-8"))
        if out["built"]:
            design = self.design(project_id)
            out["model"] = model_geometry(design)
            out["warnings"] = ranges.check_building(design, self.catalog["ranges"], None)
            out["ties"] = self.ties(project_id)
        for run_json in sorted((folder / "runs").glob("*/run.json")):
            run = json.loads(run_json.read_text(encoding="utf-8"))
            out["runs"].append({k: run[k] for k in ("run_id", "created", "motion", "summary", "warnings", "rows", "seconds")})
        return out

    def ties(self, project_id):
        """The design ties of a built project: its own ties.json, else (projects built before milestone 2) the
        library description of its accepted design."""
        folder = projects.project_folder(project_id)
        path = folder / "design" / "ties.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        meta = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        return buildings.library_tie_rows(meta.get("base_design_id") or meta["design_id"])

    def section_layouts(self, project_id):
        """The cross sections of a built project, laid out for drawing (sections.py). The beam bar rows are those its
        build wrote down, else those in the saved record of its accepted design; an edited or typed building built
        before the rows were written has none, and its beams are drawn by the rule."""
        folder = projects.project_folder(project_id)
        meta = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        saved, reason = None, None
        if (folder / "design" / sections.FILE).exists():
            saved = json.loads((folder / "design" / sections.FILE).read_text(encoding="utf-8"))
        if saved is None or saved["rows"] is None:
            if meta.get("spec"):
                built = json.loads((folder / "build.json").read_text(encoding="utf-8")) if (folder / "build.json").exists() else {}
                saved = {"slab_in": (built.get("slab") or {}).get("thickness_in"), "rows": None}
            else:
                saved = self.saved_rows(meta.get("base_design_id") or meta["design_id"])
            if meta.get("spec") or meta.get("edits"):       # the record's rows are not those of the edited sections
                saved, reason = {**saved, "rows": None}, "built before the bar rows were saved with a project"
        return sections.of_building(self.design(project_id), self.ties(project_id), saved["rows"], saved["slab_in"], reason)

    def saved_rows(self, design_id):
        """Slab and bar rows from the saved record of an accepted design; the last few are held in memory."""
        with self.rows_lock:
            if design_id not in self.record_rows:
                self.record_rows[design_id] = sections.read_record(buildings.record_path(design_id))
                while len(self.record_rows) > 16:
                    self.record_rows.popitem(last=False)
            return self.record_rows[design_id]

    def nearest(self, query):
        """A typed geometry and site: the training building its sections start from, with that building's ties, and the
        warnings of the geometry and site against the training buildings."""
        spec = buildings.check_spec(query)
        template = buildings.nearest_design(spec, self.catalog["buildings"]["rows"])
        row = next(r for r in self.catalog["buildings"]["rows"] if r["design_id"] == template)
        sds, sd1 = {label: (s, d) for label, s, d in buildings.SITES}[spec["site"]]
        return {"spec": spec, "template": template,
                "template_row": {k: row[k] for k in ("design_id", "bays_x", "bays_y", "stories", "story_height_ft", "bay_x_ft",
                                                     "bay_y_ft", "sds", "sd1", "springs")},
                "ties": buildings.library_tie_rows(template), "warnings": ranges.check_spec(spec, self.catalog["ranges"], sds, sd1),
                "sites": [{"label": label, "sds": s, "sd1": d} for label, s, d in buildings.SITES]}

    def new_building(self, body, parent=None):
        spec = buildings.check_spec(body["spec"])
        template = str(body["template"])
        self.inventory.require_allowed(template)
        rows = buildings.library_tie_rows(template)
        if [r["stories"] for r in rows] and max(max(r["stories"]) for r in rows) != spec["stories"]:
            raise ValueError("the template design has another number of stories; ask for the nearest design again")
        ties = buildings.typed_ties(body["ties"], rows)
        payload = json.dumps({**spec, "template": template, "ties": ties})
        return self.submit("build-new", ["--spec", payload] + (["--parent", parent] if parent else []),
                           f"build typed {spec['bays_x']}x{spec['bays_y']} bays, {spec['stories']} stories")

    def edit(self, project_id, edits):
        """Starts the build of a new project: the project's base design with the project's own edits and ``edits``
        (relative to the project's current ties) together. A typed building is built again with its ties edited."""
        folder = projects.project_folder(project_id)
        meta = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        if meta.get("spec"):
            current = buildings.normalise_edits(edits, self.ties(project_id))
            if not current:
                raise ValueError("nothing was changed")
            ties = {tie: dict(design) for tie, design in meta["spec"]["ties"].items()}
            for tie, fields in current.items():
                ties[tie].update(fields)
            spec = {k: meta["spec"][k] for k in buildings.SPEC_GEOMETRY + ("site",)}
            return self.new_building({"spec": spec, "template": meta["spec"]["template"], "ties": ties}, parent=project_id)
        base = meta.get("base_design_id") or meta["design_id"]
        self.inventory.require_allowed(base)
        current = buildings.normalise_edits(edits, self.ties(project_id))
        if not current:
            raise ValueError("nothing was changed")
        merged = {tie: dict(fields) for tie, fields in (meta.get("edits") or {}).items()}
        for tie, fields in current.items():
            merged.setdefault(tie, {}).update(fields)
        cumulative = buildings.normalise_edits(merged, buildings.library_tie_rows(base))
        if not cumulative:
            raise ValueError("these edits give back the accepted design itself; open it instead")
        return self.submit("build", ["--design", base, "--edits", json.dumps(cumulative), "--parent", project_id],
                           f"rebuild {base} with {sum(len(f) for f in cumulative.values())} edited values")

    def references(self, project_id, run_meta):
        """Runs of the same base building (original or other edits) under the same motion and scales: their summary
        and peak story drift, for comparison with this run. The project's parent comes first."""
        meta = json.loads((projects.project_folder(project_id) / "project.json").read_text(encoding="utf-8"))
        root = lambda m: m.get("root") or m.get("base_design_id") or m["design_id"]   # noqa: E731
        base = root(meta)
        motion = run_meta["motion"]
        key = (motion["record_x"], motion["record_y"], round(float(motion["scale_x"]), 6), round(float(motion["scale_y"]), 6))
        found = []
        for other in projects.list_projects():
            if other["project_id"] == project_id or root(other) != base:
                continue
            for run_id in other["runs"]:
                try:
                    run, folder = projects.read_run(other["project_id"], run_id)
                except (OSError, ValueError):
                    continue
                m = run["motion"]
                if (m["record_x"], m["record_y"], round(float(m["scale_x"]), 6), round(float(m["scale_y"]), 6)) != key:
                    continue
                with np.load(folder / "prediction.npz") as z:
                    drift = z["floor_drift"]
                elevation = np.asarray(self.design(other["project_id"]).arrays["floor_elevation_in"], dtype=float)
                story = results.story_drift_percent(results.floor_displacement_in(drift, elevation), elevation)
                found.append({"project_id": other["project_id"], "run_id": run_id, "edited": bool(other.get("edits")),
                              "edits": other.get("edits") or {}, "parent": other["project_id"] == meta.get("parent"),
                              "summary": run["summary"], "peak_x": np.abs(story[..., 0]).max(axis=0).round(4).tolist(),
                              "peak_y": np.abs(story[..., 1]).max(axis=0).round(4).tolist()})
                break
        return sorted(found, key=lambda r: (not r["parent"], r["edited"]))[:3]

    def save_video(self, project_id, run_id, data):
        """Saves a recording the user chose to keep: one MP4 (H.264) in the run's folder, a new file that never
        replaces one. The browser's WebM is written beside it only for the conversion and removed once the MP4 exists;
        if the conversion fails, the WebM is kept instead and the page says so. Nothing is saved unless the page asks."""
        _meta, folder = projects.read_run(project_id, run_id)
        if len(data) < 1000:
            raise ValueError("the recording is empty")
        stamp = time.strftime("%Y%m%d_%H%M%S")
        mp4 = folder / f"simulation_{stamp}.mp4"
        source = folder / f"simulation_{stamp}.webm.converting"
        if mp4.exists() or source.exists() or source.with_suffix("").exists():
            raise FileExistsError(f"refused: a recording named {mp4.stem} exists")
        source.write_bytes(data)
        status = {"mp4": mp4.name, "folder": str(folder), "mp4_status": "converting", "kept": None}
        self.videos[str(mp4)] = status

        def convert():
            try:
                import imageio_ffmpeg
                command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-n", "-f", "webm",
                           "-i", str(source), "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-movflags", "+faststart", "-threads", "2", str(mp4)]
                done = subprocess.run(command, capture_output=True, text=True,
                                      creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
                                      | getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if done.returncode == 0 and mp4.exists():
                    source.unlink()                     # the browser's WebM was only the input of the conversion
                    status.update(mp4_status="done", kept=mp4.name, size_mb=round(mp4.stat().st_size / 1e6, 1))
                else:
                    raise RuntimeError(done.stderr[-400:])
            except Exception as error:                   # the WebM is kept and the page says so
                webm = source.with_suffix("")
                source.replace(webm)
                status.update(mp4_status=f"failed ({type(error).__name__}: {error}); the WebM was kept", kept=webm.name,
                              size_mb=round(webm.stat().st_size / 1e6, 1))
        threading.Thread(target=convert, name="studio-video", daemon=True).start()
        return status

    def video_status(self, project_id, run_id, name):
        _meta, folder = projects.read_run(project_id, run_id)
        return self.videos.get(str(folder / name)) or {"mp4": name, "mp4_status": "done" if (folder / name).exists() else "unknown"}

    def run_file(self, project_id, run_id, name):
        """A recording of the run (simulation_*.mp4 or .webm), by name, from the run's own folder only."""
        _meta, folder = projects.read_run(project_id, run_id)
        if not (name.startswith("simulation_") and name.endswith((".mp4", ".webm"))) or "/" in name or "\\" in name:
            raise ValueError("not a recording of this run")
        return folder / name

    def run(self, project_id, run_id):
        meta, _folder = projects.read_run(project_id, run_id)
        prediction = self.prediction(project_id, run_id)
        prediction = {**prediction, "dt_sec": float(prediction.get("dt_sec", meta["motion"]["dt_sec"]))}
        found, reason = self.recorded(project_id, run_id)
        return {"run": meta, "scene": results.scene(self.design(project_id), prediction, found),
                "references": self.references(project_id, meta), "opensees_reason": reason}

    def hinge(self, project_id, run_id, spring):
        found, _reason = self.recorded(project_id, run_id)
        return results.hinge_detail(self.design(project_id), self.prediction(project_id, run_id), spring, found)

    def motion_preview(self, record_x, record_y, scale_x, scale_y):
        from . import previews
        return previews.motion_preview(record_x, record_y, scale_x, scale_y, self.catalog["ranges"])

    def status(self):
        return {"version": __version__, "checkpoint": str(self.checkpoint), "run": self.checkpoint.parent.name,
                "file": self.checkpoint.name, "inventory": self.inventory.path.name,
                "inventory_sha256": self.inventory.sha256,
                "buildings": {"train": len(self.inventory.train_designs), "validation": len(self.inventory.validation_designs),
                              "test": len(self.inventory.test_designs)},
                "test_inventory": self.inventory.test_path.name if self.inventory.test_path else None,
                "test_inventory_sha256": self.inventory.test_sha256,
                "threads": paths.S["threads"], "ranges_basis": self.catalog["ranges"]["basis"],
                "queue": [{k: j[k] for k in ("id", "kind", "label", "status")} for j in self.jobs.values()
                          if j["status"] in ("queued", "running")]}


def make_handler(state):
    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                          ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                          ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8"}

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(paths.WEB), **kwargs)

        def log_message(self, format, *args):
            if len(args) > 1 and str(args[1]).startswith(("4", "5")):
                super().log_message(format, *args)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _json(self, value, code=200):
            body = json.dumps(value, separators=(",", ":"), allow_nan=False, default=_plain).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _fail(self, error, code=400):
            self._json({"error": f"{type(error).__name__}: {error}"}, code)

        def do_GET(self):
            url = urlparse(self.path)
            if not url.path.startswith("/api/"):
                return super().do_GET()
            part = [p for p in url.path.split("/") if p][1:]
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if part == ["status"]:
                    return self._json(state.status())
                if part == ["buildings"]:
                    return self._json([{k: v for k, v in row.items() if k not in ("sample_folder", "record_sha256")}
                                       for row in state.catalog["buildings"]["rows"]])
                if part == ["motions"]:
                    return self._json(state.catalog["motions"]["rows"])
                if part == ["ranges"]:
                    return self._json(state.catalog["ranges"])
                if part == ["projects"]:
                    return self._json(projects.list_projects())
                if len(part) == 2 and part[0] == "project":
                    return self._json(state.project(part[1]))
                if len(part) == 3 and part[0] == "project" and part[2] == "sections":
                    return self._json(state.section_layouts(part[1]))
                if len(part) == 3 and part[0] == "project" and part[2] == "recorded":
                    return self._json(state.recorded_cases(part[1]))
                if len(part) == 4 and part[0] == "project" and part[2] == "run":
                    return self._json(state.run(part[1], part[3]))
                if len(part) == 6 and part[0] == "project" and part[2] == "run" and part[4] == "hinge":
                    return self._json(state.hinge(part[1], part[3], int(part[5])))
                if len(part) == 6 and part[0] == "project" and part[2] == "run" and part[4] == "video":
                    return self._json(state.video_status(part[1], part[3], part[5]))
                if len(part) == 6 and part[0] == "project" and part[2] == "run" and part[4] == "file":
                    path = state.run_file(part[1], part[3], part[5])
                    body = path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4" if path.suffix == ".mp4" else "video/webm")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return None
                if part == ["nearest"]:
                    return self._json(state.nearest(query))
                if part == ["motion"]:
                    return self._json(state.motion_preview(query["record_x"], query["record_y"], float(query["scale"]),
                                                           float(query.get("scale_y") or query["scale"])))
                if len(part) == 2 and part[0] == "jobs":
                    job = state.jobs.get(part[1])
                    if job is None:
                        return self._json({"error": "no such job"}, 404)
                    return self._json({k: v for k, v in job.items() if k != "arguments"})
                return self._json({"error": f"unknown request {url.path}"}, 404)
            except (FileNotFoundError, KeyError) as error:
                return self._fail(error, 404)
            except Exception as error:
                traceback.print_exc()
                return self._fail(error, 500)

        def do_POST(self):
            url = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            part = [p for p in url.path.split("/") if p][1:]
            try:
                if len(part) == 5 and part[0] == "project" and part[2] == "run" and part[4] == "video":
                    if length > 2_000_000_000:
                        raise ValueError("the recording is larger than 2 GB")
                    return self._json(state.save_video(part[1], part[3], self.rfile.read(length)))
                body = json.loads(self.rfile.read(length) or b"{}")
                if url.path == "/api/build":
                    design_id = str(body["design_id"])
                    state.inventory.require_allowed(design_id)
                    job = state.submit("build", ["--design", design_id], f"build {design_id}")
                    return self._json({"job": job["id"]})
                if url.path == "/api/new":
                    job = state.new_building(body)
                    return self._json({"job": job["id"]})
                if url.path == "/api/section":
                    return self._json(sections.typed(body))
                if url.path == "/api/edit":
                    job = state.edit(projects.safe(body["project_id"]), body.get("edits") or {})
                    return self._json({"job": job["id"]})
                if url.path == "/api/predict":
                    project_id = projects.safe(body["project_id"])
                    projects.project_folder(project_id)
                    scale = float(body["scale"])
                    scale_y = float(body.get("scale_y") or scale)
                    if not (0.0 < scale <= 50.0 and 0.0 < scale_y <= 50.0):
                        raise ValueError("scale factors must lie between 0 and 50")
                    known = {(m["record_x"], m["record_y"]) for m in state.catalog["motions"]["rows"]}
                    if (body["record_x"], body["record_y"]) not in known:
                        raise ValueError("this record pair is not one of the motions of the model's training, validation or test runs")
                    job = state.submit("predict", ["--project", project_id, "--record-x", body["record_x"],
                                                   "--record-y", body["record_y"], "--scale", repr(scale),
                                                   "--scale-y", repr(scale_y)],
                                       f"predict {body['record_x']} x {scale:g}")
                    return self._json({"job": job["id"]})
                return self._json({"error": f"unknown request {url.path}"}, 404)
            except Exception as error:
                return self._fail(error, 400)

    return Handler


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON")


def free_port(start):
    import socket
    for port in range(int(start), int(start) + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit(f"no free port between {start} and {int(start) + 49}")


def serve(checkpoint=None, port=None):
    state = State(checkpoint or paths.DEFAULT_CHECKPOINT)
    port = free_port(port or paths.S["port"])
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    return server, state, f"http://127.0.0.1:{port}/"
