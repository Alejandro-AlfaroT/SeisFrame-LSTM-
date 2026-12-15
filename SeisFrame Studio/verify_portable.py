"""Checks a portable copy of SeisFrame Studio (make_portable.py) end to end, on the computer it is on.

    python -X utf8 -B verify_portable.py            (from the copy's SeisFrame Studio folder)
    options: --no-typed   skip the typed building (the longest step)
             --keep       keep the projects the check made (removed by default)

Starts the program without a window on a free port, with a file-open recorder in every Python process it starts, and
through its own interface: builds the smallest training building, predicts it under one of its recorded cases (the
OpenSees comparison, or the reason it is missing), predicts it under a record of each record catalog, and builds a
typed building on the same grid from that building's sections. Then it stops the program and reports
  - FAIL for every file read below a ``from`` folder of the copy's path map (the computer the copy was made from),
  - every other file read outside the copy and the Python environment (for information),
  - the Python packages the program used, written to requirements_portable.txt beside the copy when that file does not
    exist yet (torch left out: it is installed on its own, see SETUP.md).
Refuses to run outside a portable copy (no path map in settings.json).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from seisframe_studio import paths                         # noqa: E402

RECORDER = r'''
import atexit, os, sys
_log = os.environ.get("SEISFRAME_VERIFY_LOG")
_seen = set()
def _hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            p = os.path.abspath(os.fsdecode(args[0]))
        except Exception:
            return
        if p not in _seen:
            _seen.add(p)
            with open(_log + ".opens", "a", encoding="utf-8") as f:
                f.write(p + "\n")
def _modules():
    with open(_log + ".modules", "a", encoding="utf-8") as f:
        f.write("\n".join(sorted({m.split(".")[0] for m in list(sys.modules)})) + "\n")
if _log:
    sys.addaudithook(_hook)
    atexit.register(_modules)
'''


def call(url, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if body is None else "POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def wait(base, job_id, limit=900):
    started = time.perf_counter()
    while time.perf_counter() - started < limit:
        job = call(f"{base}api/jobs/{job_id}")
        if job["status"] in ("done", "failed"):
            if job["status"] == "failed":
                raise RuntimeError(f"job {job['label']} failed: {job.get('error')}")
            return job["result"], round(time.perf_counter() - started, 1)
        time.sleep(1.0)
    raise TimeoutError(f"job {job_id} took longer than {limit} s")


def record_ids(catalog):
    manifest = Path(catalog) / "metadata" / "record_manifest.csv"
    if not manifest.exists():
        return set()
    with open(manifest, newline="", encoding="utf-8") as stream:
        return {row["record_id"] for row in csv.DictReader(stream)}


def outside(path, roots):
    low = path.replace("\\", "/").lower()
    return not any(low == r or low.startswith(r + "/") for r in roots)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--no-typed", action="store_true")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    if not paths.PATH_MAP:
        raise SystemExit("refused: settings.json has no path_map, so this is not a portable copy")
    import re
    page = (paths.WEB / "index.html").read_text(encoding="utf-8")
    online = re.findall(r'(?:src|href)="(https?://[^"]+)"', page)
    missing = [s for s in re.findall(r'<script src="([^"]+)"', page) if not s.startswith("http") and not (paths.WEB / s).exists()]
    if online or missing:
        raise SystemExit(f"FAIL: the page loads {online} from the internet and misses the local files {missing}")
    work = Path(tempfile.mkdtemp(prefix="seisframe_verify_"))
    (work / "sitecustomize.py").write_text(RECORDER, encoding="utf-8")
    log = work / "files"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(work), os.environ.get("PYTHONPATH", "")]).strip(os.pathsep),
               SEISFRAME_VERIFY_LOG=str(log), KMP_DUPLICATE_LIB_OK="TRUE", CUDA_VISIBLE_DEVICES="-1",
               PYTHONIOENCODING="utf-8")
    server = subprocess.Popen([sys.executable, "-X", "utf8", "-B", "studio.py", "--no-window", "--port", "8870"],
                              cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace")
    steps, made, base = [], [], None
    try:
        for line in server.stdout:
            print("  [program]", line.rstrip(), flush=True)
            if "SeisFrame Studio at " in line:
                base = line.split("SeisFrame Studio at ", 1)[1].split()[0]
                break
        if base is None:
            raise RuntimeError("the program did not start")
        threading.Thread(target=lambda: [print("  [program]", ln.rstrip(), flush=True) for ln in server.stdout],
                         daemon=True).start()
        status = call(base + "api/status")
        steps.append(f"started: model {status['run']}/{status['file']}, buildings {status['buildings']}")
        rows = call(base + "api/buildings")
        train = [r for r in rows if r["split"] == "train"]
        row = min(train, key=lambda r: (r["springs"], r["design_id"]))
        result, seconds = wait(base, call(base + "api/build", {"design_id": row["design_id"]})["job"])
        project = result["project"]
        made.append(project)
        steps.append(f"built {row['design_id']} ({row['stories']} stories, {row['springs']} springs) in {seconds} s")
        cases = call(f"{base}api/project/{project}/recorded")["cases"]
        case = min(cases, key=lambda c: c["rows"])
        result, seconds = wait(base, call(base + "api/predict", {
            "project_id": project, "record_x": case["record_x"], "record_y": case["record_y"],
            "scale": case["scale_x"], "scale_y": case["scale_y"]})["job"])
        run = call(f"{base}api/project/{project}/run/{result['run']}", timeout=300)
        compared = run.get("opensees_reason") is None
        steps.append(f"predicted the recorded case {case['run_id']} ({case['event']}) in {seconds} s; OpenSees "
                     + ("comparison shown" if compared else f"comparison not shown: {run['opensees_reason']}"))
        hinge = call(f"{base}api/project/{project}/run/{result['run']}/hinge/0", timeout=300)
        steps.append(f"hinge 0 detail read ({len(hinge)} parts)")
        motions = call(base + "api/motions")
        earlier = set()
        for i, catalog in enumerate(paths.MOTION_CATALOGS, start=1):
            only = record_ids(catalog) - earlier
            earlier |= only
            pick = next((m for m in motions if m["record_x"] in only), None)
            if pick is None:
                steps.append(f"record catalog {i}: no motion found only there")
                continue
            result, seconds = wait(base, call(base + "api/predict", {
                "project_id": project, "record_x": pick["record_x"], "record_y": pick["record_y"], "scale": 1.0})["job"])
            call(f"{base}api/project/{project}/run/{result['run']}", timeout=300)
            steps.append(f"record catalog {i}: predicted {pick['record_x']} ({pick['event']}) in {seconds} s")
        if not args.no_typed:
            sds = {0.40: "sdc_c", 0.75: "sdc_d_low", 1.00: "sdc_d_high", 1.25: "sdc_e", 1.50: "sdc_e_near"}
            site = sds[min(sds, key=lambda s: abs(s - row["sds"]))]
            query = {k: row[k] for k in ("bays_x", "bays_y", "stories", "story_height_ft", "bay_x_ft", "bay_y_ft")}
            near = call(base + "api/nearest?" + urllib.parse.urlencode({**query, "site": site}))
            ties = {t["tie"]: t["design"] for t in near["ties"]}
            result, seconds = wait(base, call(base + "api/new", {"spec": near["spec"], "template": near["template"],
                                                                "ties": ties})["job"], limit=1800)
            made.append(result["project"])
            steps.append(f"built a typed {query['bays_x']}x{query['bays_y']} bay, {query['stories']} story building "
                         f"from {near['template']} in {seconds} s")
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
        time.sleep(1.0)
    copy_root = paths.ROOT.resolve()
    keep = [str(copy_root), sys.prefix, sys.base_prefix, tempfile.gettempdir(), str(work)]
    keep = [k.replace("\\", "/").rstrip("/").lower() for k in keep]
    origins = [old.replace("\\", "/").rstrip("/").lower() for old, _new in paths.PATH_MAP]
    opened = sorted(set((log.with_name(log.name + ".opens")).read_text(encoding="utf-8").splitlines())) \
        if log.with_name(log.name + ".opens").exists() else []
    fails = [p for p in opened if not outside(p, origins)]
    other = [p for p in opened if outside(p, keep) and outside(p, origins)]
    modules = set((log.with_name(log.name + ".modules")).read_text(encoding="utf-8").split()) \
        if log.with_name(log.name + ".modules").exists() else set()
    from importlib import metadata
    owners = metadata.packages_distributions()
    modules |= {"imageio_ffmpeg"}            # the server's video saving (not exercised here)
    dists = sorted({d for m in modules for d in owners.get(m, [])}, key=str.lower)
    lines, local_builds = [], []
    for d in dists:
        if d.lower() == "torch" or d.lower().startswith("nvidia"):
            continue
        try:
            version = metadata.version(d)
        except metadata.PackageNotFoundError:
            continue
        # a build for this computer's PyTorch and CUDA (pyg_lib, torch_scatter, torch_sparse: optional speed-ups that
        # torch_geometric uses only when present) or a conda-only package (mkl-service) cannot come from PyPI as named
        if "+" in version or d.lower() == "mkl-service":
            local_builds.append(f"# {d}=={version}")
        else:
            lines.append(f"{d}=={version}")
    requirements = copy_root / "requirements_portable.txt"
    existed = requirements.exists()
    if not existed:
        requirements.write_text("# measured by verify_portable.py; torch is installed on its own (SETUP.md)\n"
                                + "\n".join(lines) + "\n"
                                + "# also loaded on the computer the copy was made from, not needed elsewhere (builds for "
                                  "its PyTorch and CUDA, or conda-only):\n" + "\n".join(local_builds) + "\n",
                                encoding="utf-8")
    if not args.keep:
        for project in made:
            folder = paths.PROJECTS / project
            if folder.is_dir() and folder.resolve().parent == paths.PROJECTS.resolve():
                shutil.rmtree(folder)
    shutil.rmtree(work, ignore_errors=True)
    print("\n".join(steps))
    print(f"files opened: {len(opened)}; below the path map's origins (the source computer): {len(fails)}; "
          f"elsewhere outside the copy and Python: {len(other)}")
    for p in fails[:20]:
        print("  FAIL", p)
    for p in other[:20]:
        print("  info", p)
    print(f"packages used: {len(dists)} ({', '.join(dists)}); requirements {'kept as it was' if existed else 'written'} -> {requirements}")
    print("RESULT:", "FAIL" if fails else "PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
