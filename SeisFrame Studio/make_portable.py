"""Makes a portable copy of SeisFrame Studio: the program, the code it runs, the model and the part of the dataset it
reads, in one folder that can be copied to another computer (any drive, any folder name).

    & "$env:USERPROFILE\\anaconda3\\envs\\OpPy\\python.exe" -X utf8 -B make_portable.py --out <new folder>
    options: --with-opensees  also the stored OpenSees response histories (about 83 GB more; without them every
                              prediction works and the OpenSees comparison says the history is not on the computer)
             --with-projects  also this computer's SeisFrame Studio projects
             --dry-run        list what would be copied and its size, copy nothing

What goes in (layout below the new folder):
    SeisFrame Studio\\                  the program, its catalog, a settings.json with the path map (paths.local)
    RC Structure\\, RC Hybrid Surrogate Model\\   the code the program imports (not their outputs folders)
    research\\...                       the checkpoint and its config.json, its inventory, the test inventory files
    data\\...                           per building: design.json, design.npz and the run .json files of its samples
                                       (and the run .npz files with --with-opensees); per building its saved design
                                       record folder from the design library, and the library's packages; record
                                       catalogs that are not inside RC Structure
    Start SeisFrame.cmd, SETUP.md, environment_OpPy.yml, PORTABLE_MANIFEST.json

The inventories are copied byte for byte (their SHA-256 is the checkpoint's); the paths they record are moved by the
path map in the copy's settings.json. Everything is only read here; the new folder must not exist or must be empty.
Runs at below-normal priority.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from seisframe_studio import buildings, paths              # noqa: E402

SKIP_NAMES = {"__pycache__", ".pytest_cache", ".matplotlib"}
CODE_TREES = {"RC Structure": {"outputs"}, "RC Hybrid Surrogate Model": {"outputs"}}
STUDIO_PARTS = ("seisframe_studio", "web", "tests", "catalog", "studio.py", "make_portable.py", "verify_portable.py",
                "README.md", ".gitignore")
TEST_FILES = ("OPENED.json", "near_collapse_removed.json")


def under(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def tree(src, dst_rel, skip=()):
    """(source, destination relative path) of every file below ``src``, without caches and the ``skip`` folders of
    its top level."""
    src = Path(src)
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if path.is_dir() or SKIP_NAMES & set(rel.parts) or (rel.parts and rel.parts[0] in skip):
            continue
        yield path, Path(dst_rel) / rel


def plan(with_opensees, with_projects):
    """Every file to copy as {destination relative path: source}, by group, and the path map of the copy."""
    groups = {}

    def add(group, src, dst):
        groups.setdefault(group, {})[Path(dst)] = Path(src)

    root = paths.ROOT
    # the program and the code it imports
    for part in STUDIO_PARTS:
        src = paths.STUDIO / part
        if src.is_dir():
            for s, d in tree(src, Path(paths.STUDIO.name) / part):
                add("program", s, d)
        elif src.exists():
            add("program", src, Path(paths.STUDIO.name) / part)
    if with_projects:
        for s, d in tree(paths.PROJECTS, Path(paths.STUDIO.name) / "projects"):
            add("projects", s, d)
    for name, skip in CODE_TREES.items():
        for s, d in tree(root / name, name, skip):
            add("code", s, d)
    # the model: checkpoint, config.json, inventory, test inventory
    checkpoint = paths.DEFAULT_CHECKPOINT
    for path in (checkpoint, checkpoint.with_name("config.json"), paths.TEST_INVENTORY,
                 *(paths.TEST_INVENTORY.with_name(n) for n in TEST_FILES)):
        if not under(path, root):
            raise SystemExit(f"refused: {path} is not inside {root}; the copy keeps the model files at their place "
                             "below that folder")
        if path.exists():
            add("model", path, path.resolve().relative_to(root.resolve()))
    config = json.loads(checkpoint.with_name("config.json").read_text(encoding="utf-8"))
    recorded_inventory = str(config["inventory"])
    inventory_path = paths.local(recorded_inventory)
    rules = []
    if under(inventory_path, root):
        add("model", inventory_path, inventory_path.resolve().relative_to(root.resolve()))
        rules.append((str(Path(recorded_inventory).parents[len(inventory_path.resolve().relative_to(root.resolve()).parts) - 1]), "."))
    else:
        add("model", inventory_path, Path("inventory") / inventory_path.name)
        rules.append((str(Path(recorded_inventory).parent), "inventory"))
    raw = json.loads(inventory_path.read_bytes())
    test_raw = json.loads(paths.TEST_INVENTORY.read_bytes()) if paths.TEST_INVENTORY.exists() else {"samples": []}
    samples = list(raw["samples"]) + list(test_raw["samples"])
    # the samples: one data root for every recorded sample folder
    recorded = [str(e["design_folder"]) for e in samples]
    data_root = os.path.commonpath([str(Path(p)) for p in recorded])
    rules.append((data_root, "data"))
    allowed = set(raw["train_designs"]) | set(raw["validation_designs"]) | {e["design_id"] for e in test_raw["samples"]}
    seen = set()
    for entry in samples:
        source = paths.local(entry["design_folder"])
        dst = Path("data") / Path(entry["design_folder"]).relative_to(data_root)
        if source not in seen:
            seen.add(source)
            for name in ("design.json", "design.npz"):
                add("samples", source / name, dst / name)
        add("samples", source / "runs" / f"{entry['run_id']}.json", dst / "runs" / f"{entry['run_id']}.json")
        if with_opensees:
            add("opensees", source / "runs" / f"{entry['run_id']}.npz", dst / "runs" / f"{entry['run_id']}.npz")
    # the design library: each allowed building's record folder, the packages, the index files
    library = paths.DESIGN_LIBRARY
    library_root = library.parent
    if under(library_root, data_root):
        library_dst = Path("data") / library_root.resolve().relative_to(Path(data_root).resolve())
    else:
        library_dst = Path("data") / "design_library"
        rules.append((str(library_root), str(library_dst)))
    for design_id in sorted(allowed):
        folder = buildings.record_path(design_id).parent
        for s, d in tree(folder, library_dst / folder.relative_to(library_root)):
            add("library", s, d)
    for s, d in tree(library_root / "packages", library_dst / "packages"):
        add("library", s, d)
    for path in library_root.iterdir():
        if path.is_file():
            add("library", path, library_dst / path.name)
    # record catalogs outside the code folders
    for i, catalog in enumerate(paths.MOTION_CATALOGS, start=1):
        if under(catalog, root):
            continue
        dst = Path("data") / f"record_catalog_{i}"
        rules.append((str(catalog), str(dst)))
        for s, d in tree(catalog, dst):
            add("motions", s, d)
    return groups, rules, {"samples": len(samples), "buildings": len(allowed), "sample_folders": len(seen)}


LAUNCHER = r"""@echo off
rem Starts SeisFrame Studio from this folder with the OpPy Python environment (see SETUP.md).
cd /d "%~dp0SeisFrame Studio"
set "PY=%USERPROFILE%\anaconda3\envs\OpPy\python.exe"
if not exist "%PY%" set "PY=%USERPROFILE%\miniconda3\envs\OpPy\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\anaconda3\envs\OpPy\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -X utf8 -B studio.py %*
pause
"""

SETUP = """**SeisFrame Studio, portable copy**

Made {made} from {source} by make_portable.py. {summary}

**On the other computer**

1. Copy this whole folder anywhere (any drive, any folder name). Keep its inside as it is.
2. Python: the program needs the OpPy environment (Python 3.12 with PyTorch, NumPy, OpenSeesPy and the packages
   listed in requirements_portable.txt, which verify_portable.py measured on this computer). With Anaconda:

```powershell
conda create -n OpPy python=3.12 -y
```

```powershell
& "$env:USERPROFILE\\anaconda3\\envs\\OpPy\\python.exe" -m pip install torch=={torch} --index-url https://download.pytorch.org/whl/cpu
```

```powershell
& "$env:USERPROFILE\\anaconda3\\envs\\OpPy\\python.exe" -m pip install -r requirements_portable.txt
```

   The program runs the model on the processor, so the CPU build of PyTorch is enough. environment_OpPy.yml is the
   full list of this computer's environment, for reference.
3. Start: double-click Start SeisFrame.cmd (it looks for the OpPy Python under anaconda3 or miniconda3, else uses
   `python`). The program opens in a Microsoft Edge window. It needs no internet access: three.js and Plotly are
   kept with the page (SeisFrame Studio\\web\\vendor).
4. Check (optional): from the SeisFrame Studio folder, `python -X utf8 -B verify_portable.py` builds one building,
   predicts one motion and reports any file it read outside this folder.

**What is in it**

{groups}

The OpenSees comparison: {opensees}
"""


def conda_export(out):
    """environment_OpPy.yml from conda (when conda is found next to this Python environment)."""
    prefix = Path(sys.prefix)
    for conda in (prefix.parents[1] / "Scripts" / "conda.exe", prefix.parents[1] / "condabin" / "conda.bat"):
        if conda.exists():
            done = subprocess.run([str(conda), "env", "export", "-p", str(prefix), "--no-builds"], capture_output=True,
                                  text=True, encoding="utf-8", errors="replace")
            if done.returncode == 0:
                (out / "environment_OpPy.yml").write_text(done.stdout, encoding="utf-8")
                return True
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-opensees", action="store_true")
    parser.add_argument("--with-projects", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    paths.quiet_process(1)
    out = args.out.resolve()
    if under(out, paths.ROOT) or any(under(out, p) for p in (paths.DESIGN_LIBRARY.parent,)):
        raise SystemExit(f"refused: {out} is inside the folders it copies from")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refused: {out} exists and is not empty")
    groups, rules, counts = plan(args.with_opensees, args.with_projects)
    missing = [str(s) for g in groups.values() for s in g.values() if not s.exists()]
    if missing:
        raise SystemExit(f"refused: {len(missing)} source files are missing, for example {missing[:3]}")
    sizes = {g: sum(s.stat().st_size for s in files.values()) for g, files in groups.items()}
    total_files, total = sum(len(f) for f in groups.values()), sum(sizes.values())
    for g, files in groups.items():
        print(f"{g:10s} {len(files):7d} files {sizes[g] / 1e9:8.2f} GB", flush=True)
    print(f"{'total':10s} {total_files:7d} files {total / 1e9:8.2f} GB", flush=True)
    print("path map:", json.dumps(rules), flush=True)
    if args.dry_run:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    started, done_bytes, done_files = time.perf_counter(), 0, 0
    for g, files in groups.items():
        for dst, src in files.items():
            target = out / dst
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            if target.stat().st_size != src.stat().st_size:
                raise SystemExit(f"copy of {src} has another size")
            done_bytes += target.stat().st_size
            done_files += 1
            if done_files % 2000 == 0:
                print(f"  {done_files}/{total_files} files, {done_bytes / 1e9:.2f} of {total / 1e9:.2f} GB, "
                      f"{time.perf_counter() - started:.0f} s", flush=True)
    studio = out / paths.STUDIO.name
    (studio / "projects").mkdir(exist_ok=True)
    (studio / "settings.json").write_text(json.dumps({"path_map": [[a, b] for a, b in rules]}, indent=1), encoding="utf-8")
    (out / "Start SeisFrame.cmd").write_bytes(LAUNCHER.replace("\n", "\r\n").encode("ascii"))
    exported = conda_export(out)
    made = time.strftime("%Y-%m-%d %H:%M")
    manifest = {"made": made, "source_root": str(paths.ROOT), "checkpoint": str(paths.DEFAULT_CHECKPOINT),
                "options": {"with_opensees": args.with_opensees, "with_projects": args.with_projects},
                "path_map": rules, "counts": counts,
                "groups": {g: {"files": len(f), "bytes": sizes[g]} for g, f in groups.items()},
                "environment_export": exported, "seconds": round(time.perf_counter() - started, 1)}
    (out / "PORTABLE_MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    table = "\n".join(f"- {g}: {len(f)} files, {sizes[g] / 1e9:.2f} GB" for g, f in groups.items())
    from importlib import metadata
    (out / "SETUP.md").write_text(SETUP.format(
        made=made, source=paths.ROOT, groups=table, torch=metadata.version("torch").split("+")[0],
        summary=f"{counts['buildings']} buildings, {counts['samples']} recorded runs, {total / 1e9:.1f} GB.",
        opensees=("the stored OpenSees response histories are included." if args.with_opensees else
                  "the stored OpenSees response histories are NOT included (about 83 GB); predictions work, and a "
                  "prediction of a recorded case says its history is not on this computer.")), encoding="utf-8")
    print(f"done: {out} ({done_files} files, {done_bytes / 1e9:.2f} GB, {time.perf_counter() - started:.0f} s); "
          f"environment export {'written' if exported else 'not found'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
