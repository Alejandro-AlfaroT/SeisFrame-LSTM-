"""Where SeisFrame Studio finds the structural code, the surrogate, the saved designs and its own folders.

Every location can be changed in ``settings.json`` beside this package's folder (keys of DEFAULTS); nothing outside
SeisFrame Studio's own folder is ever written. A relative location in settings.json is taken from ROOT, the folder that
holds SeisFrame Studio.

``path_map`` (settings.json only) moves the data to another computer without changing a file the model's checkpoint
names: a list of [from, to] pairs, where ``from`` is the start of a path as this program's files record it (the
inventories list every sample folder by its full path on the computer that made the dataset) and ``to`` is where that
folder is on this computer (relative: from ROOT). ``local`` applies it; the inventories are read as stored, their
SHA-256 checked on the stored bytes, and only the paths taken from them are moved. A portable copy (make_portable.py)
writes its own settings.json with this map.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
ROOT = STUDIO.parent
DEFAULTS = {
    "rc_structure": str(ROOT / "RC Structure"),
    "surrogate_package": str(ROOT / "RC Hybrid Surrogate Model"),
    "design_library": r"C:\Users\andro\Documents\SeisFrame_Data\SFP1000B\library\designs",
    # The final model (500 epochs, weights of epoch 498), since 2026-11-29. Until then the full-set model of
    # 2026-11-24 (research/ntha1000b_combined_run_20261124/runs/gru_seed1_e100_wd03_full/best.pt, epoch 93); it still
    # opens with --checkpoint.
    "checkpoint": str(ROOT / "research" / "final_model_run_20261125" / "runs" / "gru_seed1_e500_wd03_story025" / "best.pt"),
    # The held-out test buildings, as listed by the one scoring of the test set; used only when OPENED.json beside it
    # says the scoring is complete (surrogate.attach_test).
    "test_inventory": str(ROOT / "research" / "test_scoring_20261129" / "test_inventory.json"),
    # Record catalogs (Ground_Motions folders), searched in this order; only read. The second is the extension
    # campaign's runtime copy, the only place that lists its peer_extension_v1 records.
    "motion_catalogs": [str(ROOT / "RC Structure" / "Ground_Motions"),
                        r"C:\NTHA1000B_EXT1\runtime\RC Structure\Ground_Motions"],
    "threads": 2,
    "port": 8790,
}


def settings():
    """DEFAULTS, overridden by the keys of settings.json when that file exists."""
    path = STUDIO / "settings.json"
    values = dict(DEFAULTS)
    if path.exists():
        values.update(json.loads(path.read_text(encoding="utf-8")))
    return values


def rooted(value):
    """A location of settings.json: as given when absolute, else taken from ROOT."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _slashed(text):
    return str(text).replace("\\", "/").rstrip("/")


def local(path, rules=None):
    """``path`` on this computer: the longest ``from`` of the path map (``rules``, default settings.json's path_map)
    that is a leading part of ``path`` (whole folder names, letter case ignored) is replaced by its ``to``. A path no
    rule matches is returned unchanged."""
    text = _slashed(path)
    low = text.lower()
    best = None
    for old, new in (PATH_MAP if rules is None else rules):
        head = _slashed(old)
        if (low == head.lower() or low.startswith(head.lower() + "/")) and (best is None or len(head) > len(best[0])):
            best = (head, new)
    if best is None:
        return Path(path)
    rest = [p for p in text[len(best[0]):].split("/") if p]
    return rooted(best[1]).joinpath(*rest)


S = settings()
PATH_MAP = [(str(old), str(new)) for old, new in S.get("path_map") or []]
RC_STRUCTURE = local(rooted(S["rc_structure"]))
EXPORT_TOOL = RC_STRUCTURE / "tools" / "hinge_samples"
SURROGATE_PACKAGE = local(rooted(S["surrogate_package"]))
DESIGN_LIBRARY = local(rooted(S["design_library"]))
DEFAULT_CHECKPOINT = local(rooted(S["checkpoint"]))
TEST_INVENTORY = local(rooted(S["test_inventory"]))
MOTION_CATALOGS = [local(rooted(p)) for p in S["motion_catalogs"]]
PROJECTS = STUDIO / "projects"
CATALOG = STUDIO / "catalog"
ACCEPTANCE = STUDIO / "acceptance"
WEB = STUDIO / "web"
PYTHON = sys.executable


def _front(path):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def use_surrogate():
    """Makes the surrogate package (rc_hybrid_surrogate) importable."""
    _front(SURROGATE_PACKAGE)


def use_structure():
    """Makes the structural code (Structure_Parameters, Model, Loads, ...) and the sample export tool importable."""
    _front(EXPORT_TOOL)
    _front(RC_STRUCTURE)


def quiet_process(threads=None):
    """Processor only, a fixed number of threads, below-normal priority: the graphics card and most of the processor
    stay with whatever else runs on the machine (a training run)."""
    threads = int(threads or S["threads"])
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(threads)
    if os.name == "nt":
        below_normal = 0x4000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), below_normal)
    return threads


def child_environment(threads=None):
    """The environment of a worker process: the quiet settings of ``quiet_process`` and UTF-8 output."""
    threads = int(threads or S["threads"])
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "-1", "KMP_DUPLICATE_LIB_OK": "TRUE", "PYTHONIOENCODING": "utf-8",
                "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
                "FOR_DISABLE_CONSOLE_CTRL_HANDLER": "1"})
    return env
