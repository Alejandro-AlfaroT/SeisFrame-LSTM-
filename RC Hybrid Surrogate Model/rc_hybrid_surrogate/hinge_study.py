"""The 75-building hinge training study (2026-11-16): the frozen inventory, the random state and resumable checkpoints.

The inventory (schema seisframe_hinge_training_inventory_v1, written by the study's audit) names every sample the
study may use, its split, event and intensity, and the SHA-256 of every file the trainer reads. ``load_inventory``
refuses any file whose digest differs and any building that appears in both splits, so a run always reads exactly the
frozen data. The split is by whole building: every run of a building, and every hinge and time step of it, is on one
side only.

A checkpoint holds everything a run needs to continue as if it had not stopped: the model, optimiser and schedule
states, the epoch, the best score so far, the input statistics and feature schema, the inventory identity, the
configuration and every random state (Python, NumPy, the torch CPU and CUDA generators and the run's own generator of
sample order and hinge subsets). It is written atomically (a temporary file, then a rename).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch

INVENTORY_SCHEMA = "seisframe_hinge_training_inventory_v1"
CHECKPOINT_SCHEMA = "seisframe_hinge_study_checkpoint_v1"


class InventoryError(ValueError):
    """An inventory that is malformed, or a file that is not the one it names."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Inventory:
    path: Path
    sha256: str
    data: dict
    samples: dict          # split -> [(design folder, run id)]
    info: dict             # (design folder, run id) -> {design_id, run_id, job_id, split, event, intensity}

    @property
    def modal_slots(self):
        return int(self.data["modal_slots"])


def load_inventory(path, verify=True):
    """The frozen inventory at ``path``; with ``verify`` every file digest is checked (refused on any difference)."""
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("schema") != INVENTORY_SCHEMA:
        raise InventoryError(f"{path}: schema {data.get('schema')!r}, expected {INVENTORY_SCHEMA!r}")
    train, validation = set(data["train_designs"]), set(data["validation_designs"])
    if train & validation:
        raise InventoryError(f"{path}: buildings in both splits: {sorted(train & validation)}")
    sampled = {e["design_id"] for e in data["samples"]}
    if sampled != set(data["design_sha256"]):
        raise InventoryError(f"{path}: designs without digests {sorted(sampled - set(data['design_sha256']))[:5]}, "
                             f"digests without samples {sorted(set(data['design_sha256']) - sampled)[:5]}")
    misplaced = sorted({e["design_id"] for e in data["samples"] if Path(e["design_folder"]).name != e["design_id"]})
    if misplaced:
        raise InventoryError(f"{path}: design folders not named after their design: {misplaced[:5]}")
    samples, info, problems = {"train": [], "validation": []}, {}, []
    for entry in data["samples"]:
        expected = "train" if entry["design_id"] in train else "validation" if entry["design_id"] in validation else None
        if expected != entry["split"]:
            raise InventoryError(f"{entry['job_id']}: split {entry['split']!r} but the building is in {expected!r}")
        folder = Path(entry["design_folder"])
        key = (folder, entry["run_id"])
        if key in info:
            raise InventoryError(f"{entry['job_id']}: listed twice")
        samples[entry["split"]].append(key)
        info[key] = {k: entry[k] for k in ("design_id", "run_id", "job_id", "split", "event", "intensity")}
        if verify:
            for suffix, digest in ((".npz", entry["run_npz_sha256"]), (".json", entry["run_json_sha256"])):
                target = folder / "runs" / f"{entry['run_id']}{suffix}"
                if not target.is_file() or file_sha256(target) != digest:
                    problems.append(f"{target}: missing or changed")
    if verify:
        for design_id, digests in data["design_sha256"].items():
            folder = next(Path(e["design_folder"]) for e in data["samples"] if e["design_id"] == design_id)
            for name, key in (("design.npz", "design_npz"), ("design.json", "design_json")):
                if file_sha256(folder / name) != digests[key]:
                    problems.append(f"{folder / name}: changed")
    if problems:
        raise InventoryError(f"{len(problems)} file(s) differ from the frozen inventory: {problems[:5]}")
    return Inventory(path, hashlib.sha256(raw).hexdigest(), data, samples, info)


# ---- random state -----------------------------------------------------------------------------------------------------
def capture_random_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "generator": generator.get_state()}


def restore_random_state(state, generator):
    """Restores what capture_random_state saved. Generator states are byte tensors that torch accepts on the CPU only,
    so they are moved there whatever device the checkpoint was loaded onto."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])
    generator.set_state(state["generator"].cpu())


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


# ---- checkpoints ------------------------------------------------------------------------------------------------------
def write_json_atomically(path, value):
    """JSON through a temporary file and a rename: a stopped write never leaves a broken file under the final name."""
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def save_checkpoint(path, **state):
    """Writes ``state`` to ``path`` through a temporary file and a rename, so a stopped write never leaves a broken
    checkpoint under the final name."""
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    torch.save({"schema": CHECKPOINT_SCHEMA, **state}, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, device="cpu"):
    """A checkpoint read onto ``device`` (the CPU by default: load_state_dict then copies to the model's device)."""
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"{path}: not a checkpoint of this study (schema {state.get('schema')!r})")
    return state


def incompatibilities(saved, current, keys):
    """The keys of a run configuration whose values differ between a checkpoint and the current call."""
    return sorted(key for key in keys if json.dumps(saved.get(key), sort_keys=True, default=str)
                  != json.dumps(current.get(key), sort_keys=True, default=str))


def source_identity(paths):
    """SHA-256 of the given source files (recorded with every checkpoint; a change is reported on resume)."""
    return {Path(p).name: file_sha256(p) for p in paths}
