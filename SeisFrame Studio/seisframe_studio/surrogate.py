"""A SeisFrame-LSTM checkpoint and the buildings it may be shown on.

Any checkpoint of the hinge study (schema seisframe_hinge_study_checkpoint_v1) is accepted: the model sizes come from
its ``model_config``, the input statistics, feature blocks, mode slots and input names from the checkpoint itself,
and the selected weights from ``best_model`` (a last.pt) or ``model`` (a best.pt, whose ``best_model`` is empty). The
inventory the model was trained on is named in the run's config.json beside the checkpoint and must have the SHA-256
the checkpoint records. Its training and validation buildings are opened from the saved designs.

The 64 held-out test buildings are opened too since 2026-11-29 (Andro: "Add test buildings"), after the one scoring of
the test set (research/test_scoring_20261129): their list is the test inventory that scoring wrote, and it is used
only when the scoring's OPENED.json beside it says the scoring is complete. Before that, or without the file, no test
building is listed, read or built. The test buildings are in neither split of any checkpoint's inventory (checked), so
they are new buildings for every model; their records are the 319 the scoring kept (failed analyses and the one
near-collapse record left out, as in the scores).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

from . import paths

SCHEMA = "seisframe_hinge_study_checkpoint_v1"


class SurrogateError(ValueError):
    """A checkpoint or inventory the program cannot use."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Inventory:
    path: Path
    sha256: str
    data: dict
    train_designs: frozenset = field(default_factory=frozenset)
    validation_designs: frozenset = field(default_factory=frozenset)
    test_designs: frozenset = field(default_factory=frozenset)
    test_samples: tuple = ()
    test_path: Path | None = None
    test_sha256: str | None = None

    @property
    def allowed(self):
        return self.train_designs | self.validation_designs | self.test_designs

    @property
    def catalog_key(self):
        """The catalog folder name: the inventory's SHA-256 (12 characters), and the test inventory's when attached."""
        return self.sha256[:12] + (f"_test_{self.test_sha256[:12]}" if self.test_sha256 else "")

    def split_of(self, design_id):
        if design_id in self.train_designs:
            return "train"
        if design_id in self.validation_designs:
            return "validation"
        if design_id in self.test_designs:
            return "test"
        return None

    def require_allowed(self, design_id):
        if design_id not in self.allowed:
            raise SurrogateError(f"{design_id!r} is not a training, validation or test building of this model; "
                                 "the program does not open it")
        return self.split_of(design_id)

    def samples(self, design_id=None):
        """Inventory entries (one per recorded run; the test inventory's after the model's own), of one building when
        ``design_id`` is given."""
        return [e for e in (*self.data["samples"], *self.test_samples) if design_id is None or e["design_id"] == design_id]


TEST_SCHEMA = "seisframe_hinge_test_inventory_v1"


def attach_test(inventory, path=None):
    """The inventory with the held-out test buildings of the test inventory at ``path`` (paths.TEST_INVENTORY), when
    the test set has been scored (OPENED.json beside it, status complete); the inventory unchanged otherwise."""
    path = Path(path or paths.TEST_INVENTORY)
    opened = path.with_name("OPENED.json")
    if not path.exists() or not opened.exists():
        return inventory
    if json.loads(opened.read_text(encoding="utf-8")).get("status") != "complete":
        return inventory
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("schema") != TEST_SCHEMA:
        raise SurrogateError(f"{path}: schema {data.get('schema')!r}, expected {TEST_SCHEMA!r}")
    samples = tuple(_local_folders(data["samples"]))
    if any(e.get("split") != "test" for e in samples):
        raise SurrogateError(f"{path}: an entry is not of the test split")
    designs = frozenset(e["design_id"] for e in samples)
    both = designs & (inventory.train_designs | inventory.validation_designs)
    if both:
        raise SurrogateError(f"{path}: {len(both)} test building(s) are training or validation buildings of this model, "
                             f"for example {sorted(both)[0]}")
    inventory.test_designs, inventory.test_samples = designs, samples
    inventory.test_path, inventory.test_sha256 = path, hashlib.sha256(raw).hexdigest()
    return inventory


def _local_folders(samples):
    """The inventory entries with each sample folder moved by settings.json's path map (paths.local). The stored file
    is not changed: its SHA-256 is taken from the bytes on disk before this."""
    for entry in samples:
        if "design_folder" in entry:
            entry["design_folder"] = str(paths.local(entry["design_folder"]))
    return samples


def load_inventory(path, expected_sha256=None):
    path = Path(path)
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and sha != expected_sha256:
        raise SurrogateError(f"{path}: SHA-256 {sha[:12]} is not the {expected_sha256[:12]} the checkpoint was trained on")
    data = json.loads(raw)
    _local_folders(data.get("samples") or [])
    train, validation = frozenset(data["train_designs"]), frozenset(data["validation_designs"])
    if train & validation:
        raise SurrogateError(f"{path}: buildings in both splits")
    return Inventory(path, sha, data, train, validation)


@dataclass
class Surrogate:
    path: Path
    model: object
    model_config: dict
    statistics: dict
    blocks: tuple
    modal_slots: int
    spring_inputs: tuple
    epoch: int
    best_epoch: int
    inventory: Inventory
    settings: dict
    weights_key: str

    @property
    def label(self):
        return f"{self.path.parent.name} / {self.path.name} (epoch {self.best_epoch})"

    def describe(self):
        return {"checkpoint": str(self.path), "run": self.path.parent.name, "file": self.path.name,
                "epoch_saved": self.epoch, "epoch_of_weights": self.best_epoch, "weights_key": self.weights_key,
                "hinge_cell": self.model_config.get("hinge_cell"), "blocks": list(self.blocks),
                "modal_slots": self.modal_slots, "inventory": str(self.inventory.path),
                "inventory_sha256": self.inventory.sha256,
                "training_buildings": len(self.inventory.train_designs),
                "validation_buildings": len(self.inventory.validation_designs),
                "test_buildings": len(self.inventory.test_designs),
                "test_inventory": str(self.inventory.test_path) if self.inventory.test_path else None,
                "test_inventory_sha256": self.inventory.test_sha256}


def inventory_path_of(checkpoint_path, state=None):
    """The inventory named by the run's config.json beside the checkpoint (moved by settings.json's path map)."""
    config = Path(checkpoint_path).parent / "config.json"
    if not config.exists():
        raise SurrogateError(f"{config} is missing: the checkpoint's inventory cannot be found")
    return paths.local(json.loads(config.read_text(encoding="utf-8"))["inventory"])


def load(checkpoint_path=None, threads=None):
    """The model of a checkpoint on the processor, in evaluation mode, with its inventory."""
    import torch
    paths.use_surrogate()
    from rc_hybrid_surrogate.hinge_model import HingeModel

    checkpoint_path = Path(checkpoint_path or paths.DEFAULT_CHECKPOINT)
    if threads:
        torch.set_num_threads(int(threads))
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if state.get("schema") != SCHEMA:
        raise SurrogateError(f"{checkpoint_path}: schema {state.get('schema')!r}, expected {SCHEMA!r}")
    weights_key = "best_model" if state.get("best_model") else "model"
    model = HingeModel(**state["model_config"])
    model.load_state_dict(state[weights_key])
    model.eval()
    inventory = attach_test(load_inventory(inventory_path_of(checkpoint_path, state), state.get("inventory_sha256")))
    blocks = tuple(state["blocks"])
    return Surrogate(path=checkpoint_path, model=model, model_config=dict(state["model_config"]),
                     statistics=state["statistics"], blocks=blocks, modal_slots=state.get("modal_slots"),
                     spring_inputs=tuple(state.get("spring_inputs") or ()), epoch=int(state.get("epoch", -1)),
                     best_epoch=int(state.get("best_epoch", state.get("epoch", -1))), inventory=inventory,
                     settings=dict(state.get("settings") or {}), weights_key=weights_key)


def load_inventory_of(checkpoint_path=None):
    """The inventory of a checkpoint without loading the model (for catalogs and the server), with the test buildings
    once the test set has been scored (attach_test)."""
    import torch
    checkpoint_path = Path(checkpoint_path or paths.DEFAULT_CHECKPOINT)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return attach_test(load_inventory(inventory_path_of(checkpoint_path, state), state.get("inventory_sha256")))
