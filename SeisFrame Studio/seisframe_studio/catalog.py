"""The catalog of one inventory: its allowed buildings, its motions and its training ranges, written once.

    python -m seisframe_studio.catalog [--checkpoint PATH]

Files go to catalog/<first 12 characters of the inventory SHA-256>/ (buildings.json, motions.json, ranges.json), or
catalog/<that>_test_<first 12 of the test inventory's SHA-256>/ once the test buildings are attached
(surrogate.attach_test). A catalog that exists is kept: it is a function of the frozen inventories alone, so a second
build would be the same. The ranges are always those of the training buildings.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import buildings, motions, paths, ranges
from .surrogate import load_inventory_of

FILES = ("buildings.json", "motions.json", "ranges.json")


def folder_of(inventory):
    return paths.CATALOG / inventory.catalog_key


def load(inventory):
    """The three catalog files of an inventory as dicts; FileNotFoundError when the catalog has not been built."""
    folder = folder_of(inventory)
    return {name.split(".")[0]: json.loads((folder / name).read_text(encoding="utf-8")) for name in FILES}


def build(inventory, log=print):
    folder = folder_of(inventory)
    if all((folder / name).exists() for name in FILES):
        log(f"catalog of {inventory.path.name} present in {folder}, kept")
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    head = {"inventory": str(inventory.path), "inventory_sha256": inventory.sha256,
            "test_inventory": str(inventory.test_path) if inventory.test_path else None,
            "test_inventory_sha256": inventory.test_sha256}
    parts = {"buildings.json": lambda: {**head, "rows": buildings.catalog_rows(inventory)},
             "motions.json": lambda: {**head, "rows": motions.catalog_rows(inventory)},
             "ranges.json": lambda: {"inventory": str(inventory.path), "inventory_sha256": inventory.sha256,
                                     **ranges.training_ranges(inventory)}}
    for name, make in parts.items():
        target = folder / name
        if target.exists():
            log(f"{name}: present, kept")
            continue
        value = make()
        partial = target.with_name(target.name + ".partial")
        partial.write_text(json.dumps(value, indent=1), encoding="utf-8")
        partial.replace(target)
        rows = len(value.get("rows", [])) if "rows" in value else "-"
        log(f"{name}: written ({rows} rows), {time.perf_counter() - started:.1f} s")
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, default=paths.DEFAULT_CHECKPOINT)
    args = parser.parse_args(argv)
    paths.quiet_process(1)
    build(load_inventory_of(args.checkpoint))
    return 0


if __name__ == "__main__":
    sys.exit(main())
