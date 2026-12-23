"""Train one combined SeisFrame model and compare its best checkpoint with epoch 498."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from filelock import FileLock, Timeout

import train_hinge_study as study
import compare_hinge_study as compare


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent / "research"
REFERENCE = RESEARCH / "final_model_run_20261125/runs/gru_seed1_e500_wd03_story025"
INVENTORY = RESEARCH / "ntha1000b_combined_run_20261124/inventory/inventory_ntha1000b_ext1_no_extreme.json"
OUTPUT = RESEARCH / "hinge_ablations_20261221"
# The original study disabled early stopping after epoch 150. Its startup config still says 80.
TRAINING = [
    "--inventory", str(INVENTORY), "--device", "cuda", "--hinge-cell", "gru",
    "--seed", "1", "--epochs", "500", "--early-stop-patience", "0",
    "--lr", "0.001", "--lr-floor-fraction", "0.05", "--weight-decay", "0.03",
    "--springs-per-step", "80", "--story-weight", "0.25", "--grad-clip", "1",
    "--graph-layers", "3", "--hinge-hidden", "80", "--run-cache", "0",
    "--role-split", "--film", "--story-context",
    "--checkpoint-every", "5", "--eval-chunk", "96", "--evaluate-train",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan():
    original = read(REFERENCE / "config.json")
    final = read(REFERENCE / "resources.json")
    if (final["epochs"], final["best_epoch"], final["early_stop_patience"]) != (500, 498, 0):
        raise SystemExit("Unexpected reference run. Check the epoch-498 results before starting.")
    # The trainer additionally verifies every design and record digest on each launch.
    inventory = study.st.load_inventory(INVENTORY, verify=False)
    if inventory.sha256 != original["settings"]["inventory_sha256"]:
        raise SystemExit("The inventory differs from the epoch-498 inventory.")
    folder = OUTPUT / "runs" / "combined"
    # Preserve an interrupted attempt if it stopped before writing the first checkpoint.
    while folder.exists() and not (folder / "last.pt").exists() and not (folder / "resources.json").exists():
        folder = folder.with_name(folder.name + "_retry")
    argv = [*TRAINING, "--output", str(folder)]
    architecture = dict(graph_layers=3, hinge_hidden=80, role_split=True, film=True, story_context=True)
    expected = dict(original["settings"], early_stop_patience=0, **architecture)
    settings = study.settings(study.parse(argv), inventory)
    changed = study.st.incompatibilities(expected, settings, study.RESUME_KEYS)
    if changed:
        raise SystemExit(f"Combined model differs from the intended settings in {changed}")
    model = study.HingeModel(**{**original["model"], **architecture})
    count = study.parameter_counts(model)["total"]
    if count != 988_918:
        raise SystemExit(f"Unexpected combined parameter count of {count:,}")
    complete = (folder / "resources.json").is_file()
    action = "start"
    if folder.exists():
        saved = read(folder / "config.json")
        if saved["settings"] != settings or saved["sources"] != study.st.source_identity(study.SOURCES):
            raise SystemExit(f"Run settings or source files changed since {folder} began.")
        if complete:
            action = "finished"
        else:
            action = "resume"
            argv.append("--resume")
    print(f"One combined model | {count:,} parameters | {action} | {folder}", flush=True)
    return folder, argv, complete


def run():
    folder, argv, complete = plan()
    if not complete:
        subprocess.run([sys.executable, "-B", "-u", str(HERE / "train_hinge_study.py"), *argv], check=True)
    result = read(folder / "resources.json")
    if result["epochs"] != 500 or result["stopped_early"]:
        raise SystemExit(f"Incomplete schedule in {folder}")
    prefix = OUTPUT / "combined_vs_epoch498"
    if not prefix.with_suffix(".md").exists():
        compare.main([str(prefix), str(REFERENCE), str(folder)])
    print(f"Validation comparison saved to {prefix}.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="check settings and counts without launching training")
    if parser.parse_args().dry_run:
        plan()
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(OUTPUT / "queue.lock"), timeout=0):
            run()
    except Timeout:
        raise SystemExit("Another copy of the combined run is active.") from None


if __name__ == "__main__":
    main()
