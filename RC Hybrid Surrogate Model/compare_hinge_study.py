"""Compares the arms of the 75-building hinge study across paired seeds (reads finished runs only).

    python compare_hinge_study.py OUT_PREFIX RUN_DIR [RUN_DIR ...]

Each RUN_DIR is a finished train_hinge_study.py run (config.json, resources.json, evaluation/validation_summary.json).
Writes OUT_PREFIX.md and OUT_PREFIX.csv: every run's validation scores (buildings weighted equally), parameter counts,
time and memory; per arm the mean and the spread over its seeds; and per seed the paired difference LSTM minus GRU.
Ten validation buildings select the checkpoint: they are not an independent test, and no difference here establishes
a winner. Refuses existing outputs.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

METRICS = ("moment_rmse", "plastic_rmse", "plastic_peak_pos_abs_error_median", "plastic_peak_neg_abs_error_median",
           "plastic_peak_pos_relative_error_median", "plastic_peak_neg_relative_error_median",
           "moment_peak_pos_abs_error_median", "moment_peak_neg_abs_error_median", "yield_precision", "yield_recall",
           "first_yield_abs_error_sec_median", "end_plastic_abs_error_median_yielded",
           "work_relative_error_median_yielded", "plastic_work_relative_error_median_yielded")
GROUPS = ("all", "frame_beam", "gravity_beam", "frame_column", "gravity_column")


def read_run(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    resources = json.loads((folder / "resources.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "evaluation" / "validation_summary.json").read_text(encoding="utf-8"))
    settings = config["settings"]
    row = {"run": folder.name, "cell": settings["hinge_cell"], "seed": settings["seed"],
           "lstm_cell_init": settings["lstm_cell_init"] if settings["hinge_cell"] == "lstm" else "",
           "parameters": config["parameters"]["total"], "hinge_parameters": config["parameters"]["hinge_cell_and_its_initializers"],
           "best_epoch": resources["best_epoch"], "epochs": resources["epochs"],
           "train_seconds_per_epoch": resources["train_seconds_per_epoch_median"],
           "validation_seconds_per_record": resources.get("validation_inference", {}).get("seconds_per_record"),
           "peak_gpu_gib": resources.get("peak_gpu_memory_gib_training"),
           "inventory": settings["inventory_sha256"][:12], "buildings": summary["buildings"], "records": summary["records"]}
    overall = summary["overall_buildings_weighted_equally"]
    for group in GROUPS:
        for metric in METRICS:
            row[f"{group}.{metric}"] = (overall.get(group) or {}).get(metric)
    return row


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    prefix, folders = Path(argv[0]), argv[1:]
    for suffix in (".md", ".csv"):
        if Path(str(prefix) + suffix).exists():
            raise SystemExit(f"refused: {prefix}{suffix} exists")
    rows = [read_run(f) for f in folders]
    inventories = {r["inventory"] for r in rows}
    if len(inventories) != 1:
        raise SystemExit(f"refused: the runs come from different inventories {sorted(inventories)}")
    with open(str(prefix) + ".csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["**Hinge cell comparison: validation buildings weighted equally**", "",
             f"Inventory {rows[0]['inventory']}..., {rows[0]['buildings']} validation buildings, {rows[0]['records']} records. "
             "The validation buildings select the checkpoint; they are not an independent test, and nothing below "
             "establishes a winner.", "",
             "| Run | Cell | Seed | Parameters | Hinge-cell parameters | Best epoch | s / epoch | Peak GPU GiB | "
             "Moment RMSE | Plastic RMSE (0.01 rad) | Yield recall | Yield precision |", "|" + "---|" * 12]
    for r in sorted(rows, key=lambda r: (r["seed"], r["cell"])):
        lines.append(f"| {r['run']} | {r['cell']} | {r['seed']} | {r['parameters']:,} | {r['hinge_parameters']:,} | "
                     f"{r['best_epoch']} | {r['train_seconds_per_epoch']} | {r['peak_gpu_gib']} | "
                     f"{r['all.moment_rmse']:.4f} | {r['all.plastic_rmse']:.4f} | {r['all.yield_recall']} | {r['all.yield_precision']} |")
    for group in GROUPS:
        lines += ["", f"**{group}: mean (spread over seeds) per arm, and the paired difference LSTM - GRU**", "",
                  "| Metric | GRU | LSTM | LSTM - GRU, mean over pairs (min, max) |", "|---|---|---|---|"]
        for metric in METRICS:
            key = f"{group}.{metric}"
            by_cell = {cell: [r[key] for r in rows if r["cell"] == cell and r[key] is not None] for cell in ("gru", "lstm")}
            pairs = []
            for seed in sorted({r["seed"] for r in rows}):
                g = [r[key] for r in rows if r["seed"] == seed and r["cell"] == "gru" and r[key] is not None]
                l = [r[key] for r in rows if r["seed"] == seed and r["cell"] == "lstm" and r[key] is not None]
                if g and l:
                    pairs.append(l[0] - g[0])
            cell_text = {c: (f"{np.mean(v):.4g} ({np.min(v):.4g} to {np.max(v):.4g})" if v else "-") for c, v in by_cell.items()}
            diff = f"{np.mean(pairs):+.4g} ({np.min(pairs):+.4g}, {np.max(pairs):+.4g}); {len(pairs)} pair(s)" if pairs else "-"
            lines.append(f"| {metric} | {cell_text['gru']} | {cell_text['lstm']} | {diff} |")
    Path(str(prefix) + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12 + len(rows)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
