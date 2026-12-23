"""Trains the hinge model on hinge training samples (schema seisframe_hinge_sample_v1).

    python train_hinges.py --samples SAMPLE_ROOT --output NEW_FOLDER
        [--test-designs ID ...] [--validation-designs ID ...] [--test-events NAME ...] [--validation-events NAME ...]
        [--blocks base members modal] [--epochs 50] [--springs-per-step 256] [--max-rows N] [--device cuda]

Samples are split by building and by earthquake event (hinge_sample.split): a test design or a test event never
reaches training or validation. The statistics that standardise the inputs come from the training designs alone.
One optimisation step uses one run and a random subset of its springs; scoring always uses every spring.

Written into the output folder, which must not exist: config.json, history.json (loss per epoch), best.pt (lowest
validation loss, or lowest training loss when there is no validation sample), last.pt and scores.json (the best
model scored on every part of the split, by spring class).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

MODEL_ROOT = Path(__file__).resolve().parent
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from rc_hybrid_surrogate import hinge_sample as hs  # noqa: E402
from rc_hybrid_surrogate.hinge_data import HingeDataset, fit_statistics, graphs_of  # noqa: E402
from rc_hybrid_surrogate.hinge_model import HingeModel  # noqa: E402
from rc_hybrid_surrogate.hinge_training import LOSS_WEIGHTS, evaluate, hinge_loss, to_device  # noqa: E402


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", nargs="+", default=["base", "members"])
    for name in ("test-designs", "validation-designs", "test-events", "validation-events"):
        parser.add_argument(f"--{name}", nargs="*", default=[])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--springs-per-step", type=int, default=256)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--graph-layers", type=int, default=4)
    parser.add_argument("--frame-hidden", type=int, default=128)
    parser.add_argument("--frame-layers", type=int, default=2)
    parser.add_argument("--hinge-hidden", type=int, default=64)
    parser.add_argument("--role-split", action="store_true", help="use separate beam and column GRUs and output heads")
    parser.add_argument("--film", action="store_true", help="modulate hinge cell inputs and outputs with the static embedding")
    parser.add_argument("--story-context", action="store_true", help="condition hinges on motion from predicted floors")
    parser.add_argument("--dropout", type=float, default=0.0)
    for name, value in LOSS_WEIGHTS.items():
        parser.add_argument(f"--{name}-weight", type=float, default=value)
    return parser.parse_args(argv)


def split_samples(root, args):
    """The parts of the split as lists of (design folder, run id), and the event of every sample."""
    rows = []
    for folder, run_id in hs.discover(root):
        design_id = json.loads((folder / hs.DESIGN_JSON).read_text(encoding="utf-8"))["design_id"]
        event = str(json.loads((folder / hs.RUNS_DIR / f"{run_id}.json").read_text(encoding="utf-8"))["ground_motion"]["event"])
        rows.append((design_id, event, folder, run_id))
    if not rows:
        raise SystemExit(f"no sample under {root}")
    known_designs, known_events = {r[0] for r in rows}, {r[1] for r in rows}
    for label, named, known in (("design", args.test_designs + args.validation_designs, known_designs),
                                ("event", args.test_events + args.validation_events, known_events)):
        unknown = sorted(set(named) - known)
        if unknown:
            raise SystemExit(f"unknown {label}(s) {unknown}; the samples have {sorted(known)}")
    cells = hs.split(rows, test_events=args.test_events, validation_events=args.validation_events,
                     test_designs=args.test_designs, validation_designs=args.validation_designs)
    return {name: [(r[2], r[3]) for r in members] for name, members in cells.items()}, rows


def main(argv=None):
    args = parse(argv)
    if args.output.exists():
        raise SystemExit(f"refused: {args.output} exists")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cells, rows = split_samples(args.samples, args)
    if not cells["train"]:
        raise SystemExit("the split leaves no training sample")
    statistics = fit_statistics(graphs_of(cells["train"], args.blocks).values())
    datasets = {name: HingeDataset(members, statistics, args.blocks, args.max_rows) for name, members in cells.items()}
    first = datasets["train"][0]
    model = HingeModel(node_dim=first["node_x"].shape[1], edge_dim=first["edge_attr"].shape[1],
                       spring_dim=first["spring_x"].shape[1], global_dim=first["global_x"].shape[0],
                       motion_dim=first["ground_motion"].shape[1], hidden=args.hidden, graph_layers=args.graph_layers,
                       frame_hidden=args.frame_hidden, frame_layers=args.frame_layers, hinge_hidden=args.hinge_hidden,
                       dropout=args.dropout, role_split=args.role_split, film=args.film,
                       story_context=args.story_context).to(args.device)
    weights = {name: getattr(args, f"{name}_weight") for name in LOSS_WEIGHTS}
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(args.epochs, 1), eta_min=0.05 * args.lr)

    args.output.mkdir(parents=True)
    spring_names = list(datasets["train"].design(cells["train"][0][0])[1].spring_names)
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "schema": hs.SCHEMA, "split": {name: [[Path(f).name, r] for f, r in members] for name, members in cells.items()},
              "events": sorted({r[1] for r in rows}), "model": model.config, "loss_weights": weights,
              "spring_inputs": spring_names, "parameters": int(sum(p.numel() for p in model.parameters()))}
    (args.output / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(f"samples: " + ", ".join(f"{name} {len(members)}" for name, members in cells.items()),
          f"| parameters {config['parameters']:,} | device {args.device}", flush=True)

    def checkpoint(path, epoch, monitored):
        torch.save({"model": model.state_dict(), "model_config": model.config, "statistics": statistics,
                    "blocks": list(args.blocks), "spring_inputs": spring_names, "epoch": epoch, "monitored_loss": monitored}, path)

    history, best = [], float("inf")
    generator = torch.Generator().manual_seed(args.seed)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {}
        for item in torch.randperm(len(datasets["train"]), generator=generator).tolist():
            sample = to_device(datasets["train"][item], args.device)
            springs = sample["spring_x"].shape[0]
            index = torch.randperm(springs, generator=generator)[:min(springs, args.springs_per_step)].to(args.device)
            loss, parts = hinge_loss(model(sample, index), sample, index, weights)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value
        schedule.step()
        train = {key: value / len(datasets["train"]) for key, value in totals.items()}
        row = {"epoch": epoch, "seconds": round(time.perf_counter() - started, 1), "train": train}
        if len(datasets["validation"]):
            row["validation"], _ = evaluate(model, datasets["validation"], args.device, weights)
        monitored = row.get("validation", train)["total"]
        if monitored < best:
            best = monitored
            checkpoint(args.output / "best.pt", epoch, monitored)
        history.append(row)
        (args.output / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        print(f"epoch {epoch:>4}  train {train['total']:.5f} (m {train['moment']:.5f} p {train['plastic']:.5f} "
              f"peak {train['peak']:.5f} floor {train['floor']:.5f})"
              + (f"  validation {row['validation']['total']:.5f}" if "validation" in row else "")
              + f"  {row['seconds']:.0f} s", flush=True)
    checkpoint(args.output / "last.pt", args.epochs, monitored)

    model.load_state_dict(torch.load(args.output / "best.pt", map_location=args.device, weights_only=False)["model"])
    scores = {}
    for name, dataset in datasets.items():
        if len(dataset):
            loss, summary = evaluate(model, dataset, args.device, weights)
            scores[name] = {"loss": loss, "scores": summary}
    (args.output / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    for name, entry in scores.items():
        overall = entry["scores"]["all"]
        print(f"{name}: {entry['scores']['samples']} samples, moment ratio rmse {overall['moment_ratio_rmse']:.4f}, "
              f"plastic rmse {overall['plastic_rmse']:.4f}, peak error (yielded, median) "
              f"{overall.get('peak_relative_error_median', float('nan')):.3f}, yield recall {overall['yield_recall']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
