"""Trains a hinge model from a frozen inventory, with optional local-response ablations.

    python train_hinge_study.py --inventory FROZEN_INVENTORY.json --output NEW_FOLDER --hinge-cell gru --seed 1
        [--epochs 60] [--lstm-cell-init zero] [--run-cache 0] [--device cuda]
    python train_hinge_study.py --inventory FROZEN_INVENTORY.json --output EXISTING_FOLDER --resume [same options]
    python train_hinge_study.py ... --smoke-designs sfp300b_case_0053_o0001 [--epochs 2]   (training buildings only)
    python train_hinge_study.py ... --hinge-cell gru --graph-layers 3 --hinge-hidden 80 --role-split --film --story-context

The data are exactly the inventory's samples (every file digest is checked) on its whole-building split. The
original paired arms differ only in the hinge cell: same samples, features (base, members and modal with fixed mode slots and
presence flags), statistics fitted on the training buildings' present values, targets, losses, optimiser, schedule,
budget, sample order and hinge subsets (one generator, seeded by --seed), and the modules both cells share start from
identical weights (HingeModel.initialize). Train a pair with the same --seed and the two values of --hinge-cell.

Optional IMK consistency terms (hinge_training, 2026-11-17): --imk-sign-weight, --imk-unload-weight,
--imk-preyield-weight and --imk-backbone-weight (0 = off, the default), --imk-indicator (both or predicted) and
--imk-ramp-epochs N (the weights rise linearly from 0 at epoch 1 to full at epoch N + 1).

Optional gated plastic head (hinge_model, 2026-11-17): --plastic-head gated (default level), with --gate-gradient
full|local (default full; the full gradient stalled the 75-building run, use local). A run started before these
options existed is read as level / full.

Optional story-drift term (2026-11-25): --story-weight W (0 = off, the default) adds W times a Huber on the story drift
(hinge_training.story_drift) to the loss. The checkpoint is still selected by the validation loss without it. The
validation report has the story-drift R2 of the predictions whether the term is on or off (hinge_training.StoryScore).

Optional early stop (2026-11-24): --early-stop-patience N (0 = off, the default) ends the training when N epochs in a row
give no new best monitored loss (the one that selects the checkpoint). The final evaluation then runs on the best model as
usual, the last history row carries "stopped_early", and resources.json records it. A resumed run that had stopped does not
train further.

Checkpoint selection: the lowest validation data loss (the total without the IMK terms; the total itself when they are
off) with every validation building weighted equally (its records averaged first); ties keep the earlier epoch.

Written into the output folder: config.json; last.pt every epoch
(atomically; it carries the model, optimiser, schedule, random states, the history and the best weights so far, and
is written before anything derived from it); history.json and best.pt after it; checkpoints/epoch_NNNN.pt every
--checkpoint-every epochs (resumable like last.pt); resume_log.json; and after the last epoch evaluation/ (records,
buildings and summary of the best model on the validation and training buildings, example plots), written as
evaluation.partial/ and renamed when complete, then resources.json, the completion marker. --resume continues from
last.pt after checking that the inventory, the statistics and every training setting are the ones it was started
with; an incomplete evaluation is moved aside and run again; nothing earlier is removed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

# The OpPy environment holds two OpenMP runtimes (conda's MKL NumPy and the PyTorch wheel); the process aborts when the
# second one starts. The repository's other tools set the same switch before importing either.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import torch  # noqa: E402

MODEL_ROOT = Path(__file__).resolve().parent
if str(MODEL_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL_ROOT))

from rc_hybrid_surrogate import hinge_data as hd  # noqa: E402
from rc_hybrid_surrogate import hinge_evaluation as he  # noqa: E402
from rc_hybrid_surrogate import hinge_study as st  # noqa: E402
from rc_hybrid_surrogate.hinge_data import HingeDataset, fit_statistics, graphs_of  # noqa: E402
from rc_hybrid_surrogate.hinge_model import (GATE_GRADIENTS, HINGE_CELLS, LSTM_CELL_INITS, PLASTIC_HEADS,  # noqa: E402
                                             HingeModel)
from rc_hybrid_surrogate.hinge_training import (IMK_INDICATORS, IMK_WEIGHTS, LOSS_WEIGHTS, Accuracy, StoryScore,  # noqa: E402
                                                hinge_loss, to_device)

SELECTION_RULE = ("lowest validation total loss with every validation building weighted equally (records averaged "
                  "within a building first); ties keep the earlier epoch")
IMK_SELECTION_RULE = ("lowest validation data loss (the total without the IMK consistency terms) with every validation "
                      "building weighted equally (records averaged within a building first); ties keep the earlier epoch")
# What a run started before the IMK options existed is read as having (they were off).
IMK_DEFAULTS = {"imk_weights": {name: 0.0 for name in IMK_WEIGHTS}, "imk_indicator": "both", "imk_ramp_epochs": 10}
# ... and before the plastic head option existed (the level head)
HEAD_DEFAULTS = {"plastic_head": "level", "gate_gradient": "full"}
# ... and before early stopping existed (off)
EARLY_STOP_DEFAULTS = {"early_stop_patience": 0}
# ... and before the story-drift term existed (off)
STORY_DEFAULTS = {"story_weight": 0.0}
# Older checkpoints have a single shared hinge cell, static concatenation and global frame context.
ABLATION_DEFAULTS = {"role_split": False, "film": False, "story_context": False}
STORY_SELECTION_RULE = ("lowest validation loss without the story-drift term (and without the IMK terms) with every validation "
                        "building weighted equally (records averaged within a building first); ties keep the earlier epoch")
# Settings that must be the same to resume a run (the device and the evaluation chunk may change).
RESUME_KEYS = ("inventory_sha256", "hinge_cell", "lstm_cell_init", "seed", "epochs", "lr", "weight_decay",
               "lr_floor_fraction", "springs_per_step", "grad_clip", "blocks", "hidden", "graph_layers",
               "frame_hidden", "frame_layers", "frame_out", "hinge_embed", "hinge_hidden", "dropout", "max_rows",
               "smoke_designs", "modal_slots", "loss_weights", "selection_rule", "deterministic", "imk_weights",
               "imk_indicator", "imk_ramp_epochs", "plastic_head", "gate_gradient", "early_stop_patience", "story_weight",
               *ABLATION_DEFAULTS)
SOURCES = [MODEL_ROOT / "train_hinge_study.py"] + [MODEL_ROOT / "rc_hybrid_surrogate" / f"{name}.py" for name in
                                                   ("hinge_sample", "hinge_data", "hinge_model", "hinge_training",
                                                    "hinge_study", "hinge_evaluation")]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="continue the run in --output from its last.pt")
    p.add_argument("--hinge-cell", choices=HINGE_CELLS, required=True)
    p.add_argument("--lstm-cell-init", choices=LSTM_CELL_INITS, default="zero",
                   help="LSTM only: the cell state starts at zero (default) or from a learned initializer")
    p.add_argument("--seed", type=int, required=True, help="the pair seed: the same for the GRU and the LSTM arm")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--lr-floor-fraction", type=float, default=0.05, help="cosine schedule down to this fraction of --lr")
    p.add_argument("--springs-per-step", type=int, default=256)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--blocks", nargs="+", default=["base", "members", "modal"])
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--graph-layers", type=int, default=4)
    p.add_argument("--frame-hidden", type=int, default=128)
    p.add_argument("--frame-layers", type=int, default=2)
    p.add_argument("--frame-out", type=int, default=64)
    p.add_argument("--hinge-embed", type=int, default=64)
    p.add_argument("--hinge-hidden", type=int, default=64)
    p.add_argument("--role-split", action="store_true", help="use separate beam and column GRUs and output heads")
    p.add_argument("--film", action="store_true", help="modulate hinge cell inputs and outputs with the static embedding")
    p.add_argument("--story-context", action="store_true",
                   help="condition hinges on local motion from predicted floors, independently of --story-weight")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--plastic-head", choices=PLASTIC_HEADS, default=HEAD_DEFAULTS["plastic_head"],
                   help="plastic rotation as a level (default) or as the running sum of gated increments (hinge_model)")
    p.add_argument("--gate-gradient", choices=GATE_GRADIENTS, default=HEAD_DEFAULTS["gate_gradient"],
                   help="gated head only: the running sum's full gradient or each increment's local one (hinge_model)")
    for name, value in LOSS_WEIGHTS.items():
        p.add_argument(f"--{name}-weight", type=float, default=value)
    for name in IMK_WEIGHTS:
        p.add_argument(f"--{name.replace('_', '-')}-weight", type=float, default=0.0,
                       help="weight of this IMK consistency term (hinge_training); 0 = off")
    p.add_argument("--imk-indicator", choices=IMK_INDICATORS, default=IMK_DEFAULTS["imk_indicator"],
                   help="branch of the IMK terms from the predicted AND the reference moment (both) or the predicted alone")
    p.add_argument("--imk-ramp-epochs", type=int, default=IMK_DEFAULTS["imk_ramp_epochs"],
                   help="the IMK weights rise linearly from 0 at epoch 1 to full at epoch N + 1 (0 = full from the start)")
    p.add_argument("--story-weight", type=float, default=STORY_DEFAULTS["story_weight"],
                   help="weight of the story-drift Huber term (hinge_training.story_drift); 0 = off")
    p.add_argument("--early-stop-patience", type=int, default=EARLY_STOP_DEFAULTS["early_stop_patience"],
                   help="stop after this many epochs in a row without a new best monitored loss (0 = off)")
    p.add_argument("--run-cache", type=int, default=0, help="runs kept in memory per data set (0 = none; graphs are always kept)")
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--eval-chunk", type=int, default=512)
    p.add_argument("--evaluate-train", action=argparse.BooleanOptionalAction, default=True,
                   help="also evaluate the best model on the training buildings at the end")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--deterministic", action="store_true", help="ask cuDNN for deterministic kernels (slower)")
    p.add_argument("--max-rows", type=int, help="SMOKE ONLY: cut every record to this many clock rows")
    p.add_argument("--smoke-designs", nargs="*", default=[],
                   help="SMOKE ONLY: train on these training buildings' records only; no validation building is read")
    args = p.parse_args(argv)
    if args.role_split and args.hinge_cell != "gru":
        p.error("--role-split requires --hinge-cell gru")
    if args.early_stop_patience < 0:
        p.error("--early-stop-patience must be 0 (off) or a positive number of epochs")
    if not args.story_weight >= 0.0:
        p.error("--story-weight must be 0 (off) or positive")
    return args


def settings(args, inventory):
    out = {key: getattr(args, key) for key in ("hinge_cell", "lstm_cell_init", "seed", "epochs", "lr", "weight_decay",
                                               "lr_floor_fraction", "springs_per_step", "grad_clip", "blocks", "hidden",
                                               "graph_layers", "frame_hidden", "frame_layers", "frame_out",
                                               "hinge_embed", "hinge_hidden", "dropout", "max_rows", "smoke_designs",
                                               "deterministic", "plastic_head", "gate_gradient",
                                               "early_stop_patience", "story_weight", *ABLATION_DEFAULTS)}
    out.update({"inventory_sha256": inventory.sha256, "modal_slots": inventory.modal_slots if "modal" in args.blocks else None,
                "loss_weights": {name: getattr(args, f"{name}_weight") for name in LOSS_WEIGHTS},
                "imk_weights": {name: getattr(args, f"{name}_weight") for name in IMK_WEIGHTS},
                "imk_indicator": args.imk_indicator, "imk_ramp_epochs": args.imk_ramp_epochs})
    out["selection_rule"] = (STORY_SELECTION_RULE if out["story_weight"] > 0.0 else
                             IMK_SELECTION_RULE if imk_setting(out) else SELECTION_RULE)
    return out


def imk_setting(config):
    """The hinge_loss ``imk`` argument of a run configuration (None when every IMK weight is 0)."""
    weights = {name: float(value) for name, value in (config.get("imk_weights") or {}).items()}
    if not any(value > 0.0 for value in weights.values()):
        return None
    return {"weights": weights, "indicator": config.get("imk_indicator", "both")}


def imk_scale(epoch, ramp_epochs):
    """The factor on the IMK weights in an epoch: 0 at epoch 1, rising linearly to 1 at epoch ramp_epochs + 1."""
    return 1.0 if ramp_epochs <= 0 else min(1.0, (epoch - 1) / ramp_epochs)


def early_stop_reached(epoch, best_epoch, patience):
    """Whether ``patience`` epochs in a row have given no new best monitored loss (0 = early stopping off)."""
    return patience > 0 and best_epoch is not None and epoch - best_epoch >= patience


def split_samples(args, inventory):
    train, validation = list(inventory.samples["train"]), list(inventory.samples["validation"])
    if args.smoke_designs:
        unknown = sorted(set(args.smoke_designs) - set(inventory.data["train_designs"]))
        if unknown:
            raise SystemExit(f"--smoke-designs takes training buildings only; not training buildings: {unknown}")
        train = [key for key in train if inventory.info[key]["design_id"] in args.smoke_designs]
        validation = []
    return train, validation


def parameter_counts(model):
    """Trainable counts per module. The hinge subtotal excludes heads and FiLM generators."""
    def count(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    out = {name: count(module) for name, module in model.named_children()}
    out["total"] = count(model)
    cell_modules = ("hinge", "beam_gru", "col_gru", "hinge_start", "hinge_cell_start")
    out["hinge_cell_and_its_initializers"] = sum(out.get(name, 0) for name in cell_modules)
    return out


@torch.no_grad()
def validation_losses(model, dataset, device, weights, info, chunk, imk=None):
    """Per-record loss parts on every spring (the IMK terms at full weight when ``imk`` is given), their
    building-weighted means (the data loss among them selects the checkpoint), and the accuracy over every spring
    of every record (hinge_training.Accuracy; reported only, it selects nothing)."""
    model.eval()
    per_record, by_building, accuracy, story = [], {}, Accuracy(), StoryScore()
    for item in range(len(dataset)):
        key = dataset.samples[item]
        sample = to_device(dataset[item], device)
        output = model.predict(sample, chunk=chunk)
        _total, parts = hinge_loss(output, sample, None, weights, imk)
        accuracy.add(output, sample)
        story.add(output, sample)
        design = info[key]["design_id"]
        per_record.append({"design_id": design, "run_id": key[1], **parts})
        by_building.setdefault(design, []).append(parts)
    names = list(dict.fromkeys(name for rows in by_building.values() for r in rows for name in r))
    means = {name: float(np.mean([np.mean([r[name] for r in rows]) for rows in by_building.values()]))
             for name in names} if by_building else {}
    report = accuracy.summary()
    report["story"] = story.summary()
    return means, per_record, report


def accuracy_text(row):
    """The all-hinge accuracy of an epoch row for the epoch line, training / validation."""
    sides = [(row.get(name) or {}).get("all") or {} for name in ("train_accuracy", "validation_accuracy")]
    if not any(sides):
        return ""
    def pair(key):
        return "/".join("-" if side.get(key) is None else f"{side[key]:.2f}" for side in sides if side)
    story = ((row.get("validation_accuracy") or {}).get("story") or {}).get("r2")
    return (f"  R2 m {pair('moment_r2')} p {pair('plastic_r2')}  hit {pair('yield_recall')}"
            + ("" if story is None else f"  story {story:.3f}"))


def write_csv(path, rows):
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def final_evaluation(model, datasets, args, inventory, out_dir):
    out_dir.mkdir(exist_ok=True)
    resources = {}
    for name, dataset in datasets.items():
        if not len(dataset) or (name == "train" and not args.evaluate_train):
            continue
        examples_wanted = set()
        if name == "validation":
            by_intensity = {}
            for key in dataset.samples:
                meta = inventory.info[key]
                by_intensity.setdefault(meta["intensity"], (meta["design_id"], key[1]))
            examples_wanted = set(by_intensity.values())
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        records, examples = he.evaluate_records(model, dataset, args.device, inventory.info, args.eval_chunk, examples_wanted)
        seconds = time.perf_counter() - started
        resources[f"{name}_inference"] = {"records": len(records), "seconds": round(seconds, 1),
                                          "seconds_per_record": round(seconds / max(len(records), 1), 3),
                                          "peak_gpu_memory_gib": (round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
                                                                  if args.device.startswith("cuda") else None)}
        summary = he.aggregate(records)
        (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        (out_dir / f"{name}_records.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
        write_csv(out_dir / f"{name}_records.csv", [{"design_id": r["design_id"], "run_id": r["run_id"], "event": r["event"],
                                                    "intensity": r["intensity"], **he.flatten(r["summary"])} for r in records])
        write_csv(out_dir / f"{name}_by_building.csv", [{"design_id": d, **he.flatten(s)}
                                                       for d, s in summary["by_building"].items()])
        key_of = {(inventory.info[k]["design_id"], k[1]): k for k in dataset.samples}
        for (design_id, run_id), example in examples.items():
            event = inventory.info[key_of[(design_id, run_id)]]["event"]
            he.plot_example(out_dir / f"example_{design_id}_{run_id}.png", example,
                            f"{design_id} / {run_id} ({event}) - best {args.hinge_cell.upper()} model, seed {args.seed}")
            try:                                               # IMK-derived hysteresis beside it (2026-11-24)
                he.plot_example_imk(out_dir / f"example_imk_{design_id}_{run_id}.png", example,
                                    f"{design_id} / {run_id} ({event}) - best {args.hinge_cell.upper()} model, "
                                    f"seed {args.seed}, IMK hysteresis")
            except ImportError as error:
                print(f"IMK example figure skipped: {error}", flush=True)
        overall = summary["overall_buildings_weighted_equally"].get("all", {})
        print(f"{name}: {summary['records']} records of {summary['buildings']} buildings | moment rmse "
              f"{overall.get('moment_rmse')} | plastic rmse {overall.get('plastic_rmse')} | yield recall "
              f"{overall.get('yield_recall')}", flush=True)
    return resources


def main(argv=None):
    args = parse(argv)
    out = args.output
    if args.resume:
        if not (out / "last.pt").is_file() or not (out / "config.json").is_file():
            raise SystemExit(f"refused: --resume needs {out / 'last.pt'} and {out / 'config.json'}")
    elif out.exists():
        raise SystemExit(f"refused: {out} exists (use --resume to continue a run in it)")
    if args.max_rows or args.smoke_designs:
        print("SMOKE RUN: --max-rows or --smoke-designs is set; this is not the study's training run", flush=True)
    torch.backends.cudnn.benchmark = False
    if args.deterministic:
        torch.backends.cudnn.deterministic = True

    print("checking the frozen inventory (every file digest) ...", flush=True)
    inventory = st.load_inventory(args.inventory, verify=True)
    config = settings(args, inventory)
    train, validation = split_samples(args, inventory)
    if not train:
        raise SystemExit("no training sample")
    slots = config["modal_slots"]
    statistics = fit_statistics(graphs_of(train, args.blocks, slots).values())
    datasets = {"train": HingeDataset(train, statistics, args.blocks, args.max_rows, cache_runs=args.run_cache, modal_slots=slots),
                "validation": HingeDataset(validation, statistics, args.blocks, args.max_rows, cache_runs=args.run_cache,
                                           modal_slots=slots)}
    first = datasets["train"][0]
    model = HingeModel(node_dim=first["node_x"].shape[1], edge_dim=first["edge_attr"].shape[1],
                       spring_dim=first["spring_x"].shape[1], global_dim=first["global_x"].shape[0],
                       motion_dim=first["ground_motion"].shape[1], hidden=args.hidden, graph_layers=args.graph_layers,
                       frame_hidden=args.frame_hidden, frame_layers=args.frame_layers, frame_out=args.frame_out,
                       hinge_embed=args.hinge_embed, hinge_hidden=args.hinge_hidden, dropout=args.dropout,
                       hinge_cell=args.hinge_cell, lstm_cell_init=args.lstm_cell_init,
                       role_split=args.role_split, film=args.film, story_context=args.story_context,
                       plastic_head=args.plastic_head, gate_gradient=args.gate_gradient).initialize(args.seed).to(args.device)
    weights = {**config["loss_weights"], "story": config["story_weight"]}
    imk = imk_setting(config)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max(args.epochs, 1),
                                                          eta_min=args.lr_floor_fraction * args.lr)
    st.seed_everything(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    spring_inputs = list(datasets["train"].design(train[0][0])[1].spring_names)
    sources = st.source_identity(SOURCES)
    history, best, best_epoch, start_epoch, resume_log = [], float("inf"), None, 1, []
    best_state = None                                     # the best weights, kept inside every last.pt as well
    stopped_early = False                                 # the run ended before its last epoch (early_stop_reached)

    if args.resume:
        saved = st.load_checkpoint(out / "last.pt")                # on the CPU; the states are copied to the device
        previous = {**IMK_DEFAULTS, **HEAD_DEFAULTS, **EARLY_STOP_DEFAULTS, **STORY_DEFAULTS,
                    **ABLATION_DEFAULTS, **saved["settings"]}
        different = st.incompatibilities(previous, config, RESUME_KEYS)
        if different:
            raise SystemExit(f"refused: --resume with different settings: {different}")
        for key in ("spring_mean", "spring_std", "edge_mean", "edge_std", "global_mean", "global_std"):
            if not np.array_equal(saved["statistics"][key], statistics[key]):
                raise SystemExit(f"refused: the input statistics ({key}) differ from the run's")
        if saved["spring_inputs"] != spring_inputs:
            raise SystemExit("refused: the spring input schema differs from the run's")
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        schedule.load_state_dict(saved["schedule"])
        st.restore_random_state(saved["random_state"], generator)
        best, best_epoch, start_epoch = saved["best"], saved["best_epoch"], saved["epoch"] + 1
        best_state = saved["best_model"]
        history = list(saved["history"])                   # the history of the checkpoint, not of history.json
        stopped_early = bool(history and history[-1].get("stopped_early"))
        log_path = out / "resume_log.json"
        resume_log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else []
        changed = sorted(k for k, v in sources.items() if saved["sources"].get(k) != v)
        resume_log.append({"resumed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "from_epoch": saved["epoch"],
                           "device": args.device, "source_files_changed_since_start": changed})
        st.write_json_atomically(log_path, resume_log)
        print(f"resuming after epoch {saved['epoch']} (best {best:.6f} at epoch {best_epoch})"
              + (f"; source files changed since the start: {changed}" if changed else ""), flush=True)
    else:
        out.mkdir(parents=True)
        (out / "checkpoints").mkdir()
        environment = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                       "device": args.device, "device_name": (torch.cuda.get_device_name(0) if args.device.startswith("cuda")
                                                              else platform.processor())}
        record = {"settings": config, "inventory": str(args.inventory), "run_cache": args.run_cache,
                  "checkpoint_every": args.checkpoint_every, "eval_chunk": args.eval_chunk,
                  "samples": {"train": len(train), "validation": len(validation)},
                  "buildings": {"train": len({inventory.info[k]["design_id"] for k in train}),
                                "validation": len({inventory.info[k]["design_id"] for k in validation})},
                  "model": model.config, "parameters": parameter_counts(model), "spring_inputs": spring_inputs,
                  "environment": environment, "sources": sources,
                  "lstm_cell_state": ("starts at zero" if args.lstm_cell_init == "zero" else "starts from a learned initializer")
                  if args.hinge_cell == "lstm" else "not applicable (GRU)",
                  "hinge_hidden_state": "starts from tanh(Linear(static hinge embedding)), the same initializer in both arms"}
        (out / "config.json").write_text(json.dumps(record, indent=1), encoding="utf-8")

    params = parameter_counts(model)
    print(f"{args.hinge_cell.upper()} arm, seed {args.seed} | training {len(train)} records of "
          f"{len({inventory.info[k]['design_id'] for k in train})} buildings, validation {len(validation)} | "
          f"parameters {params['total']:,} (hinge cell {params['hinge_cell_and_its_initializers']:,}) | {args.device}", flush=True)

    def save(path, epoch, with_best=True):
        st.save_checkpoint(path, model=model.state_dict(), model_config=model.config, optimiser=optimiser.state_dict(),
                           schedule=schedule.state_dict(), epoch=epoch, best=best, best_epoch=best_epoch,
                           best_model=best_state if with_best else None, history=history,
                           statistics=statistics, blocks=list(args.blocks), modal_slots=slots, spring_inputs=spring_inputs,
                           settings=config, inventory_sha256=inventory.sha256, sources=sources,
                           random_state=st.capture_random_state(generator))

    for epoch in (() if stopped_early else range(start_epoch, args.epochs + 1)):
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        lr_used = optimiser.param_groups[0]["lr"]          # the rate of this epoch (the schedule steps at its end)
        scale = imk_scale(epoch, config["imk_ramp_epochs"])
        imk_step = {**imk, "scale": scale} if imk else None
        started = time.perf_counter()
        model.train()
        totals, accuracy = {}, Accuracy()
        for item in torch.randperm(len(datasets["train"]), generator=generator).tolist():
            sample = to_device(datasets["train"][item], args.device)
            springs = sample["spring_x"].shape[0]
            index = torch.randperm(springs, generator=generator)[:min(springs, args.springs_per_step)].to(args.device)
            output = model(sample, index)
            loss, parts = hinge_loss(output, sample, index, weights, imk_step)
            accuracy.add(output, sample, index)             # on the springs of this step, before the step is taken
            if not torch.isfinite(loss):
                raise SystemExit(f"stopped: non-finite loss at epoch {epoch} on {datasets['train'].samples[item]}")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(norm):
                raise SystemExit(f"stopped: non-finite gradient at epoch {epoch}")
            optimiser.step()
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value
        schedule.step()
        train_seconds = time.perf_counter() - started
        row = {"epoch": epoch, "lr": lr_used, "train_seconds": round(train_seconds, 1),
               "train": {key: value / len(datasets["train"]) for key, value in totals.items()},
               "train_accuracy": accuracy.summary()}
        if imk:
            row["imk_scale"] = scale
        if len(datasets["validation"]):
            v_started = time.perf_counter()
            row["validation"], row["validation_records"], row["validation_accuracy"] = validation_losses(
                model, datasets["validation"], args.device, weights, inventory.info, args.eval_chunk, imk)
            row["validation_seconds"] = round(time.perf_counter() - v_started, 1)
        losses = row.get("validation", row["train"])
        monitored = losses.get("data_total", losses["total"])          # the data loss: the total when IMK is off
        row["monitored"] = "validation (buildings weighted equally)" if "validation" in row else "training"
        if args.device.startswith("cuda"):
            row["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        try:
            import psutil
            row["process_memory_gib"] = round(psutil.Process().memory_info().rss / 2 ** 30, 3)
        except Exception:                                   # noqa: BLE001 -- psutil missing: memory not recorded
            pass
        improved = monitored < best
        if improved:
            best, best_epoch = monitored, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row["best_epoch"] = best_epoch
        stopped_early = epoch < args.epochs and early_stop_reached(epoch, best_epoch, args.early_stop_patience)
        if stopped_early:
            row["stopped_early"] = True                    # before last.pt, so a resume knows the training has ended
        history.append(row)
        # last.pt first (it carries the best weights and the history), then the files derived from it: a stop between
        # two writes leaves last.pt consistent, and resume rebuilds everything from it
        save(out / "last.pt", epoch)
        st.write_json_atomically(out / "history.json", history)
        if improved:
            save(out / "best.pt", epoch, with_best=False)
        if args.checkpoint_every and epoch % args.checkpoint_every == 0:
            save(out / "checkpoints" / f"epoch_{epoch:04d}.pt", epoch)
        print(f"epoch {epoch:>4}  train {row['train']['total']:.5f}"
              + (f"  validation {row['validation']['total']:.5f}" if "validation" in row else "")
              + accuracy_text(row)
              + f"  best {best_epoch}  {train_seconds:.0f}+{row.get('validation_seconds', 0):.0f} s"
              + (f"  gpu {row['peak_gpu_memory_gib']:.2f} GiB" if "peak_gpu_memory_gib" in row else ""), flush=True)
        if stopped_early:
            print(f"stopped early after epoch {epoch}: no new best monitored loss for {args.early_stop_patience} epochs "
                  f"(best {best:.6f} at epoch {best_epoch})", flush=True)
            break

    if (out / "resources.json").is_file():
        print("resources.json exists: training is complete and evaluated; nothing to do", flush=True)
        return 0
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for leftover in ("evaluation", "evaluation.partial"):
        if (out / leftover).exists():                       # an evaluation that was stopped: kept aside, never removed
            (out / leftover).rename(out / f"{leftover}.incomplete_{stamp}")
            print(f"an incomplete {leftover}/ was moved aside; the final evaluation runs again", flush=True)
    final = st.load_checkpoint(out / "last.pt")
    if ((final["epoch"] != args.epochs and not stopped_early) or final["best_epoch"] != best_epoch
            or final["best_model"] is None):
        raise SystemExit("refused: last.pt is not the end of this run's training; resume it first")
    model.load_state_dict(final["best_model"])               # the best weights as last.pt records them
    resources = final_evaluation(model, datasets, args, inventory, out / "evaluation.partial")
    (out / "evaluation.partial").rename(out / "evaluation")
    epoch_rows = [r for r in history if "train_seconds" in r]
    resources.update({"parameters": params, "best_epoch": best_epoch, "best_monitored_loss": best,
                      "epochs": len(history), "stopped_early": stopped_early,
                      "early_stop_patience": args.early_stop_patience, "train_seconds_per_epoch_median": float(np.median([r["train_seconds"] for r in epoch_rows])),
                      "validation_seconds_per_epoch_median": (float(np.median([r["validation_seconds"] for r in epoch_rows]))
                                                              if any("validation_seconds" in r for r in epoch_rows) else None),
                      "peak_gpu_memory_gib_training": max((r.get("peak_gpu_memory_gib") or 0) for r in epoch_rows),
                      "process_memory_gib_max": max((r.get("process_memory_gib") or 0) for r in epoch_rows)})
    st.write_json_atomically(out / "resources.json", resources)     # the completion marker, written last
    return 0


if __name__ == "__main__":
    sys.exit(main())
