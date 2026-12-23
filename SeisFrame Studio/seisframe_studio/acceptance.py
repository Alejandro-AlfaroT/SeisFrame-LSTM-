"""The first acceptance check: a training or validation building rebuilt by the program gives the same model inputs
and the same prediction as its stored sample.

    python -m seisframe_studio.acceptance --design sfp1000b_case_0413_o0030 [--run c2_peer151] [--checkpoint PATH]

The building is built by the program's own route (a worker process: saved record -> OpenSees model -> gravity ->
modes -> design part, into a new project), the motion is loaded from the record manifest by the program's motion
loader, and the prediction is made by the program's inference module. The reference is the training reader
(hinge_data.HingeDataset) on the stored sample, which is what the training and the case explorer use.

Rule (2026-11-25):
  R1  every graph array is identical, except spring_x, whose columns differ by at most 1e-4 after standardising
      (eigenvector round-off: 3.5e-5 measured on the mode-4 X share of sfp1000b_case_0037_o0001, 4e-6 of its value;
      the first two reports of 2026-11-25 passed at 1e-5),
      apart from the three mode-share columns that are eigen-solver rounding in every training building
      (inference.NOISE_INPUTS): there both builds must stay at rounding level (|value| <= 1e-6 of the building's
      largest mode share);
  R2  the applied motion, its folded form and the peak accelerations are identical to the stored sample's;
  R3  with those three columns taken from the stored sample, the prediction matches to 1e-5;
  R4  reported, not judged: the difference of the prediction with the rebuilt columns.
The report goes to acceptance/<date>_<design>_<run>/ (acceptance.json and acceptance.md); an existing report is never
replaced.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import paths

GRAPH_FIELDS = ("node_x", "edge_index", "edge_attr", "spring_joint", "spring_far", "spring_class", "spring_story",
                "spring_gravity_ratio", "floor_node", "floor_elevation", "global_x", "spring_backbone", "spring_present")
TOLERANCE_STANDARDISED = 1e-4
TOLERANCE_PREDICTION = 1e-5
NOISE_LEVEL = 1e-6


def build_in_worker(design_id, checkpoint, log):
    """Builds the design in a worker process (the program's route) and returns the new project id."""
    command = [paths.PYTHON, "-X", "utf8", "-B", "-m", "seisframe_studio.worker", "build", "--design", design_id,
               "--checkpoint", str(checkpoint)]
    process = subprocess.run(command, cwd=str(paths.STUDIO), env=paths.child_environment(1), capture_output=True,
                             text=True, encoding="utf-8")
    done = None
    for line in process.stdout.splitlines():
        if line.startswith("{"):
            event = json.loads(line)
            log(f"  worker: {event.get('text') or event.get('event')}")
            if event["event"] == "done":
                done = event
            if event["event"] == "error":
                raise RuntimeError(event["text"] + "\n" + event.get("trace", ""))
    if process.returncode or done is None:
        raise RuntimeError(f"the build worker failed ({process.returncode}): {process.stderr[-2000:]}")
    return done["project"], done["summary"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--design", required=True)
    parser.add_argument("--run", help="a recorded run of the building (default: its shortest)")
    parser.add_argument("--checkpoint", type=Path, default=paths.DEFAULT_CHECKPOINT)
    args = parser.parse_args(argv)
    paths.quiet_process(1)
    import torch
    torch.set_num_threads(1)
    from . import inference, motions
    from .surrogate import load
    paths.use_surrogate()
    from rc_hybrid_surrogate import hinge_data as hd

    lines = []

    def log(text):
        lines.append(text)
        print(text, flush=True)

    surrogate = load(args.checkpoint, threads=1)
    split = surrogate.inventory.require_allowed(args.design)
    entries = surrogate.inventory.samples(args.design)
    entry = (next(e for e in entries if e["run_id"] == args.run) if args.run else min(entries, key=lambda e: e["rows"]))
    folder = Path(entry["design_folder"])
    report_dir = paths.ACCEPTANCE / f"{time.strftime('%Y%m%d')}_{args.design}_{entry['run_id']}"
    if report_dir.exists():
        raise SystemExit(f"refused: {report_dir} exists")
    log(f"{args.design} / {entry['run_id']} ({split}, {entry['event']}), model {surrogate.label}")

    started = time.perf_counter()
    project_id, build_summary = build_in_worker(args.design, args.checkpoint, log)
    build_seconds = time.perf_counter() - started
    rebuilt_folder = paths.PROJECTS / project_id / "design"
    stored, rebuilt = inference.load_design(folder), inference.load_design(rebuilt_folder)
    g0, g1 = inference.graph_of(stored, surrogate), inference.graph_of(rebuilt, surrogate)

    # R1 graph arrays
    graph_rows, r1 = [], True
    for name in GRAPH_FIELDS:
        a, b = np.asarray(getattr(g0, name)), np.asarray(getattr(g1, name))
        same = a.shape == b.shape and np.array_equal(a, b)
        r1 &= same
        graph_rows.append({"array": name, "shape": list(a.shape), "identical": bool(same)})
    names = list(g0.spring_names)
    r1 &= names == list(g1.spring_names) == list(surrogate.spring_inputs)
    s0 = hd.standardise(g0, surrogate.statistics)[0]
    s1 = hd.standardise(g1, surrogate.statistics)[0]
    noise = [names.index(n) for n in inference.NOISE_INPUTS if n in names]
    other = [k for k in range(len(names)) if k not in noise]
    other_diff = float(np.abs(s0[:, other] - s1[:, other]).max())
    share_cols = [k for k, n in enumerate(names) if "_share_" in n and k not in noise]
    share_scale = float(np.abs(g0.spring_x[:, share_cols]).max())
    noise_rows = []
    for k in noise:
        level = max(float(np.abs(g0.spring_x[:, k]).max()), float(np.abs(g1.spring_x[:, k]).max())) / share_scale
        noise_rows.append({"input": names[k], "largest_raw_over_largest_share": level,
                           "largest_standardised_stored": float(np.abs(s0[:, k]).max()),
                           "largest_standardised_rebuilt": float(np.abs(s1[:, k]).max()),
                           "largest_standardised_difference": float(np.abs(s0[:, k] - s1[:, k]).max())})
    r1 &= other_diff <= TOLERANCE_STANDARDISED and all(r["largest_raw_over_largest_share"] <= NOISE_LEVEL for r in noise_rows)
    graph_rows.append({"array": "spring_x (all but the three noise columns, standardised)", "shape": list(s0.shape),
                       "identical": bool(np.array_equal(s0[:, other], s1[:, other])), "largest_difference": other_diff})

    # R2 motion
    run_meta = json.loads((folder / "runs" / f"{entry['run_id']}.json").read_text(encoding="utf-8"))
    gm = run_meta["ground_motion"]
    ax, ay, dt = motions.load_pair(gm["record_x"], gm["record_y"], gm["scale_factor"], gm.get("scale_factor_y"))
    with np.load(folder / "runs" / f"{entry['run_id']}.npz") as z:
        sx, sy = z["gm_acc_x_in_s2"], z["gm_acc_y_in_s2"]
    dataset = hd.HingeDataset([(folder, entry["run_id"])], surrogate.statistics, surrogate.blocks, None, cache_runs=False,
                              modal_slots=surrogate.modal_slots)
    reference = dataset[0]
    folded, peak, rows = inference.motion_inputs(ax, ay, dt)
    motion_rows = [
        {"item": "applied X component (in/s2, float32)", "identical": bool(sx.shape == ax.shape and np.array_equal(sx, ax))},
        {"item": "applied Y component (in/s2, float32)", "identical": bool(sy.shape == ay.shape and np.array_equal(sy, ay))},
        {"item": f"folded motion ({rows} rows)", "identical": bool(np.array_equal(folded, reference["ground_motion"].numpy()))},
        {"item": "peak accelerations", "identical": bool(np.array_equal(peak, reference["intensity"].numpy()))},
        {"item": "time step", "identical": bool(dt == float(gm["dt_sec"]))}]
    r2 = all(r["identical"] for r in motion_rows)

    # R3, R4 predictions
    mine = inference.model_sample(g1, surrogate.statistics, folded, peak)
    held = dict(mine)
    held["spring_x"] = mine["spring_x"].clone()
    held["spring_x"][:, noise] = reference["spring_x"][:, noise]
    with torch.no_grad():
        t0 = time.perf_counter()
        p_ref = surrogate.model.predict(reference, chunk=96)
        t1 = time.perf_counter()
        p_mine = surrogate.model.predict(mine, chunk=96)
        p_held = surrogate.model.predict(held, chunk=96)
    prediction_rows = []
    for name in ("moment_ratio", "plastic", "floor_drift"):
        largest = float(p_ref[name].abs().max())
        d_held = float((p_ref[name] - p_held[name]).abs().max())
        d_mine = float((p_ref[name] - p_mine[name]).abs().max())
        prediction_rows.append({"output": name, "largest_value": largest, "difference_noise_columns_as_stored": d_held,
                                "difference_as_rebuilt": d_mine, "as_rebuilt_over_largest": d_mine / largest if largest else 0.0})
    r3 = all(r["difference_noise_columns_as_stored"] <= TOLERANCE_PREDICTION for r in prediction_rows)
    passed = bool(r1 and r2 and r3)

    report = {"schema": "seisframe_studio_acceptance_v1", "date": time.strftime("%Y-%m-%d %H:%M:%S"),
              "design_id": args.design, "split": split, "run_id": entry["run_id"], "event": entry["event"],
              "model": surrogate.describe(), "project": project_id, "build": build_summary,
              "seconds": {"build_in_worker": round(build_seconds, 1), "prediction_one_thread": round(t1 - t0, 2)},
              "rows": rows, "springs": int(stored.springs),
              "rules": {"R1_graph": bool(r1), "R2_motion": bool(r2), "R3_prediction_to_round_off": bool(r3)},
              "passed": passed, "graph": graph_rows, "noise_inputs": noise_rows, "motion": motion_rows,
              "prediction": prediction_rows}
    report_dir.mkdir(parents=True)
    (report_dir / "acceptance.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = [f"**Acceptance check: {args.design} / {entry['run_id']}**", "",
          f"{split} building, earthquake {entry['event'].replace('_', '')}, {stored.springs} hinges, {rows} clock rows. "
          f"Model {surrogate.label}. Built by the program in a worker process in {build_seconds:.0f} s "
          f"(project {project_id}). Result: **{'PASSED' if passed else 'NOT PASSED'}**.", "",
          "| Rule | Result |", "|---|---|",
          f"| R1 graph arrays identical (spring inputs to 1e-4 standardised; three noise inputs at rounding level) | {'pass' if r1 else 'fail'} |",
          f"| R2 motion, folded motion and peak accelerations identical | {'pass' if r2 else 'fail'} |",
          f"| R3 prediction to 1e-5 with the three noise inputs as stored | {'pass' if r3 else 'fail'} |", "",
          "| Output | Largest value | Difference, noise inputs as stored | Difference, as rebuilt | As rebuilt over largest |",
          "|---|---|---|---|---|"]
    for r in prediction_rows:
        md.append(f"| {r['output']} | {r['largest_value']:.4g} | {r['difference_noise_columns_as_stored']:.2g} | "
                  f"{r['difference_as_rebuilt']:.2g} | {100 * r['as_rebuilt_over_largest']:.2f} % |")
    md += ["", "| Noise input | Largest raw / largest mode share | Largest standardised, stored | Largest standardised, rebuilt |",
           "|---|---|---|---|"]
    for r in noise_rows:
        md.append(f"| {r['input']} | {r['largest_raw_over_largest_share']:.1e} | {r['largest_standardised_stored']:.3g} | "
                  f"{r['largest_standardised_rebuilt']:.3g} |")
    md += ["", "Units: moment ratio M / My; plastic rotation in 0.01 rad; floor drift in percent of floor elevation."]
    (report_dir / "acceptance.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (report_dir / "console.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"{'PASSED' if passed else 'NOT PASSED'}: R1 {r1}, R2 {r2}, R3 {r3}; report {report_dir}")
    for r in prediction_rows:
        log(f"  {r['output']:13s} as stored {r['difference_noise_columns_as_stored']:.2g}, as rebuilt "
            f"{r['difference_as_rebuilt']:.2g} ({100 * r['as_rebuilt_over_largest']:.2f} % of the largest value)")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
