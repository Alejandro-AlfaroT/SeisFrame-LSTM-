"""The force screens of the exported samples under a sample root (2026-11-15), one row per run; reads only.

    python screen_summary.py SAMPLE_ROOT OUT.csv

Lists every run the sample readers list (<design>/runs/<run_id>.npz with its .json) and writes OUT.csv with the screen
of each (export_design.py run --force-screen; Analysis.Force_Envelope.sample_screen): the status ("flagged", "clear",
"incomplete", or "not screened" for a run exported without the screen), the rows over phi Vn, whether the run's rows
file is there, and per action the largest peak over phi Vn with its location; with the analysis completion and the
motion. Prints the count of runs by
status. A flagged run is listed, never removed: which runs a dataset keeps is decided where the dataset is assembled.
Refuses an existing OUT.csv.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

RC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RC_ROOT))
from Data_Generation import Hinge_Sample as hs                                 # noqa: E402

KINDS = ("beam_shear", "column_shear", "joint_shear")
NOT_SCREENED = "not screened"


def where(at):
    """One line for the location of a screen row (its compact form)."""
    if not at:
        return None
    if at.get("kind") == "joint_shear":
        return f"joint {at.get('node')} {at.get('axis')}, level {at.get('level')} ({at.get('location')})"
    return f"member {at.get('tag')} {at.get('component')}, story {at.get('story')} ({at.get('location')})"


def run_row(folder, run_id, meta):
    screen = meta.get("force_screen")
    analysis, motion = meta.get("analysis") or {}, meta.get("ground_motion") or {}
    rows_file = (screen or {}).get("rows_file")
    row = {"design_id": folder.name, "run_id": run_id, "peer_result_id": meta.get("peer_result_id"),
           "scale_factor": motion.get("scale_factor"), "analysis_completed": analysis.get("completed"),
           "screen_status": screen["status"] if screen else NOT_SCREENED,
           "rows_over_phi_vn": screen.get("rows_over_design") if screen else None,
           "rows_file_present": (folder / hs.RUNS_DIR / rows_file).is_file() if rows_file else None,
           "reasons": "; ".join(screen.get("reasons") or []) if screen else None}
    for kind in KINDS:
        part = ((screen or {}).get("summary") or {}).get(kind) or {}
        row[f"{kind}_largest_peak_over_phi_vn"] = part.get("largest_peak_over_design")
        row[f"{kind}_rows_over_phi_vn"] = part.get("rows_over_design")
        row[f"{kind}_largest_at"] = where(part.get("largest_at"))
    return row


def collect(root):
    rows = []
    for design_json in sorted(Path(root).glob(f"*/{hs.DESIGN_JSON}")):
        folder = design_json.parent
        for run_id in hs.list_runs(folder):
            meta = json.loads((folder / hs.RUNS_DIR / f"{run_id}.json").read_text(encoding="utf-8"))
            rows.append(run_row(folder, run_id, meta))
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    root, out = Path(argv[0]), Path(argv[1])
    if out.exists():
        print(f"refused: {out} exists")
        return 2
    rows = collect(root)
    if not rows:
        print(f"no run under {root}")
        return 1
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(row["screen_status"] for row in rows)
    print(f"{len(rows)} runs: " + ", ".join(f"{status} {n}" for status, n in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
