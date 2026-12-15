"""Hinge training samples of one saved grouped design: its design part, and one response-history run (2026-11-12).

    python export_design.py design RECORD SAMPLE_ROOT --design-id ID [--damping-policy P]
    python export_design.py run    RECORD SAMPLE_ROOT --design-id ID --result-id N --scale F --diagnostic

RECORD is a saved grouped design record: ``records/oNNNN.json.gz`` of a design search or a ``grouped_design.json``.

``design`` installs the record under the analysis profile, builds the model, applies gravity, runs the eigen analysis
and writes the design part (Data_Generation.Hinge_Sample_Export.design_from_domain). No ground motion is applied.

``run`` does the same and then runs ONE nonlinear response-history analysis under the record pair with that PEER
result id, both components scaled by F, storing the hinge histories at every step, and writes the run part beside
the design part (written first if it is not there; compared with the built model if it is). This is an analysis that
can take many minutes for a large building; nothing in the repository starts it.

With ``--force-screen sample_peak_over_phi_vn_v1`` (2026-11-15) the run is observed for its member shears and joint
shears (Analysis.Force_Envelope; the observer reads the member forces the analysis queries anyway, so the analysis and
the run id are the same) and screened against the design strengths of the record: the run's description carries the
screen ("force_screen": flagged, clear or incomplete) and runs/<run_id>.force_screen.json.gz holds the envelope and
every row. A flagged run is written like any other.

The release of designs for generation (Design.SMRF_Qualification.GENERATION_RELEASE_READY) is not decided by this
tool. While that flag is False a run is refused unless --diagnostic is given, and the run then says in its
description that it is a diagnostic run of a design that has not been released.

The analysis holds its histories in preallocated arrays (``--history-storage arrays``, the default since 2026-11-16;
``lists`` is the earlier way). The files are the same bit for bit; the arrays take about a quarter of the memory.

``--solver umfpack`` (2026-11-16) solves the transient analysis with the sparse LU solver of OpenSees instead of the
banded solver (``band_general``, the default and the earlier analysis); the run's description then names it.

``design --damping-policy initial_modal_damping_cap_025_v1`` (2026-11-17) also establishes the capped damping policy
on the installed design as a run does, before the model is built: a design the policy refuses is refused (exit code
3) and no design part is written; otherwise the policy's record is written beside the design part
(damping_policy.json). A preflight thus finds a refused design before any run.

Exit codes: 0 done; 1 a run whose analysis did not complete (the run is written); 2 a refused job (an existing
output, a failed sample check); 3 a refused design (2026-11-17): the damping policy cannot be established on it
(DampingPolicyError) or the process could not get the memory it needed (MemoryError); no run is written. Every
refusal prints one line starting with 'refused:'.

Nothing existing is overwritten.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RC_ROOT))
import openseespy.opensees as ops                                              # noqa: E402
import Ground_Motion_Main as gm                                                # noqa: E402
import Structure_Parameters as sp                                              # noqa: E402
from Analysis import Damping_Policy as damping                                 # noqa: E402
from Analysis import Fixed_Design_Diagnostics as fdd                           # noqa: E402
from Analysis import Force_Envelope as fe                                       # noqa: E402
from Analysis import NTHA as ntha                                               # noqa: E402
from Data_Generation import Hinge_Sample as hs                                 # noqa: E402
from Data_Generation import Hinge_Sample_Export as export                      # noqa: E402
from Design import SMRF_Qualification as qualification                         # noqa: E402
from Design.Grouped_Record import load_saved_record                            # noqa: E402
from Loads.Ground_Motion import load_ground_motion_pair_by_result_id           # noqa: E402
from Model.Analysis_Profile import PROFILES, V2_FLEXURE                        # noqa: E402

SAME_EXACTLY = ("spring_material_tag", "spring_command")
SAME_DESIGN = SAME_EXACTLY + ("spring_gravity_moment_kip_in", "spring_gravity_rotation_rad")
SCREEN_SUFFIX = ".force_screen.json.gz"
DAMPING_JSON = "damping_policy.json"


def read_record(path):
    """(record, sha256 of the file) of a saved grouped design record, gzip or plain JSON."""
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    record = load_saved_record(path) if path.suffix == ".gz" else json.loads(path.read_text(encoding="utf-8"))
    return record, digest


def built_design(record_path, design_id, profile, damping_policy=None):
    """Installs the record, builds the model to its gravity state with its modes; returns what the two commands need.

    Under the capped damping policy (Analysis.Damping_Policy, 2026-11-14) the policy is established on the installed
    design first, in its own domains; its gravity-state periods must then be those of the model built here."""
    record, digest = read_record(record_path)
    # The process is put on the risk category the named profile is declared under (2026-11-12). The record must
    # then carry that category: the installation refuses another one, it is never relabelled.
    required_risk = ((PROFILES.get(profile) or {}).get("required_state") or {}).get("ASCE_RISK_CATEGORY")
    if required_risk is not None:
        sp.apply_risk_category(required_risk)
    overrides, site_check = fdd.install_record(record, design_id, profile)
    policy = damping.policy_id(damping_policy)
    damping_record = damping.measure_cap_policy() if policy == damping.POLICY_CAP_025 else None
    gravity, reference_modes, modes, _check, _tangent = gm.build_gravity_modal_state()
    if damping_record is not None:
        damping_record["gravity_state"]["matches_built_model"] = gravity_state_matches(damping_record, gravity, modes)
    arrays, meta = export.design_from_domain(design_id, modes, record=record, source={
        "record": str(record_path), "record_sha256": digest, "geometry_overrides": overrides,
        "analysis_profile_check": site_check.get("analysis_profile"), "risk_basis": site_check.get("risk_basis")})
    return arrays, meta, reference_modes, damping_record


def gravity_state_matches(damping_record, gravity, modes):
    """The damping policy's gravity state is the built model's: the same roof displacements of the gravity analysis
    (one deterministic solve) and the same periods to 1e-6 (the eigen analyses ask for different mode counts, which
    moves ARPACK's converged values in the ninth digit). Raises otherwise."""
    analysis = damping_record["gravity_state"]["analysis"] or {}
    same_solve = all(abs(float(analysis.get(k, 0.0)) - float(gravity.get(k, 0.0))) <= 1e-12 * max(1.0, abs(float(gravity.get(k, 0.0))))
                     for k in ("ux", "uy", "uz"))
    measured = damping_record["gravity_state"]["periods_sec"]
    built = [m.get("period") for m in modes if m.get("valid")][:len(measured)]
    periods = bool(built) and all(abs(a - b) <= 1e-6 * abs(b) for a, b in zip(built, measured))
    if not (same_solve and periods):
        raise hs.SampleError("the damping policy's gravity state is not the gravity state of the built model")
    return True


def write_or_compare(folder, arrays, meta):
    """Writes the design part, or checks that the one on disk is the built model. Returns True if it was written."""
    if not (folder / hs.DESIGN_JSON).exists():
        hs.write_design(folder, arrays, meta)
        return True
    existing, _ = hs.read_design(folder)
    for name in SAME_DESIGN:
        if existing[name].shape != arrays[name].shape:
            raise hs.SampleError(f"{folder.name}: {name} of the design on disk is not the built model; not mixed")
        # Tags and installed commands must be identical; the gravity state may differ by rounding between machines.
        same = (np.array_equal(existing[name], arrays[name]) if name in SAME_EXACTLY else
                np.allclose(existing[name], arrays[name], rtol=1e-9, atol=1e-9 * float(np.abs(arrays[name]).max())))
        if not same:
            raise hs.SampleError(f"{folder.name}: {name} of the design on disk is not the built model; not mixed")
    return False


def write_screen(path, envelope, screen):
    """The envelope and every screen row of one run (gzip JSON) beside it; an existing file is never replaced. It is
    written to <name>.partial and moved into place, so an interrupted write leaves nothing under the final name."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refused: {path.name} exists")
    partial = path.with_name(path.name + ".partial")
    with gzip.open(partial, "wt", encoding="utf-8") as stream:
        json.dump({"screen": screen, "envelope": envelope}, stream, default=hs._plain)
    os.replace(partial, path)


def write_damping_record(path, damping_record):
    """The damping policy's record of a design (JSON) beside its design part; an existing file is never replaced. It
    is written to <name>.partial and moved into place."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refused: {path.name} exists")
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(damping_record, indent=1, default=hs._plain), encoding="utf-8")
    os.replace(partial, path)


def command_design(args):
    # --damping-policy (2026-11-17): the policy is established as a run establishes it; a refusal raises
    # DampingPolicyError before anything is written (exit code 3 in main).
    policy = damping.policy_id(args.damping_policy) if args.damping_policy is not None else None
    arrays, meta, _, damping_record = built_design(args.record, args.design_id, args.profile, policy)
    ops.wipe()
    folder = args.sample_root / args.design_id
    written = hs.write_design(folder, arrays, meta)
    print(f"{args.design_id}: design written, {written['counts']}")
    if damping_record is not None:
        write_damping_record(folder / DAMPING_JSON, damping_record)
        gaps = ", ".join(f"{name} {state['spectrum_gap']:.4g}" for name, state in damping_record["completeness"].items())
        print(f"{args.design_id}: damping policy {damping_record['policy_id']} established: a0 {damping_record['a0']!r}, "
              f"a1 {damping_record['a1']!r}, {damping_record['retained_modes']} retained modes, spectrum gap {gaps}; "
              f"record in {DAMPING_JSON}")
    elif policy is not None:
        print(f"{args.design_id}: damping policy {policy}: nothing to establish before a run (the earlier rule)")
    return 0


def command_run(args):
    released = bool(qualification.GENERATION_RELEASE_READY)
    if not released and not args.diagnostic:
        print("refused: designs are not released for generation (GENERATION_RELEASE_READY is False). "
              "Give --diagnostic to run this design as a diagnostic run; the run will say so.")
        return 2
    folder = args.sample_root / args.design_id
    policy = damping.policy_id(args.damping_policy)
    run_id = args.run_id or (f"peer{int(args.result_id)}_s{args.scale:.4f}".replace(".", "p")
                             + ("_dc025" if policy == damping.POLICY_CAP_025 else ""))
    if (folder / hs.RUNS_DIR / f"{run_id}.npz").exists():
        print(f"refused: run {run_id} exists in {folder}")
        return 2
    screened = args.force_screen == fe.SAMPLE_SCREEN
    screen_file = folder / hs.RUNS_DIR / f"{run_id}{SCREEN_SUFFIX}"
    if screened and screen_file.exists():
        print(f"refused: the force screen of run {run_id} exists in {folder}")
        return 2
    arrays, meta, reference_modes, damping_record = built_design(args.record, args.design_id, args.profile, policy)
    written = write_or_compare(folder, arrays, meta)
    observer = record = None
    if screened:
        record, digest = read_record(args.record)
        if digest != meta["source"]["record_sha256"]:
            raise hs.SampleError("the record file changed while the model was built; the run is not screened")
        observer = fe.from_record(record, label=f"{args.design_id}/{run_id}")
    _key, record_x, record_y = load_ground_motion_pair_by_result_id(args.result_id, set_name=args.set_name,
                                                                   scale_factor=args.scale)
    started = time.perf_counter()
    if damping_record is None:
        damping_record = damping.legacy_record(reference_modes, args.damping_ratio)
        results = ntha.run_ntha(record_x, record_y=record_y, damping_ratio=args.damping_ratio, modal_results=reference_modes,
                                dt_factor=args.dt_factor, hinge_history_stride=1, damping_record=damping_record,
                                step_observer=observer,
                                linear_system=args.solver,
                                history_storage=args.history_storage)
    else:
        results = ntha.run_ntha(record_x, record_y=record_y, damping_ratio=damping_record["cap_ratio"],
                                modal_results=reference_modes, dt_factor=args.dt_factor, hinge_history_stride=1,
                                rayleigh_coefficients=(damping_record["a0"], damping_record["a1"]),
                                damping_record=damping_record, step_observer=observer,
                                linear_system=args.solver,
                                history_storage=args.history_storage)
    elapsed = time.perf_counter() - started
    if args.keep_full_rate and results["hinge_history_time"]:
        full = folder / hs.RUNS_DIR / f"{run_id}.full_rate.npz"
        full.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(full, hinge_tag_order=np.asarray(results["hinge_tag_order"]),
                            time_sec=np.asarray(results["hinge_history_time"], dtype=float),
                            rotation_rad=np.asarray(results["hinge_rotation_history"], dtype=float),
                            moment_kip_in=np.asarray(results["hinge_moment_history"], dtype=float),
                            gravity_rotation_rad=np.asarray(results["hinge_gravity_state"]["rotation"], dtype=float),
                            gravity_moment_kip_in=np.asarray(results["hinge_gravity_state"]["moment"], dtype=float))
    run, run_meta = export.run_from_results(
        results, arrays, record_x, record_y, dt_sec=record_x.dt_sec * args.dt_factor, check_rule=not args.no_rule_check,
        extra={"elapsed_sec": elapsed, "set_name": args.set_name, "peer_result_id": int(args.result_id),
               **ntha.linear_system_record(args.solver),
               "release": {"generation_release_ready": released,
                           "status": "released" if released else "diagnostic run of a design that has not been released"}})
    screen = None
    if screened:
        screen = fe.sample_screen(results["force_envelope"], record, completed=run_meta["analysis"]["completed"])
        run_meta["force_screen"] = fe.sample_screen_description(screen, rows_file=screen_file.name)
    done = hs.write_run(folder, run_id, run, run_meta)
    if screen is not None:
        try:
            write_screen(screen_file, results["force_envelope"], screen)
        except Exception as error:                          # the run is written: report, do not mask it
            print(f"warning: run {run_id} is written with its screen status, but its rows file {screen_file.name} "
                  f"was not ({type(error).__name__}: {error})")
    rule, analysis = done["rule_check"], done["analysis"]
    print(f"{args.design_id} / {run_id}: {done['counts']['springs']} springs, {done['counts']['rows']} rows, "
          f"{analysis['steps_completed']}/{analysis['steps_requested']} steps in {elapsed:.0f} s, "
          f"{analysis['recoveries']} recoveries ({analysis['subdivided_steps']} subdivided), "
          + ("rule check not made" if rule["passed"] is None else f"rule {rule['exact']}/{rule['checked']} exact, "
             f"worst {rule['worst_error_over_my']:.1e}")
          + (", design written" if written else "")
          + (f"; force screen {screen['status']}, {screen['rows_over_design']} rows over phi Vn" if screen else ""))
    return 0 if analysis["completed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("design", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("record", type=Path)
        sub.add_argument("sample_root", type=Path)
        sub.add_argument("--design-id", required=True)
        sub.add_argument("--profile", default=V2_FLEXURE)
    commands.choices["design"].add_argument(
        "--damping-policy", choices=damping.POLICIES, default=None,
        help="also establish this damping policy on the installed design, as a run does; a design the policy refuses "
             "is refused with exit code 3 and no design part is written (default: no policy is established)")
    run = commands.choices["run"]
    run.add_argument("--result-id", type=int, required=True, help="PEER result id of the record pair")
    run.add_argument("--set-name", default="peer_strong_63")
    run.add_argument("--scale", type=float, required=True, help="one scale factor for both components")
    run.add_argument("--dt-factor", type=float, default=0.5, help="analysis step over record step")
    run.add_argument("--damping-ratio", type=float, default=0.05,
                     help="the target ratio of the earlier rule (modes 1 and 3); not used by the capped policy")
    run.add_argument("--damping-policy", choices=damping.POLICIES, default=damping.POLICY_RAYLEIGH_MODES_1_3,
                     help="rayleigh_target_modes_1_3_v1 (default: the earlier rule) or initial_modal_damping_cap_025_v1 "
                          "(2.5 percent ceiling on the initial modal damping of the reference and gravity states)")
    run.add_argument("--force-screen", choices=fe.SAMPLE_SCREENS, default="none",
                     help="sample_peak_over_phi_vn_v1: observe the member and joint shears and flag the run when any "
                          "peak passes its design strength phi Vn (the run is written either way; the run id is the "
                          "same); none (default): no screen")
    run.add_argument("--run-id")
    run.add_argument("--diagnostic", action="store_true", help="run although designs are not released for generation")
    run.add_argument("--keep-full-rate", action="store_true", help="also keep the full-rate hinge histories of the run")
    run.add_argument("--no-rule-check", action="store_true")
    run.add_argument("--solver", choices=tuple(ntha.LINEAR_SYSTEMS), default=ntha.DEFAULT_LINEAR_SYSTEM,
                     help="linear system of the transient analysis: band_general (default, the earlier analysis) "
                          "or umfpack (sparse LU)")
    run.add_argument("--history-storage", choices=ntha.HISTORY_STORAGES, default="arrays",
                     help="arrays (default): preallocated float64 history arrays; lists: Python lists, the earlier "
                          "way (the same files, about four times the memory)")
    args = parser.parse_args(argv)
    try:
        return command_design(args) if args.command == "design" else command_run(args)
    except (hs.SampleError, FileExistsError) as error:
        print(f"refused: {type(error).__name__}: {error}")
        return 2
    except (damping.DampingPolicyError, MemoryError) as error:
        # A refused design (2026-11-17): the damping policy cannot be established on it, or the process could not get
        # the memory it needed. Exit code 3, apart from a refused job (2) and an incomplete analysis (1); no run is
        # written.
        print(f"refused: {type(error).__name__}: {str(error) or 'the process could not get the memory it needed'}")
        return 3


if __name__ == "__main__":
    sys.exit(main())
