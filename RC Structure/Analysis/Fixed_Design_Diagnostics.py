"""Fixed-design diagnostics on a saved record: a direction-explicit pushover, or one ground-motion pair with full-rate hinge loops.

    python Analysis/Fixed_Design_Diagnostics.py pushover --root D:/StructGNN_outputs/dv150_v10 --case case_0074 \
        --runs y+ --output-root <folder> [--du 0.05 --max-steps 1200 --target-drift 0.04 \
        --gravity-dead 1.0 --gravity-live 0.25 --pattern elf]

    python Analysis/Fixed_Design_Diagnostics.py ground-motion --root D:/StructGNN_outputs/dv150_v10 --case case_0074 \
        --result-id 11 --set-name peer_strong_63 --scale 1.0 --output-root <isolated folder> \
        [--damping-ratio 0.05 --rayleigh-mode-i 0 --rayleigh-mode-j 2 --dt-factor 1.0 --x-only --plot-limit 24 \
         --member-material IMKBilin]

Both commands read <root>/<case>/design.json and hash it, apply the record's
OWN geometry (record["geometry"]) and seismic site (record["seismic"]: the
named entry is applied, then SDS, SD1, S1 and R are checked value by value)
-- no generation plan is consulted -- and install the saved design
explicitly (Design_Driver.apply_design: sections, cage, hoops, slab,
transfer, slab reinforcement; no cache loading, no source-identity check,
no redesign). The saved record is read only and its hash is checked again at
the end. One worker, isolated output. Diagnostic evidence about the declared
model, kept apart from design qualification and training data.

pushover: Analysis.Pushover_Diagnostic.run_diagnostic for each requested run
in sequence, writing <output-root>/<case>/<run>/summary.json and steps.jsonl
plus a manifest with the record's SHA-256 and the current source identity.

ground-motion, in order: build the current IMK model with the production
NTHA conventions (Ground_Motion_Main.build_gravity_modal_state: elastic
reference modal analysis, D + L gravity at factor 1.0 through the saved slab
transfer, then the post-gravity modal diagnostic); measure the gravity
state; verify the installed sections, reinforcement, slab and hinge registry
against the record (per member, end and sign for the beam strengths);
attach a full-rate material recorder to every hinge spring in the domain;
load the record pair with its component ids; run Analysis.NTHA.run_ntha
with Rayleigh damping from the reference modes; save the production
outputs; read the recorders within the retained window; evaluate every
spring against its own installed backbone (path-aware and virgin-backbone
yield calls; native capping My/Kh + dp and the retained native du per sign,
Analysis/Hinge_Hysteresis_Diagnostic); justify a history stride against the full rate; plot the
yielded loops; write manifest.json. A failed or empty solve still writes the
manifest with the observed failure and no fabricated response.

Merged on 2026-09-25 from Design/Benchmark_Diagnostic.py (which used to take
the geometry and site from the generation plan; it now takes them from the
record like the ground-motion runner, as reviewed) and
Design/Pilot_Ground_Motion_Diagnostic.py (unchanged behaviour).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

RC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RC))
sys.path.insert(0, str(RC / "Data_Generation"))


# ---- shared preamble --------------------------------------------------------------------------------
def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(RC.parent), timeout=20).stdout.strip() or None
    except Exception:                                   # noqa: BLE001 -- identity is reported, never required
        return None


def read_record(root, case):
    """The saved record, its raw bytes and its path; the bytes are hashed by the callers.

    A case directory holds either a uniform record (design.json) or a grouped one (grouped_design.json);
    a directory with both is ambiguous and is refused.
    """
    candidates = [Path(root) / case / name for name in ("design.json", "grouped_design.json")]
    present = [path for path in candidates if path.exists()]
    if len(present) != 1:
        raise RuntimeError(f"{Path(root) / case} must hold exactly one design record (design.json or grouped_design.json); "
                           f"found {[path.name for path in present]}.")
    record_path = present[0]
    raw = record_path.read_bytes()
    return record_path, raw, json.loads(raw)


def install_record(record, case_label, profile_id=None):
    """Apply the record's own geometry and site (values checked), then install the saved design.

    The record's risk basis is checked against the configured one: a record that names another
    category or importance factor is refused, never relabelled. ``profile_id`` applies an analysis
    profile (Model/Analysis_Profile) after the design is installed; the record must have been
    designed for that profile and must carry its risk basis, so a Risk II or other-profile record
    cannot be run as a V2 case. Without a profile a record that predates the explicit risk basis is
    still installable for a legacy diagnostic, and the check says so.

    Returns the geometry overrides and the site check so the manifest can state both.
    """
    import Structure_Parameters as sp
    import Geometry_Overrides as go
    from Design import Design_Driver as driver

    geometry, seismic = record["geometry"], record["seismic"]
    overrides = {"NUM_BAY_X": int(geometry["num_bay_x"]), "NUM_BAY_Y": int(geometry["num_bay_y"]), "NUM_FLOOR": int(geometry["num_floor"]),
                 "STORY_H": float(geometry["story_h_in"]), "BAY_X": float(geometry["bay_x_in"]), "BAY_Y": float(geometry["bay_y_in"])}
    if geometry.get("ground_story_h_in") is not None:
        overrides["GROUND_STORY_H"] = float(geometry["ground_story_h_in"])
    go.apply_geometry_overrides(overrides, variant_name=case_label, emit=False)
    sp.apply_seismic_site(seismic["site_label"])
    site_check = {k: {"record": seismic[k], "installed": getattr(sp, attr), "match": math.isclose(float(seismic[k]), float(getattr(sp, attr)), rel_tol=1e-12)}
                  for k, attr in (("sds", "ASCE_SDS"), ("sd1", "ASCE_SD1"), ("s1", "ASCE_S1"), ("r", "ASCE_R"))}
    if not all(v["match"] for v in site_check.values()):
        raise RuntimeError(f"the named site entry does not reproduce the record's seismic values: {site_check}")
    if seismic.get("risk_category") is not None or seismic.get("importance_factor") is not None:
        try:
            basis = sp.seismic_design_basis(risk_category=seismic.get("risk_category"), importance_factor=seismic.get("importance_factor"))
        except ValueError as exc:
            raise RuntimeError(f"the record's risk basis is not the configured one: {exc} Redesign the case; do not relabel it.") from exc
        site_check["risk_basis"] = {"record": {"risk_category": seismic.get("risk_category"), "importance_factor": seismic.get("importance_factor")},
                                    "installed": {"risk_category": basis["risk_category"], "importance_factor": basis["importance_factor"]},
                                    "match": True}
    else:
        if profile_id:
            raise RuntimeError(f"the record carries no risk basis (designed before the explicit Risk Category / Ie basis); it cannot be "
                               f"run under profile {profile_id}. Redesign the case; do not relabel it.")
        site_check["risk_basis"] = {"record": None, "installed": {"risk_category": sp.ASCE_RISK_CATEGORY, "importance_factor": sp.ASCE_IE},
                                    "match": None,
                                    "note": "legacy record without a risk basis; a diagnostic of the saved design under the current sources, "
                                            "not a design of the configured risk category"}
    from Design.Grouped_Record import apply_record
    apply_record(record)                                    # a uniform or a grouped record, each by its own rules
    if profile_id:
        from Model.Analysis_Profile import PROFILES, apply_profile
        recorded = (((record.get("request_identity") or {}).get("policy") or {}).get("model_profile")) or {}
        designed_for = recorded.get("id")
        # A replay profile reinstalls designs made for the profile it replays (Analysis_Profile design_profile).
        accepted = {profile_id, (PROFILES.get(profile_id) or {}).get("design_profile")} - {None}
        if designed_for not in accepted:
            raise RuntimeError(f"the record was designed for profile {designed_for!r}, not {profile_id!r}; use the profile it was designed "
                               "for, or redesign the case.")
        installed = apply_profile(profile_id)
        site_check["analysis_profile"] = {"record": designed_for, "installed": installed["id"], "match": True,
                                          "model_differences": recorded_model_differences(recorded, installed)}
    return overrides, site_check


def recorded_model_differences(recorded, installed):
    """The governed and reported model keys whose value in the saved record's profile identity differs from the
    profile now installed. Reported, never applied and never refused: the saved design (sections, cage, slab) does
    not depend on these keys, and the reinstalled model is the CURRENT one. A key the record does not carry (for
    example IMK_MEMBER_SPRING_CALIBRATION in a design made before the 2026-10-29 freeze, whose springs followed the
    pre-freeze rule) is reported with record value None."""
    differences = []
    for part in ("settings", "state"):
        old, new = recorded.get(part) or {}, installed.get(part) or {}
        for key in sorted(set(old) | set(new)):
            if old.get(key) != new.get(key):
                differences.append({"key": key, "record": old.get(key), "installed": new.get(key)})
    return differences


def installed_material_calibrations():
    """Member springs per provenance calibration_id and per status, read from the hinge registry after the build
    (released and elastic ends excluded, as in Analysis_Profile.installed_topology): what the installed materials
    record, beside the configured IMK_CYCLIC_CALIBRATION_* constants of the manifest."""
    from Model.IMK_Hinges import hinge_registry
    ids, statuses = {}, {}
    for entry in hinge_registry().values():
        for end_materials in (entry.get("installed_materials") or {}).values():
            for material in (end_materials or {}).values():
                material = material or {}
                if material.get("released") or material.get("material_type") == "Elastic":
                    continue
                provenance = material.get("provenance") or {}
                key_id, key_status = str(provenance.get("calibration_id")), str(provenance.get("status"))
                ids[key_id] = ids.get(key_id, 0) + 1
                statuses[key_status] = statuses.get(key_status, 0) + 1
    return {"installed_material_calibration_ids": ids, "installed_material_calibration_statuses": statuses}


def parse_run(text):
    text = text.strip().lower()
    if len(text) != 2 or text[0] not in "xy" or text[1] not in "+-":
        raise argparse.ArgumentTypeError("runs are x+, x-, y+ or y-")
    return text[0], 1.0 if text[1] == "+" else -1.0


# ---- pushover ---------------------------------------------------------------------------------------
def run_pushover(args):
    from Design import Design_Driver as driver
    from Analysis.Pushover_Diagnostic import DiagnosticSettings, run_diagnostic

    record_path, raw, record = read_record(args.root, args.case)
    overrides, site_check = install_record(record, args.case, getattr(args, "profile", None))
    period = driver._model_period()
    out_root = Path(args.output_root) / args.case
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {"diagnostic_runner": "Analysis/Fixed_Design_Diagnostics.py pushover",
                "case": {"case_id": args.case, "geometry": overrides, "site_label": record["seismic"]["site_label"], "site_check": site_check,
                         "geometry_applied_from": "record['geometry']", "site_applied_from": "record['seismic']['site_label'], values checked"},
                "record": str(record_path), "record_sha256": hashlib.sha256(raw).hexdigest(), "record_bytes": len(raw),
                "schema_version": record.get("schema_version"), "request_identity_sha256": (record.get("request_identity") or {}).get("sha256"),
                "model_period_sec": period, "source_identity": driver.source_sha256(), "git_head": git_head(),
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": {}}
    for direction, sign in args.runs:
        name = f"{direction}{'+' if sign > 0 else '-'}"
        settings = DiagnosticSettings(direction=direction, sign=sign, load_pattern=args.pattern, model_period_sec=period,
                                      gravity_dead_factor=args.gravity_dead, gravity_live_factor=args.gravity_live,
                                      du_in=args.du, max_steps=args.max_steps, target_roof_drift_ratio=args.target_drift,
                                      stop_on_strength_loss_fraction=args.stop_fraction, record_every=args.record_every,
                                      label=args.label or f"{args.case} {name}")
        print(f"[{args.case}] run {name}: du {args.du} in, {args.max_steps} steps max, target drift {args.target_drift}, "
              f"gravity D x {args.gravity_dead} + L x {args.gravity_live}, pattern {args.pattern}", flush=True)
        summary = run_diagnostic(settings, out_root / name, verbose=args.verbose)
        # The run's event classification follows its diagnostic version (v2: installed native spring points per sign,
        # frozen IMK V2 calibration, 2026-10-29), so event counts of different versions are never compared silently.
        manifest["runs"][name] = {"diagnostic_version": summary["diagnostic_version"],
                                  "stop_reason": summary["stop_reason"], "completed_steps": summary["completed_steps"],
                                  "peak_base_shear_kip": summary["peak_base_shear_kip"], "checks": summary["checks"],
                                  "event_count": summary["event_count"], "elapsed_sec": summary["elapsed_sec"]}
        print(f"[{args.case}] {name}: {summary['stop_reason']} after {summary['completed_steps']} steps, peak base shear "
              f"{summary['peak_base_shear_kip']:.2f} kip, checks all_pass={summary['checks']['all_pass']}", flush=True)
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["record_sha256_after"] = sha256_file(record_path)
    manifest["record_unchanged"] = manifest["record_sha256"] == manifest["record_sha256_after"]
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


# ---- ground motion ----------------------------------------------------------------------------------
def run_ground_motion(args):
    import openseespy.opensees as ops
    import Structure_Parameters as sp
    from Design import Design_Driver as driver
    from Analysis.NTHA import run_ntha
    from Analysis import Hinge_Hysteresis_Diagnostic as hd
    from Loads.Ground_Motion import load_ground_motion_pair_by_result_id, summarize_record, significant_duration_5_95, find_manifest_row
    import Ground_Motion_Main as gm

    started = time.time()
    record_path, raw, record = read_record(args.root, args.case)
    sha_before = hashlib.sha256(raw).hexdigest()
    out = Path(args.output_root) / args.case / f"peer_{args.result_id}_scale_{args.scale:g}{'_x_only' if args.x_only else ''}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"output folder {out} is not empty; the pilot writes into a fresh folder only")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"diagnostic_version": hd.DIAGNOSTIC_VERSION, "diagnostic_runner": "Analysis/Fixed_Design_Diagnostics.py ground-motion",
                "label": args.label, "case_id": args.case,
                "record_path": str(record_path), "record_sha256_before": sha_before, "status": "started"}

    def write_manifest():
        manifest["record_sha256_after"] = sha256_file(record_path)
        manifest["record_unchanged"] = manifest["record_sha256_before"] == manifest["record_sha256_after"]
        manifest["elapsed_sec"] = time.time() - started
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")

    try:
        # --- geometry and site from the record itself, then the saved design ------------------------------
        from Model import Analysis_Profile as ap
        from Analysis import Hinge_Moment_Rotation as hmr
        profile_id = getattr(args, "profile", None)
        overrides, site_check = install_record(record, args.case, profile_id)
        # An explicit diagnostic choice, never a mutation of the saved design. The default is the
        # production material, so the runner exercises what generation would install.
        from Data_Generation.Graph_Exporter import installed_deterioration_policy
        sp.IMK_MATERIAL_TYPE = args.member_material if args.member_material is not None else sp.IMK_MATERIAL_TYPE
        if profile_id:
            problems = ap.configuration_problems(profile_id)
            if problems:
                raise RuntimeError(f"the requested settings contradict profile {profile_id}: " + "; ".join(problems))
        if getattr(args, "hinge_history_stride", None) is not None:
            if args.hinge_history_stride < 1:
                raise RuntimeError("--hinge-history-stride must be at least 1")
            if profile_id and args.hinge_history_stride != sp.NTHA_HINGE_HISTORY_STRIDE:
                raise RuntimeError(f"--hinge-history-stride {args.hinge_history_stride} contradicts profile {profile_id} "
                                   f"(stride {sp.NTHA_HINGE_HISTORY_STRIDE})")
        hinge_stride = int(args.hinge_history_stride if getattr(args, "hinge_history_stride", None) is not None
                           else sp.NTHA_HINGE_HISTORY_STRIDE)
        manifest["analysis_profile"] = ap.profile_identity()
        manifest["hinge_history_stride"] = hinge_stride
        deterioration_mode = getattr(sp, "IMK_DETERIORATION_MODE", "direct")
        diagnostic_a_mode = sp.IMK_MATERIAL_TYPE == "IMKPeakOriented" and deterioration_mode == "direct"
        if diagnostic_a_mode:
            # The 2026-09-22 provisional A-mode values belong to the direct convention only. Under
            # haselton_2008 the A and K modes are suppressed (1e12) whatever these constants say,
            # so overriding them there would only misreport the identity.
            sp.IMK_LAMBDA_A, sp.IMK_C_A = 10.0, 1.0
            sp.IMK_CYCLIC_CALIBRATION_ID = "peak_oriented_diagnostic_defaults_20260922"
            sp.IMK_CYCLIC_CALIBRATION_STATUS = "provisional_not_experimentally_calibrated"
        manifest["member_material_profile"] = {
            "material_type": sp.IMK_MATERIAL_TYPE, "energy_convention": sp.IMK_ENERGY_CONVENTION,
            "deterioration_mode": deterioration_mode,
            "installed_deterioration": installed_deterioration_policy(),
            # The configured cyclic constants. They name what is installed only in direct deterioration mode without a
            # backbone lambda; the frozen calibration (2026-10-29) and the Haselton route write their own id and status
            # into each material's provenance, tallied below once the model is built.
            "configured_cyclic_calibration_id": sp.IMK_CYCLIC_CALIBRATION_ID,
            "configured_cyclic_calibration_status": sp.IMK_CYCLIC_CALIBRATION_STATUS,
            "installed_material_calibration_ids": None, "installed_material_calibration_statuses": None,
            "lamda_a": sp.IMK_LAMBDA_A if diagnostic_a_mode else None,
            "c_a": sp.IMK_C_A if diagnostic_a_mode else None,
            "energy_mapping_mode": sp.IMK_ENERGY_MAPPING_MODE,
            # The configured member-to-native spring calibration (frozen IMK V2 calibration, 2026-10-29, or the
            # explicit legacy replay); what the installed materials record follows once the model is built (below).
            "member_spring_calibration": getattr(sp, "IMK_MEMBER_SPRING_CALIBRATION", None),
            "installed_member_spring_calibrations": None,
            "joint_model_configured": sp.JOINT_MODEL,
            # Stated from the installed model once it is built (below), not from the configuration.
            "joint_springs_installed": None,
        }
        record_identity = record.get("request_identity") or {}
        record_sources = record_identity.get("source_sha256") or {}
        current_sources = driver.source_sha256()
        changed_sources = sorted(k for k in set(record_sources) | set(current_sources) if record_sources.get(k) != current_sources.get(k))
        manifest.update({
            "geometry_applied_from": "record['geometry']", "geometry": overrides, "site_applied_from": "record['seismic']['site_label'], values checked",
            "site_check": site_check,
            "identity": {"record_schema_version": record.get("schema_version"), "record_request_identity_sha256": record_identity.get("sha256"),
                         "record_qualification_accepted": (record.get("qualification") or {}).get("accepted"),
                         "record_design_source_files": len(record_sources), "current_source_files": len(current_sources),
                         "source_files_changed_since_design": changed_sources, "source_files_changed_count": len(changed_sources),
                         "current_source_sha256": current_sources, "git_head": git_head(),
                         "basis": "a fixed-design diagnostic under the CURRENT model and sources; the record was designed under its own "
                                  "request identity, whose source hashes are compared file by file above"}})

        # --- model, gravity, verification, recorders --------------------------------------------------------
        gravity, reference_modal, post_modal, reference_check, tangent_check = gm.build_gravity_modal_state()
        # What the domain and the registries actually hold: member hinges, joint springs, face interfaces.
        topology = ap.verify_installed_domain(profile_id)
        manifest["installed_topology"] = topology
        manifest["member_material_profile"]["joint_springs_installed"] = bool(topology["joint_springs_installed"])
        manifest["member_material_profile"]["face_slip_interfaces_registered"] = topology["face_slip_interfaces_registered"]
        # Springs per calibration id, read from each installed material's own provenance (released ends excluded).
        manifest["member_material_profile"]["installed_member_spring_calibrations"] = topology["installed_member_spring_calibrations"]
        manifest["member_material_profile"].update(installed_material_calibrations())
        if profile_id and not topology["consistent"]:
            raise RuntimeError(f"the installed model does not match profile {profile_id}: " + "; ".join(topology["problems"]))
        verification = hd.verify_installed_design(record)
        audit, inventory, hinges = hd.run_audit()
        gravity_measured = hd.measured_gravity_state(inventory)
        coverage = hd.attach_hinge_recorders(out / "recorders", hinges)
        joint_coverage = None
        if getattr(args, "joint_loops", False):
            from Analysis import Joint_Loops_Diagnostic as jl
            joint_coverage = jl.attach_joint_recorders(out / "recorders")
            print(f"[{args.case}] joint pinching springs recorded at full rate: "
                  f"{len(joint_coverage['joint_element_order']) if joint_coverage else 0} joints (diagnostic only)", flush=True)
        valid = [m for m in reference_modal if m.get("valid")]
        print(f"[{args.case}] installed design verified: {verification['consistent']} ({len(verification['differences'])} differences); "
              f"hinges {len(hinges)} (domain {coverage['domain_hinge_count']}); T1 {valid[0]['period']:.4f} s, T2 {valid[1]['period']:.4f} s; "
              f"gravity reaction {gravity_measured['vertical_reaction_kip']:.2f} kip vs ledger {gravity_measured['expected_vertical_load_kip']:.2f} kip", flush=True)
        for d in verification["differences"]:
            print("   DIFFERENCE:", d, flush=True)
        manifest.update({"installed_design_verification": verification, "model_audit": audit,
                         "model": {"periods_elastic_reference_sec": [m["period"] for m in valid[:6]],
                                   "mode_1_roof_direction": {"x": valid[0]["roof_eigenvector"][0], "y": valid[0]["roof_eigenvector"][1]},
                                   "periods_post_gravity_tangent_sec": [m["period"] for m in post_modal if m.get("valid")][:3],
                                   "asce_reference_period_check": reference_check, "asce_post_gravity_period_check": tangent_check,
                                   "gravity": {"floor_factor": 1.0, "dead_factor": 1.0, "live_factor": 1.0, "self_weight_factor": 1.0,
                                               "load_model": sp.effective_gravity_load_model(), **gravity_measured,
                                               "basis": "Ground_Motion_Main.build_gravity_modal_state: apply_gravity_loads() at floor factor 1.0 (D + L), "
                                                        "member self-weight, then run_gravity_analysis; the production NTHA gravity state"},
                                   "damping": {"ratio": args.damping_ratio, "rayleigh_modes_0_based": [args.rayleigh_mode_i, args.rayleigh_mode_j],
                                               "basis": "mass + initial-stiffness proportional Rayleigh from the elastic reference modal periods (production NTHA convention)"},
                                   "integrator": "Newmark 0.5 / 0.25; Newton, then KrylovNewton, then 10x subdivided KrylovNewton recovery (Analysis.NTHA._try_step)",
                                   "dt_factor": args.dt_factor},
                         "hinges": {"coverage": coverage}})

        # --- records ------------------------------------------------------------------------------------------
        key, record_x, record_y = load_ground_motion_pair_by_result_id(args.result_id, set_name=args.set_name, scale_factor=args.scale)
        if args.x_only:
            record_y = None
        components = {}
        for direction, r in (("x", record_x), ("y", record_y)):
            if r is None:
                continue
            row = find_manifest_row(r.record_id)
            components[direction] = {**summarize_record(r), "component": row.get("component"), "component_angle_deg": row.get("component_angle_deg"),
                                     "event": row.get("event_name"), "year": row.get("event_year"), "station": row.get("station_name"),
                                     "rsn": row.get("station_id"), "magnitude": row.get("magnitude"), "rrup_km": row.get("rrup_km"),
                                     "vs30_m_per_s": row.get("vs30_m_per_s"), "mechanism": row.get("mechanism"),
                                     "raw_file": row.get("raw_file"), "processed_file": row.get("processed_file"),
                                     "processed_units": row.get("processed_units"), "raw_units": row.get("raw_units"),
                                     "significant_duration_5_95_sec": significant_duration_5_95(r),
                                     "excitation": f"UniformExcitation DOF {1 if direction == 'x' else 2}, Path series at the record dt, factor 1 on the "
                                                   f"scaled record converted to in/s^2"}
        manifest["records"] = {"pair_key": key, "set_name": args.set_name, "scale_factor": args.scale, "components": components,
                               "scale_basis": "initial scale set by the caller; Data_Generation.Calibrate_Intensity's drift model at the reference "
                                              "period is an estimate, not a promise of a drift band or of yielding"}
        print(f"[{args.case}] records {key}: X {record_x.record_id}" + (f", Y {record_y.record_id}" if record_y else " (x only)") +
              f"; scale {args.scale:g}; dt {record_x.dt_sec} s; npts {record_x.npts}; PGA {record_x.pga_g:.3f} g", flush=True)

        # --- solve --------------------------------------------------------------------------------------------
        t0 = time.time()
        results = None
        try:
            results = run_ntha(record_x, record_y=record_y, damping_ratio=args.damping_ratio, modal_results=reference_modal,
                               rayleigh_mode_i=args.rayleigh_mode_i, rayleigh_mode_j=args.rayleigh_mode_j, dt_factor=args.dt_factor,
                               log_path=out / "opensees_ntha.log", hinge_history_stride=hinge_stride)
        finally:
            solve_seconds = time.time() - t0
            hd.close_recorders()
        status = results["status"]
        time_history = results["time_history"]
        analysis_dt = results["record_summary_x"]["analysis_dt_sec"]
        scheduled_steps = results["record_summary_x"]["analysis_steps"]
        scheduled_duration = analysis_dt * scheduled_steps
        record_duration = record_x.duration_sec if record_y is None else max(record_x.duration_sec, record_y.duration_sec)
        last_time = float(time_history[-1]) if time_history else None
        manifest["model"]["damping"].update({"a0": results["rayleigh_a0"], "a1": results["rayleigh_a1"]})
        manifest["model"].update({"analysis_dt_sec": analysis_dt, "analysis_steps_scheduled": scheduled_steps})
        manifest["solver"] = {"completed_steps": status["completed_steps"], "requested_steps": status["npts_requested"], "failed": status["failed"],
                              "failed_step": status["failed_step"], "failed_time_sec": status["failed_time_sec"],
                              "convergence_summary": status["convergence_summary"], "solve_seconds": solve_seconds,
                              "retained_window_sec": [float(time_history[0]) if time_history else None, last_time],
                              "scheduled_duration_sec": scheduled_duration, "record_duration_sec_dt_times_npts_minus_1": record_duration,
                              "truncated": bool(status["failed"]) or status["completed_steps"] < scheduled_steps,
                              "truncation_basis": "completed steps below the scheduled dt x npts steps, or a failed step"}
        print(f"[{args.case}] NTHA: {status['completed_steps']}/{status['npts_requested']} steps, failed={status['failed']}, {solve_seconds:.0f} s", flush=True)
        if time_history:
            file_counts = gm.save_ntha_outputs(out / "ntha", results, gravity, reference_modal)
        else:
            # No completed step: the production tables have no rows to write, but the hinge schema, the
            # spring table and the gravity state the run started from are still evidence of the failure.
            file_counts = {"note": "no completed step: production outputs not written; hinge schema, spring table and gravity state written",
                           **hmr.write_hinge_moment_rotation(out / "ntha", results)}
        ops.wipe()
        manifest["production_outputs"] = {"dir": str(out / "ntha"), **file_counts}

        # --- response ------------------------------------------------------------------------------------------
        if time_history:
            n = sp.NUM_FLOOR
            peak_x = max(results["peak_story_drift_x"]); peak_y = max(results["peak_story_drift_y"])
            drift_hist = results["story_drift_history"]
            resultant = max((math.hypot(row[k], row[n + k]) for row in drift_hist for k in range(n)), default=0.0)
            manifest["response"] = {
                "peak_story_drift_x": peak_x, "peak_story_drift_x_story": 1 + results["peak_story_drift_x"].index(peak_x),
                "peak_story_drift_y": peak_y, "peak_story_drift_y_story": 1 + results["peak_story_drift_y"].index(peak_y),
                "peak_story_drift_resultant_simultaneous": resultant,
                "peak_story_drift_definition": "max over completed steps and stories of |u_k - u_{k-1}| / h at the floor masters, per direction; the "
                                               "resultant is the simultaneous hypot of the two directions at the same step and story",
                "max_abs_roof_disp_in": {"x": max(abs(v) for v in results["roof_disp_x"]), "y": max(abs(v) for v in results["roof_disp_y"])},
                "peak_base_shear_kip": {"x": max(abs(v) for v in results["base_shear_x"]), "y": max(abs(v) for v in results["base_shear_y"])}}
        else:
            manifest["response"] = {"missing": True, "reason": "no completed step"}

        # --- hinges --------------------------------------------------------------------------------------------
        recorded = hd.read_hinge_recorders(coverage, time_limit=last_time)
        rows_eval = hd.evaluate_hinge_histories(recorded, hinges)
        summary = hd.yield_summary(rows_eval)
        strides = hd.stride_justification(recorded, hinges, rows_eval) if summary["springs_with_response"] else {"missing": True}
        plots = hd.plot_hinge_loops(recorded, hinges, rows_eval, out / "loops", limit=args.plot_limit) if summary["springs_with_response"] else []
        histories = hd.write_histories_npz(recorded, out / "hinge_histories_full_rate.npz") if summary["springs_with_response"] else None
        subdivided = status["convergence_summary"]["recovery_strategy_counts"]
        subdivide_steps = sum(v for k, v in subdivided.items() if "subdivide" in k)
        alignment = {axis: {"rows_in_window": recorded[axis]["rows"], "rows_dropped_beyond_window": recorded[axis]["rows_dropped_beyond_window"],
                            "time_strictly_increasing": recorded[axis]["time_strictly_increasing"],
                            "first_time": float(recorded[axis]["time"][0]) if recorded[axis]["rows"] else None,
                            "last_time": float(recorded[axis]["time"][-1]) if recorded[axis]["rows"] else None,
                            "ntha_snapshots": len(time_history), "last_snapshot_time": last_time,
                            "expected_rows_from_recovery": len(time_history) + 9 * subdivide_steps,
                            "rows_match_snapshots_plus_substeps": recorded[axis]["rows"] == len(time_history) + 9 * subdivide_steps}
                     for axis in ("y", "z")}
        (out / "hinge_evaluation.json").write_text(json.dumps(rows_eval, indent=1), encoding="utf-8")
        # The stored moment-rotation snapshots against the full-rate recorders, matched by time.
        exported, _spring_rows, export_schema = hmr.read_hinge_moment_rotation(out / "ntha")
        manifest["hinges"]["moment_rotation_export"] = {
            "schema_version": export_schema.get("schema_version"), "available": export_schema.get("available"),
            "counts": export_schema.get("counts"), "missing": export_schema.get("missing"), "sampling": export_schema.get("sampling"),
            "reference_state": export_schema.get("reference_state"),
            "agreement_with_full_rate_recorders": hmr.compare_with_recorders(exported, recorded) if exported is not None else None,
            "files": [str(out / "ntha" / name) for name in (hmr.NPZ_NAME, hmr.SCHEMA_NAME, hmr.SPRINGS_NAME)]}
        manifest["hinges"].update({"recorder_alignment": alignment, "summary": summary, "stride_justification": strides,
                                   "yielded": [r for r in rows_eval if r.get("yielded")],
                                   "criteria_disagreements": [r for r in rows_eval if r.get("criteria_disagree")][:50],
                                   "histories_npz": histories, "evaluation_json": str(out / "hinge_evaluation.json"), "plots": plots})
        if joint_coverage:
            from Analysis import Joint_Loops_Diagnostic as jl
            manifest["joints"] = jl.run_joint_evaluation(joint_coverage, out, last_time, plot_limit=args.plot_limit)
            js = manifest["joints"]["summary"]
            print(f"[{args.case}] joint springs: {js['yielded_springs']} / {js['springs']} yielded; max rotation "
                  f"{js['max_rotation_over_theta_y']:.2f} theta_y; max moment {js['max_moment_over_mn']:.2f} Mn", flush=True)
        manifest["status"] = "completed" if not status["failed"] else "solver_failed"
        if time_history:
            print(f"[{args.case}] peak interstory drift X {100 * peak_x:.3f}% (story {manifest['response']['peak_story_drift_x_story']}), "
                  f"Y {100 * peak_y:.3f}% (story {manifest['response']['peak_story_drift_y_story']}); yielded springs {summary['yielded_springs']} / "
                  f"{summary['springs']} on {summary['yielded_members']} members; max native plastic spring rotation "
                  f"{summary['max_plastic_rotation_peak']:.4f} rad; max native capping ratio {summary['max_capping_ratio']:.3f}", flush=True)
    except Exception:                                   # noqa: BLE001 -- the observed failure is the result
        manifest["status"] = "error"
        manifest["error"] = traceback.format_exc()
        print(manifest["error"], flush=True)
        try:
            hd.close_recorders()
        except Exception:                               # noqa: BLE001
            pass
    write_manifest()
    print(f"[{args.case}] {manifest['status']}; record unchanged {manifest['record_unchanged']}; {manifest['elapsed_sec']:.0f} s; manifest {out / 'manifest.json'}", flush=True)
    return manifest


# ---- command line -----------------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub):
        sub.add_argument("--root", required=True, help="verification root holding <case>/design.json")
        sub.add_argument("--case", required=True)
        sub.add_argument("--output-root", required=True)
        sub.add_argument("--label", default="")
        sub.add_argument("--profile", default=None,
                         help="analysis profile (Model/Analysis_Profile) to apply after the design is installed, e.g. "
                              "v2_nonlinear_flexure_screening_v1; the record must have been designed for it and carry its risk basis")

    push = commands.add_parser("pushover", help="direction-explicit pushover diagnostic on the saved design")
    common(push)
    push.add_argument("--runs", nargs="+", type=parse_run, default=[("y", 1.0)], help="x+, x-, y+ or y-")
    push.add_argument("--du", type=float, default=0.05)
    push.add_argument("--max-steps", type=int, default=1200)
    push.add_argument("--target-drift", type=float, default=0.04)
    push.add_argument("--gravity-dead", type=float, default=1.0)
    push.add_argument("--gravity-live", type=float, default=0.25)
    push.add_argument("--pattern", default="elf", choices=("elf", "uniform", "triangular"))
    push.add_argument("--stop-fraction", type=float, default=0.2)
    push.add_argument("--record-every", type=int, default=1)
    push.add_argument("--verbose", action="store_true")
    push.set_defaults(func=run_pushover)

    gm = commands.add_parser("ground-motion", help="one record pair on the saved design with full-rate hinge loops")
    common(gm)
    gm.add_argument("--result-id", type=int, required=True, help="PEER result_id pair in the record set")
    gm.add_argument("--set-name", default="peer_strong_63")
    gm.add_argument("--scale", type=float, default=1.0, help="scale factor applied to both components (the catalog's processed files are in in/s^2; the loader converts units)")
    gm.add_argument("--damping-ratio", type=float, default=0.05)
    gm.add_argument("--rayleigh-mode-i", type=int, default=0)
    gm.add_argument("--rayleigh-mode-j", type=int, default=2)
    gm.add_argument("--dt-factor", type=float, default=1.0)
    gm.add_argument("--x-only", action="store_true")
    gm.add_argument("--plot-limit", type=int, default=24)
    gm.add_argument("--joint-loops", action="store_true",
                    help="also record the joint pinching springs at full rate and plot their loops (Analysis/Joint_Loops_Diagnostic; "
                         "diagnostic only, never a production output)")
    import Structure_Parameters as sp          # plain data; the OpenSees imports stay inside the run functions
    gm.add_argument("--member-material", choices=("IMKBilin", "IMKPeakOriented"), default=sp.IMK_MATERIAL_TYPE,
                    help="member flexural law (default: the production setting in Structure_Parameters; a profile "
                         "that sets another material refuses the contradiction). Under the "
                         "direct deterioration convention PeakOriented uses the provisional diagnostic A-mode "
                         "values 10 and 1; under haselton_2008 A and K are suppressed and nothing is overridden")
    gm.add_argument("--hinge-history-stride", type=int, default=None,
                    help="store the hinge moment-rotation history every N scheduled steps (default: the configured "
                         "NTHA_HINGE_HISTORY_STRIDE, which the V2 profile sets to 1)")
    gm.set_defaults(func=run_ground_motion)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
