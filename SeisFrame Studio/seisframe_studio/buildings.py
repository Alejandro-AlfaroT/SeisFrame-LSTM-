"""Accepted designs the program can open, and the build of one into the inputs of the surrogate.

A building is opened from its saved grouped design record in the design library
(<library>/<building key>/SFP1000B__case_NNNN__oNNNN/record.json.gz), and only when the model's inventory lists it as a
training or validation building, or the scored test inventory lists it as a held-out test building
(surrogate.attach_test). Its record must have the SHA-256 that the building's sample recorded, so the program builds
exactly the design the model was trained, validated or tested on.

``build`` runs the structural code's own route (tools/hinge_samples/export_design.built_design): the record is
installed under its analysis profile, the OpenSees model is built, gravity is applied and the eigen analysis is run,
and the live domain is read into the design part of a sample (Data_Generation/Hinge_Sample_Export.design_from_domain),
which is written with Data_Generation/Hinge_Sample.write_design. It holds the structural code's module-level state,
so it runs in a worker process of its own (worker.py), one building per process.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from . import paths, sections
from .surrogate import SurrogateError, file_sha256


def case_parts(design_id):
    """("case_NNNN", "oNNNN") of a design id such as sfp1000b_case_0063_o0001."""
    stem = design_id.split("_", 1)[1] if design_id.startswith("sfp1000b_") else design_id
    case, design = stem.rsplit("_", 1)
    return case, design


def record_path(design_id, library=None):
    """The saved record of an allowed design (exactly one match of its own name in the library)."""
    case, design = case_parts(design_id)
    library = Path(library or paths.DESIGN_LIBRARY)
    found = list(library.glob(f"*/SFP1000B__{case}__{design}/record.json.gz"))
    if len(found) != 1:
        raise SurrogateError(f"{design_id}: {len(found)} saved records found in {library}, expected 1")
    return found[0]


def sample_folder(inventory, design_id):
    """The building's design folder of the frozen inventory (the first campaign that lists it)."""
    for entry in inventory.samples(design_id):
        return Path(entry["design_folder"])
    raise SurrogateError(f"{design_id}: no sample in the inventory")


def catalog_rows(inventory):
    """One row per training, validation or test building: identity, geometry, site, counts and its recorded runs."""
    runs = {}
    for entry in inventory.samples():
        runs.setdefault(entry["design_id"], []).append(entry)
    rows = []
    for design_id in sorted(inventory.allowed):
        entries = runs.get(design_id, [])
        if not entries:
            continue
        folder = Path(entries[0]["design_folder"])
        meta = json.loads((folder / "design.json").read_text(encoding="utf-8"))
        g, site = meta["geometry"], meta["site"]
        rows.append({
            "design_id": design_id, "split": inventory.split_of(design_id),
            "bays_x": int(g["NUM_BAY_X"]), "bays_y": int(g["NUM_BAY_Y"]), "stories": int(g["NUM_FLOOR"]),
            "story_height_ft": float(g["STORY_H"]) / 12.0, "bay_x_ft": float(g["BAY_X"]) / 12.0,
            "bay_y_ft": float(g["BAY_Y"]) / 12.0, "sds": float(site["sds"]), "sd1": float(site["sd1"]),
            "risk_category": site.get("risk_category"), "analysis_profile": meta.get("analysis_profile"),
            "springs": int(meta["counts"]["springs"]), "members": int(meta["counts"]["members"]),
            "modes": int(meta["counts"].get("modal", 0)), "record_sha256": meta["source"]["record_sha256"],
            "sample_folder": str(folder),
            "runs": [{"run_id": e["run_id"], "event": e["event"], "intensity": e.get("intensity"),
                      "scale_factor": e.get("scale_factor"), "rows": e.get("rows"), "split": e["split"],
                      "campaign": e.get("campaign")} for e in entries]})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Design ties: the unit of the Assign step
# ---------------------------------------------------------------------------------------------------------------------
# Under the system policy of the training buildings, the members of one three-story band and one system tie (frame
# column, frame beam, gravity column, gravity beam) share one design (Model/Member_Groups.GroupedDesign.ties).
EDITABLE = ("b_in", "h_in", "fc_ksi", "bar_size", "top_bars", "bot_bars", "side_bars", "stirrup_bar_size",
            "stirrup_legs", "stirrup_spacing_in", "stirrup_legs_by_direction")
FLOAT_FIELDS = ("b_in", "h_in", "fc_ksi", "stirrup_spacing_in")
BAR_SIZES = (3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 18)          # Structure_Parameters.REBAR
TIE_ORDER = ("sfrs_column", "sfrs_beam", "gravity_column", "gravity_beam")


def tie_rows(block):
    """The design ties of a member_groups block ({"assignments", "designs"}), in band order, frame system first."""
    designs, ties = block["designs"], {}
    for group in block["assignments"]["groups"]:
        tie = group["design_tie"]
        row = ties.setdefault(tie, {"tie": tie, "band": group["band"], "stories": set(), "system": group["system"],
                                    "kind": "column" if group["member_type"] == "column" else "beam", "groups": [],
                                    "members": 0, "design": None})
        row["stories"].update(group["stories_or_floors"])
        row["groups"].append(group["group_id"])
        row["members"] += int(group["member_count"])
        if row["design"] is None:
            row["design"] = {k: v for k, v in designs[group["group_id"]].items() if k != "member_type"}
    out = []
    for row in ties.values():
        row["stories"] = sorted(row["stories"])
        out.append(row)
    return sorted(out, key=lambda r: (r["band"], TIE_ORDER.index(r["tie"].split("__", 1)[1])))


def library_tie_rows(design_id, library=None):
    """The ties of an accepted design from its library description (design.json beside the saved record)."""
    description = record_path(design_id, library).with_name("design.json")
    return tie_rows(json.loads(description.read_text(encoding="utf-8"))["member_groups"])


def normalise_edits(edits, rows):
    """Checked edits {tie: {field: value}} against the ties ``rows``: known ties and fields, whole numbers where the
    structural code needs them, bar sizes of its rebar table, and one concrete grade for all beams of a band (the
    structural code keeps one beam grade per floor). Values equal to the current design are dropped. Raises ValueError."""
    by_tie = {row["tie"]: row for row in rows}
    clean = {}
    for tie, fields in (edits or {}).items():
        if tie not in by_tie:
            raise ValueError(f"unknown design tie {tie!r}")
        row, changed = by_tie[tie], {}
        for field, value in (fields or {}).items():
            if field not in EDITABLE:
                raise ValueError(f"{tie}: {field!r} cannot be edited")
            if field == "stirrup_legs_by_direction":
                if row["kind"] != "column":
                    raise ValueError(f"{tie}: hoop legs by direction apply to columns only")
                if isinstance(value, dict):
                    value = [value.get("across_b_face"), value.get("across_h_face")]
                value = {"across_b_face": int(value[0]), "across_h_face": int(value[1])}
                if min(value.values()) < 2:
                    raise ValueError(f"{tie}: at least 2 hoop legs across each face")
            elif field in FLOAT_FIELDS:
                value = float(value)
                if not value > 0:
                    raise ValueError(f"{tie}: {field} must be positive")
            else:
                if float(value) != int(float(value)):
                    raise ValueError(f"{tie}: {field} must be a whole number")
                value = int(float(value))
                if field in ("bar_size", "stirrup_bar_size") and value not in BAR_SIZES:
                    raise ValueError(f"{tie}: bar #{value} is not in the rebar table {BAR_SIZES}")
            if value != row["design"].get(field):
                changed[field] = value
        if changed:
            clean[tie] = changed
    bands = {}
    for row in rows:
        if row["kind"] == "beam":
            fc = clean.get(row["tie"], {}).get("fc_ksi", row["design"]["fc_ksi"])
            bands.setdefault(row["band"], set()).add(fc)
    for band, grades in bands.items():
        if len(grades) > 1:
            raise ValueError(f"band {band}: frame and gravity beams must keep one concrete grade (all beams of a floor share "
                             f"one grade in the structural code); found {sorted(grades)} ksi")
    return clean


def _apply_edits(state, edits, mg):
    """The installed grouped design with whole ties changed."""
    from dataclasses import replace
    ties = state.tie_designs()
    updates = {}
    for tie, fields in edits.items():
        values = dict(fields)
        legs = values.pop("stirrup_legs_by_direction", None)
        if legs is not None:
            values["stirrup_legs_by_direction"] = (legs["across_b_face"], legs["across_h_face"])
        updates[tie] = replace(ties[tie], **values)
    return state.with_tied_designs(updates)


def build(design_id, out_folder, inventory, library=None, edits=None, new_design_id=None):
    """Builds an allowed design, with ``edits`` ({tie: {field: value}}, normalise_edits) when given, and writes its
    design part and its tie table into ``out_folder`` (refused if it holds a design).

    Without edits this is exactly the structural code's route (export_design.built_design), the route of the
    acceptance check. With edits the saved design is installed the same way, the edited ties replace their designs
    (the structural code re-checks them: valid values, no upward section growth, the column size cap), the floor
    transfer is solved again when the floor signatures changed (beam lines or supports), and the model is built,
    loaded with gravity and its modes found as before. Runs the structural code in THIS process: call it from a worker."""
    paths.use_structure()
    inventory.require_allowed(design_id)
    out_folder = Path(out_folder)
    if (out_folder / "design.npz").exists() or (out_folder / "design.json").exists():
        raise FileExistsError(f"refused: {out_folder} already holds a design")
    sample_meta = json.loads((sample_folder(inventory, design_id) / "design.json").read_text(encoding="utf-8"))
    record = record_path(design_id, library)
    profile = sample_meta["analysis_profile"]
    started = time.perf_counter()
    digest = file_sha256(record)
    if digest != sample_meta["source"]["record_sha256"]:
        raise SurrogateError(f"{design_id}: the saved record {record} is not the one the model's sample was built from")
    import export_design                                    # RC Structure/tools/hinge_samples
    import openseespy.opensees as ops
    from Data_Generation import Hinge_Sample as writer
    from Model import Member_Groups as mg
    checked = time.perf_counter()
    transfer_note = None
    if not edits:
        arrays, meta, _reference_modes, _damping = export_design.built_design(record, design_id, profile)
    else:
        import Ground_Motion_Main as gm
        import Structure_Parameters as sp
        from Analysis import Fixed_Design_Diagnostics as fdd
        from Data_Generation import Hinge_Sample_Export as export
        from Design import Design_Driver as driver
        from Design import SMRF_Floor_Sections as floor_sections
        from Design.SMRF_Floor_Transfer import build_floor_transfers_by_floor
        from Model.Analysis_Profile import PROFILES
        saved, _ = export_design.read_record(record)
        required_risk = ((PROFILES.get(profile) or {}).get("required_state") or {}).get("ASCE_RISK_CATEGORY")
        if required_risk is not None:
            sp.apply_risk_category(required_risk)
        fdd.install_record(saved, design_id, profile)
        mg.install(_apply_edits(mg.active(), edits, mg))
        description = floor_sections.by_floor()
        transfer_note = {"solved_again": False, "reason": "beam lines and supports unchanged: the saved floor transfer"}
        if description != saved["floor_sections"]:
            old = saved["floor_transfer"]
            first = next(iter(old["transfers"].values()))
            sp.FLOOR_TRANSFER = build_floor_transfers_by_floor(
                saved["slab"], driver._slab_geometry(), description, sp.FLOOR_LIVE_LOAD_KSF, mesh_per_bay=old["mesh_per_bay"],
                live_patterns=first.get("live_patterns") or (), reuse=old)
            transfer_note = {"solved_again": True, "distinct_floors": len(sp.FLOOR_TRANSFER["transfers"]),
                             "reused": len(sp.FLOOR_TRANSFER["reused_signatures"]), "mesh_per_bay": old["mesh_per_bay"],
                             "reason": "beam lines or supports changed: Design.SMRF_Floor_Transfer.build_floor_transfers_by_floor"}
        _gravity, _reference, modes, _check, _tangent = gm.build_gravity_modal_state()
        arrays, meta = export.design_from_domain(new_design_id or f"{design_id}__edited", modes, record=saved, source={
            "record": str(record), "record_sha256": digest, "edited_from": design_id, "edits": edits,
            "floor_transfer": transfer_note})
    built = time.perf_counter()
    ties = tie_rows({"assignments": mg.active().assignments,
                     "designs": {gid: mg.design_record(d) for gid, d in mg.active().designs.items()}})
    ops.wipe()
    meta = {**meta, "source": {**meta.get("source", {}), "built_by": "SeisFrame Studio",
                               "built_on": time.strftime("%Y-%m-%d %H:%M:%S")}}
    written = writer.write_design(out_folder, arrays, meta)
    (out_folder / "ties.json").write_text(json.dumps(ties, indent=1), encoding="utf-8")
    sections.write(out_folder)                              # the beam bar rows, for the section drawings only
    return {"design_id": meta["design_id"], "base_design_id": design_id, "edits": edits or {}, "record": str(record),
            "record_sha256": digest, "analysis_profile": profile, "counts": written["counts"], "floor_transfer": transfer_note,
            "seconds": {"record_check": round(checked - started, 2), "build_gravity_modes": round(built - checked, 2),
                        "write": round(time.perf_counter() - built, 2)}}


# ---------------------------------------------------------------------------------------------------------------------
# A new building typed on a grid (milestone 3)
# ---------------------------------------------------------------------------------------------------------------------
SITES = (("sdc_c", 0.40, 0.19), ("sdc_d_low", 0.75, 0.38), ("sdc_d_high", 1.00, 0.60), ("sdc_e", 1.25, 0.75),
         ("sdc_e_near", 1.50, 0.90))                       # Structure_Parameters.SEISMIC_SITE_OPTIONS (label, SDS, SD1)
SPEC_GEOMETRY = ("bays_x", "bays_y", "stories", "story_height_ft", "bay_x_ft", "bay_y_ft")


def check_spec(spec):
    """A typed building's geometry and site, checked and in plain types. Raises ValueError."""
    out = {}
    for key in ("bays_x", "bays_y", "stories"):
        value = float(spec[key])
        if value != int(value) or not 1 <= value <= 20:
            raise ValueError(f"{key} must be a whole number from 1 to 20")
        out[key] = int(value)
    for key in ("story_height_ft", "bay_x_ft", "bay_y_ft"):
        value = float(spec[key])
        if not 6.0 <= value <= 60.0 or abs(value * 2 - round(value * 2)) > 1e-9:
            raise ValueError(f"{key} must lie between 6 and 60 ft in half-foot steps (the generator's grid)")
        out[key] = value
    if spec.get("site") not in [s[0] for s in SITES]:
        raise ValueError(f"site must be one of {[s[0] for s in SITES]}")
    out["site"] = spec["site"]
    return out


def nearest_design(spec, rows):
    """The training building closest to a typed geometry and site among those with the same number of stories (so
    the same three-story bands and design ties): its sections are where a new building starts."""
    sds = {label: s for label, s, _ in SITES}[spec["site"]]
    same = [r for r in rows if r["split"] == "train" and r["stories"] == spec["stories"]]
    if not same:
        raise ValueError(f"no training building has {spec['stories']} stories; start from one with 3 to 9 stories")

    def distance(r):
        return ((r["bays_x"] - spec["bays_x"]) / 3) ** 2 + ((r["bays_y"] - spec["bays_y"]) / 3) ** 2 \
            + ((r["story_height_ft"] - spec["story_height_ft"]) / 6) ** 2 + ((r["bay_x_ft"] - spec["bay_x_ft"]) / 12) ** 2 \
            + ((r["bay_y_ft"] - spec["bay_y_ft"]) / 12) ** 2 + ((r["sds"] - sds) / 0.6) ** 2
    return min(same, key=distance)["design_id"]


def typed_ties(ties, reference_rows):
    """Full tie designs {tie: design} checked against the tie list of the building (``reference_rows``): every tie
    given, every field present and valid (normalise_edits' rules), one beam grade per band."""
    by_tie = {r["tie"]: r for r in reference_rows}
    if set(ties) != set(by_tie):
        raise ValueError(f"the ties must be exactly {sorted(by_tie)}")
    blank = [{**r, "design": {f: None for f in EDITABLE if f != "stirrup_legs_by_direction" or r["kind"] == "column"}}
             for r in reference_rows]
    clean = normalise_edits({tie: {f: v for f, v in d.items() if f in EDITABLE and v is not None and
                                   (f != "stirrup_legs_by_direction" or by_tie[tie]["kind"] == "column")}
                             for tie, d in ties.items()}, blank)
    for tie, row in by_tie.items():
        needed = [f for f in EDITABLE if f != "stirrup_legs_by_direction"]
        missing = [f for f in needed if f not in clean.get(tie, {})]
        if missing:
            raise ValueError(f"{tie}: {missing} missing")
    return clean


def _generator_setup(spec, folder, template_id):
    """The generator's own case file and design-evidence profile for a typed building, made from an accepted design's
    (their scopes are the only part that differs from case to case), and the generator arguments that use them."""
    record = record_path(template_id)
    entry = json.loads(record.with_name("entry.json").read_text(encoding="utf-8"))
    package = record.parents[2].parent / "packages" / entry["package_id"]
    template = json.loads((package / "profiles" / f"{entry['case_id']}.json").read_text(encoding="utf-8"))
    name = f"studio_bx{spec['bays_x']}_by{spec['bays_y']}_s{spec['stories']}".replace(".", "p")
    case = {"case_id": "studio_typed", "label": "typed in SeisFrame Studio", "num_bay_x": spec["bays_x"],
            "num_bay_y": spec["bays_y"], "num_floor": spec["stories"], "bay_x_width_ft": spec["bay_x_ft"],
            "bay_y_width_ft": spec["bay_y_ft"], "story_height_ft": spec["story_height_ft"], "seismic_site": spec["site"],
            "geometry_name": name, "purpose": "a building typed in SeisFrame Studio"}
    folder.mkdir(parents=True, exist_ok=True)
    case_file, profile_file = folder / "case.json", folder / "design_evidence_profile.json"
    case_file.write_text(json.dumps(case, indent=1), encoding="utf-8")
    profile = dict(template, profile_id="studio_typed_frame_transfer_production_v2")
    profile["scope"] = {**template["scope"], "case_id": "studio_typed", "case_sha256": file_sha256(case_file),
                        "geometry": {"num_bay_x": spec["bays_x"], "num_bay_y": spec["bays_y"], "num_floor": spec["stories"],
                                     "bay_x_in": 12.0 * spec["bay_x_ft"], "bay_y_in": 12.0 * spec["bay_y_ft"],
                                     "story_h_in": 12.0 * spec["story_height_ft"]}}
    profile_file.write_text(json.dumps(profile, indent=1), encoding="utf-8")
    prefix = "<PACKAGE>/"
    argv = [a.replace(f"{prefix}cases/{entry['case_id']}.json", str(case_file))
             .replace(f"{prefix}profiles/{entry['case_id']}.json", str(profile_file))
             .replace("<OUTPUT>", str(folder / "unused_output")) for a in entry["arguments"]]
    return argv, {"template_design": template_id, "template_profile": template["profile_id"]}


def build_new(spec, ties, out_folder, generator_folder, template_id, new_design_id):
    """Builds a typed building by the generator's own route and writes its design part and tie table.

    The generator's prepare() sets up the case (geometry, site, risk category, concrete grade policy, the design
    configuration and the design-evidence profile, as for every training building); the typed tie designs replace the
    seed's (the structural code re-checks them: valid designs, no upward section growth, the 36 in column cap, the
    concrete grade families); the generator's slab_stage() chooses the slab thickness, solves the floor transfer and
    selects the slab bar layout; the beam bar rows must fit (Model/Member_Bar_Layers.row_audit). Then the model is
    built, loaded with gravity and its modes found. Runs the structural code in THIS process: call it from a worker."""
    paths.use_structure()
    route = str(paths.RC_STRUCTURE / "tools" / "genetic_design_search")
    if route not in sys.path:
        sys.path.insert(0, route)
    out_folder = Path(out_folder)
    if (out_folder / "design.npz").exists():
        raise FileExistsError(f"refused: {out_folder} already holds a design")
    started = time.perf_counter()
    argv, template = _generator_setup(spec, Path(generator_folder), template_id)
    import run as generator                                 # RC Structure/tools/genetic_design_search/run.py
    import Ground_Motion_Main as gm
    import Structure_Parameters as sp
    import openseespy.opensees as ops
    from Data_Generation import Hinge_Sample as writer
    from Data_Generation import Hinge_Sample_Export as export
    from Design import Grouped_Design as gd
    from Design import Perimeter_Systems as systems
    from Model import Member_Bar_Layers as bar_layers
    from Model import Member_Groups as mg
    seed_state, cfg, _policy, _request = generator.prepare(generator.parser().parse_args(argv))
    designs = {}
    for tie, fields in ties.items():
        values = dict(fields)
        legs = values.pop("stirrup_legs_by_direction", None)
        values["stirrup_legs_by_direction"] = None if legs is None else (legs["across_b_face"], legs["across_h_face"])
        values["member_type"] = "column" if tie.endswith("_column") else "beam_x"
        designs[tie] = mg.MemberDesign(**values)
    unknown = sorted(set(designs) - set(seed_state.ties()))
    if unknown or set(seed_state.ties()) != set(designs):
        raise ValueError(f"the typed ties {sorted(designs)} are not the ties of this grid {sorted(seed_state.ties())}")
    state = seed_state.with_tied_designs(designs)
    systems.apply_lateral_design_basis(cfg)
    sp.DETAIL_BASIS = cfg.floor_analysis.detail_basis
    sp.BEAM_TORSION_DESIGN = None
    mg.install(state)
    gd._require_family_grades(state)
    prepared = time.perf_counter()
    try:
        slab = gd.slab_stage(cfg, {})
    except gd.CandidateInfeasible as exc:
        raise ValueError(f"the slab stage found no slab for these sections: {exc}") from None
    slab_done = time.perf_counter()
    audit = bar_layers.row_audit(state)
    bar_layers.raise_arrangement_errors(audit)
    if not audit["valid"]:
        raise ValueError("the beam bars do not fit in their rows at the joints (Model/Member_Bar_Layers.row_audit): "
                         + json.dumps(audit.get("invalid") or audit.get("problems") or audit, default=str)[:600])
    sp.JOINT_SHEAR_CATEGORIES = None
    ops.wipe()
    _gravity, _reference, modes, _check, _tangent = gm.build_gravity_modal_state()
    arrays, meta = export.design_from_domain(new_design_id, modes, record={"member_groups": {"assignments": state.assignments}},
                                             source={"typed": spec, "generator_route": template})
    built = time.perf_counter()
    rows = tie_rows({"assignments": mg.active().assignments,
                     "designs": {gid: mg.design_record(d) for gid, d in mg.active().designs.items()}})
    ops.wipe()
    meta = {**meta, "source": {**meta.get("source", {}), "built_by": "SeisFrame Studio",
                               "built_on": time.strftime("%Y-%m-%d %H:%M:%S")}}
    written = writer.write_design(out_folder, arrays, meta)
    (out_folder / "ties.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    sections.write(out_folder)                              # the beam bar rows, for the section drawings only
    reinforcement = slab["reinforcement"] or {}
    return {"design_id": new_design_id, "typed": spec, "template": template, "counts": written["counts"],
            "slab": {"thickness_in": slab["slab"]["thickness_in"], "layout_selected": bool(reinforcement.get("layout")),
                     "attempts": [a.get("status") for a in slab["attempts"]],
                     "distinct_floors": len(slab["description"]["distinct"])},
            "seconds": {"prepare": round(prepared - started, 2), "slab_stage": round(slab_done - prepared, 2),
                        "build_gravity_modes": round(built - slab_done, 2)}}


def model_geometry(design):
    """Nodes, members, springs and floors of a built design for drawing (feet for positions, inches for sections)."""
    a, meta = design.arrays, design.meta
    node_index = {int(t): i for i, t in enumerate(a["node_tag"])}
    member_index = {int(t): i for i, t in enumerate(a["member_tag"])}
    grid = a["node_kind"] != 2
    return {
        "design_id": meta["design_id"], "geometry": meta["geometry"], "site": meta["site"],
        "member_types": list(meta["member_types"]), "systems": list(meta["systems"]),
        "nodes": np.round(a["node_xyz_in"] / 12.0, 4).tolist(), "node_level": a["node_level"].astype(int).tolist(),
        "node_is_grid": grid.tolist(),
        "members": {"tag": a["member_tag"].astype(int).tolist(),
                    "i": [node_index[int(t)] for t in a["member_node_i"]],
                    "j": [node_index[int(t)] for t in a["member_node_j"]],
                    "type": a["member_type"].astype(int).tolist(), "system": a["member_system"].astype(int).tolist(),
                    "level": a["member_level"].astype(int).tolist(), "b_in": a["member_b_in"].tolist(),
                    "h_in": a["member_h_in"].tolist(), "fc_ksi": a["member_fc_ksi"].tolist(),
                    "bar_size": a["member_bar_size"].astype(int).tolist(),
                    "top_bars": a["member_top_bars"].astype(int).tolist(),
                    "bot_bars": a["member_bot_bars"].astype(int).tolist(),
                    "side_bars": a["member_side_bars"].astype(int).tolist(),
                    "tie_bar_size": a["member_tie_bar_size"].astype(int).tolist(),
                    "tie_legs": a["member_tie_legs"].astype(int).tolist(),
                    "tie_spacing_in": a["member_tie_spacing_in"].tolist(),
                    "axial_ratio": np.round(a["member_axial_ratio"], 4).tolist(),
                    "flange_width_in": [None if not np.isfinite(v) else round(float(v), 2) for v in a["member_flange_width_in"]]},
        "springs": {"member": [member_index[int(t)] for t in a["spring_member_tag"]],
                    "end": a["spring_end_id"].astype(int).tolist(),
                    "node": [node_index[int(t)] for t in a["spring_joint_node"]],
                    "axis": a["spring_axis_direction"].astype(int).tolist(),
                    "level": a["spring_level"].astype(int).tolist()},
        "floors": {"elevation_ft": (a["floor_elevation_in"] / 12.0).tolist(), "weight_kip": a["floor_weight_kip"].tolist()},
        "modes": {"period_sec": a["modal_period_sec"].tolist(), "mass_ratio_x": a["modal_mass_ratio"][:, 0].tolist(),
                  "mass_ratio_y": a["modal_mass_ratio"][:, 1].tolist(),
                  "floor_shape": np.round(a["modal_floor_shape"], 6).tolist()},
    }
