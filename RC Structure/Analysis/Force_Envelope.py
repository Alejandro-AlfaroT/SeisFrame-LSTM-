"""Run-wide envelope of the force-controlled actions of a response history (2026-11-14): member shears and joint shears.

An observer of Analysis.NTHA.run_ntha (``step_observer``): it reads the member local forces the analysis already queries
at every scheduled step (``localForce``, 12 values: N, Vy, Vz, T, My, Mz at end i, then end j) and keeps, for every
quantity, the signed extremes with their times, the absolute peak with its time, the value at the gravity state and,
when capacities are given, the first time the magnitude exceeded each.

Member shear
    beams: the vertical shear at both ends (local z = global z: indices 2 and 8); columns: the shear in global x (local z
    = global X: indices 2 and 8) and in global y (local y = -global Y: indices 1 and 7), with the concurrent axial force.

Joint shear, every floor joint and both directions (the free body of the design formulation, Design.SMRF_Joints)
    The beam face moments (sagging positive) of the beam on the minus side (the joint at its j end) and on the plus side
    (the joint at its i end), M_minus = -My_j + Vz_j a and M_plus = My_i + Vz_i a, a = half the column depth along the
    direction; their flange forces T or C = M / jd with jd = JD_FACTOR d of the beam group; the horizontal force of the
    beams on the top of the joint F_top = M_minus / jd_minus - M_plus / jd_plus; the force of the column above on the
    joint (-Vz_i of that column in x, +Vy_i in y) and of the column below (-Vz_j in x, +Vy_j in y). Upper free body
    Vj_up = F_top + column above, lower free body Vj_low = -F_top + column below; they differ by the floor force that
    reaches the joint node. The floor (diaphragm) force enters at slab level, at the top of the joint, so the shear on
    the joint's mid-depth plane is the lower free body's: the joint shear is Vj_low, |T + C - Vcol below| under a sway,
    as in design (at the roof the upper body has no column at all). The upper body is kept for audit only.

Scope: the scheduled steps only (the sub-steps of a subdivided recovery are committed but not observed, as for every
other stored quantity); centerline member forces of the rigid-joint model (joint shear failure is not modelled, so the
envelope is a demand screen, not a modelled failure); jd = 0.9 d is this screen's lever-arm assumption.
"""
from __future__ import annotations

import math

import numpy as np

import Structure_Parameters as sp

METHOD = "nlrha_force_envelope_v1"
JD_FACTOR = 0.9
BEAM = "beam"
COLUMN = "column"


class _Track:
    """Signed extremes, absolute peak and first exceedances of a set of quantities (vectorized)."""

    def __init__(self, count):
        self.max = np.full(count, -np.inf)
        self.min = np.full(count, np.inf)
        self.t_max = np.full(count, np.nan)
        self.t_min = np.full(count, np.nan)
        self.peak = np.zeros(count)
        self.t_peak = np.full(count, np.nan)
        self.gravity = np.full(count, np.nan)
        self.first_over = {}

    def start(self, values):
        self.gravity = np.asarray(values, dtype=float).copy()

    def update(self, values, time, capacities=None):
        values = np.asarray(values, dtype=float)
        up, down = values > self.max, values < self.min
        self.max[up], self.t_max[up] = values[up], time
        self.min[down], self.t_min[down] = values[down], time
        magnitude = np.abs(values)
        higher = magnitude > self.peak
        self.peak[higher], self.t_peak[higher] = magnitude[higher], time
        for name, limit in (capacities or {}).items():
            first = self.first_over.setdefault(name, np.full(len(values), np.nan))
            new = (magnitude > limit) & np.isnan(first)
            first[new] = time
        return higher

    def row(self, index):
        out = {"max": _num(self.max[index]), "t_max": _num(self.t_max[index]), "min": _num(self.min[index]),
               "t_min": _num(self.t_min[index]), "peak_abs": _num(self.peak[index]), "t_peak": _num(self.t_peak[index]),
               "gravity": _num(self.gravity[index])}
        for name, first in self.first_over.items():
            out[f"first_over_{name}_sec"] = _num(first[index])
        return out


def _num(value):
    value = float(value)
    return value if math.isfinite(value) else None


class ForceEnvelope:
    """The step observer. ``members``: [{tag, kind ("beam" | "column"), axis ("x" | "y", beams), node_i, node_j,
    group_id, story, grid_i, grid_j}]; ``joints``: [{node, level, grid_i, grid_j, axis, minus, plus, above, below
    (member tags or None), half_depth_in, jd_minus_in, jd_plus_in}]; ``capacities``: optional {"member": {(tag,
    component): {name: limit}}, "joint": {(node, axis): {name: limit}}} for the first-exceedance times."""

    def __init__(self, members, joints, capacities=None, label=None):
        self.label = label
        self.members = list(members)
        self.tags = [m["tag"] for m in self.members]
        self.index = {tag: k for k, tag in enumerate(self.tags)}
        self.components = []                                   # (member index, component name, force index, sign)
        for k, member in enumerate(self.members):
            if member["kind"] == BEAM:
                self.components += [(k, "vz_i", 2, 1.0), (k, "vz_j", 8, 1.0)]
            else:
                self.components += [(k, "vx_i", 2, 1.0), (k, "vx_j", 8, 1.0), (k, "vy_i", 1, -1.0), (k, "vy_j", 7, -1.0)]
        self.component_member = np.array([c[0] for c in self.components], dtype=int)
        self.component_force = np.array([c[2] for c in self.components], dtype=int)
        self.component_sign = np.array([c[3] for c in self.components], dtype=float)
        self.is_column_component = np.array([self.members[c[0]]["kind"] == COLUMN for c in self.components])
        self.joints = list(joints)
        self._joint_arrays()
        self.member_track = _Track(len(self.components))
        self.axial_at_peak = np.full(len(self.components), np.nan)
        self.up_track = _Track(len(self.joints))
        self.low_track = _Track(len(self.joints))
        self.peak_parts = [None] * len(self.joints)
        self.capacities = capacities or {}
        self._member_limits = self._limits("member", [(self.members[c[0]]["tag"], c[1]) for c in self.components])
        self._joint_limits = self._limits("joint", [(j["node"], j["axis"]) for j in self.joints])
        self.steps = 0
        self.last_time = None

    def _limits(self, kind, keys):
        table = self.capacities.get(kind) or {}
        names = sorted({name for row in table.values() for name in row})
        return {name: np.array([float((table.get(key) or {}).get(name, np.inf)) for key in keys]) for name in names}

    def _joint_arrays(self):
        def pick(field):
            return np.array([self.index[j[field]] if j.get(field) is not None else -1 for j in self.joints], dtype=int)
        self.j_minus, self.j_plus, self.j_above, self.j_below = (pick(f) for f in ("minus", "plus", "above", "below"))
        self.j_a = np.array([float(j["half_depth_in"]) for j in self.joints])
        self.j_jd_minus = np.array([float(j.get("jd_minus_in") or 1.0) for j in self.joints])
        self.j_jd_plus = np.array([float(j.get("jd_plus_in") or 1.0) for j in self.joints])
        self.j_is_x = np.array([j["axis"] == "x" for j in self.joints])

    def _matrix(self, element_forces):
        try:
            rows = [element_forces[tag] for tag in self.tags]
        except KeyError as error:
            raise ValueError(f"member {error} has no local force in this step") from None
        matrix = np.asarray(rows, dtype=float)
        if matrix.shape != (len(self.tags), 12):
            raise ValueError(f"local forces must be 12 values per member, got {matrix.shape}")
        return matrix

    def _member_values(self, forces):
        return self.component_sign * forces[self.component_member, self.component_force]

    def _joint_values(self, forces):
        zero = np.zeros(len(self.joints))

        def take(index, column):
            out = zero.copy()
            present = index >= 0
            out[present] = forces[index[present], column]
            return out

        m_minus = -take(self.j_minus, 10) + take(self.j_minus, 8) * self.j_a
        m_plus = take(self.j_plus, 4) + take(self.j_plus, 2) * self.j_a
        f_top = m_minus / self.j_jd_minus - m_plus / self.j_jd_plus
        above = np.where(self.j_is_x, -take(self.j_above, 2), take(self.j_above, 1))
        below = np.where(self.j_is_x, -take(self.j_below, 8), take(self.j_below, 7))
        return f_top + above, -f_top + below, f_top, above, below

    def start(self, element_forces, time=0.0):
        forces = self._matrix(element_forces)
        self.member_track.start(self._member_values(forces))
        up, low, *_ = self._joint_values(forces)
        self.up_track.start(up)
        self.low_track.start(low)

    def step(self, step, time, strategy, element_forces):
        forces = self._matrix(element_forces)
        values = self._member_values(forces)
        higher = self.member_track.update(values, time, self._member_limits)
        if higher.any():
            self.axial_at_peak[higher] = forces[self.component_member[higher], 0]
        up, low, f_top, above, below = self._joint_values(forces)
        higher_up = self.up_track.update(up, time, self._joint_limits)
        higher_low = self.low_track.update(low, time, self._joint_limits)
        for k in np.nonzero(higher_up | higher_low)[0]:
            self.peak_parts[k] = {"time": float(time), "beam_top_force_kip": float(f_top[k]),
                                  "column_above_force_kip": float(above[k]), "column_below_force_kip": float(below[k])}
        self.steps += 1
        self.last_time = float(time)

    def result(self):
        members = {}
        member_caps = self.capacities.get("member") or {}
        joint_caps = self.capacities.get("joint") or {}
        for c, (k, name, _force, _sign) in enumerate(self.components):
            member = self.members[k]
            entry = members.setdefault(str(member["tag"]), {key: member.get(key) for key in (
                "kind", "axis", "group_id", "story", "grid_i", "grid_j")} | {"components": {}})
            row = self.member_track.row(c)
            if self.is_column_component[c]:
                row["axial_at_peak_kip"] = _num(self.axial_at_peak[c])
            if (member["tag"], name) in member_caps:
                row["capacity_kip"] = dict(member_caps[(member["tag"], name)])
            entry["components"][name] = row
        joints = []
        for k, joint in enumerate(self.joints):
            up, low = self.up_track.row(k), self.low_track.row(k)
            joints.append({**{key: joint.get(key) for key in ("node", "level", "grid_i", "grid_j", "axis", "minus", "plus",
                                                              "above", "below", "half_depth_in", "jd_minus_in", "jd_plus_in")},
                           "upper": up, "lower": low,
                           "peak_abs": low["peak_abs"] or 0.0, "joint_shear_body": "lower (floor force at slab level)",
                           "peak_parts": self.peak_parts[k],
                           **({"capacity_kip": dict(joint_caps[(joint["node"], joint["axis"])])}
                              if (joint["node"], joint["axis"]) in joint_caps else {})})
        return {"method": METHOD, "label": self.label, "steps_observed": self.steps, "last_time_sec": self.last_time,
                "jd_factor": JD_FACTOR, "members": members, "joints": joints,
                "scope": ("scheduled steps; centerline member forces of the rigid-joint model; joint shear from beam face "
                          "moments over jd = 0.9 d and the column shears; a demand screen, joint failure is not modelled")}


# ---- building the observer from an installed grouped design and its saved record --------------------------------------
def from_record(record, capacities=True, label=None):
    """The observer of the installed grouped design whose saved record is ``record`` (its capacity_design gives the
    effective depths and, with ``capacities``, the nominal and design strengths for the first-exceedance times)."""
    from Model import Member_Groups as mg
    from Model.Build_Model import node_tag
    cap = record["capacity_design"]
    designs = record["member_groups"]["designs"]
    members, by_position = [], {}
    for member in mg.all_members():
        kind = COLUMN if member.member_type == "column" else BEAM
        axis = None if kind == COLUMN else ("x" if member.member_type == "beam_x" else "y")
        members.append({"tag": member.member_tag, "kind": kind, "axis": axis, "node_i": member.node_i,
                        "node_j": member.node_j, "group_id": member.group_id, "story": member.story_or_floor,
                        "grid_i": member.grid_i, "grid_j": member.grid_j})
        by_position[(member.member_type, member.story_or_floor, member.grid_i, member.grid_j)] = member

    def depth(group_id):
        d = (cap["beams"].get(group_id) or {}).get("effective_depth_in")
        return JD_FACTOR * float(d) if d else JD_FACTOR * 0.9 * float(designs[group_id]["h_in"])

    joints = []
    nx, ny = sp.NUM_BAY_X, sp.NUM_BAY_Y
    for k in range(1, sp.NUM_FLOOR + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                below = by_position[("column", k, i, j)]
                above = by_position.get(("column", k + 1, i, j))
                column = designs[below.group_id]
                for axis in ("x", "y"):
                    kind = f"beam_{axis}"
                    minus = by_position.get((kind, k, i - 1, j) if axis == "x" else (kind, k, i, j - 1))
                    plus = by_position.get((kind, k, i, j) if axis == "x" else (kind, k, i, j))
                    if plus is not None and (axis == "x" and i == nx or axis == "y" and j == ny):
                        plus = None
                    # "x" sees the column depth h, "y" its width b (Design.SMRF_Capacity_Design directions)
                    half = 0.5 * float(column["h_in"] if axis == "x" else column["b_in"])
                    joints.append({"node": node_tag(k, i, j), "level": k, "grid_i": i, "grid_j": j, "axis": axis,
                                   "minus": None if minus is None else minus.member_tag,
                                   "plus": None if plus is None else plus.member_tag,
                                   "above": None if above is None else above.member_tag, "below": below.member_tag,
                                   "half_depth_in": half,
                                   "jd_minus_in": None if minus is None else depth(minus.group_id),
                                   "jd_plus_in": None if plus is None else depth(plus.group_id)})
    limits = capacity_limits(record, members, joints) if capacities else None
    return ForceEnvelope(members, joints, limits, label=label)


def capacity_limits(record, members, joints):
    """{"member": {(tag, component): {"nominal": Vn, "design": phi Vn}}, "joint": {(node, axis): {...}}} from the
    record's capacity_design: a beam's phi Vn at each end (its least over the record's rows), a column's story phi Vn
    in each direction (capped at 8 sqrt(f'c) b d, ACI 318-19 22.5.1.2), the joint type's strength in each direction."""
    cap = record["capacity_design"]
    phi_shear = 0.75
    out = {"member": {}, "joint": {}}
    beam_rows = {}
    for group in cap["beams"].values():
        for row in group.get("members") or []:
            entry = beam_rows.setdefault(int(row["member_tag"]), {"i": math.inf, "j": math.inf})
            entry["i"] = min(entry["i"], float(row.get("phi_vn_left_kip") or math.inf))
            entry["j"] = min(entry["j"], float(row.get("phi_vn_right_kip") or math.inf))
    for member in members:
        if member["kind"] == BEAM:
            row = beam_rows.get(int(member["tag"]))
            if row:
                for end in ("i", "j"):
                    if math.isfinite(row[end]):
                        out["member"][(member["tag"], f"vz_{end}")] = {"design": row[end], "nominal": row[end] / phi_shear}
        else:
            screen = ((cap["columns"].get(member["group_id"]) or {}).get("screen") or {}).get("rows") or {}
            for axis in ("x", "y"):
                story_row = (screen.get(axis) or {}).get(str(member["story"]))
                if story_row and story_row.get("phi_vn_capped_kip"):
                    design = float(story_row["phi_vn_capped_kip"])
                    for end in ("i", "j"):
                        out["member"][(member["tag"], f"v{axis}_{end}")] = {"design": design, "nominal": design / phi_shear}
    by_node = {}
    for type_id, kind in cap["joint_types"].items():
        for name in kind.get("joints") or []:
            by_node[int(str(name).split("_")[-1])] = kind
    for joint in joints:
        kind = by_node.get(int(joint["node"]))
        item = ((kind or {}).get("shear") or {}).get(joint["axis"])
        if item and item.get("nominal_vn_kip"):
            out["joint"][(joint["node"], joint["axis"])] = {"nominal": float(item["nominal_vn_kip"]),
                                                            "design": float(item["phi_vn_kip"])}
    return out


# ---- the screen -----------------------------------------------------------------------------------------------------
SCREEN_BASIS = ("single-record screen adapted from ASCE 7-22 16.4.2.1 (Eqs. 16.4-1 and 16.4-2): the run's signed extremes "
                "stand for the suite mean Q_u; Q_ns is the run's gravity state (1.0 D + 1.0 L, so the dead-load factor "
                "applied to all of it over-counts the live part); capacity phi R_n with B = 1.0 (nominal material "
                "strengths, no expected values); every member shear and joint shear treated as critical, with the phi of "
                "ACI 318-19 the design used (0.75 shear; 0.85 special-frame joints, 0.75 Chapter 15 joints). An adaptation "
                "for a learning dataset, not a Chapter 16 acceptance evaluation, which needs the mean over a suite of "
                "records (16.4) and expected strengths where B is taken from them.")


def _screen_demand(row, gammas, importance_factor):
    """max |gamma Q_ns + 1.3 Ie (Q - Q_ns)| over both gravity factors and both signed extremes of the run."""
    q_ns = row.get("gravity") or 0.0
    values = [abs(g * q_ns + 1.3 * importance_factor * (q - q_ns)) for g in gammas
              for q in (row.get("max"), row.get("min")) if q is not None]
    return max(values) if values else None


def assess(envelope, sds, importance_factor=1.0):
    """The SCREEN_BASIS screen of a run's envelope (ForceEnvelope.result() with capacities): one row per member shear
    component and per joint direction, with the screened demand over phi Vn, the raw peak over the nominal Vn (does
    the run reach the nominal strength at all) and the first time it did; a summary per action kind."""
    sms = 1.5 * float(sds)
    gammas = (1.2 + 0.12 * sms, 0.9 - 0.12 * sms)
    rows = []
    for tag, member in envelope["members"].items():
        for name, row in member["components"].items():
            cap = row.get("capacity_kip")
            if not cap:
                continue
            demand = _screen_demand(row, gammas, importance_factor)
            rows.append({"kind": "beam_shear" if member["kind"] == BEAM else "column_shear", "tag": int(tag),
                         "component": name, "group_id": member.get("group_id"), "story": member.get("story"),
                         "grid": [member.get("grid_i"), member.get("grid_j")], "peak_abs_kip": row["peak_abs"],
                         "gravity_kip": row["gravity"], "t_peak_sec": row["t_peak"], "screen_demand_kip": demand,
                         "design_strength_kip": cap["design"], "nominal_strength_kip": cap["nominal"],
                         "screen_ratio": demand / cap["design"] if demand is not None else None,
                         "peak_over_nominal": (row["peak_abs"] or 0.0) / cap["nominal"],
                         "first_over_nominal_sec": row.get("first_over_nominal_sec"),
                         "first_over_design_sec": row.get("first_over_design_sec")})
    for joint in envelope["joints"]:
        cap = joint.get("capacity_kip")
        if not cap:
            continue
        # the joint shear is the lower free body's (the floor force enters at slab level; ForceEnvelope docstring)
        lower = joint["lower"]
        demand = _screen_demand(lower, gammas, importance_factor)
        rows.append({"kind": "joint_shear", "node": joint["node"], "axis": joint["axis"], "level": joint["level"],
                     "grid": [joint["grid_i"], joint["grid_j"]], "peak_abs_kip": lower["peak_abs"],
                     "gravity_kip": lower["gravity"], "t_peak_sec": lower["t_peak"],
                     "screen_demand_kip": demand, "design_strength_kip": cap["design"],
                     "nominal_strength_kip": cap["nominal"],
                     "screen_ratio": demand / cap["design"] if demand is not None else None,
                     "peak_over_nominal": (lower["peak_abs"] or 0.0) / cap["nominal"],
                     "first_over_nominal_sec": lower.get("first_over_nominal_sec"),
                     "first_over_design_sec": lower.get("first_over_design_sec"),
                     "upper_body_peak_abs_kip": joint["upper"]["peak_abs"]})
    summary = {}
    for kind in ("beam_shear", "column_shear", "joint_shear"):
        subset = [r for r in rows if r["kind"] == kind and r["screen_ratio"] is not None]
        if not subset:
            summary[kind] = {"rows": 0}
            continue
        worst = max(subset, key=lambda r: r["screen_ratio"])
        raw = max(subset, key=lambda r: r["peak_over_nominal"])
        summary[kind] = {"rows": len(subset), "largest_screen_ratio": worst["screen_ratio"],
                         "largest_screen_ratio_at": {k: worst.get(k) for k in ("tag", "component", "group_id", "story",
                                                                               "node", "axis", "level", "grid")},
                         "rows_over_1": sum(1 for r in subset if r["screen_ratio"] > 1.0),
                         "largest_peak_over_nominal": raw["peak_over_nominal"],
                         "rows_reaching_nominal": sum(1 for r in subset if r["peak_over_nominal"] > 1.0)}
    return {"basis": SCREEN_BASIS, "s_ms": sms, "importance_factor": float(importance_factor),
            "gravity_factors": list(gammas), "summary": summary, "rows": rows}


# ---- the sample screen (2026-11-15) ---------------------------------------------------------------------------------
SAMPLE_SCREEN = "sample_peak_over_phi_vn_v1"
SAMPLE_SCREENS = ("none", SAMPLE_SCREEN)
SAMPLE_KINDS = ("beam_shear", "column_shear", "joint_shear")
SAMPLE_SCREEN_BASIS = (
    "decision of 2026-11-15 on the gravity-joint demand basis: the design keeps the nominal-moment demand of ACI 318-19 "
    "Chapter 15 for the gravity joints, and every response-history sample is screened. A sample is flagged when the "
    "run's absolute peak of any member shear (beam ends; column ends in global x and y) or joint shear (every floor "
    "joint, gravity and frame, both directions, on the lower free body with jd = 0.9 d) passes the design strength "
    "phi Vn of the saved record (nominal material strengths; phi 0.75 member shear, 0.85 special-frame joints of "
    "18.8.4, 0.75 Chapter 15 joints). The peak itself is compared: no load factor and no 1.3 suite factor. The response "
    "model has rigid joints and flexure-only members, so neither failure can appear in the histories. A flagged sample "
    "is kept and marked; excluding it is a choice of the dataset assembly.")
_RECORD_SYSTEMS = {"sfrs": "frame", "gravity": "gravity"}         # the system names of a grouped design record


def _member_systems(record):
    """member tag -> "frame" | "gravity" from the saved record's system assignment ("unknown" for another name)."""
    members = (((record or {}).get("member_groups") or {}).get("assignments") or {}).get("members") or []
    return {int(m["member_tag"]): _RECORD_SYSTEMS.get(m.get("system"), "unknown") for m in members}


def _joint_location(joint, systems):
    """The role of one joint direction: "frame" when a frame beam frames into the joint along it;
    "frame_line_out_of_plane" when only gravity beams do and the column below or above is a frame column (a frame
    joint loaded normal to its frame); "gravity" otherwise; "unknown" when the record names no system for a member."""
    def system(tag):
        return systems.get(int(tag), "unknown")
    beams = [system(joint[side]) for side in ("minus", "plus") if joint.get(side) is not None]
    columns = [system(joint[side]) for side in ("below", "above") if joint.get(side) is not None]
    if "frame" in beams:
        return "frame"
    if "unknown" in beams + columns:
        return "unknown"
    return "frame_line_out_of_plane" if "frame" in columns else "gravity"


def _ratio(value, limit):
    return float(value) / float(limit) if value is not None and limit else None


def _over(row, name="peak_over_design"):
    return (row.get(name) or 0.0) > 1.0


def _peak_fields(row, capacity):
    peak = row.get("peak_abs")
    return {"peak_abs_kip": peak, "t_peak_sec": row.get("t_peak"), "design_strength_kip": float(capacity["design"]),
            "nominal_strength_kip": capacity.get("nominal"), "peak_over_design": _ratio(peak, capacity["design"]),
            "peak_over_nominal": _ratio(peak, capacity.get("nominal")),
            "first_over_design_sec": row.get("first_over_design_sec"),
            "first_over_nominal_sec": row.get("first_over_nominal_sec")}


_COMPACT = ("kind", "location", "tag", "component", "node", "axis", "story", "level", "grid", "peak_abs_kip",
            "design_strength_kip", "peak_over_design", "peak_over_nominal", "t_peak_sec", "first_over_design_sec")


def _compact(row):
    return {key: row[key] for key in _COMPACT if key in row}


def _kind_summary(rows, without):
    out = {"rows": len(rows), "rows_without_design_strength": int(without),
           "rows_over_design": sum(1 for r in rows if _over(r)),
           "rows_over_nominal": sum(1 for r in rows if _over(r, "peak_over_nominal"))}
    if rows:
        worst = max(rows, key=lambda r: r["peak_over_design"] or 0.0)
        out["largest_peak_over_design"] = worst["peak_over_design"]
        out["largest_at"] = _compact(worst)
        out["largest_peak_over_nominal"] = max((r["peak_over_nominal"] or 0.0) for r in rows)
        locations = {}
        for r in rows:
            entry = locations.setdefault(r["location"], {"rows": 0, "rows_over_design": 0, "largest_peak_over_design": 0.0})
            entry["rows"] += 1
            entry["rows_over_design"] += int(_over(r))
            entry["largest_peak_over_design"] = max(entry["largest_peak_over_design"], r["peak_over_design"] or 0.0)
        out["by_location"] = dict(sorted(locations.items()))
    return out


def sample_screen(envelope, record, completed=True):
    """The SAMPLE_SCREEN_BASIS screen of one run. ``envelope``: ForceEnvelope.result() of an observer built with the
    capacities (from_record); ``record``: the saved design record (member systems, joint checks); ``completed``:
    whether the analysis ran every scheduled step.

    Status "flagged" when any row passes phi Vn (whatever else holds); "clear" when none does, every action has a
    design strength, steps were observed and the run completed; "incomplete" otherwise, with the reasons. Each joint
    row also carries the design demand of its joint type in that direction (vj_kip of the record) and the peak over it:
    information on the nominal-moment basis, not part of the flag."""
    systems = _member_systems(record)
    checks = {}
    for joint_type in (((record or {}).get("capacity_design") or {}).get("joint_types") or {}).values():
        for name in joint_type.get("joints") or []:
            checks[int(str(name).split("_")[-1])] = joint_type.get("shear") or {}
    rows, without = [], dict.fromkeys(SAMPLE_KINDS, 0)
    for tag, member in envelope["members"].items():
        kind = "beam_shear" if member["kind"] == BEAM else "column_shear"
        for name, row in member["components"].items():
            capacity = row.get("capacity_kip") or {}
            if not capacity.get("design"):
                without[kind] += 1
                continue
            rows.append({"kind": kind, "location": systems.get(int(tag), "unknown"), "tag": int(tag), "component": name,
                         "group_id": member.get("group_id"), "story": member.get("story"),
                         "grid": [member.get("grid_i"), member.get("grid_j")], **_peak_fields(row, capacity)})
    for joint in envelope["joints"]:
        capacity = joint.get("capacity_kip") or {}
        if not capacity.get("design"):
            without["joint_shear"] += 1
            continue
        check = (checks.get(int(joint["node"])) or {}).get(joint["axis"]) or {}
        lower = joint["lower"]                              # the joint shear is the lower free body's (see assess)
        rows.append({"kind": "joint_shear", "location": _joint_location(joint, systems), "node": int(joint["node"]),
                     "axis": joint["axis"], "level": joint.get("level"), "grid": [joint.get("grid_i"), joint.get("grid_j")],
                     "joint_type": check.get("type_id"), "design_clause": check.get("clause"),
                     "beam_moment_basis": check.get("beam_moment_basis"), **_peak_fields(lower, capacity),
                     "design_vu_of_type_kip": check.get("vj_kip"),
                     "peak_over_design_vu_of_type": _ratio(lower.get("peak_abs"), check.get("vj_kip"))})
    steps = int(envelope.get("steps_observed") or 0)
    over = [r for r in rows if _over(r)]
    reasons = []
    if any(without.values()):
        reasons.append("actions without a design strength: " + ", ".join(f"{k} {v}" for k, v in without.items() if v))
    if steps == 0:
        reasons.append("no step was observed")
    if not completed:
        reasons.append("the analysis did not run every scheduled step; the screen covers the steps it ran")
    status = "flagged" if over else ("incomplete" if reasons else "clear")
    return {"method": SAMPLE_SCREEN, "basis": SAMPLE_SCREEN_BASIS, "status": status, "flagged": bool(over),
            "reasons": reasons, "envelope_method": envelope.get("method"), "jd_factor": envelope.get("jd_factor"),
            "steps_observed": steps, "last_time_sec": envelope.get("last_time_sec"), "run_completed": bool(completed),
            "rows_over_design": len(over),
            "summary": {kind: _kind_summary([r for r in rows if r["kind"] == kind], without[kind]) for kind in SAMPLE_KINDS},
            "rows": rows}


def sample_screen_description(screen, rows_file=None, listed=20):
    """The part of a sample screen kept in the run's description: everything but the rows, with the rows over phi Vn
    listed largest first, at most ``listed`` per action, and the count of those not listed; ``rows_file`` names the
    file that holds every row."""
    out = {key: value for key, value in screen.items() if key != "rows"}
    over = sorted((r for r in screen["rows"] if _over(r)), key=lambda r: -r["peak_over_design"])
    shown = []
    for kind in SAMPLE_KINDS:
        shown += [_compact(r) for r in over if r["kind"] == kind][:listed]
    out["rows_over_design_listed"] = shown
    out["rows_over_design_not_listed"] = len(over) - len(shown)
    out["rows_file"] = rows_file
    return out
