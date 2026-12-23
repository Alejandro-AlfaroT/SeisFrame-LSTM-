"""Rigid joint zones in the columns of the hinge member model: an option for the next dataset (decided 2026-12-22).

The member spring calibration IMK_Spring_Mapping.RESPONSE_STIFFNESS_COLUMN_ZONES switches them on; every other calibration
builds the centerline frame, where a column's hinges sit at the joint centers. With the option

  * a column and its two hinges run from beam face to beam face. The zone at a joint is half the depth of the deepest beam
    that frames into it (the convention of Member_Properties.column_clear_height_in); the base has no zone;
  * the beams still reach the joint center (PEER/ATC-72-1, 3.4.3: special moment frames whose columns are at least 1.2 times
    as strong as their beams). The same zone is used at frame, gravity and roof joints.

Each zone is a short elastic element between the joint and the face, ZONE_STIFFNESS_FACTOR times as stiff as the uncracked
column, with the P-Delta transformation of the columns. A rigid link would do for the stiffness, but it carries no P-Delta
moment over the joint depth. The zone carries the column's self-weight over its length. Its force at the joint is what the
column delivers to the joint; the column element's own end force is the one at the beam face.

The hinge registry keeps the joints as the member's nodes and the clear height as its length; ``joint_zones`` is added to
the entry of every column.
"""
from __future__ import annotations

import openseespy.opensees as ops

import Structure_Parameters as sp
from Model import IMK_Spring_Mapping as spring_mapping
from Model import Member_Groups as mg

# Face nodes and zone elements: above the members and the floor masters, below the joint springs (1,500,000).
ZONE_TAG_BASE = 1_000_000
ZONE_STIFFNESS_FACTOR = 100.0
END_IDS = {"i": 1, "j": 2}


def active():
    """Whether the configured calibration gives the columns joint zones (never raises)."""
    return spring_mapping.active_calibration() == spring_mapping.RESPONSE_STIFFNESS_COLUMN_ZONES


def zone_tag(ele_tag, end):
    """Tag of the face node and of the zone element at one end ("i" or "j") of a column."""
    tag = ZONE_TAG_BASE + 10 * int(ele_tag) + END_IDS[end]
    if tag >= min(sp.JOINT_ELEMENT_TAG_BASE, sp.JOINT_BEAM_CORE_TAG_BASE):
        raise ValueError(f"Column {ele_tag}: its zone tag {tag} runs into the joint spring tags.")
    return tag


def joint_zone_in(level, i, j):
    """Half the depth of the deepest beam at the joint; 0 at the base (level 0)."""
    if level < 1:
        return 0.0
    joint = mg.joint_members(level, i, j)
    return 0.5 * max(joint[key].design.h_in for key in ("beam_x_minus", "beam_x_plus", "beam_y_minus", "beam_y_plus")
                     if joint[key] is not None)


def column_zones_in(ele_tag):
    """{"i": zone at the lower joint, "j": zone at the upper joint} of a column, inch."""
    kind, story, i, j = mg.member_position(ele_tag)
    if kind != "column":
        raise ValueError(f"Member {ele_tag} is a {kind}, not a column.")
    return {"i": joint_zone_in(story - 1, i, j), "j": joint_zone_in(story, i, j)}


def create_column(ele_tag, n_i, n_j, transf_tag):
    """The hinge column between the beam faces of joints n_i (below) and n_j, and its zones."""
    from Model.IMK_Hinges import create_imk_member, hinge_backbone
    zones = column_zones_in(ele_tag)
    x, y, bottom = ops.nodeCoord(n_i)
    x_top, y_top, top = ops.nodeCoord(n_j)
    height = top - bottom
    if (x, y) != (x_top, y_top) or not height > sum(zones.values()):
        raise ValueError(f"Column {ele_tag}: joint zones {zones} do not fit a vertical column of {height} in.")
    faces, elements = {"i": n_i, "j": n_j}, {"i": None, "j": None}
    for end, z in (("i", bottom + zones["i"]), ("j", top - zones["j"])):
        if zones[end]:
            faces[end] = elements[end] = zone_tag(ele_tag, end)
            ops.node(faces[end], x, y, z)
    design = mg.resolve(ele_tag).design
    b, h, e = design.b_in, design.h_in, sp.concrete_ec_ksi(design.fc_ksi)
    stiff = [ZONE_STIFFNESS_FACTOR * v for v in (sp.approx_rect_j(b, h), sp.rect_iy(b, h), sp.rect_iz(b, h))]
    for end, (start, stop) in (("i", (n_i, faces["i"])), ("j", (faces["j"], n_j))):          # upward, as the column
        if elements[end] is not None:
            ops.element("elasticBeamColumn", elements[end], start, stop, ZONE_STIFFNESS_FACTOR * sp.rect_area(b, h), e,
                        sp.concrete_shear_modulus_ksi(e), *stiff, transf_tag)
    create_imk_member(ele_tag, faces["i"], faces["j"], "column", transf_tag, joint_nodes=(n_i, n_j))
    hinge_backbone(ele_tag)["joint_zones"] = {"length_in": zones, "elements": elements, "joint_to_joint_length_in": height,
                                              "rule": "half the depth of the deepest beam at the joint; none at the base"}


def zones_of(ele_tag):
    """The ``joint_zones`` entry of a member of the current build, or None."""
    from Model.IMK_Hinges import hinge_backbone
    return (hinge_backbone(ele_tag) or {}).get("joint_zones")


def installed_elements():
    """{column tag: its zone elements} in the current domain. Empty without the option, and for a domain built by another
    builder (the design's elastic frame), whatever the hinge registry still holds from an earlier build."""
    if not active():
        return {}
    from Model.IMK_Hinges import hinge_registry
    present = {int(t) for t in ops.getEleTags()}
    found = {tag: [z for z in entry["joint_zones"]["elements"].values() if z in present]
             for tag, entry in hinge_registry().items() if entry.get("joint_zones")}
    return {tag: elements for tag, elements in found.items() if elements}


def forces_at_joints(ele_tag, forces, read):
    """A member's 12 end forces at its joints: ``forces`` itself, except that an end with a zone takes the zone's force at the
    joint. ``read`` returns the same response of an element (ops.eleForce, or its local force)."""
    zones = zones_of(ele_tag)
    if zones is None or not forces:
        return forces
    lower, upper = zones["elements"]["i"], zones["elements"]["j"]
    start = list(forces[:6]) if lower is None else list(read(lower))[:6]
    stop = list(forces[6:12]) if upper is None else list(read(upper))[6:12]
    return start + stop


def installation_problems():
    """Why the columns of the current domain do not have the zones of their own joints; empty when they do."""
    from Model.IMK_Hinges import hinge_registry
    present, problems = {int(t) for t in ops.getEleTags()}, []
    for tag, entry in hinge_registry().items():
        if entry["member_type"] != "column":
            continue
        zones, wanted = entry.get("joint_zones"), column_zones_in(tag)
        if zones is None:
            problems.append(f"column {tag} has no joint zone record")
            continue
        for end in ("i", "j"):
            joint, face, element = entry[f"node_{end}"], entry[f"end_node_{end}"], zones["elements"][end]
            distance = abs(ops.nodeCoord(face)[2] - ops.nodeCoord(joint)[2])
            if abs(distance - wanted[end]) > 1e-6:
                problems.append(f"column {tag} end {end}: the face is {distance:g} in from the joint, not {wanted[end]:g}")
            if (element is None) != (wanted[end] == 0.0) or (element is not None and (
                    element not in present or sorted(ops.eleNodes(element)) != sorted((joint, face)))):
                problems.append(f"column {tag} end {end}: no zone element between the joint and the face")
    return problems
