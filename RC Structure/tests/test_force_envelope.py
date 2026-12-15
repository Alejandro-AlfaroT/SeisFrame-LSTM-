"""The force-controlled envelope of the response histories (Analysis.Force_Envelope, 2026-11-14): the joint shear
signs on a cruciform joint whose answer is known by hand, in both directions, and the member shear tracking."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import openseespy.opensees as ops                                               # noqa: E402
from Analysis import Force_Envelope as fe                                        # noqa: E402

H, L, P, JD = 144.0, 240.0, 10.0, 20.0


def cruciform(axis):
    """Column below (1), column above (2), beam on the minus side (3, the joint at its j end), beam on the plus side
    (4, the joint at its i end); the base pinned, the beam ends on vertical rollers, P at the column top along
    ``axis``. Returns {tag: localForce}. Statics: column shears P; beam moments at the joint P H each; beam shears
    P H / L; the joint shear magnitude 2 P H / jd - P (both free bodies)."""
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    unit = (1.0, 0.0) if axis == "x" else (0.0, 1.0)
    ops.node(1, 0.0, 0.0, 0.0)
    ops.node(2, 0.0, 0.0, H)
    ops.node(3, 0.0, 0.0, 2 * H)
    ops.node(4, -L * unit[0], -L * unit[1], H)
    ops.node(5, L * unit[0], L * unit[1], H)
    # out-of-plane DOFs held: the other translation and the rotations about the vertical and the in-plane axis
    other, bend = (2, 4) if axis == "x" else (1, 5)
    for node in (1, 2, 3, 4, 5):
        dofs = [0] * 6
        dofs[other - 1] = 1
        dofs[bend - 1] = 1
        dofs[5] = 1
        if node == 1:
            dofs[0] = dofs[1] = dofs[2] = 1
        if node in (4, 5):
            dofs[2] = 1
        ops.fix(node, *dofs)
    ops.geomTransf("Linear", 1, 1, 0, 0)              # columns: the model's vecxz
    ops.geomTransf("Linear", 2, 0, 0, 1)              # beams: the model's vecxz
    section = (400.0, 4000.0, 1600.0, 2.0e4, 1.0e4, 1.0e4)
    ops.element("elasticBeamColumn", 1, 1, 2, *section, 1)
    ops.element("elasticBeamColumn", 2, 2, 3, *section, 1)
    ops.element("elasticBeamColumn", 3, 4, 2, *section, 2)
    ops.element("elasticBeamColumn", 4, 2, 5, *section, 2)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(3, P * unit[0], P * unit[1], 0.0, 0.0, 0.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.test("NormDispIncr", 1e-12, 10)
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    forces = {tag: list(ops.eleResponse(tag, "localForce")) for tag in (1, 2, 3, 4)}
    ops.wipe()
    return forces


def floor_loaded(axis, top_load, floor_load, roof=False):
    """The cruciform with a floor force F at the joint node (the diaphragm force, entering at slab level) and P at the
    top of the column above; ``roof`` leaves the column above out (P must then be 0). Statics: column below shear
    P + F, column above P; beam moments at the joint (2P + F) H / 2 each, so T + C = (2P + F) H / jd and the joint shear
    on the mid-depth plane (the floor force above it) is T + C - (P + F)."""
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)
    unit = (1.0, 0.0) if axis == "x" else (0.0, 1.0)
    nodes = {1: (0.0, 0.0, 0.0), 2: (0.0, 0.0, H), 4: (-L * unit[0], -L * unit[1], H), 5: (L * unit[0], L * unit[1], H)}
    if not roof:
        nodes[3] = (0.0, 0.0, 2 * H)
    for tag, xyz in nodes.items():
        ops.node(tag, *xyz)
    other, bend = (2, 4) if axis == "x" else (1, 5)
    for tag in nodes:
        dofs = [0] * 6
        dofs[other - 1] = dofs[bend - 1] = dofs[5] = 1
        if tag == 1:
            dofs[0] = dofs[1] = dofs[2] = 1
        if tag in (4, 5):
            dofs[2] = 1
        ops.fix(tag, *dofs)
    ops.geomTransf("Linear", 1, 1, 0, 0)
    ops.geomTransf("Linear", 2, 0, 0, 1)
    section = (400.0, 4000.0, 1600.0, 2.0e4, 1.0e4, 1.0e4)
    ops.element("elasticBeamColumn", 1, 1, 2, *section, 1)
    if not roof:
        ops.element("elasticBeamColumn", 2, 2, 3, *section, 1)
    ops.element("elasticBeamColumn", 3, 4, 2, *section, 2)
    ops.element("elasticBeamColumn", 4, 2, 5, *section, 2)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(2, floor_load * unit[0], floor_load * unit[1], 0.0, 0.0, 0.0, 0.0)
    if not roof:
        ops.load(3, top_load * unit[0], top_load * unit[1], 0.0, 0.0, 0.0, 0.0)
    ops.constraints("Plain")
    ops.numberer("Plain")
    ops.system("FullGeneral")
    ops.test("NormDispIncr", 1e-12, 10)
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    assert ops.analyze(1) == 0
    tags = (1, 3, 4) if roof else (1, 2, 3, 4)
    forces = {tag: list(ops.eleResponse(tag, "localForce")) for tag in tags}
    ops.wipe()
    return forces


def observer(axis, capacities=None):
    members = [{"tag": 1, "kind": fe.COLUMN}, {"tag": 2, "kind": fe.COLUMN},
               {"tag": 3, "kind": fe.BEAM, "axis": axis}, {"tag": 4, "kind": fe.BEAM, "axis": axis}]
    joints = [{"node": 2, "level": 1, "axis": axis, "minus": 3, "plus": 4, "above": 2, "below": 1,
               "half_depth_in": 0.0, "jd_minus_in": JD, "jd_plus_in": JD}]
    return fe.ForceEnvelope(members, joints, capacities)


class CruciformJoint(unittest.TestCase):
    def test_joint_shear_is_t_plus_c_minus_column_shear_both_directions(self):
        expected = 2.0 * P * H / JD - P
        for axis in ("x", "y"):
            forces = cruciform(axis)
            env = observer(axis)
            env.start({tag: [0.0] * 12 for tag in forces}, 0.0)
            env.step(0, 1.0, "Newton", forces)
            joint = env.result()["joints"][0]
            self.assertAlmostEqual(joint["upper"]["peak_abs"], expected, places=6, msg=axis)
            self.assertAlmostEqual(joint["lower"]["peak_abs"], expected, places=6, msg=axis)
            self.assertAlmostEqual(joint["peak_abs"], expected, places=6)

    def test_member_shears_and_first_exceedance(self):
        forces = cruciform("x")
        capacities = {"member": {(1, "vx_i"): {"nominal": 0.6 * P}}, "joint": {(2, "x"): {"nominal": 1.0e6}}}
        env = observer("x", capacities)
        env.start({tag: [0.0] * 12 for tag in forces}, 0.0)
        env.step(0, 0.5, "Newton", {tag: [0.5 * v for v in f] for tag, f in forces.items()})
        env.step(1, 1.0, "Newton", forces)
        result = env.result()
        column = result["members"]["1"]["components"]
        self.assertAlmostEqual(column["vx_i"]["peak_abs"], P, places=9)
        self.assertAlmostEqual(column["vx_i"]["t_peak"], 1.0)
        self.assertAlmostEqual(column["vx_i"]["first_over_nominal_sec"], 1.0)    # 0.5 P at t = 0.5 is not over
        self.assertIsNone(result["joints"][0]["upper"].get("first_over_nominal_sec"))
        beam = result["members"]["3"]["components"]
        self.assertAlmostEqual(beam["vz_i"]["peak_abs"], P * H / L, places=9)
        self.assertAlmostEqual(beam["vz_j"]["peak_abs"], P * H / L, places=9)
        self.assertEqual(column["vx_i"]["gravity"], 0.0)

    def test_the_joint_shear_is_the_lower_free_body_with_a_floor_force(self):
        p, f = P, 2.0 * P
        for axis in ("x", "y"):
            forces = floor_loaded(axis, p, f)
            env = observer(axis, {"joint": {(2, axis): {"nominal": 1.0e6, "design": 1.0e6}}})
            env.start({tag: [0.0] * 12 for tag in forces}, 0.0)
            env.step(0, 1.0, "Newton", forces)
            result = env.result()
            joint = result["joints"][0]
            t_plus_c = (2 * p + f) * H / JD
            self.assertAlmostEqual(joint["lower"]["peak_abs"], t_plus_c - (p + f), places=6, msg=axis)
            self.assertAlmostEqual(joint["upper"]["peak_abs"], t_plus_c - p, places=6, msg=axis)      # audit only
            self.assertAlmostEqual(joint["peak_abs"], t_plus_c - (p + f), places=6)
            screen = fe.assess(result, sds=0.0)                                                    # gamma 1.2 and 0.9
            row = next(r for r in screen["rows"] if r["kind"] == "joint_shear")
            self.assertAlmostEqual(row["peak_abs_kip"], t_plus_c - (p + f), places=6)
            self.assertAlmostEqual(row["screen_demand_kip"], 1.3 * (t_plus_c - (p + f)), places=6)  # no gravity part

    def test_a_roof_joint_is_relieved_by_the_column_below(self):
        f = P
        forces = floor_loaded("x", 0.0, f, roof=True)
        members = [{"tag": 1, "kind": fe.COLUMN}, {"tag": 3, "kind": fe.BEAM, "axis": "x"},
                   {"tag": 4, "kind": fe.BEAM, "axis": "x"}]
        joints = [{"node": 2, "level": 1, "axis": "x", "minus": 3, "plus": 4, "above": None, "below": 1,
                   "half_depth_in": 0.0, "jd_minus_in": JD, "jd_plus_in": JD}]
        env = fe.ForceEnvelope(members, joints)
        env.start({tag: [0.0] * 12 for tag in forces}, 0.0)
        env.step(0, 1.0, "Newton", forces)
        joint = env.result()["joints"][0]
        self.assertAlmostEqual(joint["peak_abs"], f * H / JD - f, places=6)                       # T + C - Vcol below
        self.assertAlmostEqual(joint["upper"]["peak_abs"], f * H / JD, places=6)                  # no column above

    def test_a_missing_member_is_refused(self):
        env = observer("x")
        with self.assertRaises(ValueError):
            env.step(0, 0.0, "Newton", {1: [0.0] * 12})


if __name__ == "__main__":
    unittest.main()
