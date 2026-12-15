"""Initial modal damping of the nonlinear response-history analyses (policy decision of 2026-11-14).

Two policies, chosen per run and recorded with it:

* ``rayleigh_target_modes_1_3_v1``: the earlier rule, kept so the existing pilot and its records stay reproducible.
  Rayleigh coefficients giving the target ratio (5 % by default) at reference modes 1 and 3
  (Analysis.NTHA._compute_rayleigh); nothing else is checked.

* ``initial_modal_damping_cap_025_v1``: a 2.5 % ceiling on the added initial modal damping (ASCE/SEI 7-22 16.3.5
  limits the additional inherent damping of the significant modes to 2.5 %). The damping is Rayleigh damping
  proportional to the nodal masses and to the initial stiffness of the elastic member elements; the zeroLength hinge
  springs carry none (the zeroLength default, -doRayleigh 0, checked in the built domain) and neither do the penalty
  constraints. The procedure:

  1. the reference eigen analysis (undeformed, before gravity) and the gravity-equilibrated one, each with
     3 x NUM_FLOOR retained modes (the diaphragm spectrum of a rigid-floor model: ux, uy and rz of every floor) and
     a few more that show the spectrum is complete: a frequency gap after the retained modes, every floor's
     rigid-body x, y and rotation captured by the retained modes, each retained mode horizontal. When the eigen
     solver leaves the first extra mode unresolved, both states are computed again with more extra modes
     (EXTRA_MODE_RETRIES, 2026-11-17);
  2. the nominal fit: the ceiling ratio at the lowest and the highest retained reference frequencies;
  3. the assigned damping matrix (the one the transient analysis uses) is projected on the retained modes of both
     states. It is measured in a separate domain, built again with the hinge springs removed, because the generic
     Rayleigh reactions of OpenSees include a zeroLength spring whatever its -doRayleigh flag; the initial stiffness
     does not depend on the gravity state, so one domain serves both sets of modes;
  4. both coefficients are scaled by min(1, cap (1 - margin) / the largest projected ratio) over both states and
     every retained mode;
  5. the scaled coefficients are assigned in that domain and every projection is measured again.

  This is a ceiling, not uniform damping: the intermediate modes are damped less. It holds for the two initial states
  checked; nothing is asserted about the damping after yielding, and nonclassical coupling is only reported (the
  largest normalized off-diagonal term of the projected matrix). The 5 %-damped target spectrum of the ground-motion
  scaling is a separate convention and is not changed.

The measurement wipes the OpenSees domain (it builds its own domains); call it after the record is installed and
before the response-history model is built.
"""
from __future__ import annotations

import math

import numpy as np
import openseespy.opensees as ops

import Structure_Parameters as sp

POLICY_RAYLEIGH_MODES_1_3 = "rayleigh_target_modes_1_3_v1"
POLICY_CAP_025 = "initial_modal_damping_cap_025_v1"
POLICIES = (POLICY_RAYLEIGH_MODES_1_3, POLICY_CAP_025)

CAP_RATIO = 0.025
CAP_MARGIN = 1.0e-6                 # relative: the scaled largest ratio is cap x (1 - margin)
MODES_PER_FLOOR = 3                 # ux, uy, rz of a rigid floor
EXTRA_MODES = 3                     # computed beyond the retained ones, to show the gap
# More extra modes, in this order, when the first extra mode is unresolved (2026-11-17): on large plans ARPACK stops
# at its iteration limit before it converges the penalty-constraint modes that follow the diaphragm spectrum.
EXTRA_MODE_RETRIES = (12, 24)
MIN_DIAPHRAGM_CAPTURE = 0.99        # least share of a floor's rigid-body motion the retained modes reproduce
MIN_SPECTRUM_GAP = 5.0              # least omega(first extra) / omega(last retained)
MIN_HORIZONTAL_SHARE = 0.999        # least share of a retained mode's generalized mass in horizontal translation
RECHECK_TOLERANCE = 1.0e-9          # absolute, on a damping ratio
ELASTIC_ELEMENT_TYPES = ("ElasticBeam3d",)
HINGE_ELEMENT_TYPES = ("ZeroLength",)

PLACEMENT = ("Rayleigh damping: alphaM on the nodal masses and betaKinit on the initial stiffness of the elastic member "
             "elements (ElasticBeam3d); none on the zeroLength hinge springs (-doRayleigh 0, the default, measured zero "
             "in the built domain); none on the penalty constraints; no element mass")
PLACEMENT_EARLIER = ("Rayleigh damping: alphaM on the nodal masses and betaKinit on the initial stiffness of the elastic "
                     "member elements; the zeroLength hinge springs are built without -doRayleigh (default 0, excluded); "
                     "not measured on this path")
SCOPE = ("A ceiling on the added initial modal damping of the retained modes in the undeformed reference and the "
         "gravity-equilibrated states. Not uniform damping (intermediate modes are damped less), not a statement about "
         "damping after yielding, and not an empirical damping calibration. The 5 % target spectrum of the ground-motion "
         "scaling is a separate convention.")


class DampingPolicyError(RuntimeError):
    """The damping policy could not be established on the built model (incomplete spectrum, unexpected elements)."""


def policy_id(value):
    """The damping policy a run declares; None is the earlier rule. An unknown id raises."""
    if value is None:
        return POLICY_RAYLEIGH_MODES_1_3
    if value not in POLICIES:
        raise ValueError(f"damping policy {value!r} is not one of {POLICIES}.")
    return value


def rayleigh_fit(omega_i, omega_j, ratio):
    """(a0, a1) of the Rayleigh damping with ``ratio`` at the two circular frequencies (rad/s)."""
    omega_i, omega_j = float(omega_i), float(omega_j)
    if not (omega_i > 0.0 and omega_j > omega_i):
        raise DampingPolicyError(f"a Rayleigh fit needs 0 < omega_i < omega_j, got {omega_i} and {omega_j}.")
    return 2.0 * ratio * omega_i * omega_j / (omega_i + omega_j), 2.0 * ratio / (omega_i + omega_j)


def legacy_record(reference_modes, ratio, mode_i=0, mode_j=2):
    """What the earlier rule assigns: the coefficients of Analysis.NTHA._compute_rayleigh and their inputs."""
    from Analysis.NTHA import _compute_rayleigh
    a0, a1 = _compute_rayleigh(reference_modes, ratio, mode_i, mode_j)
    valid = [m for m in reference_modes if m.get("valid")]
    return {"policy_id": POLICY_RAYLEIGH_MODES_1_3, "target_ratio": float(ratio), "a0": a0, "a1": a1,
            "fit_modes": [mode_i + 1, mode_j + 1],
            "fit_periods_sec": [valid[mode_i]["period"], valid[mode_j]["period"]],
            "modal_state": "elastic reference before gravity",
            "placement": PLACEMENT_EARLIER,
            "scope": ("the earlier rule: the target ratio at two modes; other modes, the gravity state and the hinge "
                      "exclusion are not checked")}


# ---- the measurement ---------------------------------------------------------------------------------------------
def _eigen_state(count, modal):
    """(modes, node tags, phi[mode, node, dof]) of the current domain with ``count`` modes."""
    saved = sp.NUM_MODES
    sp.NUM_MODES = int(count)
    try:
        modes = modal()
    finally:
        sp.NUM_MODES = saved
    if len(modes) < count:
        raise DampingPolicyError(f"the eigen analysis returned {len(modes)} of {count} modes.")
    nodes = list(ops.getNodeTags())
    phis = np.array([[ops.nodeEigenvector(n, i + 1) for n in nodes] for i in range(count)], dtype=float)
    return modes, nodes, phis


def _diaphragm_vectors(nodes):
    """Unit rigid-body motions of every floor (ux, uy, rz about the floor's plan centre) on the massed grid nodes."""
    from Model.Build_Model import node_tag
    index = {n: i for i, n in enumerate(nodes)}
    x_center, y_center = sp.NUM_BAY_X * sp.BAY_X / 2.0, sp.NUM_BAY_Y * sp.BAY_Y / 2.0
    vectors = []
    for k in range(1, sp.NUM_FLOOR + 1):
        for dof in ("ux", "uy", "rz"):
            u = np.zeros((len(nodes), 6))
            for j in range(sp.NUM_BAY_Y + 1):
                for i in range(sp.NUM_BAY_X + 1):
                    row = index[node_tag(k, i, j)]
                    x, y = i * sp.BAY_X - x_center, j * sp.BAY_Y - y_center
                    if dof == "ux":
                        u[row, 0] = 1.0
                    elif dof == "uy":
                        u[row, 1] = 1.0
                    else:
                        u[row, 0], u[row, 1], u[row, 5] = -y, x, 1.0
            vectors.append((k, dof, u))
    return vectors


def _first_extra_resolved(modes, retained):
    """Whether the eigen analysis resolved the first mode beyond the retained ones: valid (Analysis.Modal: eigenvalue
    above EIGENVALUE_TOL) and not below the last retained one. An eigenvalue ARPACK did not converge comes back as
    0, a denormal or another leftover value (measured 2026-11-17)."""
    if len(modes) <= retained:
        return False
    first, last = modes[retained], modes[retained - 1]
    return bool(first.get("valid") and last.get("valid") and first["lambda"] >= last["lambda"])


def _completeness(modes, nodes, phis, retained, mass):
    """The checks that the retained modes are the complete horizontal diaphragm spectrum of this state."""
    omegas = [m.get("omega") for m in modes]
    valid = all(m.get("valid") for m in modes[:retained])
    gap = (omegas[retained] / omegas[retained - 1]
           if len(modes) > retained and modes[retained].get("valid") and omegas[retained - 1] else None)
    generalized = np.einsum("ind,nd,ind->i", phis, mass, phis)
    horizontal = np.einsum("ind,nd,ind->i", phis[:, :, :2], mass[:, :2], phis[:, :, :2])
    shares = [float(horizontal[i] / generalized[i]) if generalized[i] > 0 else 0.0 for i in range(retained)]
    captures = []
    kept = phis[:retained]
    gen = generalized[:retained]
    for floor, dof, u in _diaphragm_vectors(nodes):
        norm = float(np.einsum("nd,nd,nd->", u, mass, u))
        coupling = np.einsum("ind,nd,nd->i", kept, mass, u)
        captured = float(np.sum(coupling ** 2 / gen) / norm) if norm > 0 else 0.0
        captures.append({"floor": floor, "dof": dof, "captured": captured})
    cumulative = {axis: float(sum(((m.get("participation") or {}).get(f"modal_mass_ratio_{axis}") or 0.0)
                                  for m in modes[:retained])) for axis in ("x", "y")}
    least = min(captures, key=lambda c: c["captured"])
    passed = (valid and gap is not None and gap >= MIN_SPECTRUM_GAP and least["captured"] >= MIN_DIAPHRAGM_CAPTURE
              and min(shares) >= MIN_HORIZONTAL_SHARE)
    return {"passed": bool(passed), "retained_modes_valid": bool(valid), "spectrum_gap": gap,
            "least_diaphragm_capture": least, "diaphragm_capture": captures,
            "least_horizontal_share": min(shares), "horizontal_share": shares,
            "cumulative_mass_ratio": cumulative,
            "thresholds": {"spectrum_gap": MIN_SPECTRUM_GAP, "diaphragm_capture": MIN_DIAPHRAGM_CAPTURE,
                           "horizontal_share": MIN_HORIZONTAL_SHARE}}


def _mode_rows(modes, retained):
    return [{"mode": m["mode"], "period_sec": m.get("period"), "omega_rad_s": m.get("omega"),
             "mass_ratio_x": (m.get("participation") or {}).get("modal_mass_ratio_x"),
             "mass_ratio_y": (m.get("participation") or {}).get("modal_mass_ratio_y")} for m in modes[:retained]]


def _set_velocities(nodes, phi):
    for n, row in zip(nodes, phi):
        for d, value in enumerate(row, 1):
            ops.setNodeVel(n, d, float(value), "-commit")


def _rayleigh_products(nodes, phis, alpha_m, beta_k0):
    """Phi^T C Phi of the Rayleigh damping (alphaM, betaKinit) the domain assigns, from its Rayleigh reactions."""
    ops.rayleigh(float(alpha_m), 0.0, float(beta_k0), 0.0)
    product = np.zeros((len(phis), len(phis)))
    for i, phi in enumerate(phis):
        _set_velocities(nodes, phi)
        ops.reactions("-rayleigh")
        reaction = np.array([ops.nodeReaction(n) for n in nodes], dtype=float)
        product[:, i] = np.einsum("jnd,nd->j", phis, reaction)
    return product


def _ratios(c_gen, m_gen, omegas):
    return [float(c_gen[i, i] / (2.0 * omegas[i] * m_gen[i, i])) for i in range(len(omegas))]


def _offdiagonal_index(c_gen):
    diag = np.sqrt(np.abs(np.diag(c_gen)))
    normalized = np.abs(c_gen) / np.outer(diag, diag)
    np.fill_diagonal(normalized, 0.0)
    return float(normalized.max()) if normalized.size else 0.0


def _element_inventory():
    types = {}
    for tag in ops.getEleTags():
        types.setdefault(ops.eleType(tag), []).append(tag)
    unexpected = sorted(set(types) - set(ELASTIC_ELEMENT_TYPES) - set(HINGE_ELEMENT_TYPES))
    if unexpected:
        raise DampingPolicyError(f"the damping projection assumes elastic members and zeroLength hinges only; the domain "
                                 f"also holds {unexpected}.")
    return types


def measure_cap_policy(*, build=None, gravity=None, modal=None, verify_domain=None, cap=CAP_RATIO, margin=CAP_MARGIN):
    """The ``initial_modal_damping_cap_025_v1`` coefficients of the installed design, with their evidence.

    ``build``, ``gravity`` (apply the gravity loads and solve them), ``modal`` and ``verify_domain`` default to the
    production model builder, gravity, eigen analysis and profile check of the response-history route. Wipes the
    domain before and after. Raises DampingPolicyError when the spectrum is incomplete or the domain holds other
    elements than the projection assumes.
    """
    from Analysis.Modal import run_modal_analysis
    from Model.Build_Model import build_model
    if build is None:
        build = build_model
    if modal is None:
        modal = run_modal_analysis
    if gravity is None:
        from Analysis.Gravity import run_gravity_analysis
        from Loads.Gravity_Loads import apply_gravity_loads

        def gravity():
            apply_gravity_loads()
            return run_gravity_analysis()
    if verify_domain is None:
        from Model.Analysis_Profile import UNPROFILED, active_profile_id, verify_installed_domain

        def verify_domain():
            if active_profile_id() != UNPROFILED:
                verify_installed_domain(raise_on_failure=True)
    retained = MODES_PER_FLOOR * int(sp.NUM_FLOOR)
    attempts = []
    try:
        # 1. Both states' modes, in the response-history model as the response-history route builds it. When the
        #    first extra mode is unresolved in either state, both are computed again with more extra modes
        #    (2026-11-17); a design whose first count resolves it is computed exactly as before.
        for extra in (EXTRA_MODES,) + tuple(EXTRA_MODE_RETRIES):
            count = retained + extra
            ops.wipe()
            build()
            verify_domain()
            reference_modes, nodes, phi_reference = _eigen_state(count, modal)
            gravity_result = gravity()
            gravity_modes, nodes_after, phi_gravity = _eigen_state(count, modal)
            if nodes_after != nodes:
                raise DampingPolicyError("the node inventory changed between the reference and the gravity eigen analyses.")
            unresolved = {name: modes[retained].get("lambda") if len(modes) > retained else None
                          for name, modes in (("reference", reference_modes), ("gravity", gravity_modes))
                          if not _first_extra_resolved(modes, retained)}
            if not unresolved:
                break
            attempts.append({"computed_modes": count, "unresolved_first_extra_eigenvalue": unresolved})
        # 2. The assigned damping, in a domain built again without gravity: the hinge exclusion checked in place,
        #    then the hinge springs removed so the generic Rayleigh reactions are the assigned damping forces.
        ops.wipe()
        build()
        if list(ops.getNodeTags()) != nodes:
            raise DampingPolicyError("the rebuilt domain does not have the node inventory of the eigen analyses.")
        types = _element_inventory()
        hinges = [tag for kind in HINGE_ELEMENT_TYPES for tag in types.get(kind, [])]
        ops.rayleigh(0.0, 0.0, 1.0, 0.0)
        _set_velocities(nodes, phi_reference[0])
        hinge_force = max((max((abs(v) for v in ops.eleResponse(tag, "rayleighForces")), default=0.0) for tag in hinges),
                          default=0.0)
        if hinge_force != 0.0:
            raise DampingPolicyError(f"a zeroLength hinge carries Rayleigh damping (largest force {hinge_force}); the policy "
                                     "assumes -doRayleigh 0 on every hinge spring.")
        for tag in hinges:
            ops.remove("ele", tag)
        mass = np.array([ops.nodeMass(n) for n in nodes], dtype=float)
        states = {}
        for name, modes, phis in (("reference", reference_modes, phi_reference), ("gravity", gravity_modes, phi_gravity)):
            kept = phis[:retained]
            m_gen = _rayleigh_products(nodes, kept, 1.0, 0.0)
            k_gen = _rayleigh_products(nodes, kept, 0.0, 1.0)
            m_direct = np.einsum("ind,nd,jnd->ij", kept, mass, kept)
            mass_check = float(np.max(np.abs(m_gen - m_direct)) / np.max(np.abs(m_direct)))
            states[name] = {"modes": modes, "phis": kept, "m_gen": m_gen, "k_gen": k_gen,
                            "omegas": np.array([m["omega"] for m in modes[:retained]], dtype=float),
                            "mass_projection_check": mass_check,
                            "completeness": _completeness(modes, nodes, phis, retained, mass)}
        failed = [name for name, state in states.items() if not state["completeness"]["passed"]]
        if failed:
            raise DampingPolicyError(f"the retained modes are not the complete diaphragm spectrum in {failed}: "
                                     + "; ".join(f"{n}: {states[n]['completeness']['least_diaphragm_capture']}, gap "
                                                 f"{states[n]['completeness']['spectrum_gap']}" for n in failed)
                                     + (f"; the first extra mode was unresolved with "
                                        f"{[a['computed_modes'] for a in attempts]} computed modes" if attempts else ""))
        # 3. Nominal fit at the lowest and highest retained reference frequencies; its projection on both states.
        omega_low, omega_high = states["reference"]["omegas"][0], states["reference"]["omegas"][-1]
        nominal_a0, nominal_a1 = rayleigh_fit(omega_low, omega_high, cap)
        nominal = {name: _ratios(nominal_a0 * s["m_gen"] + nominal_a1 * s["k_gen"], s["m_gen"], s["omegas"])
                   for name, s in states.items()}
        largest = max(((name, i, value) for name, values in nominal.items() for i, value in enumerate(values)),
                      key=lambda item: item[2])
        if not largest[2] > 0.0:
            raise DampingPolicyError("the projected damping ratios are not positive.")
        # 4. One multiplier on both coefficients.
        multiplier = min(1.0, cap * (1.0 - margin) / largest[2])
        a0, a1 = nominal_a0 * multiplier, nominal_a1 * multiplier
        predicted = {name: [multiplier * v for v in values] for name, values in nominal.items()}
        # 5. The scaled coefficients assigned and every projection measured again.
        rechecked, offdiagonal = {}, {}
        for name, s in states.items():
            c_gen = _rayleigh_products(nodes, s["phis"], a0, a1)
            rechecked[name] = _ratios(c_gen, s["m_gen"], s["omegas"])
            offdiagonal[name] = _offdiagonal_index(c_gen)
        difference = max(abs(r - p) for name in states for r, p in zip(rechecked[name], predicted[name]))
        final_largest = max(max(values) for values in rechecked.values())
        if difference > RECHECK_TOLERANCE or final_largest > cap:
            raise DampingPolicyError(f"the assigned coefficients do not reproduce the scaled ratios (difference {difference}, "
                                     f"largest {final_largest}).")
        return {
            "policy_id": POLICY_CAP_025, "cap_ratio": cap, "margin_relative": margin,
            "a0": a0, "a1": a1, "multiplier": multiplier,
            "nominal": {"a0": nominal_a0, "a1": nominal_a1, "lower_mode": 1, "upper_mode": retained,
                        "lower_period_sec": 2.0 * math.pi / omega_low, "upper_period_sec": 2.0 * math.pi / omega_high,
                        "state": "elastic reference before gravity"},
            "largest_nominal": {"state": largest[0], "mode": largest[1] + 1, "ratio": largest[2]},
            "retained_modes": retained, "computed_modes": count,
            **({"extra_mode_attempts": attempts} if attempts else {}),
            "mode_count_rule": f"{MODES_PER_FLOOR} x NUM_FLOOR (rigid floors: ux, uy, rz), {EXTRA_MODES} more for the gap",
            "projected_ratios_nominal": nominal, "projected_ratios_final": rechecked,
            "largest_final_ratio": final_largest, "recheck_max_difference": difference,
            "offdiagonal_index_final": offdiagonal,
            "completeness": {name: s["completeness"] for name, s in states.items()},
            "mass_projection_check": {name: s["mass_projection_check"] for name, s in states.items()},
            "modes": {name: _mode_rows(s["modes"], retained) for name, s in states.items()},
            "hinge_exclusion": {"zero_length_elements": len(hinges), "largest_rayleigh_force": hinge_force,
                                "verified": True},
            "element_types": {kind: len(tags) for kind, tags in sorted(types.items())},
            "gravity_state": {"analysis": {k: gravity_result.get(k) for k in ("ok", "ux", "uy", "uz")}
                              if isinstance(gravity_result, dict) else None,
                              "periods_sec": [m.get("period") for m in gravity_modes[:retained]]},
            "placement": PLACEMENT, "scope": SCOPE,
        }
    finally:
        ops.wipe()
