"""Shared inch-pound slab rules. Special seismic joint hooks use 18.8.5.1 separately."""
import math

from Design import ACI_Edition as aci


def shear_size_factor(depth_in):
    """22.5.5.1.3, US printing p.445. The September 2026 errata leave it unchanged."""
    if not math.isfinite(depth_in) or depth_in <= 0:
        raise ValueError("A positive finite effective depth in inches is required.")
    ratio = 2.0 / (1.0 + depth_in / 10.0)
    return min(1.0, ratio if aci.is_2025() else math.sqrt(ratio))


def standard_hook_2025(bar_size, db_in, fc_ksi, stress_ksi, *, normalweight=True):
    """25.4.3.1–2 for uncoated bars. No favorable cover or tie credit.

    The caller checks physical bend, confinement and embedment. Use actual
    design stress, including any 8.7.4.2.2 substitution, exactly once.
    """
    if bar_size not in (3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 18):
        raise ValueError("Unsupported hooked bar size.")
    if any(not math.isfinite(x) or x <= 0 for x in (db_in, fc_ksi, stress_ksi)):
        raise ValueError("Hook diameter, concrete strength and bar stress must be positive and finite.")
    size = {10: 1.15, 11: 1.15, 14: 1.3, 18: 1.5}.get(bar_size, 1.0)
    lam = 1.0 if normalweight else 0.75
    root = min(100.0, math.sqrt(fc_ksi * 1000.0))  # 25.4.1.4
    length = 1000.0 * stress_ksi * size * db_in / (50.0 * lam * root)
    return max(length, 8.0 * db_in, 6.0), {
        "db_in": db_in, "psi_e": 1.0, "psi_s": size, "psi_cc": 1.0, "psi_r": 1.0,
        "lambda": lam, "stress_ksi": stress_ksi, "equation": "ACI 318-25 25.4.3.1"
    }
