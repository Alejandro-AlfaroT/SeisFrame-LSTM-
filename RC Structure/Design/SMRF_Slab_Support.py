"""Gravity free bodies for the conventional 318-25 floor comparison.

The validated plate transfer is a nodal load model on the centerline rectangle.
The frame receives loads outside that rectangle separately. Include only the
direct slab/interface actions inside each cut, never the frame end shears.
This screen does not recover a physical mesh trace or lateral slab actions.
"""
import math

from Design import ACI_Edition as aci
from Design import SMRF_Floor_Sections as sections
from Design import SMRF_Slab_Local_Shear as shear
from Design.SMRF_Common import make_check, not_evaluated
from Design.SMRF_Demands import live_load_patterns, strength_load_combinations
from Design.SMRF_Floor_Transfer import global_couple, validate_floor_transfer

SHEAR = "slab.support_gravity_shear"
STEEL = "slab.support_local_steel"
CLAUSES = {SHEAR: "ACI 318-25 8.4.4, 22.6.2-5 (plate gravity transfer)",
           STEEL: "ACI 318-25 8.6.1.2 (plate gravity transfer)"}


def _interface_nodes(case, lx, ly):
    """Slab on frame, positive downward P and physical global Mx, My."""
    for c in case["columns"]:
        yield (c["grid_i"] * lx, c["grid_j"] * ly, c["direct_load_kip"],
               c["couple_global_mx_kip_in"], c["couple_global_my_kip_in"])
    for beam in case["beams"]:
        axis, span, line = beam["axis"], beam["span_index"], beam["line_index"]
        couples = {f: global_couple(axis, a, b) for f, a, b in beam["node_couples"]}
        for f, load in beam["node_loads"]:
            i, j = (span + f, line) if axis == "x" else (line, span + f)
            yield (i * lx, j * ly, load, *couples[f])


def cut_resultant(perimeter, nodes, pressure_ksf, panels, lx, ly):
    """Net signed upward shear and physical moments about the trace centroid.

    The support acts opposite to the exported interface loads. Subtract the
    applied pressure only on each loaded panel's intersection with this cut.
    """
    x0, x1, y0, y1 = perimeter["bounds_in"]
    cx, cy = perimeter["centroid_in"]
    v = mx = my = 0.
    for x, y, load, moment_x, moment_y in nodes:
        if x0 <= x <= x1 and y0 <= y <= y1:
            v += load
            mx += (y - cy) * load - moment_x
            my -= (x - cx) * load + moment_y
    for i, j in panels:
        left, right = max(x0, i*lx), min(x1, (i+1)*lx)
        bottom, top = max(y0, j*ly), min(y1, (j+1)*ly)
        if left < right and bottom < top:
            load = pressure_ksf * (right-left) * (top-bottom) / 144.
            v -= load
            mx -= ((bottom+top)/2 - cy) * load
            my += ((left+right)/2 - cx) * load
    return v, mx, my


def _gravity_cases(sds, patterns):
    # Only the gravity component of each seismic family can be recovered here.
    seen = set()
    for case in strength_load_combinations(sds, live_patterns=patterns):
        key = case["dead"], case["live"], case["live_pattern"]
        if key not in seen:
            seen.add(key)
            label = case["family"] + "_vertical_only" if case["ex"] or case["ey"] else case["id"]
            yield label, *key


def _support_results(transfer, layout, thickness, fc, fy, sds):
    geometry = transfer["geometry"]
    nx, ny = geometry["num_bay_x"], geometry["num_bay_y"]
    lx, ly = geometry["bay_x_in"], geometry["bay_y_in"]
    footprint = dict(x_min_in=0., y_min_in=0., x_max_in=nx*lx, y_max_in=ny*ly)
    area = nx*lx*ny*ly/144.
    dead, live = transfer["dead_pressure_ksf"], transfer["live_pressure_ksf"]
    # Installed geometry and loads are matched upstream, recheck completeness
    # and force/couple balance here before using any individual unit load.
    validate_floor_transfer(transfer, geometry, transfer["sections"], thickness, dead*area, live*area)
    patterns = live_load_patterns(nx, ny) if live else []
    panels = [(i, j) for i in range(nx) for j in range(ny)]
    loaded = {"dead": panels, "live": panels}
    loaded.update({"live_pattern_" + p["id"]: p["panels"] for p in patterns})
    cases = transfer["unit_cases"]
    if set(cases) != set(loaded) or any(sorted(loaded["live_pattern_" + p["id"]]) != sorted(p["panels"])
                                        for p in transfer["live_patterns"]):
        raise ValueError("Incomplete or inconsistent frame live-load pattern coverage")
    nodes = {key: list(_interface_nodes(case, lx, ly)) for key, case in cases.items() if case}
    layers = layout["layers"]
    depths = [min(layers[f"{axis}_{face}"]["effective_depth_in"] for face in ("top", "bottom"))
              for axis in ("x", "y")]
    if not all(0 < d < thickness for d in depths):
        raise ValueError("Invalid effective depth in the installed mat")
    combinations = list(_gravity_cases(sds, patterns))
    for i in range(nx+1):
        for j in range(ny+1):
            column = sections.support(transfer["sections"], i, j)
            perimeter = shear.critical_perimeter(
                footprint, column_x_in=i*lx, column_y_in=j*ly,
                column_h_x_in=column["h_in"], column_b_y_in=column["b_in"],
                effective_depth_x_in=depths[0], effective_depth_y_in=depths[1])
            unit = {key: cut_resultant(perimeter, points, dead if key == "dead" else live, loaded[key], lx, ly)
                    for key, points in nodes.items()}
            for label, df, lf, pattern in combinations:
                live_key = "live" if pattern == "all" else "live_pattern_" + pattern
                q = unit[live_key] if live else (0., 0., 0.)
                force = [df*a + lf*b for a, b in zip(unit["dead"], q)]
                field = shear.critical_section_field(perimeter, fc_ksi=fc, slab_resultant_kip_kipin=force)
                steel = shear.local_minimum_steel(
                    perimeter, footprint, slab_thickness_in=thickness, fc_ksi=fc, fy_ksi=fy,
                    vuv_ksi=field["vuv_ksi"], provided_developed_area_in2={})
                info = dict(grid=[i, j], combination=label, position=perimeter["support_type"],
                            signed_v_mx_my_kip_kipin=force, bo_in=perimeter["bo_in"],
                            depth_in=perimeter["effective_depth_in"], centroid_in=perimeter["centroid_in"])
                yield field, steel, info


def support_rows(transfers, layout, thickness, fc, fy, *, floors, sds):
    """Separate envelopes for peak shear and the direct-stress steel trigger."""
    worst = trigger = None
    positions = set()
    checked = 0
    seen = set()
    try:
        if (not aci.is_2025() or not transfers or len(transfers) != floors
                or set(map(str, transfers)) != {str(f) for f in range(1, floors+1)}):
            raise ValueError("Requires a 318-25 transfer for every installed floor")
        for level in range(1, floors+1):
            transfer = transfers.get(level, transfers.get(str(level)))
            # validate_floor_transfers_by_floor returns the same object for identical floors.
            if id(transfer) in seen:
                continue
            seen.add(id(transfer))
            for field, steel, info in _support_results(transfer, layout, thickness, fc, fy, sds):
                checked += 1
                positions.add(info["position"])
                info["level"] = level
                ratio = steel["vuv_ksi"] / steel["trigger_shear_ksi"]
                if not math.isfinite(ratio) or not math.isfinite(field["utilization"]):
                    raise ValueError("Nonfinite slab support result")
                if worst is None or field["utilization"] > worst[0]:
                    worst = field["utilization"], field, info
                if trigger is None or ratio > trigger[0]:
                    trigger = ratio, steel, info
        if not checked:
            raise ValueError("No critical sections were checked")
    except (KeyError, IndexError, ValueError, TypeError, AttributeError, ArithmeticError) as exc:
        return [not_evaluated(name, clause, f"Support gravity evidence incomplete: {exc}")
                for name, clause in CLAUSES.items()]
    scope = dict(positions=sorted(positions), distinct_floors=len(seen), support_cases=checked,
                 basis="Centerline plate gravity free body. Point transfers inside the cut, including its boundary. "
                       "No lateral slab actions, openings, shear reinforcement or FE peak assessment.")
    _, field, info = worst
    peak = make_check(SHEAR, CLAUSES[SHEAR], field["code_peak_shear_ksi"], field["phi_vc_ksi"], "<=", "ksi",
                      details={**scope, **info, "field": field})
    _, steel, info = trigger
    if steel["triggered"]:
        local = not_evaluated(STEEL, CLAUSES[STEEL], "Developed tension steel by face and direction is required")
        local["details"].update(scope, **info, local=steel)
    else:
        local = make_check(STEEL, CLAUSES[STEEL], steel["vuv_ksi"], steel["trigger_shear_ksi"], "<=", "ksi",
                           details={**scope, **info, "triggered": False})
    return [peak, local]
