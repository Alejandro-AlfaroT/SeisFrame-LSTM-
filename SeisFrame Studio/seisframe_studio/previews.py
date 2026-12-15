"""Motion previews for the page, without the model: the scaled pair, its peaks, its length on the model's clock and
the 5 %-damped pseudo-acceleration spectra of both components, with the training-range warnings of the motion."""

from __future__ import annotations

import numpy as np

from . import motions, ranges

CLOCK_DT = 0.02
G = 386.4
PERIODS = np.geomspace(0.05, 5.0, 60)


def spectra(acc_in_s2, dt, periods=PERIODS, zeta=0.05):
    """Pseudo-acceleration spectrum in g (Newmark average acceleration on the record's own step, from rest)."""
    a = np.asarray(acc_in_s2, dtype=float)
    w = 2.0 * np.pi / np.asarray(periods)
    k, c = w ** 2, 2.0 * zeta * w
    kh = k + 2.0 * c / dt + 4.0 / dt ** 2
    a1, a2 = 4.0 / dt ** 2 + 2.0 * c / dt, 4.0 / dt + c
    u = np.zeros_like(w)
    v = np.zeros_like(w)
    acc = np.full_like(w, -a[0])
    peak = np.zeros_like(w)
    for i in range(1, len(a)):
        un = (-a[i] + a1 * u + a2 * v + acc) / kh
        vn = 2.0 / dt * (un - u) - v
        acc = 4.0 / dt ** 2 * (un - u) - 4.0 / dt * v - acc
        u, v = un, vn
        np.maximum(peak, np.abs(u), out=peak)
    return k * peak / G


def motion_preview(record_x, record_y, scale_x, scale_y, limits):
    ax, ay, dt = motions.load_pair(record_x, record_y, scale_x, scale_y)
    rows = int(np.floor(len(ax) * dt / CLOCK_DT + 1e-6)) + 1
    peak = [float(np.abs(ax).max() / G), float(np.abs(ay).max() / G)]
    stride = max(1, int(np.ceil(len(ax) / 4000)))
    return {"record_x": record_x, "record_y": record_y, "scale_x": scale_x, "scale_y": scale_y, "dt": dt,
            "samples": int(len(ax)), "duration_sec": float((len(ax) - 1) * dt), "rows": rows, "peak_g": peak,
            "stride": stride, "x_g": np.round(ax[::stride] / G, 4).tolist(), "y_g": np.round(ay[::stride] / G, 4).tolist(),
            "periods": PERIODS.tolist(), "sa_x_g": np.round(spectra(ax, dt), 4).tolist(),
            "sa_y_g": np.round(spectra(ay, dt), 4).tolist(),
            "warnings": ranges.check_motion(peak, rows, max(scale_x, scale_y), limits)}
