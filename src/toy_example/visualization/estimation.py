"""Covariance-envelope figures."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse

from toy_example.config import EstimatorConfig, SystemConfig
from toy_example.estimation import envelope, period_bound
from toy_example.estimation.period_bound import ResetTables
from toy_example.simulation.simulator import EKFRollout
from toy_example.visualization.common import draw_scene, setup_xy


def plot_ekf_run(sys: SystemConfig, est: EstimatorConfig, ro: EKFRollout, i: int = 0, ellipse_every: float = 0.5,
                 tables: ResetTables | None = None) -> plt.Figure:
    """One EKF closed-loop run. Top: true vs estimated path, kσ position ellipses, dropout zones.
    Bottom: per axis the error e = x̂ - x with the EKF kσ band and the bound box k √a s along this run's
    measurement history, and the BRT box k √c s + hold margin; last panel: a, the per-period bound c, and λ_max(C).
    Gray time spans: periods after a missed measurement (true position in a dropout zone).
    With `tables`, c is the 4D BRT's per-period node (rounded up) and its 3σ circle (cS) is drawn around the
    estimate; otherwise c is the exact per-period peak."""
    t = ro.times[:-1]
    _, a_post = envelope.path_bound(sys, est, ro.received)
    box = envelope.half_widths(a_post[i], est)
    p = ro.covariances[i]
    sigma = np.sqrt(np.diagonal(p, axis1=-2, axis2=-1))
    k = est.k_sigma
    every = round(est.meas_dt / est.control_dt)
    missed = [j for j in range(every, len(t), every) if not ro.received[i, j]]
    if tables is None:
        c = envelope.period_peaks(sys, est, a_post)[i]
    else:
        c = tables.nodes[period_bound.node_path(tables, ro.received[:, ::every])[i]]
    c_step = np.repeat(c, every)[: len(t)]
    c_box = envelope.half_widths(c_step, est) + envelope.hold_margin(sys, est)

    fig = plt.figure(figsize=(16, 8))
    grid = fig.add_gridspec(2, 4, height_ratios=(1.3, 1))
    ax = fig.add_subplot(grid[0, :])
    draw_scene(ax, sys, zones=est.dropout_zones)
    hit = int(np.argmax(ro.failure[i] < 0)) if ro.collided[i] else None
    ax.plot(ro.states[i, :, 0], ro.states[i, :, 1], "-", color="k", lw=2, label="true")
    ax.plot(ro.estimates[i, :, 0], ro.estimates[i, :, 1], "-", color="tab:blue", lw=1, label="EKF estimate")
    marks = np.arange(0, len(t), round(ellipse_every / est.control_dt))
    for j in marks:
        w, v = np.linalg.eigh(p[j, :2, :2])
        angle = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
        ax.add_patch(Ellipse(ro.estimates[i, j, :2], 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=angle,
                             facecolor="tab:blue", edgecolor="none", alpha=0.25, zorder=3))
    ax.plot(ro.estimates[i, marks, 0], ro.estimates[i, marks, 1], "o", color="tab:blue", ms=4, zorder=4,
            label=f"estimate + {k:g}σ position ellipse (every {ellipse_every:g} s)")
    for j in marks:
        ax.add_patch(Circle(ro.estimates[i, j, :2], k * np.sqrt(c_step[j]) * est.meas_std[0], fill=False,
                            edgecolor="tab:purple", lw=1, zorder=3))
    ax.plot([], [], color="tab:purple", lw=1, label=f"{k:g}σ of c S (bound used by the BRT)")
    if missed:
        ax.plot(ro.states[i, missed, 0], ro.states[i, missed, 1], "|", color="dimgray", ms=8, zorder=4,
                label="missed measurement")
    if hit is not None:
        ax.plot(*ro.states[i, hit, :2], "x", color="tab:red", ms=12, mew=3, zorder=7, label="collision")
    setup_xy(ax, sys)
    ax.legend(fontsize=8, loc="upper right")
    outcome = f"collision t={ro.collision_time[i]:.2f} s" if ro.collided[i] else "safe"
    ax.set_title(f"EKF closed loop, run {i}: x0 = {np.round(ro.states[i, 0], 2)}, {outcome}, "
                 f"{len(missed)} missed measurements")

    def shade(ax):
        for j in missed:
            ax.axvspan(t[j], t[j] + est.meas_dt, color="gray", alpha=0.15, lw=0)

    for d, (name, unit) in enumerate(zip(("x", "y", "θ"), ("m", "m", "rad"))):
        ax = fig.add_subplot(grid[1, d])
        shade(ax)
        ax.plot(t, ro.errors[i, :, d], color="k", lw=1, label="error x̂ - x")
        ax.fill_between(t, -k * sigma[:, d], k * sigma[:, d], color="tab:blue", alpha=0.2, label=f"EKF ±{k:g}σ")
        ax.plot(t, box[:, d], color="tab:orange", lw=1, label="bound box (a_k|k)")
        ax.plot(t, -box[:, d], color="tab:orange", lw=1)
        ax.plot(t, c_box[:, d], color="tab:purple", lw=1.5, label="BRT box (c + hold margin)")
        ax.plot(t, -c_box[:, d], color="tab:purple", lw=1.5)
        ax.set_xlabel("t (s)")
        ax.set_ylabel(f"e_{name} ({unit})")
        ax.grid(True)
        if d == 0:
            ax.legend(fontsize=8)
    ax = fig.add_subplot(grid[1, 3])
    shade(ax)
    s_inv = np.diag(1 / np.asarray(est.meas_std))
    lam = np.linalg.eigvalsh(s_inv @ ro.covariances @ s_inv)[..., -1]
    ax.plot(t, lam[i], color="tab:blue", lw=1, label="λ_max(C_k|k) (EKF)")
    ax.plot(t, a_post[i], color="tab:orange", lw=1, label="a_k|k (bound)")
    ax.stairs(c, np.append(t[::every], t[-1] + est.control_dt), baseline=None, color="tab:purple", lw=1.5,
              label="c (per-period bound)")
    ax.set_yscale("log")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("scaled covariance (× S)")
    ax.set_title("P ⪯ a S  ⟺  λ_max(C) ≤ a ≤ c", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True)
    fig.tight_layout()
    return fig

