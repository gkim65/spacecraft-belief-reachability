"""Figures for the probabilistic BRTs, in the shared light/dark style (spacecraft_belief_reachability.plotting)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from spacecraft_belief_reachability.plotting import apply_style
from toy_example.config import SystemConfig
from toy_example.reachability.theta_slice import ThetaSlice
from toy_example.visualization.common import draw_scene, setup_xy


def plot_brt_vs_exact(sys: SystemConfig, ts: ThetaSlice, exact: np.ndarray, theme: str = "light") -> plt.Figure:
    """
        plot_brt_vs_exact(sys, ts, exact, theme="light") -> Figure

    The t = 0 BRT on a θ slice (filled) against an exact unsafe set (dashed outline).

      - `sys` — system config, for the obstacle, goal and axis limits
      - `ts` — the BRT slice
      - `exact` — boolean unsafe mask on the same (x, y) grid as `ts`
      - `theme` — "light" or "dark"

    Returns the figure.
    """
    colors = apply_style(theme)
    c_brt = colors["series"][0]
    v = ts.at(0.0).T
    fig, ax = plt.subplots(figsize=(7.0, 3.9), layout="constrained")
    ax.contourf(ts.axes[0], ts.axes[1], v, levels=[v.min() - 1, 0], colors=[c_brt], alpha=0.35)
    ax.contour(ts.axes[0], ts.axes[1], v, levels=[0], colors=[c_brt], linewidths=1.5)
    ax.contour(ts.axes[0], ts.axes[1], exact.T.astype(float), levels=[0.5], colors=[colors["ink"]],
               linestyles="--", linewidths=1.2)
    draw_scene(ax, sys)
    setup_xy(ax, sys)
    ax.grid(False)
    handles = [
        Patch(facecolor=c_brt, edgecolor=c_brt, alpha=0.5, label="BRT from HJ solve"),
        Line2D([], [], color=colors["ink"], ls="--", lw=1.2, label="Exact unsafe set"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    return fig


def plot_offsets(sys: SystemConfig, offsets: np.ndarray, weights: np.ndarray, sigma_m: float,
                 theme: str = "light") -> plt.Figure:
    """
        plot_offsets(sys, offsets, weights, sigma_m, theme="light") -> Figure

    The obstacle-offset ensemble: the offsets and their weights (left), and the obstacle
    outlines they place in the scene, each as opaque as its weight (right).

      - `sys` — system config; the first obstacle is the nominal one
      - `offsets` — obstacle offsets δ_k, shape (K, 2) (m)
      - `weights` — weights w_k, shape (K,), summing to 1
      - `sigma_m` — 1-sigma obstacle-position uncertainty, for the reference rings (m)
      - `theme` — "light" or "dark"

    Returns the figure.
    """
    colors = apply_style(theme)
    ramp = _solid_ramp(colors["series"][0], theme)
    o = sys.obstacles[0]
    fig, (ax_d, ax_s) = plt.subplots(1, 2, figsize=(7.0, 4.2), layout="constrained")

    order = np.argsort(weights)
    sc = ax_d.scatter(offsets[order, 0], offsets[order, 1], c=weights[order], s=6 + 54 * weights[order] / weights.max(),
                      cmap=ramp, vmin=0.0, vmax=weights.max(), edgecolors="none", zorder=3)
    phi = np.linspace(0.0, 2.0 * np.pi, 200)
    for n, ls in zip((1, 2, 3), RISK_STYLES):
        ax_d.plot(n * sigma_m * np.cos(phi), n * sigma_m * np.sin(phi), color=colors["ink_muted"], ls=ls, lw=0.9)
        ax_d.annotate(rf"${n}\sigma$", (n * sigma_m * np.cos(0.8), n * sigma_m * np.sin(0.8)), fontsize=9,
                      color=colors["ink_muted"], xytext=(3, 3), textcoords="offset points")
    lim = 1.1 * np.abs(offsets).max()
    ax_d.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
    ax_d.set_xlabel(r"Offset $\delta_x$ (m)")
    ax_d.set_ylabel(r"Offset $\delta_y$ (m)")
    ax_d.set_title(f"{len(offsets)} obstacle offsets")
    fig.colorbar(sc, ax=ax_d, location="bottom", shrink=0.85, label=r"Weight $w_k$")

    pad = o.radius + lim
    gx = np.linspace(o.cx - pad, o.cx + pad, 241)
    gy = np.linspace(o.cy - pad, o.cy + pad, 241)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    inside = sum(w * (np.hypot(X - o.cx - dx, Y - o.cy - dy) < o.radius) for (dx, dy), w in zip(offsets, weights))
    inside = np.clip(inside, 0.0, 1.0)  # the float sum of weights can exceed 1 by ~1e-16
    cs = ax_s.contourf(gx, gy, inside.T, levels=np.linspace(0.0, 1.0, 21), cmap=ramp)
    ax_s.contour(gx, gy, inside.T, levels=[0.5], colors=[colors["ink_muted"]], linewidths=1.0)
    ax_s.add_patch(plt.Circle((o.cx, o.cy), o.radius, fill=False, color=colors["ink"], lw=1.4, ls="--"))
    ax_s.set(xlim=(gx[0], gx[-1]), ylim=(gy[0], gy[-1]), aspect="equal")
    ax_s.set_xlabel(r"$p_x$ (m)")
    ax_s.set_ylabel(r"$p_y$ (m)")
    ax_s.set_title("Where the obstacle might be")
    ax_s.grid(False)
    fig.colorbar(cs, ax=ax_s, location="bottom", shrink=0.85, ticks=np.linspace(0.0, 1.0, 6),
                 label="Probability the obstacle covers the point")
    handles = [Line2D([], [], color=colors["ink"], ls="--", lw=1.4, label="Believed position"),
               Line2D([], [], color=colors["ink_muted"], lw=1.0, label="Edge at probability 0.5")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2)
    return fig


def _solid_ramp(color: str, theme: str) -> LinearSegmentedColormap:
    """One hue from near the background (low) to full strength (high), with no transparency."""
    base = np.array(to_rgb(color))
    surface = np.ones(3) if theme == "light" else np.zeros(3)
    low = 0.85 * surface + 0.15 * base if theme == "light" else 0.75 * surface + 0.25 * base
    return LinearSegmentedColormap.from_list("solid_ramp", [tuple(low), tuple(base)])


def _alpha_ramp(color: str, alpha_min: float = 0.0, gamma: float = 1.0) -> LinearSegmentedColormap:
    """One hue from translucent (`alpha_min`) to opaque, opacity rising as (position on the scale)^`gamma`."""
    r, g, b = to_rgb(color)
    u = np.linspace(0.0, 1.0, 64)
    return LinearSegmentedColormap.from_list("alpha_ramp", [(r, g, b, alpha_min + (1.0 - alpha_min) * ui**gamma) for ui in u])


RISK_LEVELS = (1e-3, 1e-2, 1e-1)
"""Probability contours drawn on probability maps, with matching line styles in `RISK_STYLES`."""
RISK_STYLES = (":", "--", "-.")


OVERLAY_STYLES = ("-", "--", ":")
"""Line styles for the extra boundaries passed to `plot_probability` as `overlays`, in order."""


def plot_probability(sys: SystemConfig, p: np.ndarray, ts: ThetaSlice, t: float = 0.0, theme: str = "light",
                     p_min: float = 1e-4, show_risk: bool = True,
                     overlays: tuple[tuple[np.ndarray, str], ...] = ()) -> plt.Figure:
    """
        plot_probability(sys, p, ts, t=0.0, theme="light", p_min=1e-4, show_risk=True, overlays=()) -> Figure

    A probability-of-collision field on a θ slice on a log colour scale, with risk contours
    at `RISK_LEVELS` and the BRT boundary {V(t) = 0} on top.

      - `sys` — system config, for the obstacle, goal and axis limits
      - `p` — probability field on the (x, y) grid of `ts`, shape (n0, n1), in [0, 1]
      - `ts` — the BRT slice whose boundary is drawn
      - `t` — solver time of the boundary; t = 0 is the full horizon (s)
      - `theme` — "light" or "dark"
      - `p_min` — lowest probability shown; smaller values are left transparent
      - `show_risk` — draw the probability contours at `RISK_LEVELS`
      - `overlays` — up to three extra boundaries, as (V, label) with V < 0 inside, on the grid of `ts`,
        shape (n0, n1) (m); drawn in `OVERLAY_STYLES` order

    Returns the figure.
    """
    colors = apply_style(theme)
    x, y = ts.axes
    fig, ax = plt.subplots(figsize=(7.0, 3.9), layout="constrained")
    cs = ax.contourf(x, y, np.ma.masked_less(p, p_min).T, levels=np.logspace(np.log10(p_min), 0.0, 17),
                     norm=LogNorm(p_min, 1.0), cmap=_alpha_ramp(colors["series"][0], alpha_min=0.12, gamma=2.0))
    if show_risk:
        ax.contour(x, y, p.T, levels=list(RISK_LEVELS), colors=[colors["ink_muted"]], linestyles=list(RISK_STYLES),
                   linewidths=0.9)
    ax.contour(x, y, ts.at(t).T, levels=[0], colors=[colors["ink"]], linewidths=1.2)
    for (v, _), ls in zip(overlays, OVERLAY_STYLES):
        ax.contour(x, y, v.T, levels=[0], colors=[colors["series"][1]], linestyles=[ls], linewidths=1.3)
    draw_scene(ax, sys)
    ax.lines[-1].set_clip_on(False)  # goal star sits on the domain edge
    setup_xy(ax, sys)
    ax.grid(False)
    fig.colorbar(cs, ax=ax, shrink=0.85, ticks=[p_min, 1e-3, 1e-2, 1e-1, 1.0], label="Probability of collision")
    handles = [Line2D([], [], color=colors["ink"], lw=1.2, label="BRT boundary (V = 0)")]
    if show_risk:
        handles += [Line2D([], [], color=colors["ink_muted"], ls=s, lw=0.9, label=f"p = {lv:g}")
                    for lv, s in zip(RISK_LEVELS, RISK_STYLES)]
    handles += [Line2D([], [], color=colors["series"][1], ls=ls, lw=1.3, label=label)
                for (_, label), ls in zip(overlays, OVERLAY_STYLES)]
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 4))
    return fig
