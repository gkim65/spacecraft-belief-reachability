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


def _alpha_ramp(color: str, alpha_min: float = 0.0, gamma: float = 1.0) -> LinearSegmentedColormap:
    """One hue from translucent (`alpha_min`) to opaque, opacity rising as (position on the scale)^`gamma`."""
    r, g, b = to_rgb(color)
    u = np.linspace(0.0, 1.0, 64)
    return LinearSegmentedColormap.from_list("alpha_ramp", [(r, g, b, alpha_min + (1.0 - alpha_min) * ui**gamma) for ui in u])


RISK_LEVELS = (1e-3, 1e-2, 1e-1)
"""Probability contours drawn on probability maps, with matching line styles in `RISK_STYLES`."""
RISK_STYLES = (":", "--", "-.")


def plot_probability(sys: SystemConfig, p: np.ndarray, ts: ThetaSlice, t: float = 0.0, theme: str = "light",
                     p_min: float = 1e-4) -> plt.Figure:
    """
        plot_probability(sys, p, ts, t=0.0, theme="light", p_min=1e-4) -> Figure

    A probability-of-collision field on a θ slice on a log colour scale, with risk contours
    at `RISK_LEVELS` and the BRT boundary {V(t) = 0} on top.

      - `sys` — system config, for the obstacle, goal and axis limits
      - `p` — probability field on the (x, y) grid of `ts`, shape (n0, n1), in [0, 1]
      - `ts` — the BRT slice whose boundary is drawn
      - `t` — solver time of the boundary; t = 0 is the full horizon (s)
      - `theme` — "light" or "dark"
      - `p_min` — lowest probability shown; smaller values are left transparent

    Returns the figure.
    """
    colors = apply_style(theme)
    x, y = ts.axes
    fig, ax = plt.subplots(figsize=(7.0, 3.9), layout="constrained")
    cs = ax.contourf(x, y, np.ma.masked_less(p, p_min).T, levels=np.logspace(np.log10(p_min), 0.0, 17),
                     norm=LogNorm(p_min, 1.0), cmap=_alpha_ramp(colors["series"][0], alpha_min=0.12, gamma=2.0))
    ax.contour(x, y, p.T, levels=list(RISK_LEVELS), colors=[colors["ink_muted"]], linestyles=list(RISK_STYLES),
               linewidths=0.9)
    ax.contour(x, y, ts.at(t).T, levels=[0], colors=[colors["ink"]], linewidths=1.2)
    draw_scene(ax, sys)
    ax.lines[-1].set_clip_on(False)  # goal star sits on the domain edge
    setup_xy(ax, sys)
    ax.grid(False)
    fig.colorbar(cs, ax=ax, shrink=0.85, ticks=[p_min, 1e-3, 1e-2, 1e-1, 1.0], label="Probability of collision")
    handles = [Line2D([], [], color=colors["ink"], lw=1.2, label="BRT boundary (V = 0)")]
    handles += [Line2D([], [], color=colors["ink_muted"], ls=s, lw=0.9, label=f"p = {lv:g}")
                for lv, s in zip(RISK_LEVELS, RISK_STYLES)]
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    return fig
