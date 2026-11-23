"""Figures for the probabilistic BRTs, in the shared light/dark style (spacecraft_belief_reachability.plotting)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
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


def _alpha_ramp(color: str) -> LinearSegmentedColormap:
    """One hue from transparent (0) to opaque (1), so the low end reads on light and dark backgrounds."""
    r, g, b = to_rgb(color)
    return LinearSegmentedColormap.from_list("alpha_ramp", [(r, g, b, 0.0), (r, g, b, 1.0)])


def plot_probability(sys: SystemConfig, p: np.ndarray, ts: ThetaSlice, t: float = 0.0, theme: str = "light") -> plt.Figure:
    """
        plot_probability(sys, p, ts, t=0.0, theme="light") -> Figure

    A probability-of-collision field on a θ slice, with the BRT boundary {V(t) = 0} on top.

      - `sys` — system config, for the obstacle, goal and axis limits
      - `p` — probability field on the (x, y) grid of `ts`, shape (n0, n1), in [0, 1]
      - `ts` — the BRT slice whose boundary is drawn
      - `t` — solver time of the boundary; t = 0 is the full horizon (s)
      - `theme` — "light" or "dark"

    Returns the figure.
    """
    colors = apply_style(theme)
    fig, ax = plt.subplots(figsize=(7.0, 3.9), layout="constrained")
    cs = ax.contourf(ts.axes[0], ts.axes[1], p.T, levels=np.linspace(0.0, 1.0, 21), cmap=_alpha_ramp(colors["series"][0]))
    ax.contour(ts.axes[0], ts.axes[1], ts.at(t).T, levels=[0], colors=[colors["ink"]], linewidths=1.0)
    draw_scene(ax, sys)
    ax.lines[-1].set_clip_on(False)  # goal star sits on the domain edge
    setup_xy(ax, sys)
    ax.grid(False)
    fig.colorbar(cs, ax=ax, shrink=0.85, ticks=np.linspace(0.0, 1.0, 6), label="Probability of collision")
    fig.legend(handles=[Line2D([], [], color=colors["ink"], lw=1.0, label="BRT boundary (V = 0)")],
               loc="outside lower center")
    return fig
