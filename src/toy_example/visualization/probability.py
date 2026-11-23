"""Figures for the probabilistic BRTs, in the shared light/dark style (spacecraft_belief_reachability.plotting)."""

import matplotlib.pyplot as plt
import numpy as np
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
