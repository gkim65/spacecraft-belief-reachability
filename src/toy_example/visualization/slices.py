"""(x, y) slices at fixed θ for the failure function, GridInput and GridSet (rover-core visualize_* style)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from toy_example.config import SystemConfig
from toy_example.grids.axes import nearest_axis_indices
from toy_example.grids.grid_input import GridInput
from toy_example.grids.grid_set import GridSet
from toy_example.grids.grid_set_by_bound import GridSetByBound
from toy_example.reachability.bound_value import BoundValue
from toy_example.reachability.brt_sweep import BRTSweep
from toy_example.reachability.grid_value import GridValue
from toy_example.systems.dubins import failure
from toy_example.visualization.common import draw_scene, setup_xy, theta_label

CONTROL_KW = dict(levels=np.linspace(-1, 1, 21), cmap="RdBu", vmin=-1, vmax=1, extend="both")


def _slice(values: np.ndarray, axes: list[np.ndarray], theta: float) -> tuple[np.ndarray, float]:
    k = int(nearest_axis_indices(axes[2], np.array([theta]))[0])
    return values[:, :, k], float(axes[2][k])


def _panel(ax, sys, axes, field, title, zones=(), **kw):
    cs = ax.contourf(axes[0], axes[1], field.T, **kw)
    draw_scene(ax, sys, fill=False, zones=zones)
    setup_xy(ax, sys)
    ax.set_title(title)
    plt.colorbar(cs, ax=ax, shrink=0.8)


def plot_failure(sys: SystemConfig, n: int = 400) -> plt.Figure:
    x = np.linspace(sys.state_lo[0], sys.state_hi[0], n)
    y = np.linspace(sys.state_lo[1], sys.state_hi[1], n // 2)
    X, Y = np.meshgrid(x, y, indexing="ij")
    sdf = failure(np.stack([X, Y, np.zeros_like(X)], axis=-1), sys)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    lim = np.abs(sdf).max()
    _panel(ax, sys, [x, y], sdf, "Failure ℓ(x) = signed distance", levels=21, cmap="RdBu", vmin=-lim, vmax=lim)
    ax.contour(x, y, sdf.T, levels=[0], colors="k", linewidths=1)
    return fig


def plot_grid_input(sys: SystemConfig, gi: GridInput, thetas=(-np.pi / 2, 0.0, np.pi / 2, np.pi)) -> plt.Figure:
    fig, axs = plt.subplots(len(thetas), 1, figsize=(10, 3.4 * len(thetas)))
    for ax, th in zip(np.atleast_1d(axs), thetas):
        field, th_k = _slice(gi.values, gi.axes, th)
        _panel(ax, sys, gi.axes, field, f"MPC ω | {theta_label(th_k)}", **CONTROL_KW)
    fig.tight_layout()
    return fig


def plot_grid_set(sys: SystemConfig, gs: GridSet, gi: GridInput, theta: float = 0.0) -> plt.Figure:
    lower, th_k = _slice(gs.lower, gs.axes, theta)
    upper, _ = _slice(gs.upper, gs.axes, theta)
    nominal, _ = _slice(gi.values, gi.axes, theta)
    e = sys.error_bound
    fig, axs = plt.subplots(2, 2, figsize=(18, 7))
    _panel(axs[0, 0], sys, gs.axes, lower, "Lower bound ℓ", **CONTROL_KW)
    _panel(axs[0, 1], sys, gs.axes, upper, "Upper bound h", **CONTROL_KW)
    _panel(axs[1, 0], sys, gs.axes, upper - lower, "Width h − ℓ", levels=np.linspace(0, 2, 21), cmap="inferno", vmin=0, vmax=2, extend="max")
    _panel(axs[1, 1], sys, gs.axes, nominal, "Nominal ω", **CONTROL_KW)
    fig.suptitle(f"GridSet | E=±({e[0]:g},{e[1]:g},{e[2]:g}) | {theta_label(th_k)}")
    fig.tight_layout()
    return fig


def plot_grid_set_by_bound(sys: SystemConfig, family: GridSetByBound, gi: GridInput, nodes, theta: float = 0.0,
                           zones=()) -> plt.Figure:
    """GridSet at several c-nodes (rows): nominal ω, lower and upper bound, and width, at one θ."""
    nominal, th_k = _slice(gi.values, gi.axes, theta)
    fig, axs = plt.subplots(len(nodes), 4, figsize=(26, 3.3 * len(nodes)), squeeze=False)
    for row, j in zip(axs, nodes):
        gs = family.at_node(j)
        lower, _ = _slice(gs.lower, gs.axes, theta)
        upper, _ = _slice(gs.upper, gs.axes, theta)
        h = family.half_widths[j]
        label = f"c = {family.nodes[j]:.3g}, box ±({h[0]:.2f}, {h[1]:.2f}, {h[2]:.2f})"
        _panel(row[0], sys, gs.axes, nominal, f"Nominal ω | {theta_label(th_k)}", zones, **CONTROL_KW)
        _panel(row[1], sys, gs.axes, lower, f"Lower bound | {label}", zones, **CONTROL_KW)
        _panel(row[2], sys, gs.axes, upper, f"Upper bound | {label}", zones, **CONTROL_KW)
        _panel(row[3], sys, gs.axes, upper - lower, f"Width | {label}", zones,
               levels=np.linspace(0, 2, 21), cmap="inferno", vmin=0, vmax=2, extend="max")
    fig.tight_layout()
    return fig


def _value_slice(gv: GridValue, theta: float, t: float) -> tuple[np.ndarray, float]:
    k = int(nearest_axis_indices(gv.times, np.array([t]))[0])
    return _slice(gv.values[k], gv.axes, theta)


def plot_brt(sys: SystemConfig, nominal: GridValue, robust: GridValue, thetas=(-np.pi / 2, 0.0, np.pi / 2, np.pi), t: float = 0.0) -> plt.Figure:
    """Robust V(t) with the zero level of the nominal (dashed) and robust (solid) BRT."""
    fig, axs = plt.subplots(len(thetas), 1, figsize=(10, 3.4 * len(thetas)))
    for ax, th in zip(np.atleast_1d(axs), thetas):
        v_rob, th_k = _value_slice(robust, th, t)
        v_nom, _ = _value_slice(nominal, th, t)
        lim = np.abs(v_rob).max()
        _panel(ax, sys, robust.axes, v_rob, f"V robust | {theta_label(th_k)} | t={t:g}s", levels=21, cmap="RdBu", vmin=-lim, vmax=lim)
        ax.contour(nominal.axes[0], nominal.axes[1], v_nom.T, levels=[0], colors="k", linestyles="--", linewidths=1.2)
        ax.contour(robust.axes[0], robust.axes[1], v_rob.T, levels=[0], colors="k", linewidths=1.5)
        handles = [Line2D([], [], color="k", ls="--", lw=1.2), Line2D([], [], color="k", lw=1.5)]
        ax.legend(handles, ["nominal BRT (V=0)", "robust BRT (V=0)"], loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_brt_tube(sys: SystemConfig, gv: GridValue, title: str, theta: float = 0.0, n_times: int = 6) -> plt.Figure:
    """Zero level of V(t) at several t: the BRT grows as the remaining horizon T - t grows."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    draw_scene(ax, sys)
    ts = np.linspace(gv.times[-1], gv.times[0], n_times)
    colors = plt.cm.viridis(np.linspace(0, 1, n_times))
    handles, labels = [], []
    for t, c in zip(ts, colors):
        v, th_k = _value_slice(gv, theta, t)
        ax.contour(gv.axes[0], gv.axes[1], v.T, levels=[0], colors=[c], linewidths=1.5)
        handles.append(Line2D([], [], color=c, lw=1.5))
        labels.append(f"T−t={gv.times[-1] - t:.1f}s")
    setup_xy(ax, sys)
    ax.legend(handles, labels, loc="upper left", fontsize=8, ncol=2)
    ax.set_title(f"{title} | {theta_label(th_k)}")
    return fig


def plot_brt_sweep(sys: SystemConfig, sw: BRTSweep, horizons=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0)) -> plt.Figure:
    """BRT {V < 0} for each error_scale (rows) and remaining horizon T - t (columns)."""
    T = sw.times[-1]
    fig, axs = plt.subplots(len(sw.error_scales), len(horizons), figsize=(3.2 * len(horizons), 1.9 * len(sw.error_scales)),
                            sharex=True, sharey=True, squeeze=False)
    for i, error_scale in enumerate(sw.error_scales):
        for j, h in enumerate(horizons):
            ax = axs[i, j]
            v = sw.value_slice(i, T - h).T
            ax.contourf(sw.axes[0], sw.axes[1], v, levels=[v.min() - 1, 0], colors=["tab:purple"], alpha=0.3)
            ax.contour(sw.axes[0], sw.axes[1], v, levels=[0], colors=["tab:purple"], linewidths=1)
            draw_scene(ax, sys)
            setup_xy(ax, sys)
            ax.set_xlabel("")
            ax.set_ylabel("")
            if i == 0:
                ax.set_title(f"T−t = {h:g} s")
            if j == 0:
                ax.set_ylabel(f"{error_scale:g}")
    e = sys.error_bound
    fig.suptitle(f"Robust BRT with error bound error_scale·E, E = ±({e[0]:g},{e[1]:g},{e[2]:g}) | {theta_label(sw.theta)}")
    fig.supxlabel("remaining horizon T − t")
    fig.supylabel("error_scale")
    fig.tight_layout(rect=(0.015, 0, 1, 1))
    return fig


def plot_brt_levels(sys: SystemConfig, values: dict[str, GridValue], thetas=(0.0,), t: float = 0.0) -> plt.Figure:
    """Zero levels of several BRTs at time t, one panel per θ."""
    colors = plt.cm.tab10(np.arange(len(values)))
    fig, axs = plt.subplots(len(thetas), 1, figsize=(10, 3.4 * len(thetas)), squeeze=False)
    for ax, th in zip(axs[:, 0], thetas):
        draw_scene(ax, sys)
        handles = []
        for (label, gv), c in zip(values.items(), colors):
            v, th_k = _value_slice(gv, th, t)
            ax.contour(gv.axes[0], gv.axes[1], v.T, levels=[0], colors=[c], linewidths=1.5)
            handles.append(Line2D([], [], color=c, lw=1.5, label=label))
        setup_xy(ax, sys)
        ax.legend(handles=handles, loc="upper right", fontsize=8)
        ax.set_title(f"BRT zero levels | {theta_label(th_k)} | t={t:g}s")
    fig.tight_layout()
    return fig


def plot_bound_brt(sys: SystemConfig, values: dict[str, BoundValue], nodes, k: int = 0, theta: float = 0.0,
                   zones=(), hatched=None) -> plt.Figure:
    """4D BRT slices {V(t_k⁺, x, θ, c_j) ≤ 0}: one row per c-node, one column per BRT, and a last column with
    the states unsafe only in the first BRT (e.g. with the zone but not without). The zone is hatched in the
    columns named in `hatched` (default: the first) and outlined in the others."""
    hatched = (next(iter(values)),) if hatched is None else hatched
    names = list(values)
    first = values[names[0]]
    axes = first.axes
    th = first.theta_node(theta)
    fig, axs = plt.subplots(len(nodes), len(names) + 1, figsize=(6.5 * (len(names) + 1), 2.9 * len(nodes)), squeeze=False)
    for row, j in zip(axs, nodes):
        slices = {n: values[n].slice(k if values[n].values.shape[0] > 1 else 0, j, theta) for n in names}
        for ax, n in zip(row, names):
            v = slices[n]
            ax.contourf(axes[0], axes[1], v.T, levels=[v.min() - 1, 0], colors=["tab:purple"], alpha=0.35)
            ax.contour(axes[0], axes[1], v.T, levels=[0], colors=["tab:purple"], linewidths=1)
            ax.set_title(f"{n} | c = {first.nodes[j]:.3g} | {(v <= 0).mean():.1%} unsafe", fontsize=10)
        ax = row[-1]
        extra = (slices[names[0]] <= 0) & ~(slices[names[1]] <= 0)
        ax.contourf(axes[0], axes[1], extra.T.astype(float), levels=[0.5, 1.5], colors=["tab:red"], alpha=0.5)
        for n, color in zip(names[:2], ("tab:purple", "gray")):
            ax.contour(axes[0], axes[1], slices[n].T, levels=[0], colors=[color], linewidths=1)
        ax.set_title(f"unsafe only {names[0]} (red): {extra.mean():.1%}", fontsize=10)
        for a, n in zip(row, [*names, names[0]]):
            draw_scene(a, sys, zones=zones, zone_hatch=n in hatched)
            setup_xy(a, sys)
    fig.suptitle(f"4D BRT slices at t = {first.times[min(k, len(first.times) - 1)]:g} s, {theta_label(th)}", y=1.0)
    fig.tight_layout()
    return fig
