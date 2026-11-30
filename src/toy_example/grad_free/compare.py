"""Neural belief-state BRT (grad_free_reach) vs. the grid 4D BRT (reachability/bound_value.py), at t = 0 and c_0.

The neural V is evaluated at time-to-go T on the HJ grid nodes (p_x, p_y, θ) with a = a0 and τ = 0 (right after
the first measurement), which is the grid BRT's c_0 node. Reports safe volumes (raw V > 0, and certified
V + inflation > 0, the toolbox's calibrated margin), agreement, and the states the network calls safe but the grid
does not. Run from libraries/grad_free_reach (top-level imports): src/toy_example/scripts/compare_grad_free.sh.
"""

import argparse
import os
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from configs import get_cfg_defaults
from flax import nnx
from utils import find_latest_step, load_value_net, make_dynamics

from toy_example.config import Config
from toy_example.reachability import bound_value
from toy_example.visualization.common import draw_scene, save_fig, setup_xy
from toy_example.visualization.evaluation import STYLE
from toy_example.visualization.rollout import BRT_COLOR

TAGS = {"BeliefDubins": "zone", "BeliefDubinsNoDropout": "no_zone"}


@dataclass
class Comparison:
    tag: str
    grid: np.ndarray  # (n0, n1, n2) grid V(0, x, c_0)
    neural: np.ndarray  # same nodes, raw network V(T, x, a0, τ=0)
    inflation: float  # toolbox margin of the last window (≤ 0); certified safe: V + inflation > 0
    axes: list[np.ndarray]

    def fractions(self) -> dict[str, float]:
        g, n, c = self.grid > 0, self.neural > 0, self.neural + self.inflation > 0
        return {"grid safe": g.mean(), "neural safe": n.mean(), "neural certified": c.mean(),
                "agree (raw)": (g == n).mean(), "neural safe, grid unsafe": (n & ~g).mean(),
                "certified safe, grid unsafe": (c & ~g).mean()}


def load_run(run_dir: str):
    cfg = get_cfg_defaults()
    cfg.merge_from_file(os.path.join(run_dir, "config.yaml"))
    dyn = make_dynamics(cfg)
    ckpt = os.path.join(run_dir, "checkpoints")
    net = load_value_net(cfg, dyn, nnx.Rngs(0), ckpt, find_latest_step(ckpt))
    return cfg, dyn, net


def neural_on_grid(cfg, dyn, net, axes: list[np.ndarray], batch: int = 65536) -> tuple[np.ndarray, float]:
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    x = dyn.initial_state(jnp.asarray(xyz, dtype=dyn.dtype))
    t_go = float(cfg.GAME.TIME.T)
    f = nnx.jit(lambda xx: net(xx, jnp.full((xx.shape[0],), t_go, dyn.dtype))["V"])
    v = np.concatenate([np.asarray(f(x[i:i + batch])) for i in range(0, len(x), batch)])
    module = getattr(net, "net", net)
    window = int(np.floor((t_go - 1e-6) / cfg.GAME.TIME.WINDOW_TIME))
    return v.reshape([len(a) for a in axes]), float(np.asarray(module.inflations[...])[window])


def compare(run_dir: str) -> tuple[Comparison, object]:
    """(comparison, dynamics of the run)."""
    cfg, dyn, net = load_run(run_dir)
    tag = TAGS[type(dyn).__name__]
    bv = bound_value.load(Config(), tag)
    grid = np.asarray(bv.values[0, ..., bv.initial_index])
    neural, inflation = neural_on_grid(cfg, dyn, net, bv.axes)
    return Comparison(tag, grid, neural, inflation, bv.axes), dyn


def plot(r: Comparison, sys, zones, thetas=(0.0, np.pi / 2, np.pi, -np.pi / 2)) -> plt.Figure:
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, len(thetas), figsize=(4.2 * len(thetas), 2.8), squeeze=False)
        for ax, th in zip(axs[0], thetas):
            i = int(np.argmin(np.abs(r.axes[2] - th)))
            x, y = r.axes[0], r.axes[1]
            draw_scene(ax, sys, zones=zones)
            ax.contourf(x, y, (r.grid[:, :, i] <= 0).T, levels=[0.5, 1.5], colors=[BRT_COLOR], alpha=0.35)
            ax.contour(x, y, r.grid[:, :, i].T, levels=[0], colors=[BRT_COLOR], linewidths=1.5)
            ax.contour(x, y, r.neural[:, :, i].T, levels=[0], colors="k", linewidths=1.2)
            ax.contour(x, y, (r.neural[:, :, i] + r.inflation).T, levels=[0], colors="k", linestyles="--",
                       linewidths=1.0)
            setup_xy(ax, sys)
            ax.set_title(rf"$\theta$ = {r.axes[2][i]:.2f}", pad=3)
        handles = [plt.Line2D([], [], color=BRT_COLOR, lw=1.5, label="grid 4D BRT (V = 0)"),
                   plt.Line2D([], [], color="k", lw=1.2, label="neural V = 0"),
                   plt.Line2D([], [], color="k", ls="--", lw=1.0, label=f"neural certified (V = {-r.inflation:.2f})")]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle(f"Neural vs. grid BRT at t = 0, c$_0$ ({r.tag})", fontsize=10.5)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir")
    args = p.parse_args()
    r, dyn = compare(args.run_dir)
    for k, v in r.fractions().items():
        print(f"{k:<30}{100 * v:6.2f}%")
    print(f"{'inflation':<30}{r.inflation:7.3f}")
    path = save_fig(plot(r, dyn.sys, dyn.zones), Config(), f"grad_free_vs_grid_{r.tag}")
    print(f"figure: {path}")


if __name__ == "__main__":
    main()
