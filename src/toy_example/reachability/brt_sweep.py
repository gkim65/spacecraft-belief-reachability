"""Robust BRT as the perception-error bound is scaled: E -> error_scale · E, same GridInput controller.

Only the (x, y) slice at one θ is kept, for every solver time. error_scale = 0 gives the nominal BRT.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from tqdm import tqdm

from toy_example import cache
from toy_example.config import Config
from toy_example.grids import grid_set
from toy_example.grids.axes import nearest_axis_indices
from toy_example.grids.grid_input import GridInput
from toy_example.reachability.dynamics import Robust
from toy_example.reachability.grid_value import solve_values


@dataclass
class BRTSweep:
    error_scales: np.ndarray  # (n_scales,)
    times: np.ndarray  # (T,) ascending
    values: np.ndarray  # (n_scales, T, n0, n1) at θ
    axes: list[np.ndarray]  # x, y
    theta: float

    def value_slice(self, i: int, t: float) -> np.ndarray:
        k = int(nearest_axis_indices(self.times, np.array([t]))[0])
        return self.values[i, k]


def scaled(cfg: Config, error_scale: float) -> Config:
    e = tuple(error_scale * x for x in cfg.system.error_bound)
    return replace(cfg, system=replace(cfg.system, error_bound=e))


def sweep_config(cfg: Config, error_scales, theta: float) -> dict:
    return {**grid_set.key(cfg), "sweep": {"error_scales": [float(x) for x in error_scales], "theta": float(theta)}}


def path(cfg: Config) -> Path:
    return cfg.cache_dir / "brt_sweep.npz"


def build(cfg: Config, gi: GridInput, error_scales, theta: float) -> BRTSweep:
    slices = []
    for error_scale in tqdm(error_scales, desc="error scales"):
        c = scaled(cfg, error_scale)
        values, times, axes = solve_values(c, Robust(c.system, grid_set.compute(c, gi)), progress_bar=False)
        k = int(nearest_axis_indices(axes[2], np.array([theta]))[0])
        slices.append(values[:, :, :, k])
    sw = BRTSweep(np.asarray(error_scales, dtype=float), times, np.stack(slices), axes[:2], float(axes[2][k]))
    arrays = {"error_scales": sw.error_scales, "times": sw.times, "values": sw.values, "axis0": axes[0], "axis1": axes[1]}
    cache.save(path(cfg), arrays, {"config": sweep_config(cfg, error_scales, theta), "theta_node": sw.theta})
    return sw


def load(cfg: Config) -> BRTSweep:
    a, meta = cache.load(path(cfg))
    return BRTSweep(a["error_scales"], a["times"], a["values"], [a["axis0"], a["axis1"]], meta["theta_node"])
