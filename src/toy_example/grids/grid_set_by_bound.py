"""GridSets over the per-period covariance bound c: control bounds U(x, c_j) for each c-node.

At node c_j the error box is k √c_j meas_std + hold margin (c is already the whole-period bound, so the
node value is used directly). Boxes grow with c, so the sets are nested: U(x, c_i) ⊆ U(x, c_j) for i < j.
Only the distinct neighbor-count triples get a GridSet (grid_set.unique_sets). Independent of the
dropout zones, which only enter through the reset tables (estimation/period_bound.py).
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from toy_example import cache
from toy_example.config import (
    BoundGridConfig,
    Config,
    EstimatorConfig,
    SystemConfig,
    sensing_dict,
)
from toy_example.estimation import envelope, period_bound
from toy_example.grids import grid_set
from toy_example.grids.grid_input import GridInput
from toy_example.grids.grid_set import GridSet

VERSION = 1


@dataclass
class GridSetByBound:
    nodes: np.ndarray  # (n_c,) ascending c-nodes
    half_widths: np.ndarray  # (n_c, 3) error box at each node
    counts: np.ndarray  # (K, 3) per-side neighbor counts of each distinct set
    index: np.ndarray  # (n_c,) set used at each node
    sets: list[GridSet]

    def at_node(self, j: int) -> GridSet:
        return self.sets[self.index[j]]


def config_key(cfg: Config, est: EstimatorConfig, bg: BoundGridConfig) -> dict:
    return {**grid_set.key(cfg), "estimator": sensing_dict(est), "bound_grid": asdict(bg), "version": VERSION}


def path(cfg: Config) -> Path:
    return cfg.cache_dir / "grid_set_by_bound.npz"


def half_widths(sys: SystemConfig, est: EstimatorConfig, c_nodes: np.ndarray) -> np.ndarray:
    return envelope.half_widths(c_nodes, est) + envelope.hold_margin(sys, est)


def build(cfg: Config, est: EstimatorConfig, bg: BoundGridConfig, gi: GridInput) -> GridSetByBound:
    c_nodes = period_bound.nodes(cfg.system, est, bg)
    h = half_widths(cfg.system, est, c_nodes)
    sets, counts, index = grid_set.unique_sets(gi, h)
    family = GridSetByBound(c_nodes, h, counts, index, sets)
    arrays = {
        "lower": np.stack([s.lower for s in sets]),
        "upper": np.stack([s.upper for s in sets]),
        "corner_idx": np.stack([s.corner_idx for s in sets]),
        "nodes": c_nodes, "half_widths": h, "counts": counts, "index": index,
        **{f"axis{d}": a for d, a in enumerate(gi.axes)},
    }
    cache.save(path(cfg), arrays, {"config": config_key(cfg, est, bg)})
    return family


def load(cfg: Config) -> GridSetByBound:
    a, _ = cache.load(path(cfg))
    axes = [a[f"axis{d}"] for d in range(3)]
    sets = [GridSet(lo, hi, ci, axes) for lo, hi, ci in zip(a["lower"], a["upper"], a["corner_idx"])]
    return GridSetByBound(a["nodes"], a["half_widths"], a["counts"], a["index"], sets)
