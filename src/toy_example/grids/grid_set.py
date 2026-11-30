"""GridSet: per-node control bounds U(x) = [lower, upper] over the error box (rover-core scripts/grid_set).

For each node, the bounds are the min/max of GridInput over its neighbors, and corner_idx stores
the flat index of the node attaining each bound (0: lower, 1: upper). θ neighbors wrap across ±π,
because the simulator wraps the estimate. Ties pick the first node in C order, as rover-core's argmin does.

Coverage (deviation from rover-core, which takes the nodes inside x + E): the HJ solver rounds the
true state to its nearest node and the controller rounds the estimate x̂ = x + e to its nearest node,
so with 0 < |e| ≤ h the controller node can be up to floor(h/Δ + 1) nodes away per axis (0 for h = 0). Neighbor
indices are clipped at the domain edges, where the lookups clamp.

The box min/max is computed axis by axis (θ, then y, then x), which equals the per-node box
reduction and keeps rover-core's C-order tie-breaking.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from toy_example import cache
from toy_example.config import Config
from toy_example.grids.axes import nearest_indices
from toy_example.grids.grid_input import GridInput
from toy_example.systems.dubins import error_limits, wrap_angle

PERIODIC = (False, False, True)


@dataclass
class GridSet:
    lower: np.ndarray  # (n0, n1, n2)
    upper: np.ndarray
    corner_idx: np.ndarray  # (n0, n1, n2, 2) flat node indices attaining lower / upper
    axes: list[np.ndarray]

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.lower.shape

    def extremizer_state(self, states: np.ndarray, use_upper: np.ndarray) -> np.ndarray:
        """Grid node whose control attains the chosen bound at the node nearest each state."""
        i = nearest_indices(self.axes, states)
        flat = self.corner_idx[i[..., 0], i[..., 1], i[..., 2], np.asarray(use_upper, dtype=int)]
        j = np.unravel_index(flat, self.shape)
        return np.stack([self.axes[d][j[d]] for d in range(3)], axis=-1)


def neighbor_table(axis: np.ndarray, half_width: float, periodic: bool) -> np.ndarray:
    """Row i lists the indices of nodes within half_width of node i (padded with -1)."""
    if periodic:
        offset = wrap_angle(axis[None, :] - axis[:, None])
        inside = np.abs(offset) <= half_width
        order = np.argsort(np.where(inside, offset, np.inf), axis=1, kind="stable")
    else:
        lo = np.clip(np.searchsorted(axis, axis - half_width, side="left"), 0, axis.size - 1)
        hi = np.clip(np.searchsorted(axis, axis + half_width, side="right") - 1, lo, axis.size - 1)
        j = np.arange(axis.size)
        inside = (j[None, :] >= lo[:, None]) & (j[None, :] <= hi[:, None])
        order = np.argsort(~inside, axis=1, kind="stable")
    count = inside.sum(axis=1)
    table = np.where(np.arange(axis.size)[None, :] < count[:, None], order, -1)
    return table[:, : count.max()]


def _reduce_axis(vals, idx, table, axis, is_min):
    best_v = np.take(vals, table[:, 0], axis=axis)
    best_i = np.take(idx, table[:, 0], axis=axis)
    for s in range(1, table.shape[1]):
        j = table[:, s]
        valid = np.expand_dims(j >= 0, tuple(a for a in range(vals.ndim) if a != axis))
        cand_v = np.take(vals, np.maximum(j, 0), axis=axis)
        cand_i = np.take(idx, np.maximum(j, 0), axis=axis)
        better = valid & ((cand_v < best_v) if is_min else (cand_v > best_v))
        best_v = np.where(better, cand_v, best_v)
        best_i = np.where(better, cand_i, best_i)
    return best_v, best_i


def _box_extremum(values, tables, is_min):
    vals = values
    idx = np.arange(values.size, dtype=np.int64).reshape(values.shape)
    for axis in (2, 1, 0):
        vals, idx = _reduce_axis(vals, idx, tables[axis], axis, is_min)
    return vals, idx


COVERAGE = "cells"  # cache key tag: neighbor counts floor(h/Δ + 1)


def key(cfg: Config) -> dict:
    return {**cfg.to_dict(), "grid_set_coverage": COVERAGE}


def path(cfg: Config) -> Path:
    return cfg.cache_dir / "grid_set.npz"


def spacing(axes: list[np.ndarray]) -> np.ndarray:
    return np.array([ax[1] - ax[0] for ax in axes])


def neighbor_counts(half_widths: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Per-side neighbor counts covering an error box of the given half-widths (0 without error,
    where the controller sees the true state's own node)."""
    h = np.asarray(half_widths, dtype=float)
    return np.where(h > 0, np.floor(h / spacing + 1 + 1e-9), 0).astype(int)


def compute(cfg: Config, grid_input: GridInput) -> GridSet:
    _, e_hi = error_limits(cfg.system)
    return from_half_widths(grid_input, e_hi)


def from_half_widths(grid_input: GridInput, half_widths: np.ndarray) -> GridSet:
    return from_counts(grid_input, neighbor_counts(half_widths, spacing(grid_input.axes)))


def from_counts(grid_input: GridInput, counts: np.ndarray) -> GridSet:
    """GridSet over the nodes at most counts[d] steps away along each axis."""
    sp = spacing(grid_input.axes)
    tables = [neighbor_table(ax, (counts[d] + 0.5) * sp[d], PERIODIC[d]) for d, ax in enumerate(grid_input.axes)]
    lower, lo_idx = _box_extremum(grid_input.values, tables, is_min=True)
    upper, hi_idx = _box_extremum(grid_input.values, tables, is_min=False)
    return GridSet(lower, upper, np.stack([lo_idx, hi_idx], axis=-1).astype(np.int32), grid_input.axes)


def unique_sets(grid_input: GridInput, half_widths: np.ndarray) -> tuple[list[GridSet], np.ndarray, np.ndarray]:
    """One GridSet per distinct neighbor-count triple among the boxes half_widths (N, 3).

    Returns (sets, counts (K, 3) sorted, index (N,)): box n uses sets[index[n]].
    """
    counts, index = np.unique(neighbor_counts(half_widths, spacing(grid_input.axes)), axis=0, return_inverse=True)
    return [from_counts(grid_input, c) for c in counts], counts, index.reshape(-1)


def build(cfg: Config, grid_input: GridInput) -> GridSet:
    gs = compute(cfg, grid_input)
    arrays = {"lower": gs.lower, "upper": gs.upper, "corner_idx": gs.corner_idx}
    cache.save(path(cfg), {**arrays, **{f"axis{d}": a for d, a in enumerate(gs.axes)}}, {"config": key(cfg)})
    return gs


def load(cfg: Config) -> GridSet:
    a, _ = cache.load(path(cfg))
    return GridSet(a["lower"], a["upper"], a["corner_idx"], [a[f"axis{d}"] for d in range(3)])
