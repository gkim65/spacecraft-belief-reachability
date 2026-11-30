"""4D BRT over (p_x, p_y, θ, c): one robust 3D BRT per c-node, coupled by jumps at measurement times.

Period k = [t_k, t_{k+1}), t_k = k Δt: c is held, so each c-node j is a robust BRT with the GridSet of c_j
(the 4th HJ axis is the node index j, with no flow along it). Backward from V(T⁻) = ℓ_aug:
    flow through period k:  V(t_{k+1}⁻) → V(t_k⁺)   (plain Hamiltonian; v ← max(L, min(v, ℓ_aug)) after each step)
    jump at t_k, k ≥ 1:     V(t_k⁻, x, j) = min{ℓ_aug(x, j), V(t_k⁺, x, J_x(j))}
J_x = dark jump if the (x, y) cell of the node meets a dropout zone, else the measured jump (period_bound).
No jump at t_0 (y_0 gives c_0) and none at T. ℓ_aug = ℓ(x), and L = min ℓ at the failure node (c ≥ c_max),
so uncertainty failure is absorbing. Unsafe: V ≤ 0.
The exact V is nonincreasing in c (a larger box never helps); WENO5 does not preserve that ordering exactly, so
after each period V(·, j) ← min_{i ≤ j} V(·, i), which only lowers values (conservative).

Stored: V(t_k⁺) for k = 0..K-1 and V(T⁻) = ℓ_aug at k = K (all periods), or only V(0⁺) (store_all=False).
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import hj_reachability as hj
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from toy_example import cache
from toy_example.config import BoundGridConfig, Config, EstimatorConfig, Rect
from toy_example.estimation import period_bound
from toy_example.estimation.period_bound import ResetTables
from toy_example.grids import grid_set_by_bound
from toy_example.grids.axes import nearest_axis_indices
from toy_example.grids.grid_set_by_bound import GridSetByBound
from toy_example.reachability.dynamics import Robust, RobustByBound
from toy_example.reachability.grid_value import GridValue, hj_grid
from toy_example.systems.dubins import failure

VERSION = 1
SOLVER = {"accuracy": "very_high", "dissipation": "local_lax_friedrichs", "CFL": 0.75,
          "target": "value_postprocessor max(L, min(v, l_aug)) after each step", "monotone_in_c": "cummin after each period",
          "stored": "V(t_k+), k = 0..K; V(T-) = l_aug"}


@dataclass
class BoundValue:
    times: np.ndarray  # (K + 1,) period starts t_k and T
    values: np.ndarray  # (K + 1, n0, n1, n2, n_c) V(t_k⁺, x, j), or (1, ...) with only t = 0
    axes: list[np.ndarray]  # x, y, θ of the HJ grid
    nodes: np.ndarray  # (n_c,) c-nodes
    initial_index: int  # node of c_0

    def slice(self, k: int, j: int, theta: float) -> np.ndarray:
        """(x, y) slice of V(t_k⁺, ·, θ, c_j) at the grid θ nearest `theta`."""
        i = int(nearest_axis_indices(self.axes[2], np.array([theta]))[0])
        return np.asarray(self.values[k, :, :, i, j])

    def theta_node(self, theta: float) -> float:
        return float(self.axes[2][int(nearest_axis_indices(self.axes[2], np.array([theta]))[0])])

    def value(self, states: np.ndarray, k: int, j: int) -> np.ndarray:
        """V(t_k⁺, x, c_j) at the nearest grid node of each state (B, 3)."""
        idx = [nearest_axis_indices(ax, states[:, d]) for d, ax in enumerate(self.axes[:2])]
        th = nearest_axis_indices(self.axes[2], ((states[:, 2] + np.pi) % (2 * np.pi)) - np.pi)
        return np.asarray(self.values[k, idx[0], idx[1], th, j])

    def along(self, nodes: np.ndarray) -> GridValue:
        """3D BRT V(t_k⁺, x, c_{nodes[k]}) along one c-node path (K,), e.g. the measured chain from c_0; the
        last stored time T uses the last node. No gradients."""
        nodes = np.append(nodes, nodes[-1])
        values = np.stack([np.asarray(self.values[k, ..., j]) for k, j in enumerate(nodes)])
        return GridValue(values, None, self.times, self.axes)

    def unsafe_fraction(self, k: int, j: int) -> float:
        return float((np.asarray(self.values[k, ..., j]) <= 0).mean())


def dark_cells(axes: list[np.ndarray], zones: tuple[Rect, ...]) -> np.ndarray:
    """(n0, n1) True where the node's (x, y) cell [x ± Δx/2] × [y ± Δy/2] meets a zone (closed test)."""
    hx, hy = (axes[0][1] - axes[0][0]) / 2, (axes[1][1] - axes[1][0]) / 2
    x, y = np.meshgrid(axes[0], axes[1], indexing="ij")
    dark = np.zeros(x.shape, dtype=bool)
    for z in zones:
        dark |= (x - hx <= z.x_hi) & (x + hx >= z.x_lo) & (y - hy <= z.y_hi) & (y + hy >= z.y_lo)
    return dark


def _grid_4d(cfg: Config, n_c: int) -> hj.Grid:
    g3 = hj_grid(cfg)
    lo, hi = np.asarray(g3.domain.lo), np.asarray(g3.domain.hi)
    return hj.Grid.from_lattice_parameters_and_boundary_conditions(
        domain=hj.sets.Box(lo=jnp.array([*lo, 0.0]), hi=jnp.array([*hi, n_c - 1.0])),
        shape=(*g3.shape, n_c),
        periodic_dims=2,
    )


def config_key(cfg: Config, est: EstimatorConfig, bg: BoundGridConfig) -> dict:
    return {**grid_set_by_bound.config_key(cfg, est, bg), "estimator_full": asdict(est), "solver": SOLVER,
            "bound_value_version": VERSION}


def path(cfg: Config, tag: str) -> Path:
    return cfg.cache_dir / f"bound_value_{tag}.npz"


def _values_path(cfg: Config, tag: str) -> Path:
    return cfg.cache_dir / f"bound_value_{tag}_values.npy"


class Solver:
    """The pieces of the backward solve, also used to recompute one period densely (worst-case player)."""

    def __init__(self, cfg: Config, est: EstimatorConfig, family: GridSetByBound, tables: ResetTables):
        sys = cfg.system
        n_c = len(family.nodes)
        self.times = est.meas_dt * np.arange(round(sys.time_horizon / est.meas_dt) + 1)
        self.grid = _grid_4d(cfg, n_c)
        axes = [np.asarray(c) for c in self.grid.coordinate_vectors[:3]]
        xy = np.stack(np.meshgrid(axes[0], axes[1], indexing="ij"), axis=-1)
        l_xy = jnp.asarray(failure(np.concatenate([xy, np.zeros(xy.shape[:2] + (1,))], axis=-1), sys), dtype=jnp.float32)
        floor = float(l_xy.min())
        target = jnp.where(jnp.arange(n_c) == n_c - 1, floor, l_xy[:, :, None, None])
        self.project = lambda t, v: jnp.maximum(floor, jnp.minimum(v, target))
        self.settings = hj.SolverSettings.with_accuracy("very_high", value_postprocessor=self.project).replace(
            artificial_dissipation_scheme=hj.artificial_dissipation.local_lax_friedrichs, CFL_number=0.75)
        self.dynamics = RobustByBound(sys, family)
        self.sys, self.family = sys, family
        self.grid_3d = hj_grid(cfg)
        project_3d = lambda t, v: jnp.maximum(floor, jnp.minimum(v, l_xy[:, :, None]))
        self.settings_3d = self.settings.replace(value_postprocessor=project_3d)
        self._dynamics_3d = {}
        self.dark = jnp.asarray(dark_cells(axes, est.dropout_zones))[:, :, None, None]
        self.jump_dark, self.jump_meas = jnp.asarray(tables.dark), jnp.asarray(tables.measured)

    @property
    def periods(self) -> int:
        return len(self.times) - 1

    def terminal(self) -> jnp.ndarray:
        """V(T⁻) = ℓ_aug."""
        return self.project(self.times[-1], jnp.full(self.grid.shape, jnp.inf, dtype=jnp.float32))

    def flow(self, v_end: jnp.ndarray, k: int) -> jnp.ndarray:
        """V(t_{k+1}⁻) → V(t_k⁺) through period k."""
        v = hj.step(self.settings, self.dynamics, self.grid, self.times[k + 1], v_end, self.times[k], progress_bar=False)
        return jax.lax.cummin(v, axis=3)

    def jump(self, v_plus: jnp.ndarray, k: int) -> jnp.ndarray:
        """V(t_k⁺) → V(t_k⁻) at measurement time t_k, k ≥ 1."""
        return self.project(self.times[k], jnp.where(self.dark, v_plus[..., self.jump_dark], v_plus[..., self.jump_meas]))

    def dense_node(self, v_end: jnp.ndarray, k: int, j: int, n_sub: int) -> np.ndarray:
        """V(t, ·, c_j) at t = t_k + i Δt / n_sub, i = 0..n_sub (ascending, (n_sub + 1, n0, n1, n2) on the host),
        from V(t_{k+1}⁻). Within a period the c-nodes do not interact, so this is a 3D robust solve of node j."""
        v = v_end[..., j]
        if j == len(self.family.nodes) - 1:
            return np.repeat(np.asarray(v)[None], n_sub + 1, axis=0)
        set_index = int(self.family.index[j])
        if set_index not in self._dynamics_3d:
            self._dynamics_3d[set_index] = Robust(self.sys, self.family.sets[set_index])
        sub = np.linspace(self.times[k + 1], self.times[k], n_sub + 1)
        out = hj.solve(self.settings_3d, self._dynamics_3d[set_index], self.grid_3d, sub, v, progress_bar=False)
        return np.asarray(out)[::-1].copy()


def solve(cfg: Config, est: EstimatorConfig, family: GridSetByBound, tables: ResetTables, out: np.ndarray | None = None,
          progress_bar: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Backward solve. Writes V(t_k⁺) into `out` (K + 1, n0, n1, n2, n_c) if given; returns (V(0⁺), times)."""
    solver = Solver(cfg, est, family, tables)
    v = solver.terminal()
    if out is not None:
        out[solver.periods] = np.asarray(v)
    for k in tqdm(range(solver.periods - 1, -1, -1), desc="periods", disable=not progress_bar):
        v = solver.flow(v, k)
        if out is not None:
            out[k] = np.asarray(v)
        if k > 0:
            v = solver.jump(v, k)
    return np.asarray(v), solver.times


def build(cfg: Config, est: EstimatorConfig, bg: BoundGridConfig, family: GridSetByBound, tag: str,
          store_all: bool = True) -> BoundValue:
    tables = period_bound.reset_tables(cfg.system, est, bg)
    assert np.allclose(tables.nodes, family.nodes), "GridSetByBound was built with other c-nodes"
    n_c = len(family.nodes)
    grid_shape = (*hj_grid(cfg).shape, n_c)
    periods = round(cfg.system.time_horizon / est.meas_dt)
    start = time.perf_counter()
    out = np.lib.format.open_memmap(_values_path(cfg, tag), mode="w+", dtype=np.float32,
                                    shape=(periods + 1, *grid_shape)) if store_all else None
    v0, times = solve(cfg, est, family, tables, out)
    if out is None:
        np.save(_values_path(cfg, tag), v0[None])
    else:
        out.flush()
    axes = [np.asarray(c) for c in hj_grid(cfg).coordinate_vectors]
    arrays = {"times": times if store_all else times[:1], "nodes": family.nodes, **{f"axis{d}": a for d, a in enumerate(axes)}}
    meta = {"config": config_key(cfg, est, bg), "store_all": store_all, "initial_index": tables.initial_index,
            "build_seconds": time.perf_counter() - start}
    cache.save(path(cfg, tag), arrays, json.loads(json.dumps(meta, default=str)))
    return load(cfg, tag)


def load_along(cfg: Config, tag: str, key: dict, nodes: np.ndarray) -> GridValue:
    """BoundValue.along of the cached 4D BRT `tag` (built with config `key`), itself cached: reading one node per
    period touches the whole 4D file."""
    out = cfg.cache_dir / f"bound_value_{tag}_along.npz"
    along_key = {"bound_value": key, "nodes": [int(j) for j in nodes]}
    if not cache.is_current(out, along_key):
        gv = load(cfg, tag).along(nodes)
        cache.save(out, {"values": gv.values, "times": gv.times, **{f"axis{d}": ax for d, ax in enumerate(gv.axes)}},
                   {"config": along_key}, compress=False)
        return gv
    a, _ = cache.load(out)
    return GridValue(a["values"], None, a["times"], [a[f"axis{d}"] for d in range(3)])


def load(cfg: Config, tag: str) -> BoundValue:
    a, meta = cache.load(path(cfg, tag))
    values = np.load(_values_path(cfg, tag), mmap_mode="r")
    return BoundValue(a["times"], values, [a[f"axis{d}"] for d in range(3)], a["nodes"], int(meta["initial_index"]))
