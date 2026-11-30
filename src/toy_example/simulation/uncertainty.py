"""Perception-error players: e = player(state, t), with state of shape (B, 3).

A bound is a function t -> error-box half-widths (3,); the default is the constant sys.error_bound.
"""

from collections.abc import Callable

import numpy as np

from toy_example.config import SystemConfig
from toy_example.grids.axes import nearest_axis_indices
from toy_example.grids.grid_set import GridSet
from toy_example.reachability.grid_value import GridValue
from toy_example.systems.dubins import error_limits, wrap_angle

Player = Callable[[np.ndarray, float], np.ndarray]
BoxPlayer = Callable[[np.ndarray, np.ndarray], np.ndarray]  # (state (B, 3), box (B, 3)) -> e
NodePlayer = Callable[[np.ndarray, float, np.ndarray], np.ndarray]  # (state (B, 3), t, c-node (B,)) -> e
Bound = Callable[[float], np.ndarray]


def constant_bound(sys: SystemConfig) -> Bound:
    _, hi = error_limits(sys)
    return lambda t: hi


def zero() -> Player:
    return lambda state, t: np.zeros_like(state)


def uniform_random(sys: SystemConfig, seed: int = 0, bound: Bound | None = None) -> Player:
    bound = bound or constant_bound(sys)
    rng = np.random.default_rng(seed)
    return lambda state, t: rng.uniform(-bound(t), bound(t), size=state.shape)


def uniform_random_by_node(half_widths: np.ndarray, seed: int = 0) -> NodePlayer:
    """Uniform error inside the box of the current c-node (half_widths[node])."""
    rng = np.random.default_rng(seed)
    return lambda state, t, nodes: rng.uniform(-half_widths[nodes], half_widths[nodes])


def worst_case(value: GridValue, control_set: GridSet) -> Player:
    """Error whose perceived state x̂ yields the bound minimizing ∂V/∂θ ω (rover-core RuntimeRoverDark).

    x̂ is the stored extremizer node of the GridSet;
    e_θ uses the wrapped angle difference.
    """
    def player(state: np.ndarray, t: float) -> np.ndarray:
        direction = -value.gradient(state, t)[..., 2]
        e = control_set.extremizer_state(state, use_upper=direction >= 0) - state
        e[..., 2] = wrap_angle(e[..., 2])
        return e
    return player


def away_from_obstacle(sys: SystemConfig) -> BoxPlayer:
    """Hand-made adversary (not the HJ worst case): the corner of the box that makes the nearest obstacle
    look farther away, and the heading look already turned away from it."""
    centers = np.array([(o.cx, o.cy) for o in sys.obstacles])

    def player(state: np.ndarray, box: np.ndarray) -> np.ndarray:
        rel = state[:, None, :2] - centers[None]
        nearest = np.argmin(np.linalg.norm(rel, axis=-1), axis=1)
        away = rel[np.arange(len(state)), nearest]
        heading = np.stack([np.cos(state[:, 2]), np.sin(state[:, 2])], axis=-1)
        cross = heading[:, 0] * away[:, 1] - heading[:, 1] * away[:, 0]
        e = np.empty_like(state)
        e[:, :2] = np.sign(away) * box[:, :2]
        e[:, 2] = np.sign(cross) * box[:, 2]
        return e
    return player


class WorstCaseByBound:
    """Worst-case error for the 4D BRT (RoVer-CoRe player on the c-node's GridSet): the estimate is the node of
    the box whose control attains the bound minimizing ∂V/∂θ ω. V(t, x, c_node) inside a period is recomputed
    at n_sub steps from the stored period start (values between period starts cannot be interpolated), only
    for the c-nodes the runs are on."""

    def __init__(self, solver, bound_value, family, n_sub: int):
        self.solver, self.bv, self.family, self.n_sub = solver, bound_value, family, n_sub
        self.period, self.v_end, self.dense = None, None, {}

    def _values(self, k: int, j: int) -> np.ndarray:
        import jax.numpy as jnp

        if self.period != k:
            v_end = jnp.asarray(self.bv.values[k + 1])
            self.v_end = self.solver.jump(v_end, k + 1) if k + 1 < self.solver.periods else v_end
            self.period, self.dense = k, {}
        if j not in self.dense:
            self.dense[j] = self.solver.dense_node(self.v_end, k, j, self.n_sub)
        return self.dense[j]

    def __call__(self, state: np.ndarray, t: float, nodes: np.ndarray) -> np.ndarray:
        dt = self.solver.times[1]
        k = min(int(t / dt + 1e-9), self.solver.periods - 1)
        i = round((t - self.solver.times[k]) / dt * self.n_sub)
        axes = self.bv.axes
        ix = nearest_axis_indices(axes[0], state[:, 0])
        iy = nearest_axis_indices(axes[1], state[:, 1])
        it = nearest_axis_indices(axes[2], wrap_angle(state[:, 2]))
        n_th, dth = len(axes[2]), axes[2][1] - axes[2][0]
        e = np.empty_like(state)
        for j in np.unique(nodes):
            rows = nodes == j
            v = self._values(k, int(j))[i]
            grad = (v[ix[rows], iy[rows], (it[rows] + 1) % n_th] - v[ix[rows], iy[rows], (it[rows] - 1) % n_th]) / (2 * dth)
            e[rows] = self.family.at_node(j).extremizer_state(state[rows], use_upper=-grad >= 0) - state[rows]
        e[:, 2] = wrap_angle(e[:, 2])
        return e
