"""Per-period covariance bound c, the 4th BRT state: P ⪯ c S for the whole current measurement period.

c is held until the next measurement time, where it jumps (φ_Δt = envelope.flow over one period):
    dark (true position in a dropout zone):  c ← φ_Δt(c)
    measured:                                c ← φ_Δt(c / (1 + c))
Start: c_0 = φ_Δt(a0). Both maps are increasing and keep [c*, ∞) invariant (c* = steady measured value).

Nodes: the measured orbit from c_max down to c* (to orbit_tol), the dark orbit from c* up to c_max, and
c*, c_0, c_max. On nodes a jump is rounded up to the first node ≥ it (conservative: a larger c never
makes the value larger). c ≥ c_max counts as uncertainty failure (the c_max node itself is unsafe).
"""

from dataclasses import dataclass

import numpy as np

from toy_example.config import BoundGridConfig, EstimatorConfig, SystemConfig
from toy_example.estimation import envelope


def dark(sys: SystemConfig, est: EstimatorConfig, c: np.ndarray) -> np.ndarray:
    return envelope.flow(c, est.meas_dt, envelope.beta(sys, est), envelope.q(est))


def measured(sys: SystemConfig, est: EstimatorConfig, c: np.ndarray) -> np.ndarray:
    return dark(sys, est, c / (1 + c))


def initial(sys: SystemConfig, est: EstimatorConfig) -> float:
    return float(dark(sys, est, est.a0))


def steady(sys: SystemConfig, est: EstimatorConfig) -> float:
    """c* = the steady pre-update value a_{k|k-1}, the fixed point of `measured`."""
    return envelope.steady_state(sys, est)[1]


def nodes(sys: SystemConfig, est: EstimatorConfig, bg: BoundGridConfig) -> np.ndarray:
    """Ascending c-nodes in [c*, c_max]."""
    c_star = steady(sys, est)
    assert initial(sys, est) < bg.c_max, "c_0 must be below c_max"
    out = [c_star, initial(sys, est), bg.c_max]
    c = bg.c_max
    while c > c_star * (1 + bg.orbit_tol):
        out.append(c)
        c = float(measured(sys, est, c))
    c = c_star
    while c < bg.c_max:
        out.append(c)
        c = float(dark(sys, est, c))
    return np.unique(out)


def round_up(c: np.ndarray, c_nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(index of the first node ≥ c, overflow = c ≥ c_max). Overflowed indices point at the c_max node."""
    c = np.asarray(c, dtype=float)
    return np.minimum(np.searchsorted(c_nodes, c, side="left"), len(c_nodes) - 1), c >= c_nodes[-1]


@dataclass
class ResetTables:
    """Jumps between c-nodes at a measurement time: node j goes to dark[j] in a dropout zone, else to
    measured[j]; *_overflow marks jumps to c ≥ c_max (uncertainty failure)."""
    nodes: np.ndarray  # (n_c,) ascending, nodes[-1] = c_max
    initial_index: int  # node of c_0 (exact)
    dark: np.ndarray  # (n_c,) node index
    measured: np.ndarray  # (n_c,)
    dark_overflow: np.ndarray  # (n_c,) bool
    measured_overflow: np.ndarray  # (n_c,) bool

    @property
    def failure(self) -> np.ndarray:
        """Nodes that are uncertainty failures themselves (c ≥ c_max)."""
        return self.nodes >= self.nodes[-1]


def reset_tables(sys: SystemConfig, est: EstimatorConfig, bg: BoundGridConfig) -> ResetTables:
    c_nodes = nodes(sys, est, bg)
    initial_index, _ = round_up(initial(sys, est), c_nodes)
    dark_index, dark_over = round_up(dark(sys, est, c_nodes), c_nodes)
    meas_index, meas_over = round_up(measured(sys, est, c_nodes), c_nodes)
    return ResetTables(c_nodes, int(initial_index), dark_index, meas_index, dark_over, meas_over)


def node_path(tables: ResetTables, received: np.ndarray) -> np.ndarray:
    """c-node of each period along runs, shape (B, K), from received (B, K): whether the measurement at
    t_k (k ≥ 1) was used; received[:, 0] (y_0) is ignored. Period 0 starts at c_0."""
    nodes = np.empty(received.shape, dtype=int)
    nodes[:, 0] = tables.initial_index
    for k in range(1, received.shape[1]):
        nodes[:, k] = np.where(received[:, k], tables.measured[nodes[:, k - 1]], tables.dark[nodes[:, k - 1]])
    return nodes
