"""Forward-Euler closed-loop rollout (port of rover-core core/simulators.py)."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from toy_example.config import EstimatorConfig, SystemConfig
from toy_example.estimation import ekf, envelope
from toy_example.estimation.period_bound import ResetTables
from toy_example.simulation.uncertainty import (
    Bound,
    BoxPlayer,
    NodePlayer,
    Player,
    constant_bound,
)
from toy_example.systems.dubins import dynamics, failure, wrap_angle, wrap_state

Controller = Callable[[np.ndarray], np.ndarray]


@dataclass
class Rollout:
    times: np.ndarray  # (T+1,)
    states: np.ndarray  # (B, T+1, 3)
    estimates: np.ndarray  # (B, T, 3)
    controls: np.ndarray  # (B, T)
    errors: np.ndarray  # (B, T, 3)
    failure: np.ndarray  # (B, T+1) signed distance along the true trajectory

    @property
    def collided(self) -> np.ndarray:
        return (self.failure < 0).any(axis=1)

    @property
    def collision_time(self) -> np.ndarray:
        """First time with failure < 0, NaN if safe."""
        hit = self.failure < 0
        first = np.argmax(hit, axis=1)
        return np.where(hit.any(axis=1), self.times[first], np.nan)


def simulate(
    sys: SystemConfig,
    controller: Controller,
    player: Player,
    initial_states: np.ndarray,
    dt: float = 0.01,
    bound: Bound | None = None,
) -> Rollout:
    """`bound` clamps the player's error (default: the constant sys.error_bound)."""
    steps = round(sys.time_horizon / dt)
    bound = bound or constant_bound(sys)
    s_lo, s_hi = np.array(sys.state_lo), np.array(sys.state_hi)
    omega_max = sys.omega_max

    state = np.clip(wrap_state(np.atleast_2d(initial_states)), s_lo, s_hi)
    b = len(state)
    states = np.empty((b, steps + 1, 3))
    estimates = np.empty((b, steps, 3))
    errors = np.empty((b, steps, 3))
    controls = np.empty((b, steps))
    states[:, 0] = state

    for k in range(steps):
        t = k * dt
        e = np.clip(player(state, t), -bound(t), bound(t))
        x_est = wrap_state(state + e)
        u = np.clip(controller(x_est), -omega_max, omega_max)
        state = np.clip(wrap_state(state + dt * dynamics(state, u, sys)), s_lo, s_hi)
        errors[:, k], estimates[:, k], controls[:, k], states[:, k + 1] = e, x_est, u, state

    times = dt * np.arange(steps + 1)
    return Rollout(times, states, estimates, controls, errors, failure(states, sys))


@dataclass
class EKFRollout(Rollout):
    covariances: np.ndarray  # (B, T, 3, 3) P_{k|k}, the covariance of estimates[:, k]
    priors: np.ndarray  # (B, T, 3, 3) P_{k|k-1} (P_{0|0} at k = 0)
    received: np.ndarray  # (B, T) a measurement was used at step k (k = 0: the initializing y_0)


def simulate_ekf(
    sys: SystemConfig,
    est: EstimatorConfig,
    controller: Controller,
    initial_states: np.ndarray,
    seed: int = 0,
) -> EKFRollout:
    """Closed loop with the EKF: y = x + ν every meas_dt unless the true position is in a dropout zone
    (y_0 is always received), prediction every control_dt, ω = π(x̂_{k|k})."""
    dt = est.control_dt
    steps = round(sys.time_horizon / dt)
    every = round(est.meas_dt / dt)
    rng = np.random.default_rng(seed)
    s_lo, s_hi = np.array(sys.state_lo), np.array(sys.state_hi)

    state = np.clip(wrap_state(np.atleast_2d(initial_states)), s_lo, s_hi)
    b = len(state)
    states = np.empty((b, steps + 1, 3))
    estimates = np.empty((b, steps, 3))
    covariances = np.empty((b, steps, 3, 3))
    priors = np.empty((b, steps, 3, 3))
    received = np.zeros((b, steps), dtype=bool)
    errors = np.empty((b, steps, 3))
    controls = np.empty((b, steps))
    states[:, 0] = state

    x_hat, p = ekf.initialize(ekf.measure(state, est, rng), est)
    received[:, 0] = True
    for k in range(steps):
        priors[:, k] = p
        if k > 0 and k % every == 0:
            y = ekf.measure(state, est, rng)
            received[:, k] = ~envelope.in_zones(state[:, :2], est.dropout_zones)
            x_upd, p_upd = ekf.update(x_hat, p, y, est)
            x_hat = np.where(received[:, k, None], x_upd, x_hat)
            p = np.where(received[:, k, None, None], p_upd, p)
        u = np.clip(controller(x_hat), -sys.omega_max, sys.omega_max)
        e = x_hat - state
        e[:, 2] = wrap_angle(e[:, 2])
        errors[:, k], estimates[:, k], covariances[:, k], controls[:, k] = e, x_hat, p, u
        state = np.clip(wrap_state(state + dt * dynamics(state, u, sys)), s_lo, s_hi)
        x_hat, p = ekf.predict(x_hat, p, u, sys, est, dt)
        states[:, k + 1] = state

    times = dt * np.arange(steps + 1)
    return EKFRollout(times, states, estimates, controls, errors, failure(states, sys), covariances, priors, received)


@dataclass
class BoundRollout(Rollout):
    received: np.ndarray  # (B, T) a measurement was used at step k (k = 0: y_0)
    bound: np.ndarray  # (B, T) a_{k|k} along the run


def simulate_box_player(
    sys: SystemConfig,
    est: EstimatorConfig,
    controller: Controller,
    player: BoxPlayer,
    initial_states: np.ndarray,
) -> BoundRollout:
    """Error chosen by `player` inside the box k √a s, with a the bound along the run's own measurement
    history (no update while the true position is in a dropout zone)."""
    dt = est.control_dt
    steps = round(sys.time_horizon / dt)
    every = round(est.meas_dt / dt)
    s_lo, s_hi = np.array(sys.state_lo), np.array(sys.state_hi)
    b_, q_ = envelope.beta(sys, est), envelope.q(est)

    state = np.clip(wrap_state(np.atleast_2d(initial_states)), s_lo, s_hi)
    b = len(state)
    states = np.empty((b, steps + 1, 3))
    estimates = np.empty((b, steps, 3))
    errors = np.empty((b, steps, 3))
    controls = np.empty((b, steps))
    received = np.zeros((b, steps), dtype=bool)
    bound = np.empty((b, steps))
    states[:, 0] = state

    a = np.full(b, est.a0)
    received[:, 0] = True
    for k in range(steps):
        if k > 0:
            a = envelope.flow(a, dt, b_, q_)
            if k % every == 0:
                received[:, k] = ~envelope.in_zones(state[:, :2], est.dropout_zones)
                a = np.where(received[:, k], a / (1 + a), a)
        box = envelope.half_widths(a, est)
        e = np.clip(player(state, box), -box, box)
        x_est = wrap_state(state + e)
        u = np.clip(controller(x_est), -sys.omega_max, sys.omega_max)
        errors[:, k], estimates[:, k], controls[:, k], bound[:, k] = e, x_est, u, a
        state = np.clip(wrap_state(state + dt * dynamics(state, u, sys)), s_lo, s_hi)
        states[:, k + 1] = state

    times = dt * np.arange(steps + 1)
    return BoundRollout(times, states, estimates, controls, errors, failure(states, sys), received, bound)


@dataclass
class NodeRollout(Rollout):
    nodes: np.ndarray  # (B, T) c-node of the period containing step k
    c: np.ndarray  # (B, T) c at step k
    c_max: float

    @property
    def uncertainty_failure(self) -> np.ndarray:
        """c reached c_max at some step."""
        return (self.c >= self.c_max).any(axis=1)


def simulate_node_player(
    sys: SystemConfig,
    est: EstimatorConfig,
    controller: Controller,
    player: NodePlayer,
    initial_states: np.ndarray,
    tables: ResetTables,
    half_widths: np.ndarray,
    initial_node: int | None = None,
) -> NodeRollout:
    """Error chosen by `player` inside the box of the current c-node (half_widths[node], as in the 4D BRT).
    The node starts at `initial_node` (default c_0) and jumps at each measurement time: dark if the true
    position is in a zone."""
    dt = est.control_dt
    steps = round(sys.time_horizon / dt)
    every = round(est.meas_dt / dt)
    s_lo, s_hi = np.array(sys.state_lo), np.array(sys.state_hi)

    state = np.clip(wrap_state(np.atleast_2d(initial_states)), s_lo, s_hi)
    b = len(state)
    states = np.empty((b, steps + 1, 3))
    estimates = np.empty((b, steps, 3))
    errors = np.empty((b, steps, 3))
    controls = np.empty((b, steps))
    nodes = np.empty((b, steps), dtype=int)
    states[:, 0] = state

    j = np.full(b, tables.initial_index if initial_node is None else initial_node)
    for k in range(steps):
        t = k * dt
        if k > 0 and k % every == 0:
            dark = envelope.in_zones(state[:, :2], est.dropout_zones)
            j = np.where(dark, tables.dark[j], tables.measured[j])
        box = half_widths[j]
        e = np.clip(player(state, t, j), -box, box)
        x_est = wrap_state(state + e)
        u = np.clip(controller(x_est), -sys.omega_max, sys.omega_max)
        errors[:, k], estimates[:, k], controls[:, k], nodes[:, k] = e, x_est, u, j
        state = np.clip(wrap_state(state + dt * dynamics(state, u, sys)), s_lo, s_hi)
        states[:, k + 1] = state

    times = dt * np.arange(steps + 1)
    return NodeRollout(times, states, estimates, controls, errors, failure(states, sys), nodes, tables.nodes[nodes],
                       float(tables.nodes[-1]))
