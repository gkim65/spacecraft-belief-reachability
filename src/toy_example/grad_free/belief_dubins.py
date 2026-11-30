"""Dubins car with the EKF covariance bound as state, for libraries/grad_free_reach (gradient-free neural BRT).

State (p_x, p_y, θ, a, τ): a is the covariance bound P ⪯ a S, τ the time since the last measurement time.
There is no friendly control. The turn rate ω is the disturbance (DISTURB_ROLE=min): any MPC output over the
error box, ω ∈ [lo(x, c), hi(x, c)] from the GridSet at the period peak c = φ_{Δt−τ}(a) rounded up to a c-node
(option A: reproduces the grid 4D BRT, reachability/bound_value.py).
With snap_to_nodes (option A), each jump also rounds the new peak up to a node, as the grid's reset tables do,
so c moves on the same node chain as the grid; without it (option B, later), c is exact between nodes.

Between measurement times a ← φ_s(a) (exact). When τ reaches Δt: a ← a / (1 + a), or no update while the
true position is in a dropout zone (grown by half a grid cell, as the grid BRT's dark cells), and τ ← 0.
c ≥ c_max is uncertainty failure: a is set to A_FAIL for good and ℓ to its minimum (absorbing).
(p_x, p_y) is clipped to the domain after each step, as in the grid simulator (simulation/simulator.py), so the
network is never queried outside the region it is trained on.
"""

import jax
import jax.numpy as jnp
import numpy as np
from reachability.dynamics.base import Dynamics

from toy_example.config import DROPOUT_ZONES, BoundGridConfig, Config, EstimatorConfig, Rect
from toy_example.estimation import envelope, period_bound
from toy_example.grids import grid_set_by_bound
from toy_example.grids.jax_lookup import JaxGridSetByBound
from toy_example.visualization.common import draw_scene

EVENT_TOL = 1e-6
NODE_RTOL = 1e-5  # c within this relative distance above a node uses that node (float32 round-off)


class BeliefDubins(Dynamics):
    state_dim = 5
    control_dim = 0
    disturb_dim = 1
    input_dim = 6
    state_dependent_disturbance = True
    zones: tuple[Rect, ...] = DROPOUT_ZONES
    snap_to_nodes = True

    def __init__(self, dtype=jnp.float32):
        super().__init__()
        cfg = Config()
        sys, est, bg = cfg.system, EstimatorConfig(dropout_zones=self.zones), BoundGridConfig()
        family = grid_set_by_bound.load(cfg)
        assert np.allclose(family.nodes, period_bound.nodes(sys, est, bg)), "GridSetByBound built with other c-nodes"
        self.sys, self.est, self.dtype = sys, est, dtype
        self.lookup = JaxGridSetByBound(family)
        self.nodes = jnp.asarray(family.nodes, dtype=dtype)
        self.beta, self.q = envelope.beta(sys, est), envelope.q(est)
        self.period, self.c_max = est.meas_dt, bg.c_max
        self.a_min = envelope.steady_state(sys, est)[0]
        self.a_fail = 2 * bg.c_max
        self.l_fail = -max(o.radius for o in sys.obstacles)
        axes = family.sets[0].axes
        half_cell = ((axes[0][1] - axes[0][0]) / 2, (axes[1][1] - axes[1][0]) / 2)
        self.dark_boxes = jnp.array([[z.x_lo - half_cell[0], z.x_hi + half_cell[0], z.y_lo - half_cell[1],
                                      z.y_hi + half_cell[1]] for z in self.zones], dtype=dtype).reshape(-1, 4)

        lo, hi = np.asarray(sys.state_lo), np.asarray(sys.state_hi)
        self.state_low = jnp.array([*lo, self.a_min, 0.0], dtype=dtype)
        self.state_high = jnp.array([*hi, self.c_max, self.period], dtype=dtype)
        self.val_state_low, self.val_state_high = self.state_low, self.state_high
        self.u_max = self.u_min = jnp.zeros(0, dtype=dtype)
        self.d_max = jnp.array([sys.omega_max], dtype=dtype)
        self.d_min = -self.d_max

    def flow(self, a: jax.Array, s: jax.Array) -> jax.Array:
        return jnp.exp(self.beta * s) * a + self.q * jnp.expm1(self.beta * s) / self.beta

    def unflow(self, c: jax.Array, s: float) -> jax.Array:
        """a with flow(a, s) = c."""
        return jnp.exp(-self.beta * s) * (c + self.q / self.beta) - self.q / self.beta

    def peak(self, x: jax.Array) -> jax.Array:
        """c = a at the end of the current period."""
        return self.flow(x[:, 3], self.period - x[:, 4])

    def failed(self, x: jax.Array) -> jax.Array:
        return self.peak(x) >= self.c_max

    def node(self, c: jax.Array) -> jax.Array:
        i = jnp.searchsorted(self.nodes * (1 + NODE_RTOL), c, side="left")
        return jnp.minimum(i, len(self.nodes) - 1)

    def disturb_bounds(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        lo, hi = jax.vmap(self.lookup.bounds)(x[:, :3], self.node(self.peak(x)))
        fail = self.failed(x)
        lo = jnp.where(fail, -self.sys.omega_max, lo).astype(self.dtype)
        hi = jnp.where(fail, self.sys.omega_max, hi).astype(self.dtype)
        return lo[:, None], hi[:, None]

    def in_dark(self, xy: jax.Array) -> jax.Array:
        b = self.dark_boxes
        inside = ((xy[:, None, 0] >= b[:, 0]) & (xy[:, None, 0] <= b[:, 1])
                  & (xy[:, None, 1] >= b[:, 2]) & (xy[:, None, 1] <= b[:, 3]))
        return inside.any(axis=1)

    def move(self, x: jax.Array, omega: jax.Array, s: jax.Array) -> jax.Array:
        """Exact Dubins motion over s with constant ω."""
        th = x[:, 2] + omega * s / 2
        dist = self.sys.speed * s * jnp.sinc(omega * s / (2 * jnp.pi))
        return jnp.stack([x[:, 0] + dist * jnp.cos(th), x[:, 1] + dist * jnp.sin(th), x[:, 2] + omega * s], axis=-1)

    def step(self, x: jax.Array, u: jax.Array, d: jax.Array, dt: float) -> jax.Array:
        assert dt <= self.period + EVENT_TOL, "at most one measurement time per step"
        omega, a, tau = d[:, 0], x[:, 3], x[:, 4]
        event = self.period - tau <= dt + EVENT_TOL
        s1 = jnp.where(event, jnp.clip(self.period - tau, 0.0, dt), dt)
        car = self.move(x[:, :3], omega, s1)
        a = self.flow(a, s1)
        a = jnp.where(event & ~self.in_dark(car[:, :2]), a / (1 + a), a)
        if self.snap_to_nodes:
            snapped = self.unflow(self.nodes[self.node(self.flow(a, self.period))], self.period)
            a = jnp.where(event, jnp.maximum(a, snapped), a)
        s2 = dt - s1
        car = self.move(car, omega, s2)
        a = self.flow(a, s2)
        tau = jnp.where(event, s2, tau + dt)
        out = jnp.concatenate([car, a[:, None], tau[:, None]], axis=-1)
        fail = self.failed(x) | self.failed(out)
        return self.wrap_state(out.at[:, 3].set(jnp.where(fail, self.a_fail, out[:, 3])))

    def f(self, x: jax.Array, u: jax.Array, d: jax.Array) -> jax.Array:
        """Continuous part only (no resets); `step` is what the solver uses."""
        v, th = self.sys.speed, x[:, 2]
        return jnp.stack([v * jnp.cos(th), v * jnp.sin(th), d[:, 0], self.beta * x[:, 3] + self.q,
                          jnp.ones_like(th)], axis=-1)

    def avoid_l(self, x: jax.Array) -> jax.Array:
        """Signed distance to the nearest obstacle (negative inside)."""
        d = [jnp.hypot(x[:, 0] - o.cx, x[:, 1] - o.cy) - o.radius for o in self.sys.obstacles]
        return jnp.min(jnp.stack(d), axis=0)

    def l(self, x: jax.Array) -> jax.Array:
        return jnp.where(self.failed(x), self.l_fail, self.avoid_l(x))

    def wrap_state(self, x: jax.Array) -> jax.Array:
        xy = jnp.clip(x[..., :2], self.state_low[:2], self.state_high[:2])
        return x.at[..., :2].set(xy).at[..., 2].set((x[..., 2] + jnp.pi) % (2 * jnp.pi) - jnp.pi)

    def nn_inputs(self, x: jax.Array) -> jax.Array:
        lo, hi = self.state_low, self.state_high
        xy = 2 * (x[..., :2] - lo[:2]) / (hi[:2] - lo[:2]) - 1
        log_a = jnp.log(jnp.clip(x[..., 3], self.a_min, self.a_fail))
        za = 2 * (log_a - np.log(self.a_min)) / (np.log(self.a_fail) - np.log(self.a_min)) - 1
        zt = 2 * x[..., 4] / self.period - 1
        return jnp.concatenate([xy, jnp.sin(x[..., 2:3]), jnp.cos(x[..., 2:3]), za[..., None], zt[..., None]], axis=-1)

    def sample(self, key: jax.Array, n: int) -> jax.Array:
        """Uniform in (p_x, p_y, θ, τ), log-uniform in a."""
        r = jax.random.uniform(key, (n, 5), dtype=self.dtype)
        x = self.state_low + r * (self.state_high - self.state_low)
        log_a = np.log(self.a_min) + r[:, 3] * (np.log(self.c_max) - np.log(self.a_min))
        return x.at[:, 3].set(jnp.exp(log_a))

    def initial_state(self, xyz: jax.Array) -> jax.Array:
        """(p_x, p_y, θ) at t = 0 → full state with a = a0 right after the first measurement (τ = 0)."""
        n = xyz.shape[0]
        return jnp.concatenate([xyz, jnp.full((n, 1), self.est.a0, self.dtype), jnp.zeros((n, 1), self.dtype)], axis=-1)

    def plot_config(self) -> dict:
        return {"state_slices": [0.0, 0.0, 0.0, self.est.a0, 0.0],
                "state_labels": ["x", "y", r"$\theta$", "a", r"$\tau$"],
                "x_axis_idx": 0, "y_axis_idx": 1, "z_axis_idx": 2,
                "z_vals": [-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi], "aspect": "auto"}

    def render(self, ax) -> None:
        draw_scene(ax, self.sys, zones=self.zones)
        ax.set_xlim(self.sys.state_lo[0], self.sys.state_hi[0])
        ax.set_ylim(self.sys.state_lo[1], self.sys.state_hi[1])


class BeliefDubinsNoDropout(BeliefDubins):
    zones = ()

