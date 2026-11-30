"""Plain Dubins car of dubins.ipynb (constant perception-error box, no EKF) for libraries/grad_free_reach.

There is no friendly control; the perception uncertainty is the minimizing disturbance (DISTURB_ROLE=min).
- DubinsControlBox (U): d = ω in the RoVer-CoRe control box [lo(x), hi(x)] from the GridSet (grids/grid_set.py),
  the same set as the grid robust BRT (reachability/grid_value.py).
- DubinsPerception (E): d = e in the error box ±error_bound, and the car turns with the MPC output ω = π(x + e)
  (GridInput).
`step` is the simulator's (simulation/simulator.py): forward Euler, θ wrapped, (p_x, p_y) clipped to the domain.
Nearest-node lookups break ties like NumPy (grids/axes.py), so π and the box match the grid objects exactly.
"""

import jax
import jax.numpy as jnp
import numpy as np
from reachability.dynamics.base import Dynamics

from toy_example.config import Config
from toy_example.grids import grid_input, grid_set
from toy_example.visualization.common import draw_scene


class DubinsControlBox(Dynamics):
    state_dim = 3
    control_dim = 0
    disturb_dim = 1
    input_dim = 4
    state_dependent_disturbance = True

    def __init__(self, dtype=jnp.float32):
        super().__init__()
        cfg = Config()
        self.sys, self.dtype = cfg.system, dtype
        gs = grid_set.load(cfg)
        self.axes = [jnp.asarray(ax, dtype=dtype) for ax in gs.axes]
        self.lower, self.upper = jnp.asarray(gs.lower, dtype=dtype), jnp.asarray(gs.upper, dtype=dtype)
        self.state_low = jnp.asarray(self.sys.state_lo, dtype=dtype)
        self.state_high = jnp.asarray(self.sys.state_hi, dtype=dtype)
        self.val_state_low, self.val_state_high = self.state_low, self.state_high
        self.u_max = self.u_min = jnp.zeros(0, dtype=dtype)
        self.d_max = jnp.array([self.sys.omega_max], dtype=dtype)
        self.d_min = -self.d_max

    @staticmethod
    def nearest(axes: list[jax.Array], x: jax.Array) -> tuple:
        """Per-axis nearest node of each state in x (B, 3), ties to the upper node (grids/axes.py)."""
        out = []
        for d, ax in enumerate(axes):
            v = x[:, d]
            i = jnp.clip(jnp.searchsorted(ax, v, side="left"), 0, ax.size - 1)
            prev = jnp.maximum(i - 1, 0)
            out.append(jnp.where(jnp.abs(v - ax[prev]) < jnp.abs(v - ax[i]), prev, i))
        return tuple(out)

    def disturb_bounds(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        i = self.nearest(self.axes, x)
        return self.lower[i][:, None], self.upper[i][:, None]

    def turn_rate(self, x: jax.Array, d: jax.Array) -> jax.Array:
        return d[:, 0]

    def f(self, x: jax.Array, u: jax.Array, d: jax.Array) -> jax.Array:
        v, th = self.sys.speed, x[:, 2]
        omega = jnp.clip(self.turn_rate(x, d), -self.sys.omega_max, self.sys.omega_max)
        return jnp.stack([v * jnp.cos(th), v * jnp.sin(th), omega], axis=-1)

    def l(self, x: jax.Array) -> jax.Array:
        """Signed distance to the nearest obstacle (negative inside)."""
        d = [jnp.hypot(x[:, 0] - o.cx, x[:, 1] - o.cy) - o.radius for o in self.sys.obstacles]
        return jnp.min(jnp.stack(d), axis=0)

    def wrap_state(self, x: jax.Array) -> jax.Array:
        xy = jnp.clip(x[..., :2], self.state_low[:2], self.state_high[:2])
        return x.at[..., :2].set(xy).at[..., 2].set((x[..., 2] + jnp.pi) % (2 * jnp.pi) - jnp.pi)

    def nn_inputs(self, x: jax.Array) -> jax.Array:
        lo, hi = self.state_low, self.state_high
        xy = 2 * (x[..., :2] - lo[:2]) / (hi[:2] - lo[:2]) - 1
        return jnp.concatenate([xy, jnp.sin(x[..., 2:3]), jnp.cos(x[..., 2:3])], axis=-1)

    def plot_config(self) -> dict:
        return {"state_slices": [0.0, 0.0, 0.0], "state_labels": ["x", "y", r"$\theta$"],
                "x_axis_idx": 0, "y_axis_idx": 1, "z_axis_idx": 2,
                "z_vals": [-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi], "aspect": "auto"}

    def render(self, ax) -> None:
        draw_scene(ax, self.sys)
        ax.set_xlim(self.sys.state_lo[0], self.sys.state_hi[0])
        ax.set_ylim(self.sys.state_lo[1], self.sys.state_hi[1])


class DubinsPerception(DubinsControlBox):
    disturb_dim = 3
    state_dependent_disturbance = False

    def __init__(self, dtype=jnp.float32):
        super().__init__(dtype)
        gi = grid_input.load(Config())
        self.policy_axes = [jnp.asarray(ax, dtype=dtype) for ax in gi.axes]
        self.policy = jnp.asarray(gi.values, dtype=dtype)
        self.d_max = jnp.asarray(self.sys.error_bound, dtype=dtype)
        self.d_min = -self.d_max

    def disturb_bounds(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        hi = jnp.broadcast_to(self.d_max, (x.shape[0], self.disturb_dim))
        return -hi, hi

    def turn_rate(self, x: jax.Array, d: jax.Array) -> jax.Array:
        x_hat = x + d
        x_hat = x_hat.at[:, 2].set((x_hat[:, 2] + jnp.pi) % (2 * jnp.pi) - jnp.pi)
        return self.policy[self.nearest(self.policy_axes, x_hat)]
