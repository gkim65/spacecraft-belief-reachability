"""HJ dynamics for the Dubins car under a given controller (port of rover-core impl/hj_reachability/rover_dark.py).

H = ∂V/∂x v cosθ + ∂V/∂y v sinθ + ∂V/∂θ ω, with
  nominal: ω = GridInput(x)
  robust:  ω = argmin over [lower(x), upper(x)] of ∂V/∂θ ω  (worst perception error)
  EKF:     as robust, with the bounds of the error box E(t) of the covariance envelope
  4D:      as robust on (x, y, θ, j), j = c-node index, bounds of the box at c_j; no flow along j
"""

import hj_reachability as hj
import jax.numpy as jnp

from toy_example.config import SystemConfig
from toy_example.grids.grid_input import GridInput
from toy_example.grids.grid_set import GridSet
from toy_example.grids.grid_set_by_bound import GridSetByBound
from toy_example.grids.jax_lookup import (
    JaxGridInput,
    JaxGridSet,
    JaxGridSetByBound,
)


class _Dubins(hj.Dynamics):
    def __init__(self, sys: SystemConfig):
        self.speed = sys.speed

    def omega(self, state, time, grad_value):
        raise NotImplementedError

    def omega_bounds(self, state, time):
        raise NotImplementedError

    def hamiltonian(self, state, time, value, grad_value):
        theta = state[2]
        drift = grad_value[0] * self.speed * jnp.cos(theta) + grad_value[1] * self.speed * jnp.sin(theta)
        return drift + grad_value[2] * self.omega(state, time, grad_value)

    def partial_max_magnitudes(self, state, time, value, grad_value_box):
        theta = state[2]
        lo, hi = self.omega_bounds(state, time)
        return jnp.array([
            jnp.abs(self.speed * jnp.cos(theta)),
            jnp.abs(self.speed * jnp.sin(theta)),
            jnp.maximum(jnp.abs(lo), jnp.abs(hi)),
        ])

    def __call__(self, state, control, disturbance, time):
        raise NotImplementedError("the solver only uses hamiltonian()")

    def optimal_control_and_disturbance(self, state, time, grad_value):
        raise NotImplementedError("the solver only uses hamiltonian()")


class Nominal(_Dubins):
    def __init__(self, sys: SystemConfig, grid_input: GridInput):
        super().__init__(sys)
        self.omega_max = sys.omega_max
        self.policy = JaxGridInput(grid_input)

    def omega(self, state, time, grad_value):
        return self.policy(state)

    def omega_bounds(self, state, time):
        return -self.omega_max, self.omega_max


class Robust(_Dubins):
    def __init__(self, sys: SystemConfig, grid_set: GridSet):
        super().__init__(sys)
        self.control_set = JaxGridSet(grid_set)

    def omega(self, state, time, grad_value):
        return self.control_set.argmax_support(-grad_value[2], state)

    def omega_bounds(self, state, time):
        return self.control_set.bounds(state)


class RobustByBound(_Dubins):
    """State (x, y, θ, j): the 4th coordinate is the c-node index, held constant within a period."""

    def __init__(self, sys: SystemConfig, family: GridSetByBound):
        super().__init__(sys)
        self.control_set = JaxGridSetByBound(family)

    def _node(self, state):
        return jnp.round(state[3]).astype(jnp.int32)

    def omega(self, state, time, grad_value):
        lower, upper = self.control_set.bounds(state[:3], self._node(state))
        return jnp.where(-grad_value[2] >= 0, upper, lower)

    def omega_bounds(self, state, time):
        return self.control_set.bounds(state[:3], self._node(state))

    def partial_max_magnitudes(self, state, time, value, grad_value_box):
        return jnp.append(super().partial_max_magnitudes(state, time, value, grad_value_box), 0.0)
