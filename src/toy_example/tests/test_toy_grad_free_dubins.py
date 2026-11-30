"""Plain Dubins U / E dynamics for grad_free_reach (src/toy_example/grad_free/dubins.py) against the grid objects."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "libraries" / "grad_free_reach"))

from toy_example.config import Config  # noqa: E402
from toy_example.grad_free.dubins import DubinsControlBox, DubinsPerception  # noqa: E402
from toy_example.grids import axes as grid_axes  # noqa: E402
from toy_example.grids import grid_input, grid_set  # noqa: E402
from toy_example.simulation.simulator import simulate  # noqa: E402

N = 4096
DT = 0.01


@pytest.fixture(scope="module")
def setup():
    cfg = Config()
    u, e = DubinsControlBox(), DubinsPerception()
    gi, gs = grid_input.load(cfg), grid_set.load(cfg)
    rng = np.random.default_rng(0)
    lo, hi = np.asarray(cfg.system.state_lo), np.asarray(cfg.system.state_hi)
    x = lo + rng.uniform(size=(N, 3)) * (hi - lo)
    ax = gi.axes
    mid = np.stack([(a[:-1] + a[1:])[rng.integers(0, len(a) - 1, 64)] / 2 for a in ax], axis=-1)
    seam = np.column_stack([x[:64, :2], np.full(64, -np.pi)])
    x = np.concatenate([x, mid, seam]).astype(np.float32)
    err = rng.uniform(-1, 1, size=x.shape) * np.asarray(cfg.system.error_bound)
    return cfg, u, e, gi, gs, x, err.astype(np.float32)


def test_lookups_match_numpy(setup):
    """Same nearest node as grids/axes.py; exact midpoints (zero measure) may round to either neighbour."""
    cfg, u, e, gi, gs, x, _ = setup
    ours = np.stack([np.asarray(i) for i in u.nearest(u.axes, jnp.asarray(x))], axis=-1)
    ref = grid_axes.nearest_indices([a.astype(np.float32) for a in gs.axes], x)
    np.testing.assert_array_equal(ours[:N], ref[:N])
    assert np.abs(ours - ref).max() <= 1
    lo, hi = u.disturb_bounds(jnp.asarray(x[:N]))
    np.testing.assert_array_equal(np.asarray(lo[:, 0]), grid_axes.lookup(gs.lower, gs.axes, x[:N]).astype(np.float32))
    np.testing.assert_array_equal(np.asarray(hi[:, 0]), grid_axes.lookup(gs.upper, gs.axes, x[:N]).astype(np.float32))
    zero = jnp.zeros_like(jnp.asarray(x[:N]))
    np.testing.assert_array_equal(np.asarray(e.turn_rate(jnp.asarray(x[:N]), zero)),
                                  grid_axes.lookup(gi.values, gi.axes, x[:N]).astype(np.float32))


def test_zero_error_equals_control_box_with_policy(setup):
    _, u, e, gi, _, x, _ = setup
    xj = jnp.asarray(x)
    omega = e.turn_rate(xj, jnp.zeros_like(xj))[:, None]
    np.testing.assert_array_equal(np.asarray(e.step(xj, None, jnp.zeros_like(xj), DT)),
                                  np.asarray(u.step(xj, None, omega, DT)))


def test_policy_inside_control_box(setup):
    _, u, e, _, _, x, err = setup
    xj = jnp.asarray(x)
    w = e.turn_rate(xj, jnp.asarray(err))
    lo, hi = u.disturb_bounds(xj)
    assert bool(jnp.all((w >= lo[:, 0]) & (w <= hi[:, 0])))


def test_step_matches_simulator(setup):
    cfg, _, e, gi, _, x, err = setup
    inside = np.all((x >= cfg.system.state_lo) & (x < cfg.system.state_hi), axis=1)
    x, err = x[inside], err[inside]
    ro = simulate(cfg.system, gi, lambda s, t: err.astype(float), x.astype(float), dt=DT)
    ours = np.asarray(e.step(jnp.asarray(x), None, jnp.asarray(err), DT))
    np.testing.assert_allclose(ours, ro.states[:, 1], atol=1e-5)
    np.testing.assert_allclose(np.asarray(e.turn_rate(jnp.asarray(x), jnp.asarray(err))), ro.controls[:, 0],
                               atol=1e-6)


def test_jit(setup):
    _, u, e, _, _, x, err = setup
    jax.jit(lambda a, b: e.step(a, None, b, DT))(jnp.asarray(x), jnp.asarray(err)).block_until_ready()
    jax.jit(u.disturb_bounds)(jnp.asarray(x))[0].block_until_ready()
