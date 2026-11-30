"""Per-period covariance bound c (toy_example.estimation.period_bound) and GridSets over c."""

import itertools

import numpy as np
import pytest

from toy_example.config import BoundGridConfig, EstimatorConfig, SystemConfig
from toy_example.estimation import period_bound as pb
from toy_example.grids import grid_set
from toy_example.grids.grid_input import GridInput

SYS, EST, BG = SystemConfig(), EstimatorConfig(), BoundGridConfig()


@pytest.fixture(scope="module")
def tables():
    return pb.reset_tables(SYS, EST, BG)


def test_nodes_span_steady_to_c_max(tables):
    c = tables.nodes
    assert np.all(np.diff(c) > 0)
    assert c[0] == pytest.approx(pb.steady(SYS, EST))
    assert c[-1] == BG.c_max
    assert c[tables.initial_index] == pb.initial(SYS, EST)


def test_jumps_round_up_and_are_monotone(tables):
    c = tables.nodes
    assert np.all(c[tables.measured] >= pb.measured(SYS, EST, c) - 1e-15)
    ok = ~tables.dark_overflow
    assert np.all(c[tables.dark][ok] >= pb.dark(SYS, EST, c)[ok])
    assert np.all(np.diff(tables.measured) >= 0) and np.all(np.diff(tables.dark) >= 0)
    assert np.all(tables.dark >= np.arange(len(c)))


def test_overflow_and_failure(tables):
    assert tables.failure[-1] and not tables.failure[:-1].any()
    assert tables.dark_overflow[-1]
    assert np.all(tables.dark_overflow == (pb.dark(SYS, EST, tables.nodes) >= BG.c_max))
    _, over = pb.round_up(np.array([BG.c_max, BG.c_max * 1.1]), tables.nodes)
    assert over.all()


def test_measured_orbit_edges_are_exact(tables):
    """From c_max down, a measured jump lands exactly on the next orbit node (no rounding loss)."""
    c = tables.nodes
    j = len(c) - 1
    for _ in range(10):
        nxt = pb.measured(SYS, EST, c[j])
        assert c[tables.measured[j]] == nxt
        j = tables.measured[j]


def test_grid_sets_are_nested_in_the_box():
    rng = np.random.default_rng(0)
    axes = [np.linspace(0, 4, 21), np.linspace(-2, 2, 21), np.linspace(-np.pi, np.pi, 21)]
    gi = GridInput(rng.uniform(-1, 1, (21, 21, 21)), axes)
    h = np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.1], [0.3, 0.5, 0.4], [1.0, 1.2, 1.5]])
    sets, _, index = grid_set.unique_sets(gi, h)
    ordered = [sets[i] for i in index]
    for small, big in itertools.pairwise(ordered):
        assert np.all(big.lower <= small.lower) and np.all(big.upper >= small.upper)
    interior = (slice(None), slice(None), slice(1, -1))  # θ = ±π is stored twice and both copies are kept
    assert np.array_equal(ordered[0].lower[interior], gi.values[interior])
    assert np.array_equal(ordered[0].upper[interior], gi.values[interior])


def test_dark_cells_touch_the_zone():
    from toy_example.config import Rect
    from toy_example.reachability.bound_value import dark_cells

    axes = [np.linspace(0, 10, 51), np.linspace(-5, 5, 51)]  # spacing 0.2
    dark = dark_cells(axes, (Rect(4.0, 7.0, -4.0, -1.0),))
    x, y = np.meshgrid(axes[0], axes[1], indexing="ij")
    inside = (x >= 4) & (x <= 7) & (y >= -4) & (y <= -1)
    assert dark[inside].all()
    assert dark[np.isclose(x, 3.9) & (y == -2)].all()  # cell [3.8, 4.0] touches x = 4
    assert not dark[np.isclose(x, 3.6)].any() and not dark[np.isclose(y, 0.0)].any()
