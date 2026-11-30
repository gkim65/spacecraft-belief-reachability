"""BRT safe volume vs. the empirical safety rate of worst-case rollouts from random starts.

Cases: nominal (GridInput on the true state, nominal BRT), EKF without dropout (4D BRT, no zone) and EKF with the
dropout zone (4D BRT, zone). Safe: V(0, x0) > 0 (at c_0 for the 4D BRT); a rollout fails if it collides or, in
the 4D cases, reaches c_max. Run with `python -m toy_example.evaluation.safety_rate`.
"""

import argparse
import os
import time
from dataclasses import dataclass, replace

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

from toy_example import cache
from toy_example.config import DROPOUT_ZONES, BoundGridConfig, Config, EstimatorConfig
from toy_example.estimation import period_bound
from toy_example.grids import grid_input, grid_set_by_bound
from toy_example.grids.grid_input import GridInput
from toy_example.grids.grid_set_by_bound import GridSetByBound
from toy_example.reachability import bound_value, grid_value
from toy_example.reachability.bound_value import BoundValue
from toy_example.simulation import uncertainty
from toy_example.simulation.simulator import simulate, simulate_node_player
from toy_example.simulation.uncertainty import WorstCaseByBound
from toy_example.systems.dubins import failure
from toy_example.visualization.common import save_fig
from toy_example.visualization.evaluation import plot_safety_rate

CASES = ("nominal", "ekf", "ekf_zone")
TITLES = {"nominal": "no uncertainty", "ekf": "EKF, no dropout", "ekf_zone": "EKF + dropout zone"}
BOUND_TAGS = {"ekf": "no_zone", "ekf_zone": "zone"}


@dataclass
class CaseResult:
    name: str
    grid_volume: float  # fraction of HJ grid nodes with V(0) > 0
    values: np.ndarray  # (N,) V(0, x0) at the nearest node, min with ℓ(x0) (starts in the obstacle are unsafe)
    safe: np.ndarray  # (N,) the rollout never failed
    seconds: float

    @property
    def brt_safe(self) -> np.ndarray:
        return self.values > 0

    @property
    def brt_rate(self) -> float:
        return float(self.brt_safe.mean())

    @property
    def rollout_rate(self) -> float:
        return float(self.safe.mean())

    @property
    def unsound(self) -> int:
        """V > 0 but the rollout failed."""
        return int((self.brt_safe & ~self.safe).sum())

    @property
    def conservative(self) -> int:
        """V ≤ 0 but the rollout stayed safe."""
        return int((~self.brt_safe & self.safe).sum())

    @property
    def unsound_max_value(self) -> float:
        """Largest V among the unsound starts (how far inside the safe set they are), NaN if none."""
        v = self.values[self.brt_safe & ~self.safe]
        return float(v.max()) if v.size else float("nan")

    @property
    def agreement(self) -> int:
        return int((self.brt_safe == self.safe).sum())

    def rollout_ci(self, z: float = 1.96) -> tuple[float, float]:
        """Wilson score interval of the rollout safety rate."""
        n, p = len(self.safe), self.rollout_rate
        center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z / (1 + z**2 / n) * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
        return center - half, center + half


def sample_starts(cfg: Config, n: int, seed: int) -> np.ndarray:
    """Uniform over the HJ grid domain, θ in [-π, π)."""
    s = cfg.system
    return np.random.default_rng(seed).uniform(s.state_lo, s.state_hi, size=(n, 3))


def estimator(name: str) -> EstimatorConfig:
    est = EstimatorConfig()
    return replace(est, dropout_zones=DROPOUT_ZONES) if name == "ekf_zone" else est


def load_grid_input(cfg: Config) -> GridInput:
    return grid_input.load(cfg) if cache.is_current(grid_input.path(cfg), cfg.to_dict()) else grid_input.build(cfg)


def load_family(cfg: Config, est: EstimatorConfig, bg: BoundGridConfig, gi: GridInput) -> GridSetByBound:
    key = grid_set_by_bound.config_key(cfg, est, bg)
    return grid_set_by_bound.load(cfg) if cache.is_current(grid_set_by_bound.path(cfg), key) else grid_set_by_bound.build(cfg, est, bg, gi)


def load_bound_value(cfg: Config, est: EstimatorConfig, bg: BoundGridConfig, family: GridSetByBound, tag: str) -> BoundValue:
    """4D BRT with every period stored (the worst-case player needs them); rebuilds a t=0-only cache."""
    if cache.is_current(bound_value.path(cfg, tag), bound_value.config_key(cfg, est, bg)):
        bv = bound_value.load(cfg, tag)
        if len(bv.times) > 1:
            return bv
    return bound_value.build(cfg, est, bg, family, tag, store_all=True)


def run_nominal(cfg: Config, gi: GridInput, x0: np.ndarray) -> CaseResult:
    start = time.perf_counter()
    path = grid_value.path(cfg, "nominal")
    gv = grid_value.load(cfg, "nominal") if cache.is_current(path, cfg.to_dict()) else grid_value.build(cfg, "nominal", gi)
    ro = simulate(cfg.system, gi, uncertainty.zero(), x0)
    volume = float((gv.values[0] > 0).mean())
    values = np.minimum(gv.value(x0, 0.0), failure(x0, cfg.system))
    return CaseResult("nominal", volume, values, ~ro.collided, time.perf_counter() - start)


def run_bound(cfg: Config, name: str, gi: GridInput, x0: np.ndarray) -> CaseResult:
    start = time.perf_counter()
    sys, est, bg = cfg.system, estimator(name), BoundGridConfig()
    tables = period_bound.reset_tables(sys, est, bg)
    family = load_family(cfg, est, bg, gi)
    bv = load_bound_value(cfg, est, bg, family, BOUND_TAGS[name])
    j0 = bv.initial_index
    player = WorstCaseByBound(bound_value.Solver(cfg, est, family, tables), bv, family, n_sub=round(est.meas_dt / est.control_dt))
    ro = simulate_node_player(sys, est, gi, player, x0, tables, family.half_widths)
    safe = ~ro.collided & ~ro.uncertainty_failure
    volume = 1.0 - bv.unsafe_fraction(0, j0)
    values = np.minimum(bv.value(x0, 0, j0), failure(x0, sys))
    return CaseResult(name, volume, values, safe, time.perf_counter() - start)


def run(cfg: Config, name: str, gi: GridInput, x0: np.ndarray) -> CaseResult:
    return run_nominal(cfg, gi, x0) if name == "nominal" else run_bound(cfg, name, gi, x0)


def print_table(results: list[CaseResult]) -> None:
    print(f"{'case':<20}{'grid vol':>10}{'BRT rate':>10}{'rollout rate (95% CI)':>26}{'unsound (max V)':>18}"
          f"{'conserv.':>10}{'agree':>8}{'time':>8}")
    for r in results:
        lo, hi = r.rollout_ci()
        ci = f"{r.rollout_rate:.3f} [{lo:.3f}, {hi:.3f}]"
        unsound = f"{r.unsound} ({r.unsound_max_value:.3f})"
        print(f"{TITLES[r.name]:<20}{r.grid_volume:>10.3f}{r.brt_rate:>10.3f}{ci:>26}{unsound:>18}"
              f"{r.conservative:>10}{r.agreement:>8}{r.seconds:>7.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=2000, help="number of random starts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()

    cfg = Config()
    gi = load_grid_input(cfg)
    x0 = sample_starts(cfg, args.n, args.seed)
    results = []
    for name in args.cases:
        results.append(run(cfg, name, gi, x0))
        print(f"{TITLES[name]}: {results[-1].seconds:.0f} s")
    print(f"\n{args.n} starts, seed {args.seed}")
    print_table(results)
    path = save_fig(plot_safety_rate(results, TITLES), cfg, "eval_safety_rate")
    print(f"figure: {path}")


if __name__ == "__main__":
    main()
