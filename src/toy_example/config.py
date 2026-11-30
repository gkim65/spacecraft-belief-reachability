"""Experiment configuration: Dubins car, one circular obstacle, MPC under perception error."""

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE_ROOT = ROOT / ".cache"
OUTPUT_ROOT = ROOT / "outputs"

# (x, y, θ) nodes; odd θ count puts nodes exactly at θ = 0, ±π/2, ±π
RESOLUTION = (101, 101, 101)


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    radius: float


OBSTACLES = (Circle(10.0, 0.0, 2.0),)


@dataclass(frozen=True)
class Rect:
    x_lo: float
    x_hi: float
    y_lo: float
    y_hi: float


DROPOUT_ZONES = (Rect(4.0, 7.0, -4.0, -1.0),)  # no measurements while the true position is inside


@dataclass(frozen=True)
class SystemConfig:
    speed: float = 3.0
    omega_max: float = 1.0
    state_lo: tuple[float, float, float] = (0.0, -5.0, -math.pi)
    state_hi: tuple[float, float, float] = (20.0, 5.0, math.pi)
    obstacles: tuple[Circle, ...] = OBSTACLES
    goal: tuple[float, float] = (20.0, 0.0)
    time_horizon: float = 5.0
    error_bound: tuple[float, float, float] = (0.5, 0.5, 0.1)


@dataclass(frozen=True)
class MPCConfig:
    dt: float = 0.1
    horizon: int = 5
    control_weight: float = 1e-2
    obstacle_weight: float = 20.0
    obstacle_margin: float = 0.5
    robustify_uncertainty: bool = True
    robust_margin_factor: float = 1.0
    num_workers: int = -1
    batch_size: int = 100_000


@dataclass(frozen=True)
class GridConfig:
    resolution: tuple[int, int, int] = RESOLUTION


@dataclass(frozen=True)
class EstimatorConfig:
    """EKF with measurement y = x + ν, ν ~ N(0, diag(meas_std²)) every meas_dt; no disturbance on the car.

    The covariance is bounded by P ⪯ a S with S = diag(meas_std²); the error box is k_sigma √a meas_std,
    plus the true motion over one control hold. No measurement is received while the true position is
    in one of dropout_zones.
    """
    meas_std: tuple[float, float, float] = (0.3, 0.3, 0.1)  # (m, m, rad)
    meas_dt: float = 0.1
    process_noise: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)  # EKF tuning, diagonal of Q_c (m²/s, m²/s, rad²/s)
    a0: float = 1.0  # P0 = a0 S after the initializing measurement at t = 0
    k_sigma: float = 3.0
    control_dt: float = 0.01  # control hold (= simulator dt)
    dropout_zones: tuple[Rect, ...] = ()


def sensing_dict(est: EstimatorConfig) -> dict:
    """Estimator fields that set the covariance bound and the error boxes (all but dropout_zones)."""
    return {k: v for k, v in asdict(est).items() if k != "dropout_zones"}


@dataclass(frozen=True)
class BoundGridConfig:
    """Nodes of the per-period covariance bound c, the 4th BRT state (estimation/period_bound.py)."""
    c_max: float = 8.0  # c ≥ c_max counts as uncertainty failure (3σ position box ≈ 2.5 m)
    orbit_tol: float = 1e-3  # the measured orbit stops within this relative distance of the steady c*


@dataclass(frozen=True)
class Config:
    tag: str = "one_obstacle"
    system: SystemConfig = field(default_factory=SystemConfig)
    mpc: MPCConfig = field(default_factory=MPCConfig)
    grid: GridConfig = field(default_factory=GridConfig)

    @property
    def cache_dir(self) -> Path:
        """Intermediate stage results (GridInput, GridSet, GridValue)."""
        return CACHE_ROOT / self.tag

    @property
    def output_dir(self) -> Path:
        """Final outcomes (figures)."""
        return OUTPUT_ROOT / self.tag

    def to_dict(self) -> dict:
        return asdict(self)
