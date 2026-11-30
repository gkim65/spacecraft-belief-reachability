"""Multi-rate EKF for the Dubins car (batched): predict every control step, update with y = x + ν.

Notation as in .claude-plans/ekf_envelope_derivation.md: Euler prediction F = I + δA, Q_d = Q_c δ;
update with H = I, R = diag(meas_std²), wrapped heading innovation, Joseph form.
"""

import numpy as np

from toy_example.config import EstimatorConfig, SystemConfig
from toy_example.estimation import envelope
from toy_example.systems.dubins import dynamics, wrap_angle, wrap_state


def measurement_cov(est: EstimatorConfig) -> np.ndarray:
    return np.diag(np.asarray(est.meas_std) ** 2)


def jacobian(x_hat: np.ndarray, sys: SystemConfig) -> np.ndarray:
    """A = ∂f/∂x at x̂, shape (B, 3, 3)."""
    a = np.zeros((len(x_hat), 3, 3))
    a[:, 0, 2] = -sys.speed * np.sin(x_hat[:, 2])
    a[:, 1, 2] = sys.speed * np.cos(x_hat[:, 2])
    return a


def initialize(y: np.ndarray, est: EstimatorConfig) -> tuple[np.ndarray, np.ndarray]:
    """x̂_{0|0} = y_0, P_{0|0} = a0 S."""
    return wrap_state(y.copy()), np.broadcast_to(est.a0 * measurement_cov(est), (len(y), 3, 3)).copy()


def predict(x_hat, p, omega, sys: SystemConfig, est: EstimatorConfig, dt: float):
    f = np.eye(3) + dt * jacobian(x_hat, sys)
    x_next = wrap_state(x_hat + dt * dynamics(x_hat, omega, sys))
    p_next = f @ p @ f.transpose(0, 2, 1) + np.diag(est.process_noise) * dt
    return x_next, p_next


def update(x_hat, p, y, est: EstimatorConfig):
    r = measurement_cov(est)
    innovation = y - x_hat
    innovation[:, 2] = wrap_angle(innovation[:, 2])
    k = p @ np.linalg.inv(p + r)
    x_next = wrap_state(x_hat + (k @ innovation[..., None])[..., 0])
    i_k = np.eye(3) - k
    p_next = i_k @ p @ i_k.transpose(0, 2, 1) + k @ r @ k.transpose(0, 2, 1)
    return x_next, p_next


def measure(state: np.ndarray, est: EstimatorConfig, rng: np.random.Generator) -> np.ndarray:
    return state + rng.normal(size=state.shape) * np.asarray(est.meas_std)


def checks(sys: SystemConfig, est: EstimatorConfig, ro) -> dict:
    """Envelope and consistency checks of an EKFRollout over all runs and steps, against the bound along
    each run's own measurement history (envelope.path_bound).

    bound_ratio: λ_max(S^-½ P S^-½) / a for posteriors (P_{k|k}, a_{k|k}) and priors (P_{k|k-1}, a_{k|k-1});
    ≤ 1 if the bound holds. in_ekf_box / in_bound_box: fraction of samples with |e_i| ≤ k σ_i (EKF P_{k|k})
    / ≤ k √a_{k|k} s_i, per axis. nees: mean eᵀP⁻¹e (3 for a consistent filter).
    """
    a_prior, a_post = envelope.path_bound(sys, est, ro.received)
    s_inv = np.diag(1 / np.asarray(est.meas_std))
    lam_post = np.linalg.eigvalsh(s_inv @ ro.covariances @ s_inv)[..., -1]
    lam_prior = np.linalg.eigvalsh(s_inv @ ro.priors @ s_inv)[..., -1]
    sigma = np.sqrt(np.diagonal(ro.covariances, axis1=-2, axis2=-1))
    nees = np.einsum("...i,...ij,...j->...", ro.errors, np.linalg.inv(ro.covariances), ro.errors)
    every = round(est.meas_dt / est.control_dt)
    return {
        "max_bound_ratio_post": float((lam_post / a_post).max()),
        "max_bound_ratio_prior": float((lam_prior / a_prior).max()),
        "in_ekf_box": (np.abs(ro.errors) <= est.k_sigma * sigma).mean(axis=(0, 1)),
        "in_bound_box": (np.abs(ro.errors) <= envelope.half_widths(a_post, est)).mean(axis=(0, 1)),
        "mean_nees": float(nees.mean()),
        "missed_fraction": float(1 - ro.received[:, every::every].mean()),
    }
