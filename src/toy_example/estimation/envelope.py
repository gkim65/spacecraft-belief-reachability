"""Sampled scalar covariance envelope of the EKF for the Dubins car with y = x + ν every Δt.

S = diag(meas_std²) is a normalization matrix (numerically equal to R_d). With q = max_i Q_c,ii / s_i²
(so Q_c ⪯ qS) and β = v s_θ / s_p, the EKF covariance stays below a S when
    between measurements:  a(t_k + τ) = e^{βτ} a⁺_k + (q/β)(e^{βτ} − 1),
    at measurement k ≥ 1:  a⁺_k = a⁻_k / (1 + a⁻_k),
    a(0) = a0: the posterior after the initializing measurement y_0.
The flow bounds the exact linearized prediction and the Euler one F P Fᵀ + Q_d (F = I + δA, Q_d = Q_c δ):
in C = S^-½ P S^-½ coordinates ‖I + δÃ‖² = ‖F̃‖² = 1 + c²/2 + c√(1 + c²/4) ≤ e^c with c = βδ, and qδ ≤ (q/β)(e^{βδ} − 1).
The update uses C⁺ = C⁻(I + C⁻)⁻¹. This bounds the linearized covariance, not the actual error.
"""


import numpy as np

from toy_example.config import EstimatorConfig, Rect, SystemConfig

EPS = 1e-9


def beta(sys: SystemConfig, est: EstimatorConfig) -> float:
    s_x, s_y, s_theta = est.meas_std
    assert s_x == s_y, "the scalar envelope assumes equal x and y measurement noise"
    return sys.speed * s_theta / s_x


def q(est: EstimatorConfig) -> float:
    return float(np.max(np.asarray(est.process_noise) / np.asarray(est.meas_std) ** 2))


def flow(a: np.ndarray, tau: np.ndarray, b: float, q_: float) -> np.ndarray:
    source = np.expm1(b * tau) / b if b > 0 else np.asarray(tau, dtype=float)
    return np.exp(b * tau) * a + q_ * source


def posteriors(sys: SystemConfig, est: EstimatorConfig, n: int) -> np.ndarray:
    """a⁺_k for measurements k = 0..n-1 (k = 0 is the initialization a0)."""
    b, q_ = beta(sys, est), q(est)
    out = np.empty(n)
    out[0] = est.a0
    for k in range(1, n):
        prior = flow(out[k - 1], est.meas_dt, b, q_)
        out[k] = prior / (1 + prior)
    return out


def steady_state(sys: SystemConfig, est: EstimatorConfig) -> tuple[float, float]:
    """(a⁺, a⁻): posterior and prior at the periodic steady state."""
    a_post = posteriors(sys, est, 1000)[-1]
    return float(a_post), float(flow(a_post, est.meas_dt, beta(sys, est), q(est)))


def half_widths(a: np.ndarray, est: EstimatorConfig) -> np.ndarray:
    """k σ half-widths k √a meas_std, shape (..., 3)."""
    return est.k_sigma * np.sqrt(np.asarray(a))[..., None] * np.asarray(est.meas_std)


def hold_margin(sys: SystemConfig, est: EstimatorConfig) -> np.ndarray:
    """True motion over one control hold, added to the box: (v δ, v δ, ω_max δ)."""
    d = est.control_dt
    return np.array([sys.speed * d, sys.speed * d, sys.omega_max * d])


def in_zones(xy: np.ndarray, zones: tuple[Rect, ...]) -> np.ndarray:
    """True where the position (..., 2) is inside any zone (boundary included)."""
    inside = np.zeros(xy.shape[:-1], dtype=bool)
    for z in zones:
        inside |= (xy[..., 0] >= z.x_lo) & (xy[..., 0] <= z.x_hi) & (xy[..., 1] >= z.y_lo) & (xy[..., 1] <= z.y_hi)
    return inside


def path_bound(sys: SystemConfig, est: EstimatorConfig, received: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a_{k|k-1}, a_{k|k}) along a path, shape (B, steps), from the steps where a measurement was used.

    Prediction a_{k|k-1} = φ_δ(a_{k-1|k-1}) every control step; update a/(1 + a) only if received[:, k];
    k = 0 is the initialization a0 (received[:, 0] is ignored).
    """
    b, q_, dt = beta(sys, est), q(est), est.control_dt
    prior = np.empty(received.shape)
    post = np.empty(received.shape)
    prior[:, 0] = post[:, 0] = est.a0
    for k in range(1, received.shape[1]):
        prior[:, k] = flow(post[:, k - 1], dt, b, q_)
        post[:, k] = np.where(received[:, k], prior[:, k] / (1 + prior[:, k]), prior[:, k])
    return prior, post


def period_peaks(sys: SystemConfig, est: EstimatorConfig, post: np.ndarray) -> np.ndarray:
    """c_j = φ_Δt(a at the start of period j): the per-period bound, shape (B, n_periods)."""
    every = round(est.meas_dt / est.control_dt)
    return flow(post[:, ::every], est.meas_dt, beta(sys, est), q(est))
