"""Gaussian blur of a BRT slice: the probability of starting inside the BRT under (x, y) uncertainty.

p(x, y) = ∫ 1[(x', y') ∈ BRT] N((x', y'); (x, y), σ² I) dx' dy'

For a system whose trajectory does not depend on the uncertainty (no control, or a controller
that sees the true state) this is the probability of collision, the analogue of classical Pc.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from toy_example.reachability.theta_slice import ThetaSlice


def gaussian_blur(unsafe: np.ndarray, axes: list[np.ndarray], sigma_m: float) -> np.ndarray:
    """
        gaussian_blur(unsafe, axes, sigma_m) -> np.ndarray

    Convolve an (x, y) unsafe mask with an isotropic Gaussian.

      - `unsafe` — boolean mask on the grid, shape (n0, n1)
      - `axes` — [x (m), y (m)], uniformly spaced
      - `sigma_m` — 1-sigma position uncertainty, same on both axes (m)

    Returns the probability field, shape (n0, n1), in [0, 1].

    NOTE: the mask edge sits halfway between grid nodes, so p is accurate only to about half a
    cell (0.1 m in x, 0.05 m in y on the default grid); grid edges are padded with the nearest value.
    """
    cells = [sigma_m / float(np.diff(ax).mean()) for ax in axes]
    return np.clip(gaussian_filter(unsafe.astype(float), sigma=cells, mode="nearest"), 0.0, 1.0)


def blur_slice(ts: ThetaSlice, t: float, sigma_m: float) -> np.ndarray:
    """
        blur_slice(ts, t, sigma_m) -> np.ndarray

    Probability of starting inside the BRT {V(t) < 0} on a θ slice, under (x, y) uncertainty.

      - `ts` — the BRT slice
      - `t` — solver time; t = 0 is the full horizon (s)
      - `sigma_m` — 1-sigma position uncertainty (m)

    Returns the probability field, shape (n0, n1), in [0, 1].
    """
    return gaussian_blur(ts.at(t) < 0, ts.axes, sigma_m)
