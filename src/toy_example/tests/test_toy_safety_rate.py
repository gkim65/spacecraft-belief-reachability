"""Metrics of the safety-rate evaluation (toy_example.evaluation.safety_rate)."""

import numpy as np
import pytest

from toy_example.config import Config
from toy_example.evaluation.safety_rate import CaseResult, sample_starts


def test_confusion_counts():
    r = CaseResult("ekf", 0.5, np.array([1.0, 0.5, -1.0, 0.0, -2.0]), np.array([True, False, True, False, False]), 0.0)
    assert r.brt_rate == pytest.approx(0.4)
    assert r.rollout_rate == pytest.approx(0.4)
    assert (r.unsound, r.conservative, r.agreement) == (1, 1, 3)
    assert r.unsound_max_value == 0.5


def test_wilson_interval_contains_rate():
    r = CaseResult("ekf", 1.0, np.ones(100), np.r_[np.ones(97, bool), np.zeros(3, bool)], 0.0)
    lo, hi = r.rollout_ci()
    assert 0.9 < lo < 0.97 < hi < 1.0


def test_starts_in_domain_and_reproducible():
    cfg = Config()
    x = sample_starts(cfg, 500, seed=3)
    assert np.all(x >= cfg.system.state_lo) and np.all(x < cfg.system.state_hi)
    assert np.array_equal(x, sample_starts(cfg, 500, seed=3))
