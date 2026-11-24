"""Statistics used across Picasso: Wilson intervals and two-proportion tests."""

from __future__ import annotations

import math

from pydantic import BaseModel
from scipy import stats as _scipy_stats

Z_95 = 1.959963984540054


class RateCI(BaseModel):
    """A rate k/n with its Wilson score confidence interval."""

    k: int
    n: int
    rate: float
    low: float
    high: float
    confidence: float = 0.95

    @property
    def percent(self) -> float:
        return 100.0 * self.rate


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Chosen over the normal approximation because flip rates are usually close to zero,
    where the normal interval collapses to [0, 0] and understates uncertainty.
    """
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, n], got k={k}, n={n}")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    # At k = 0 and k = n the bounds are exactly 0 and 1; pin them so rounding never
    # excludes the point estimate.
    low = 0.0 if k == 0 else max(0.0, center - half)
    high = 1.0 if k == n else min(1.0, center + half)
    return (low, high)


def rate_ci(k: int, n: int, z: float = Z_95) -> RateCI:
    low, high = wilson_interval(k, n, z)
    confidence = 2 * _scipy_stats.norm.cdf(z) - 1
    return RateCI(
        k=k, n=n, rate=(k / n if n else 0.0), low=low, high=high, confidence=round(confidence, 4)
    )


def fisher_less(k_after: int, n_after: int, k_before: int, n_before: int) -> float:
    """One-sided Fisher exact p-value for H1: the 'after' rate is lower than 'before'."""
    table = [[k_after, n_after - k_after], [k_before, n_before - k_before]]
    _, p = _scipy_stats.fisher_exact(table, alternative="less")
    return float(p)


def fisher_greater(k_after: int, n_after: int, k_before: int, n_before: int) -> float:
    """One-sided Fisher exact p-value for H1: the 'after' rate is higher than 'before'."""
    table = [[k_after, n_after - k_after], [k_before, n_before - k_before]]
    _, p = _scipy_stats.fisher_exact(table, alternative="greater")
    return float(p)
