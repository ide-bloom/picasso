from __future__ import annotations

import math

import pytest

from picasso.stats import fisher_greater, fisher_less, rate_ci, wilson_interval


def test_wilson_matches_reference_values() -> None:
    # Reference values from the closed-form Wilson score interval with z = 1.96.
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(0.7225, abs=1e-4)
    assert high == 1.0


def test_wilson_is_symmetric_and_contains_the_estimate() -> None:
    for n in (1, 7, 100, 1000):
        for k in range(0, n + 1, max(1, n // 7)):
            low, high = wilson_interval(k, n)
            assert low <= k / n <= high
            mirror = wilson_interval(n - k, n)
            assert low == pytest.approx(1 - mirror[1], abs=1e-12)


def test_wilson_narrows_with_more_samples() -> None:
    widths = [
        wilson_interval(n // 10, n)[1] - wilson_interval(n // 10, n)[0] for n in (10, 100, 1000)
    ]
    assert widths[0] > widths[1] > widths[2]


def test_wilson_edge_cases() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError, match="k must be"):
        wilson_interval(5, 3)


def test_rate_ci_fields() -> None:
    r = rate_ci(3, 40)
    assert r.k == 3 and r.n == 40
    assert r.rate == pytest.approx(0.075)
    assert r.percent == pytest.approx(7.5)
    assert r.confidence == pytest.approx(0.95, abs=1e-3)
    assert rate_ci(0, 0).rate == 0.0


def test_fisher_direction() -> None:
    assert fisher_less(1, 100, 30, 100) < 1e-6
    assert fisher_less(30, 100, 1, 100) > 0.99
    assert fisher_greater(30, 100, 1, 100) < 1e-6
    assert math.isclose(fisher_less(5, 50, 5, 50), fisher_greater(5, 50, 5, 50))
