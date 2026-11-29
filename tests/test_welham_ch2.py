"""Book-тесты Welham et al. (2015), гл. 2: одна выборка (Examples 2.1A–B).

Числа книги округлены; сверка — с допуском последнего знака.
"""

from __future__ import annotations

import pytest

from core.stats.descriptive import describe, mean_ci
from core.stats.hypothesis import one_sample_t

# Example 2.1A (стр. 16): урожай коммерческого сорта, т/га, N = 7 делянок.
WHEAT_COMMERCIAL = [7, 9, 6, 12, 4, 6, 9]


def test_example_2_1a_mean_and_variance():
    """Стр. 16: ȳ = 7.5714, s² = 6.95, s = 2.64."""
    st = describe(WHEAT_COMMERCIAL).statistics
    assert st["mean"] == pytest.approx(7.5714, abs=5e-5)
    assert st["variance"] == pytest.approx(6.95, abs=5e-3)
    assert st["std"] == pytest.approx(2.64, abs=5e-3)


def test_example_2_1b_one_sample_t():
    """Стр. 32: H0 μ = 9; t = −1.433 на 6 df, |t| < 2.447 — H0 не отвергнута; 95 % ДИ (5.1, 10.0)."""
    res = one_sample_t(WHEAT_COMMERCIAL, 9)
    assert res.statistics["t"] == pytest.approx(-1.433, abs=5e-4)
    assert res.statistics["df"] == 6
    assert res.p_value > 0.05
    assert (res.statistics["ci_lower"], res.statistics["ci_upper"]) == pytest.approx((5.1, 10.0), abs=0.05)


def test_example_2_1b_mean_ci_same_interval():
    """ДИ среднего (стр. 32) — тот же интервал, что у t-теста; содержит 9."""
    est = mean_ci(WHEAT_COMMERCIAL).estimates[0]
    t = one_sample_t(WHEAT_COMMERCIAL, 9).statistics
    assert (est.ci_lower, est.ci_upper) == pytest.approx((t["ci_lower"], t["ci_upper"]))
    assert est.ci_lower < 9 < est.ci_upper
