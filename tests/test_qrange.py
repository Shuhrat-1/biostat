"""Стьюдентизированный размах: свои P и q вместо scipy, сразу для всех пар."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy import stats

from core.stats.anova import tukey_hsd
from core.stats.oneway import welch_anova
from core.stats.qrange import q_critical, q_criticals, range_sf


@pytest.mark.parametrize(("alpha", "k", "df"), [
    (0.05, 3, 10), (0.05, 6, 94), (0.01, 10, 5), (0.10, 20, 200), (0.05, 4, 1.5)])
def test_q_critical_equals_scipy_ppf(alpha, k, df):
    """brentq в скобке Бонферрони = scipy.studentized_range.ppf до 1e-9."""
    ref = stats.studentized_range.ppf(1 - alpha, k, df)
    assert q_critical(alpha, k, df) == pytest.approx(ref, rel=1e-9)


def test_q_critical_two_means_is_t():
    """k = 2: q = √2·t(1 − α/2, df) точно."""
    assert q_critical(0.05, 2, 7) == pytest.approx(np.sqrt(2) * stats.t.ppf(0.975, 7), rel=1e-15)
    with pytest.raises(ValueError):
        q_critical(0.05, 1, 7)


# --- P и q сразу для всех пар ------------------------------------------------------


@pytest.mark.parametrize("df", [0.7, 1, 1.5, 3, 8, 24.7, 300, 1e5])
def test_range_sf_of_two_means_is_t(df):
    """k = 2: P(Q > q) = 2·P(t > q/√2) точно — и при дробных df Уэлча меньше двух."""
    q = np.r_[np.linspace(0.01, 12, 60), 20, 50, 200, 1000]
    assert range_sf(q, 2, df) == pytest.approx(2 * stats.t.sf(q / np.sqrt(2), df), rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("k", [3, 12, 100])
@pytest.mark.parametrize("df", [1.0, 3.3, 24.7, 500.0])
def test_range_sf_equals_scipy(k, df):
    q = np.array([0.5, 2.0, 3.7, 6.0, 12.0])
    assert range_sf(q, k, df) == pytest.approx(stats.studentized_range.sf(q, k, df), abs=1e-9)


def test_range_sf_edges():
    """q = 0 → 1, q = ∞ → 0, неопределённое остаётся неопределённым."""
    out = range_sf(np.array([0.0, np.inf, np.nan, 3.0]), 4, np.array([5.0, 5.0, 5.0, np.nan]))
    assert out[:2].tolist() == [1.0, 0.0] and np.isnan(out[2:]).all()


@pytest.mark.parametrize(("alpha", "k", "high"), [(0.05, 3, 60), (0.001, 40, 3000), (0.2, 300, 5)])
def test_many_critical_values_equal_single_ones(alpha, k, high):
    """Интерполяция по 1/df для сотен пар = прямой счёт для одной."""
    df = np.random.default_rng(1).uniform(1, high, 400)
    many = q_criticals(alpha, k, df)
    assert many[:5] == pytest.approx([q_critical(alpha, k, float(v)) for v in df[:5]], rel=1e-7)


def test_hundred_varieties_take_a_moment():
    """4950 пар считались полминуты, в браузере — больше минуты."""
    rng = np.random.default_rng(2)
    groups = [rng.normal(v % 7, 1, 4) for v in range(100)]
    started = time.perf_counter()
    tukey, welch = tukey_hsd(*groups), welch_anova(*groups)
    assert time.perf_counter() - started < 5
    assert len(tukey.parameters["comparisons"]) == len(welch.parameters["comparisons"]) == 4950


def test_games_howell_interval_agrees_with_its_p():
    """q для ДИ был приближённым (до 0.2 %), и у границы ДИ расходился с P."""
    rng = np.random.default_rng(3)
    for _ in range(40):
        res = welch_anova(*(rng.normal(m, s, 6) for m, s in ((0, 1), (1.2, 2), (2, 1), (2.5, 3))))
        for row in res.parameters["comparisons"]:
            assert (row["p_adj"] < 0.05) == (row["ci_lower"] > 0 or row["ci_upper"] < 0) == row["reject"]
