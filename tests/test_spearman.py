"""Корреляция Спирмена (spearman_correlation): Witte, стр. 119 — r Пирсона по рангам."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats

from core.stats.correlation import pearson_correlation, spearman_correlation
from tests import witte_data as W


def test_witte_cards_rho_is_pearson_on_ranks():
    """Witte, Table 6.1 (стр. 108) и стр. 119: ранги отправленных 5,4,3,2,1 и полученных
    4,5,3,2,1 открыток; ΣD² = 2, ρ = 1 − 6·2/(5·24) = 0.9 = r Пирсона по рангам."""
    res = spearman_correlation(W.CARDS_SENT, W.CARDS_RECEIVED)
    st = res.statistics
    assert st["sum_d_squared"] == 2
    assert st["rho"] == pytest.approx(0.9)
    assert st["rho_no_ties_formula"] == pytest.approx(0.9)
    ranks = pearson_correlation(stats.rankdata(W.CARDS_SENT), stats.rankdata(W.CARDS_RECEIVED))
    assert st["rho"] == pytest.approx(ranks.statistics["r"])
    assert res.parameters["x"] == [5, 4, 3, 2, 1] and res.parameters["scatter_scale"] == "ranks"
    assert "spearman_small_n" in {w.code for w in res.warnings}
    json.dumps(res.to_dict(), allow_nan=False)


def test_matches_scipy_with_ties_and_fisher_ci():
    """С совпадениями — как scipy.spearmanr; ДИ Фишера с SE = √(1.06/(n − 3))."""
    rng = np.random.default_rng(3)
    x = rng.integers(1, 6, 30).astype(float)
    y = x + rng.integers(0, 4, 30)
    res = spearman_correlation(x, y, alternative="greater")
    ref = stats.spearmanr(x, y, alternative="greater")
    assert res.statistics["rho"] == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    half = stats.norm.ppf(0.975) * np.sqrt(1.06 / 27)
    assert res.statistics["ci_upper"] == pytest.approx(np.tanh(np.arctanh(ref.statistic) + half))
    assert "spearman_ties" in {w.code for w in res.warnings}


def test_monotonic_nonlinear_gives_rho_one():
    """y = x³: связь монотонная, ρ = 1, хотя r < 1; t и ДИ не пишутся (|ρ| = 1)."""
    x = np.arange(1, 11, dtype=float)
    res = spearman_correlation(x, x**3)
    assert res.statistics["rho"] == pytest.approx(1.0)
    assert "t" not in res.statistics and "ci_lower" not in res.statistics
    assert pearson_correlation(x, x**3).statistics["r"] < 1
    json.dumps(res.to_dict(), allow_nan=False)


def _brute_p(x, y, alternative):
    """Перебор itertools: ρ по средним рангам для каждой перестановки y."""
    import itertools

    rx, ry = stats.rankdata(x), stats.rankdata(y)
    obs = np.corrcoef(rx, ry)[0, 1]
    rhos = np.array([np.corrcoef(rx, ry[list(q)])[0, 1] for q in itertools.permutations(range(len(x)))])
    if alternative == "greater":
        return float(np.mean(rhos >= obs - 1e-12))
    if alternative == "less":
        return float(np.mean(rhos <= obs + 1e-12))
    return float(np.mean(np.abs(rhos) >= abs(obs) - 1e-12))


def test_small_n_p_is_exact_witte_cards():
    """Решение владельца 30.11: при n ≤ 9 P точный. Открытки Witte: |ρ| ≥ 0.9 у 10 из 120
    перестановок — P = 0.083, а t-приближение давало 0.037."""
    res = spearman_correlation(W.CARDS_SENT, W.CARDS_RECEIVED)
    assert res.p_value == pytest.approx(10 / 120)
    assert res.parameters["p_method"] == "exact"
    assert stats.spearmanr(W.CARDS_SENT, W.CARDS_RECEIVED).pvalue < 0.04


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_exact_p_matches_brute_force_with_ties(alternative):
    x = [1, 2, 2, 3, 5, 5, 7]
    y = [2, 1, 4, 4, 6, 3, 8]
    res = spearman_correlation(x, y, alternative=alternative)
    assert res.p_value == pytest.approx(_brute_p(x, y, alternative))
    assert "spearman_ties" in {w.code for w in res.warnings}


def test_ten_pairs_use_t_approximation():
    x = np.arange(10.0)
    y = np.array([1, 0, 3, 2, 5, 4, 7, 9, 6, 8], float)
    res = spearman_correlation(x, y)
    assert res.p_value == pytest.approx(stats.spearmanr(x, y).pvalue)
    assert "p_method" not in res.parameters


def test_perfect_order_exact_p():
    """n = 6, ранги совпали: две перестановки из 720 дают |ρ| = 1."""
    res = spearman_correlation([1, 2, 3, 4, 5, 6], [2, 4, 8, 16, 32, 64])
    assert res.p_value == pytest.approx(2 / 720)
