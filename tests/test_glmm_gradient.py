"""GLMM: точный градиент, блочная алгебра уровней, хвосты связей и настоящий максимум у малой дисперсии."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy import sparse, stats

from core.stats.glmm import glmm_analysis
from core.stats.glmm_engine import GLMMData, _m2ll, value_and_gradient
from core.stats.glmm_levels import Levels, Penalised
from core.stats.glmm_links import constant, derivatives, loglik

RNG = np.random.default_rng(17)
LINKS = ["logit", "probit", "cloglog", "log"]


def _data(link: str, crossed: bool) -> GLMMData:
    n, farm, year = 60, np.repeat(np.arange(6), 10), RNG.integers(0, 4, 60)
    x = np.column_stack([np.ones(n), np.arange(n) % 2, RNG.normal(size=n)])
    z = np.eye(6)[farm]
    groups = [np.arange(6)]
    if crossed:
        z, groups = np.hstack([np.eye(4)[year], z]), [np.arange(4), np.arange(4, 10)]
    eta = 0.3 + 0.4 * x[:, 1]
    if link == "log":
        return GLMMData(RNG.poisson(np.exp(eta)).astype(float), np.ones(n), x, z, groups, "poisson", "log")
    return GLMMData(RNG.binomial(8, 0.4, n).astype(float), np.full(n, 8.0), x, z, groups, "binomial", link)


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize(("crossed", "n_agq"), [(False, 1), (True, 1), (False, 7)])
def test_gradient_equals_differences_of_the_likelihood(link: str, crossed: bool, n_agq: int) -> None:
    d = _data(link, crossed)
    k = len(d.groups)
    point = np.r_[[0.7, 0.4][:k], 0.2, -0.3, 0.1]
    steps = np.eye(point.size) * 1e-3

    def f(p: np.ndarray) -> float:
        return _m2ll(d, p[:k], p[k:], n_agq, {})

    numeric = [(8 * (f(point + e) - f(point - e)) - (f(point + 2 * e) - f(point - 2 * e))) / 0.012 for e in steps]
    value, exact = value_and_gradient(d, point, n_agq, {})
    assert value == pytest.approx(f(point), abs=1e-9)
    assert exact == pytest.approx(numeric, rel=1e-6, abs=1e-6)
    mirrored = value_and_gradient(d, np.r_[-point[:k], point[k:]], n_agq, {})[1]  # −2ℓ чётна по θ
    assert mirrored == pytest.approx(np.r_[-exact[:k], exact[k:]])


@pytest.mark.parametrize("sizes", [(5,), (4, 9), (9, 4), (3, 12, 4)])
def test_block_elimination_equals_the_dense_matrix(sizes: tuple[int, ...]) -> None:
    n, start, parts, groups = 40, 0, [], []
    for size in sizes:
        parts.append(np.eye(size)[RNG.integers(0, size, n)])
        groups.append(np.arange(start, start + size))
        start += size
    z, lam, w = np.hstack(parts), np.concatenate([np.full(s, 0.3 + 0.4 * i) for i, s in enumerate(sizes)]), RNG.uniform(0.1, 3, n)
    levels = Levels(sparse.csr_matrix(z), groups)
    a = z * lam
    dense = np.eye(start) + (a.T * w) @ a
    h, inverse = Penalised(levels, lam, w), np.linalg.inv(dense)
    right = RNG.normal(size=(start, 3))
    assert h.logdet == pytest.approx(np.linalg.slogdet(dense)[1])
    assert h.solve(right) == pytest.approx(inverse @ right) and h.solve(right[:, 0]) == pytest.approx(inverse @ right[:, 0])
    assert h.inverse_diagonal() == pytest.approx(np.diag(inverse))
    assert h.row_products(lam) == pytest.approx(np.take_along_axis(a @ inverse, levels.codes, axis=1))
    assert levels.times(right[:, 0]) == pytest.approx(z @ right[:, 0])
    assert levels.transposed(a[:, :2]) == pytest.approx(z.T @ a[:, :2])


@pytest.mark.parametrize("link", LINKS)
def test_derivatives_of_the_links_hold_in_the_tails(link: str) -> None:
    """У p ≈ 0 и 1 прежние формулы делили ноль на ноль: cloglog и probit расходились."""
    eta = np.array([-25.0, -9.0, -1.2, 0.3, 1.5, 3.0]) if link == "cloglog" else np.array([-25.0, -9.0, -1.2, 0.3, 4.0, 20.0])
    y, m = np.full(6, 3.0), np.full(6, 7.0)
    score, weight, observed, slope = derivatives(link, y, m, eta)
    h = 1e-5

    def by_eta(what):
        return (np.asarray(what(eta + h)) - np.asarray(what(eta - h))) / (2 * h)

    assert score == pytest.approx(by_eta(lambda e: loglik(link, y, m, e)), rel=1e-6)
    assert observed == pytest.approx(-by_eta(lambda e: derivatives(link, y, m, e)[0]), rel=1e-5, abs=1e-9)
    assert slope == pytest.approx(by_eta(lambda e: derivatives(link, y, m, e)[1]), rel=1e-5, abs=1e-9)
    assert np.all(np.isfinite(weight)) and np.all(observed >= 0)


def test_likelihood_constants_match_scipy() -> None:
    y, m, eta = np.array([0.0, 2.0, 5.0]), np.array([4.0, 6.0, 5.0]), np.array([-0.4, 0.1, 0.9])
    assert loglik("probit", y, m, eta) + constant("binomial", y, m) == pytest.approx(stats.binom.logpmf(y, m, stats.norm.cdf(eta)))
    assert loglik("log", y, m, eta) + constant("poisson", y, m) == pytest.approx(stats.poisson.logpmf(y, np.exp(eta)))


def _weeds() -> tuple[list, list, list]:
    """Счёты: 10 блоков, 3 варианта по 2 делянки, SD блоков 0.22 на шкале ln."""
    r = np.random.default_rng(302)
    block, variant = np.repeat(np.arange(10), 6), np.tile(np.repeat(np.arange(3), 2), 10)
    y = r.poisson(np.exp(1.2 + 0.3 * (variant == 1) + 0.5 * (variant == 2) + r.normal(0, 0.22, 10)[block]))
    return y.tolist(), [f"b{i}" for i in block], [f"v{i}" for i in variant]


@pytest.mark.parametrize(("method", "m2ll", "variance"), [("laplace", 273.6863, 0.07956), ("agq", 273.6803, 0.07984)])
def test_a_small_variance_is_not_reported_as_zero(method: str, m2ll: float, variance: float) -> None:
    """Поиск задевал θ = 0, где градиент всегда ноль, и там оставался: сайт писал «дисперсия ≈ 0», P = 1.

    Эталон agq — прямой интеграл по группам на сетке из 1601 узла и Нелдер–Мид, без движка (−2ℓ = 273.68029).
    """
    y, block, variant = _weeds()
    res = glmm_analysis(y, stratum_1=block, factor_a=variant, distribution="poisson", method=method)
    assert res.statistics["m2ll"] == pytest.approx(m2ll, abs=1e-3)
    assert res.statistics["variance_1"] == pytest.approx(variance, rel=1e-3)
    assert res.statistics["p_random"] < 0.001
    assert "glmm_boundary" not in {w.code for w in res.warnings}


def test_no_better_maximum_is_missed() -> None:
    """Прямой перебор θ (β — каждый раз заново): поиск не хуже лучшей точки сетки."""
    from core.stats.glmm_engine import fit_glmm

    for seed in range(12):
        r = np.random.default_rng(seed)
        block, x = np.repeat(np.arange(8), 5), np.ones((40, 1))
        y = r.poisson(np.exp(0.8 + r.normal(0, [0.0, 0.2, 0.4][seed % 3], 8)[block])).astype(float)
        d = GLMMData(y, np.ones(40), x, np.eye(8)[block], [np.arange(8)], "poisson", "log")
        found = fit_glmm(d, np.array([np.log(y.mean())]))["m2ll"]
        grid = min(_m2ll(d, np.array([t]), np.array([b]), 1, {}) for t in np.linspace(0, 1, 21) for b in np.log(y.mean()) + np.linspace(-0.3, 0.1, 21))
        assert found <= grid + 1e-9


def test_forty_varieties_and_an_observation_factor_take_a_moment() -> None:
    """Каждая производная стоила отдельной подгонки: 24 варианта — 13 с, в браузере минута."""
    variety, block = np.tile(np.repeat(np.arange(40), 2), 6), np.repeat(np.arange(6), 80)
    y = RNG.poisson(np.exp(1.5 + 0.02 * variety + RNG.normal(0, 0.3, 6)[block] + RNG.normal(0, 0.3, 480)))
    started = time.perf_counter()
    res = glmm_analysis(y.tolist(), stratum_1=[f"b{i}" for i in block], stratum_2=[f"p{i}" for i in range(480)],
                        factor_a=[f"v{i:02d}" for i in variety], distribution="poisson")
    assert time.perf_counter() - started < 15
    assert "glmm_not_converged" not in {w.code for w in res.warnings} and res.statistics["variance_2"] > 0
