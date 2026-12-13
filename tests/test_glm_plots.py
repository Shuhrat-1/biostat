"""Диагностика счётов и долей: ротограмма, остатки по интервалам, квантильные остатки."""

from __future__ import annotations

import numpy as np
from scipy import stats

from core.stats.glm_plots import (
    binned_residuals,
    binomial_distribution,
    count_distribution,
    quantile_residuals,
    rootogram,
)
from tests import bridge_runner as br


def test_quantile_residuals_are_normal_under_the_true_model() -> None:
    rng = np.random.default_rng(1)
    mu = rng.uniform(0.5, 6, 3000)
    y = rng.poisson(mu)
    r = quantile_residuals(y, count_distribution(mu)[1])
    assert abs(r.mean()) < 0.06 and abs(r.std() - 1) < 0.05
    assert stats.kstest(r, "norm").pvalue > 0.01
    # NB-данные, оценённые как Пуассон: хвосты тяжелее нормальных.
    ynb = rng.negative_binomial(1.0, 1 / (1 + mu))
    rnb = quantile_residuals(ynb, count_distribution(mu)[1])
    assert rnb.std() > 1.3


def test_quantile_residuals_for_binomial() -> None:
    rng = np.random.default_rng(2)
    m = rng.integers(1, 12, 2000)
    p = rng.uniform(0.1, 0.9, 2000)
    y = rng.binomial(m, p)
    r = quantile_residuals(y, binomial_distribution(p, m)[1])
    assert stats.kstest(r, "norm").pvalue > 0.01


def test_rootogram_sums_and_excess_zeros() -> None:
    rng = np.random.default_rng(3)
    mu = np.full(500, 3.0)
    y = np.where(rng.uniform(size=500) < 0.3, 0, rng.poisson(mu))  # 30 % лишних нулей
    root = rootogram(y, count_distribution(mu)[0])
    assert sum(root["observed"]) == 500
    assert abs(sum(root["expected"]) - 500) < 1
    assert root["observed"][0] > 2 * root["expected"][0]
    assert rootogram(np.array([0.5, 1.0]), count_distribution(np.ones(2))[0]) is None


def test_binned_residuals_cover_about_95_percent() -> None:
    rng = np.random.default_rng(4)
    inside = []
    for _ in range(40):
        p = rng.uniform(0.05, 0.95, 400)
        m = np.ones(400)
        b = binned_residuals(rng.binomial(1, p), m, p)["bins"]
        inside += [abs(r) <= se for _, r, se, _ in b]
    assert 0.9 <= np.mean(inside) <= 0.99


def test_bridge_bundles() -> None:
    br.run("count_regression", br.table("count_regression", 120))
    plots = br.plots("count_regression")
    assert "rootogram" in plots and "band" in plots["quantile_qq"]
    for method in ("glm_analysis", "glmm_analysis"):
        br.run(method, br.table(method, 120))
        plots = br.plots(method)
        assert "binned" in plots and "quantile_qq" in plots, method


def test_poisson_glm_gets_a_rootogram() -> None:
    cols = br.table("count_regression", 120)
    roles = {"value": "count", "factor_a": "A"}
    res = br.run("glm_analysis", cols, roles=roles, kwargs={"distribution": "poisson", "link": "log"})
    assert not br.errors(res)
    assert "rootogram" in br.plots("glm_analysis", roles=roles)


def test_quantile_qq_uses_identity_line_so_overdispersion_shows() -> None:
    from core.stats.glm_plots import quantile_qq
    from core.stats.plotdata import qq_band

    rng = np.random.default_rng(6)
    mu = np.full(300, 4.0)
    qq = quantile_qq(rng.negative_binomial(1.0, 1 / 5, 300), count_distribution(mu)[1])
    assert qq["line"] == {"intercept": 0.0, "slope": 1.0}
    outside = sum(not lo <= v <= hi for v, lo, hi in zip(qq["sample_quantiles"],
                                                         qq["band"]["lower"], qq["band"]["upper"]))
    assert outside > 10
    lower, upper = qq_band(50, standardized=False)
    sims = np.sort(np.random.default_rng(9).standard_normal((3000, 50)), axis=1)
    assert 0.93 <= np.mean(np.all((sims >= lower) & (sims <= upper), axis=1)) <= 0.97
