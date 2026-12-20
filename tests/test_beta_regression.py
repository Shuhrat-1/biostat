"""Бета-регрессия (core/stats/beta_regression.py): сверка с прямым МП (scipy), шкалы,
сжатие Смитсона–Веркейлена, мост и карта (R2.4 → бета-регрессия).

Учебный набор BioStat LEAFSPOT — поражение листьев, % (3 фунгицида × 2 сорта × 6 блоков
RCBD); отклик имитирован: logit μ = −0.2 / −1.0 / −1.7 + 0.5·поздний сорт + шум, ν = 30,
зерно 20261220.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize, special, stats

from core.stats.beta_regression import beta_regression

LEAFSPOT_BLOCK = [
    'Б1', 'Б1', 'Б1', 'Б1', 'Б1', 'Б1', 'Б2', 'Б2', 'Б2', 'Б2', 'Б2', 'Б2', 'Б3', 'Б3', 'Б3',
    'Б3', 'Б3', 'Б3', 'Б4', 'Б4', 'Б4', 'Б4', 'Б4', 'Б4', 'Б5', 'Б5', 'Б5', 'Б5', 'Б5', 'Б5',
    'Б6', 'Б6', 'Б6', 'Б6', 'Б6', 'Б6',
]
LEAFSPOT_FUNGICIDE = [
    'контроль', 'контроль', 'A', 'A', 'B', 'B', 'контроль', 'контроль', 'A', 'A', 'B', 'B',
    'контроль', 'контроль', 'A', 'A', 'B', 'B', 'контроль', 'контроль', 'A', 'A', 'B', 'B',
    'контроль', 'контроль', 'A', 'A', 'B', 'B', 'контроль', 'контроль', 'A', 'A', 'B', 'B',
]
LEAFSPOT_CULTIVAR = [
    'Ранний', 'Поздний', 'Ранний', 'Поздний', 'Ранний', 'Поздний', 'Ранний', 'Поздний',
    'Ранний', 'Поздний', 'Ранний', 'Поздний', 'Ранний', 'Поздний', 'Ранний', 'Поздний',
    'Ранний', 'Поздний', 'Ранний', 'Поздний', 'Ранний', 'Поздний', 'Ранний', 'Поздний',
    'Ранний', 'Поздний', 'Ранний', 'Поздний', 'Ранний', 'Поздний', 'Ранний', 'Поздний',
    'Ранний', 'Поздний', 'Ранний', 'Поздний',
]
LEAFSPOT_SEVERITY = [
    58.1, 53.5, 20.9, 35.3, 14.0, 25.7, 43.6, 63.9, 37.9, 38.0, 6.2, 28.4, 55.3, 53.2, 19.4,
    22.2, 17.7, 19.7, 40.1, 62.5, 29.3, 40.6, 18.4, 25.6, 55.8, 30.2, 32.8, 38.0, 18.8, 25.8,
    34.4, 49.4, 32.8, 43.4, 10.4, 21.4,
]


def leafspot_columns() -> dict[str, list]:
    """Колонки примера страницы метода (content/examples/biostat_leafspot.json)."""
    return {"блок": LEAFSPOT_BLOCK, "фунгицид": LEAFSPOT_FUNGICIDE, "сорт": LEAFSPOT_CULTIVAR,
            "поражение %": LEAFSPOT_SEVERITY}


def _design() -> np.ndarray:
    f, c = np.array(LEAFSPOT_FUNGICIDE), np.array(LEAFSPOT_CULTIVAR)
    return np.column_stack([np.ones(f.size), f == "A", f == "B", c == "Ранний"]).astype(float)


def _direct_mle(y: np.ndarray, x: np.ndarray, inv) -> np.ndarray:
    """β и ln ν максимизацией log L бета-распределения напрямую (scipy), независимо от statsmodels."""
    def nll(th: np.ndarray) -> float:
        mu = np.clip(inv(x @ th[:-1]), 1e-12, 1 - 1e-12)
        phi = np.exp(th[-1])
        return -float(stats.beta.logpdf(y, mu * phi, (1 - mu) * phi).sum())
    start = np.r_[np.zeros(x.shape[1]), 2.0]
    return optimize.minimize(nll, start, method="BFGS", options={"gtol": 1e-9}).x


def _run(**kw):
    return beta_regression(LEAFSPOT_SEVERITY, factor_a=LEAFSPOT_FUNGICIDE,
                           factor_b=LEAFSPOT_CULTIVAR, interactions="no", **kw)


@pytest.mark.parametrize("link, inv", [("logit", special.expit), ("probit", special.ndtr)])
def test_estimates_match_direct_maximum_likelihood(link: str, inv) -> None:
    """Параметризация уровней своя, поэтому сверяем инварианты: log L, ν, μ̂ уровней."""
    res = _run(link=link)
    y = np.array(LEAFSPOT_SEVERITY) / 100
    theta = _direct_mle(y, _design(), inv)
    mu = inv(_design() @ theta[:-1])
    phi = float(np.exp(theta[-1]))
    ll = float(stats.beta.logpdf(y, mu * phi, (1 - mu) * phi).sum())
    assert res.statistics["loglik"] == pytest.approx(ll, abs=1e-6)
    assert res.statistics["precision"] == pytest.approx(phi, rel=1e-4)
    assert res.parameters["response_scale"] == "percent"
    fitted = np.array(res.parameters["plots"]["residual_vs_fitted"]["fitted"])
    assert fitted == pytest.approx(mu, abs=1e-5)


def test_level_predictions_and_odds_ratios() -> None:
    res = _run()
    preds = {p["level"]: p for p in res.parameters["factor_predictions"] if p["factor"] == "A"}
    assert preds["контроль"]["natural"] > preds["A"]["natural"] > preds["B"]["natural"]
    for p in preds.values():
        assert p["natural_lower"] < p["natural"] < p["natural_upper"]
    cmp = res.parameters["comparisons"][0]
    assert cmp["ratio_kind"] == "odds_ratio"
    assert cmp["ratio"] == pytest.approx(np.exp(cmp["difference"]))
    tests = {t["term"]: t for t in res.parameters["term_tests"]}
    assert tests["- A"]["p"] < 1e-6 and tests["- A"]["df"] == 2
    assert 0 < res.statistics["pseudo_r2"] < 1 and res.p_value < 1e-6


def test_zero_and_one_are_squeezed_with_a_warning() -> None:
    y = [0.0, 1.0] + [v / 100 for v in LEAFSPOT_SEVERITY]
    res = beta_regression(y, factor_a=["A", "B"] + LEAFSPOT_FUNGICIDE)
    codes = {w.code: w for w in res.warnings}
    assert "beta_squeezed" in codes and codes["beta_squeezed"].params == {"zeros": 1, "ones": 1}
    assert res.statistics["precision"] > 0


def test_bad_scale_and_constant_response_are_refused() -> None:
    def codes(res) -> set[str]:
        return {w.code for w in res.warnings}
    assert "beta_bad_scale" in codes(beta_regression([5, 150, 20], factor_a=list("abc")))
    assert "no_variation" in codes(beta_regression([0.3] * 6, factor_a=list("aabbcc")))
    assert "beta_bad_scale" in codes(beta_regression([0.2, 0.5, 1.3], factor_a=list("abc"),
                                                     response_scale="unit"))


def test_covariate_curve_and_quantile_residuals() -> None:
    rng = np.random.default_rng(3)
    x = np.linspace(0, 10, 40)
    mu = special.expit(-2 + 0.35 * x)
    y = rng.beta(mu * 25, (1 - mu) * 25)
    res = beta_regression(y.round(4).tolist(), covariate=x.tolist(), x_predict="2; 8")
    assert len(res.parameters["predictions"]) == 2 and len(res.parameters["curve"]["x"]) == 101
    qq = res.parameters["plots"]["glm_diagnostics"]["quantile_qq"]
    assert abs(np.mean(qq["sample_quantiles"])) < 0.3


def test_bridge_runs_and_draws() -> None:
    import tests.bridge_runner as br

    res = br.run("beta_regression", br.table("beta_regression", 120))
    assert not br.errors(res)
    plots = br.plots("beta_regression")
    assert "quantile_qq" in plots and "means_ci" in plots
