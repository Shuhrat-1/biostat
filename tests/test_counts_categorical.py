"""Гл. 18.3.4 и 18.4: смещение, таблицы сопряжённости, порядковая регрессия, NB и ZIP.

В книге для этих моделей нет численных примеров (стр. 512–513); проверки — по
определениям, по независимым реализациям (GLM statsmodels, ручные формулы) и по
восстановлению параметров на имитированных данных.
"""

from __future__ import annotations

import warnings
from math import comb

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats

from core.stats.categorical import (
    adjusted_residuals,
    contingency_test,
    ordinal_regression,
)
from core.stats.counts import count_regression
from core.stats.glm import glm_analysis
from tests.book_ch18_data import APHIDS

warnings.filterwarnings("ignore")

_Y = [r[2] for r in APHIDS]
_FIELD = [str(r[0]) for r in APHIDS]


# --- Смещение log(экспозиция) ------------------------------------------------------


def test_offset_gives_rate_per_unit_exposure():
    """Пуассон с log(e): для одного фактора МП-интенсивность = Σy/Σe в группе."""
    e = [1 + (i % 4) for i in range(45)]
    res = glm_analysis(_Y, factor_a=_FIELD, exposure=[str(v) for v in e], distribution="poisson")
    rates = [p["natural"] for p in res.parameters["factor_predictions"]]
    expected = [sum(y for y, f in zip(_Y, _FIELD) if f == g) /
                sum(v for v, f in zip(e, _FIELD) if f == g) for g in "123"]
    assert rates == pytest.approx(expected)
    assert res.parameters["offset"] == "log(exposure)"


def test_offset_scaling_shifts_intercept_only():
    """Экспозиция × k сдвигает интерсепт на −ln k, остальные параметры не меняются."""
    e = [1 + (i % 3) for i in range(45)]
    a = glm_analysis(_Y, factor_a=_FIELD, exposure=[str(v) for v in e], distribution="poisson")
    b = glm_analysis(_Y, factor_a=_FIELD, exposure=[str(10 * v) for v in e],
                     distribution="poisson")
    pa = [p["estimate"] for p in a.parameters["parameter_tests"]]
    pb = [p["estimate"] for p in b.parameters["parameter_tests"]]
    assert pb[0] == pytest.approx(pa[0] - np.log(10))
    assert pb[1:] == pytest.approx(pa[1:])
    bad = glm_analysis([1, 2, 3, 4], covariate=["1", "2", "3", "4"], n_trials=5,
                       exposure=["1", "1", "1", "1"])
    assert any(w.code == "glm_bad_exposure" for w in bad.warnings)


# --- Таблицы сопряжённости ---------------------------------------------------------


def _rows_from_counts(table: dict[tuple[str, str], int]) -> tuple[list[str], list[str]]:
    a, b = [], []
    for (r, c), n in table.items():
        a += [r] * n
        b += [c] * n
    return a, b


_TAB = {("A", "x"): 20, ("A", "y"): 15, ("A", "z"): 5,
        ("B", "x"): 10, ("B", "y"): 18, ("B", "z"): 22}


def test_chi2_matches_definition_and_counts_input():
    """χ² = Σ(O − E)²/E, E = r·c/n; данные по строкам ≡ колонка частот."""
    a, b = _rows_from_counts(_TAB)
    res = contingency_test(a, b)
    obs = np.array([[20, 15, 5], [10, 18, 22]], float)
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    assert res.statistics["chi2"] == pytest.approx(((obs - exp) ** 2 / exp).sum())
    assert res.statistics["df"] == 2
    keys = list(_TAB)
    weighted = contingency_test([k[0] for k in keys], [k[1] for k in keys],
                                count=[str(v) for v in _TAB.values()])
    assert weighted.statistics["chi2"] == pytest.approx(res.statistics["chi2"])
    cells = {(c["row"], c["column"]): c for c in res.parameters["cells"]}
    assert cells["A", "x"]["adjusted_residual"] == pytest.approx(
        adjusted_residuals(obs, exp)[0, 0])


def test_g2_equals_log_linear_independence_deviance():
    """G² = отклонение лог-линейной модели независимости A + B (стр. 513)."""
    keys = list(_TAB)
    res = contingency_test([k[0] for k in keys], [k[1] for k in keys],
                           count=[str(v) for v in _TAB.values()])
    glm = glm_analysis(list(_TAB.values()), factor_a=[k[0] for k in keys],
                       factor_b=[k[1] for k in keys], distribution="poisson", interactions="no",
                       dispersion_method="fixed")
    assert res.statistics["g2"] == pytest.approx(glm.statistics["deviance"])


def test_two_by_two_fisher_and_yates():
    """2 × 2: по умолчанию χ² без поправки Йейтса (аудит 02-05), значение с поправкой —
    рядом; точный P Фишера = сумма гипергеометрических вероятностей."""
    args = (["a", "a", "b", "b"], ["x", "y", "x", "y"])
    res = contingency_test(*args, count=["8", "2", "1", "5"])
    p_obs = comb(10, 8) * comb(6, 1) / comb(16, 9)
    probs = [comb(10, k) * comb(6, 9 - k) / comb(16, 9) for k in range(3, 10)]
    assert res.statistics["fisher_p"] == pytest.approx(sum(p for p in probs if p <= p_obs * 1.0000001))
    assert not res.statistics["yates"]
    assert res.statistics["chi2"] == pytest.approx(res.statistics["chi2_uncorrected"])
    assert res.statistics["chi2_yates"] < res.statistics["chi2"]
    assert any(w.code == "contingency_small_expected" for w in res.warnings)
    with_yates = contingency_test(*args, count=["8", "2", "1", "5"], correction="yes")
    assert with_yates.statistics["yates"]
    assert with_yates.statistics["chi2"] == pytest.approx(res.statistics["chi2_yates"])
    assert with_yates.p_value == pytest.approx(res.statistics["p_yates"])


def test_cramers_v_for_perfect_association():
    """Полная связь: V Крамера = 1; одна классификация с одним уровнем — ошибка."""
    res = contingency_test(list("aabbcc"), list("xxyyzz"))
    assert res.statistics["cramers_v"] == pytest.approx(1.0)
    one = contingency_test(list("aaaa"), list("xyxy"))
    assert any(w.code == "contingency_too_small" for w in one.warnings)


# --- Порядковая регрессия ----------------------------------------------------------


def _ordinal_data(n=1500, seed=3):
    rng = np.random.default_rng(seed)
    g = rng.choice(["c", "t"], n)
    x = rng.normal(size=n)
    latent = 0.8 * (g == "t") + 0.5 * x + rng.logistic(size=n)
    cats = np.array(["healthy", "slight", "moderate", "severe"])[np.digitize(latent, [-1, 0.5, 2])]
    return cats.tolist(), g.tolist(), [str(v) for v in x]


def _ordinal(**kw):
    y, g, x = _ordinal_data()
    return ordinal_regression(y, factor_a=g, covariate=x, levels="healthy, slight, moderate, severe",
                              interactions="no", **kw)


def test_ordinal_recovers_parameters():
    """Латентная логистическая модель: β = (0.5, 0.8), пороги (−1, 0.5, 2) восстанавливаются."""
    res = _ordinal()
    coefs = {c["term"]: c["estimate"] for c in res.parameters["coefficients"]}
    assert (coefs["x"], coefs["A t"]) == pytest.approx((0.5, 0.8), abs=0.12)
    assert [t["estimate"] for t in res.parameters["thresholds"]] == pytest.approx(
        [-1, 0.5, 2], abs=0.15)


def test_ordinal_loglik_matches_definition():
    """log L = Σ log[F(θ_y − xβ) − F(θ_(y−1) − xβ)] по возвращённым θ и β; LR модели > 0."""
    y, g, x = _ordinal_data()
    res = _ordinal()
    order = ["healthy", "slight", "moderate", "severe"]
    coefs = {c["term"]: c["estimate"] for c in res.parameters["coefficients"]}
    theta = np.r_[-np.inf, [t["estimate"] for t in res.parameters["thresholds"]], np.inf]
    eta = coefs["x"] * np.array(x, float) + coefs["A t"] * (np.array(g) == "t")
    k = np.array([order.index(v) for v in y])
    ll = np.log(stats.logistic.cdf(theta[k + 1] - eta) - stats.logistic.cdf(theta[k] - eta)).sum()
    assert res.statistics["loglik"] == pytest.approx(ll, abs=1e-4)
    assert res.statistics["lr_model"] > 0 and res.statistics["df_model"] == 2


def test_ordinal_reversed_order_flips_signs_and_probabilities_sum():
    """Обратный порядок категорий меняет знак β; вероятности категорий в сумме 1."""
    y, g, x = _ordinal_data()
    rev = ordinal_regression(y, factor_a=g, covariate=x, levels="severe, moderate, slight, healthy",
                             interactions="no")
    fwd = _ordinal()
    assert [c["estimate"] for c in rev.parameters["coefficients"]] == pytest.approx(
        [-c["estimate"] for c in fwd.parameters["coefficients"]], abs=1e-3)
    for row in fwd.parameters["category_probabilities"]:
        assert sum(row["probabilities"].values()) == pytest.approx(1.0)
    assert len(fwd.parameters["proportionality"]) == 3


def test_ordinal_guards():
    """Две категории — это биномиальная GLM; неизвестная категория — ошибка."""
    res = ordinal_regression(["a", "b", "a", "b"], factor_a=["x", "x", "y", "y"])
    assert any(w.code == "ordinal_two_categories" for w in res.warnings)
    with pytest.raises(ValueError):
        ordinal_regression(["a", "b", "c"], factor_a=["x", "y", "x"], levels="a, b")


def test_a_cut_with_a_whole_group_on_one_side_gives_a_dash() -> None:
    """Группа целиком ниже порога: отдельный наклон уходит в бесконечность (сайт −5.28, R −6.44) — прочерк."""
    score = ["low"] * 5 + ["mid"] * 7 + ["low"] * 3 + ["mid"] * 4 + ["high"] * 5
    group = ["a"] * 12 + ["b"] * 12
    for link in ("logit", "probit"):
        res = ordinal_regression(score, factor_a=group, levels="low, mid, high", link=link)
        first, second = (list(r["slopes"].values()) for r in res.parameters["proportionality"])
        assert np.isfinite(first[0]) and second == [None]
        warned = [w for w in res.warnings if w.code == "ordinal_cut_separated"]
        assert len(warned) == 1 and warned[0].params == {"cuts": "P(Y > mid)"}
    assert "ordinal_cut_separated" not in {w.code for w in _ordinal().warnings}


# --- Отрицательная биномиальная и нулевое раздувание --------------------------------


def test_negbin_factor_model_reproduces_field_means():
    """NB2 только с фактором: МП-средние групп = выборочные средние (тли, Table 18.10, стр. 504)."""
    res = count_regression(_Y, factor_a=_FIELD)
    means = [p["natural"] for p in res.parameters["factor_predictions"]]
    assert means == pytest.approx([4.6, 15.4, 20 / 3], abs=1e-4)
    assert res.statistics["p_vs_poisson"] < 0.001
    assert res.parameters["nb_alpha"]["estimate"] > 0


def test_negbin_matches_glm_with_fixed_alpha():
    """β NB2 (ML по всем параметрам) = β GLM NegativeBinomial(α = α̂) (IRLS) — две реализации."""
    rng = np.random.default_rng(5)
    n = 800
    g = rng.choice(["a", "b"], n)
    x = rng.normal(size=n)
    mu = np.exp(1 + 0.5 * (g == "b") + 0.3 * x)
    y = rng.negative_binomial(1 / 0.6, 1 / (1 + 0.6 * mu))
    res = count_regression(y.tolist(), factor_a=g.tolist(), covariate=[str(v) for v in x],
                           interactions="no")
    alpha = res.parameters["nb_alpha"]["estimate"]
    design = np.column_stack([np.ones(n), x, (g == "b").astype(float)])
    ref = sm.GLM(y, design, family=sm.families.NegativeBinomial(alpha=alpha)).fit(tol=1e-12)
    assert [p["estimate"] for p in res.parameters["parameter_tests"]] == pytest.approx(
        ref.params, abs=1e-4)
    assert alpha == pytest.approx(0.6, abs=0.12)


def test_poisson_option_equals_glm():
    """model = poisson совпадает с glm_analysis (оценки и SE при φ = 1)."""
    res = count_regression(_Y, factor_a=_FIELD, model="poisson")
    glm = glm_analysis(_Y, factor_a=_FIELD, distribution="poisson", dispersion_method="fixed")
    for a, b in zip(res.parameters["parameter_tests"], glm.parameters["parameter_tests"]):
        assert (a["estimate"], a["se"]) == pytest.approx((b["estimate"], b["se"]), rel=1e-5)


def test_zip_recovers_inflation_and_zero_counts():
    """ZIP: доля структурных нулей π = 0.3 восстанавливается, ожидаемые нули ≈ наблюдённым."""
    rng = np.random.default_rng(7)
    n = 2000
    g = rng.choice(["a", "b"], n)
    mu = np.exp(1 + 0.5 * (g == "b"))
    y = np.where(rng.random(n) < 0.3, 0, rng.poisson(mu))
    res = count_regression(y.tolist(), factor_a=g.tolist(), model="zip")
    zi = res.parameters["zero_inflation"]
    assert zi["pi"] == pytest.approx(0.3, abs=0.04) and zi["lower"] < 0.3 < zi["upper"]
    assert res.statistics["expected_zeros"] == pytest.approx(res.statistics["observed_zeros"],
                                                             rel=0.02)
    assert [p["estimate"] for p in res.parameters["parameter_tests"]] == pytest.approx(
        [1.0, 0.5], abs=0.08)


def test_zinb_without_inflation_warns():
    """Тли: у ZINB π → 0 — предупреждение «нулевого раздувания нет»."""
    res = count_regression(_Y, factor_a=_FIELD, model="zinb")
    assert any(w.code == "count_no_zero_inflation" for w in res.warnings)


_TRAP = [t for t in ("edge", "mid", "core") for _ in range(12)]
_BEETLES = [0, 0, 0, 3, 0, 0, 7, 0, 0, 1, 0, 0, 0, 0, 5, 0, 0, 12, 0, 2, 0, 0, 0, 9,
            0, 4, 0, 0, 15, 0, 0, 0, 6, 0, 0, 21]  # сценарий карты S37: 25 нулей из 36


def test_zinb_finds_the_maximum_inside_and_refuses_the_boundary() -> None:
    """У ловушек максимум есть (α = 0.31): до 22.12.2026 BFGS шагал в α < 0, и модель отклонялась зря.

    Если разброс не больше пуассоновского, максимум ZINB лежит на границе α = 0 — отказ без чисел.
    """
    res = count_regression(_BEETLES, factor_a=_TRAP, model="zinb")
    zip_fit = count_regression(_BEETLES, factor_a=_TRAP, model="zip")
    assert not res.warnings and res.parameters["nb_alpha"]["estimate"] == pytest.approx(0.3137, abs=1e-3)
    assert res.statistics["loglik"] > zip_fit.statistics["loglik"] + 2
    flat = [0] * 12 + [4, 5, 3, 4, 5, 4, 3, 5, 4, 4, 5, 3]
    refused = count_regression(flat, factor_a=["a", "b"] * 12, model="zinb")
    assert [w.code for w in refused.warnings if w.severity == "error"] == ["count_fit_failed"]
    assert refused.estimates == [] and "factor_predictions" not in refused.parameters


@pytest.mark.parametrize("model", ["poisson", "negbin", "zip", "zinb"])
def test_units_and_origin_of_the_covariate_do_not_matter(model: str) -> None:
    """Год 2000–2010 и миллионы вместо долей: log L, наклон и SE те же (раньше — остановка не в максимуме)."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 80)
    y = np.where(rng.random(80) < 0.3, 0, rng.poisson(np.exp(1 + 0.8 * x))).astype(float).tolist()
    base = count_regression(y, covariate=x.tolist(), model=model, interactions="no")
    for scale, shift in ((1.0, 2000.0), (1e6, 0.0), (1e-6, 0.0), (1e3, 1e6)):
        res = count_regression(y, covariate=(x * scale + shift).tolist(), model=model, interactions="no")
        slope, ref = res.parameters["parameter_tests"][1], base.parameters["parameter_tests"][1]
        assert res.statistics["loglik"] == pytest.approx(base.statistics["loglik"], abs=1e-6)
        assert [slope["estimate"] * scale, slope["se"] * scale] == pytest.approx([ref["estimate"], ref["se"]], rel=1e-4)
        assert "count_not_converged" not in {w.code for w in res.warnings}


def test_a_found_maximum_is_not_reported_as_not_converged() -> None:
    """BFGS часто останавливается у самого максимума с флагом «потеря точности»: до 23.12.2026 каждый
    пятый обычный набор счётов с ковариатой получал предупреждение «оценки ненадёжны»."""
    rng = np.random.default_rng(1)
    for i in range(24):
        group = np.repeat(list("abc"), 20)
        x = np.round(rng.uniform(0, [1, 20, 300][i % 3], 60), 2)
        mu = np.exp(1 + 0.5 * (group == "b") + 0.8 * x / x.max())
        y = rng.negative_binomial(2, 2 / (2 + mu)).astype(float)
        result = count_regression(y.tolist(), factor_a=group.tolist(), covariate=x.tolist(), model=["negbin", "zip"][i % 2], interactions="no")
        assert "count_not_converged" not in {w.code for w in result.warnings}, i


@pytest.mark.parametrize("scale", [1.0, 1e4])
def test_zip_standard_errors_match_the_exact_information(scale: float) -> None:
    """SE в ZIP — по точному гессиану log L; у statsmodels он приближённый, SE были занижены на 0.1–0.4 %."""
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 1, 80)
    y = np.where(rng.random(80) < 0.3, 0, rng.poisson(np.exp(1 + 0.8 * x))).astype(float)
    res = count_regression(y.tolist(), covariate=(x * scale).tolist(), model="zip", interactions="no")
    rows, zi = res.parameters["parameter_tests"], res.parameters["zero_inflation"]["pi"]

    def loglik(b: np.ndarray) -> float:
        mu, pi = np.exp(b[1] + b[2] * x), 1 / (1 + np.exp(-b[0]))
        return float(np.where(y == 0, np.log(pi + (1 - pi) * np.exp(-mu)), np.log(1 - pi) + stats.poisson.logpmf(y, mu)).sum())

    at = np.array([np.log(zi / (1 - zi)), rows[0]["estimate"], rows[1]["estimate"] * scale])
    h = np.diag([1e-3] * 3)
    info = -np.array([[(loglik(at + a + b) - loglik(at + a - b) - loglik(at - a + b) + loglik(at - a - b)) / 4e-6 for b in h] for a in h])
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    assert [rows[0]["se"], rows[1]["se"] * scale] == pytest.approx(se[1:], rel=1e-4)
