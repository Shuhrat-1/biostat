"""Числа, которые складываются из ошибок округления, показывать нельзя: на другом процессоре они другие.

Найдено 25.12.2026 прогоном всех методов в браузере и на компьютере: у постоянного отклика регрессия с блоками
давала P = 3e-11 на компьютере и P = 1 в браузере.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy import special, stats

from core.autopilot import run
from core.runner import run_method
from core.stats.glm_plots import binned_residuals
from core.validation.catalog import CATALOG
from tests import edge_tables as edge

SPECS = {s.method: s for s in CATALOG if s.slots}
MODULES = edge.modules()
VARIANCES = ("ms_resid", "ms_error", "rss", "s2")


@lru_cache
def _table(layout: str, variant: str) -> object:
    return edge.table(layout, variant)


@lru_cache
def _kinds() -> dict[str, str]:
    """Метод → вид вызова: из эталонов R, там есть каждый метод каталога."""
    cases = (json.loads(p.read_text(encoding="utf-8")) for p in (Path(__file__).parent / "golden").glob("*.json"))
    return {run["method"]: run["kind"] for case in cases for run in case["runs"]}


def _run(method: str, columns: dict, layout: str, variant: str, **params: object) -> dict:
    return run_method(_table(layout, variant), method, columns, edge.settings(SPECS[method])[1] | params,
                      module=MODULES[method], kind=_kinds()[method]).to_dict()


@pytest.mark.parametrize("method", SPECS)
@pytest.mark.parametrize("variant", ["constant", "exact"])
def test_no_method_reports_an_f_made_of_rounding_errors(method: str, variant: str) -> None:
    """Постоянный отклик и модель без остатков: отказ с причиной, а не F = 1e30 или P из 1e-31."""
    for layout in edge.LAYOUTS:
        for columns in edge.role_sets(SPECS[method]):
            try:
                result = _run(method, columns, layout, variant)
            except ValueError as error:
                assert not re.search(r"alpha ∈|df > 0", str(error)), (layout, columns, str(error))
                continue
            assert "calc_failed" not in [w["code"] for w in result["warnings"]], (layout, columns)
            numbers = {k: v for k, v in result["statistics"].items() if isinstance(v, float)}
            assert not [k for k, v in numbers.items() if k.startswith("F") and abs(v) > 1e10], (layout, columns, numbers)
            assert not [k for k in VARIANCES if 0 < abs(numbers.get(k, 0)) < 1e-20], (layout, columns, numbers)


def test_collinear_variables_are_named_in_the_regression_with_groups() -> None:
    result = _run("regression_with_groups", {"y": "y", "group": "A"}, "factorial", "collinear")
    assert [(w["code"], w["params"]) for w in result["warnings"]] == [("perfect_collinearity", {"groups": "x, x2; x, x3"})]


def test_negative_binomial_at_its_poisson_limit_is_the_poisson_model() -> None:
    """Счёты ровнее пуассоновских: α = 0. Раньше SE всех коэффициентов были в браузере и пропадали на компьютере."""
    columns = {"value": "cnt", "factor_a": "A"}
    limit = _run("count_regression", columns, "factorial", "normal")
    poisson = _run("count_regression", columns, "factorial", "normal", model="poisson")
    assert [w["code"] for w in limit["warnings"]] == ["count_poisson_sufficient"]
    assert limit["parameters"]["nb_alpha"] == {"estimate": 0.0, "se": None} and limit["statistics"]["lr_vs_poisson"] == 0
    for key in ("parameter_tests", "comparisons", "term_tests"):
        assert limit["parameters"][key] == poisson["parameters"][key]
    assert limit["statistics"]["aic"] == pytest.approx(poisson["statistics"]["aic"] + 2)


@pytest.mark.parametrize(("method", "columns", "params"), [
    ("glm_analysis", {"value": "k", "trials": "tr", "factor_a": "A"}, {}),
    ("glm_analysis", {"value": "k", "trials": "tr", "factor_a": "A"}, {"link": "probit"}),
    ("glm_analysis", {"value": "k", "trials": "tr", "factor_a": "A", "covariate": "x"}, {}),
    ("glmm_analysis", {"value": "k", "trials": "tr", "factor_a": "A", "stratum_1": "b"}, {}),
    ("count_regression", {"value": "cnt", "factor_a": "A"}, {}),
    ("count_regression", {"value": "cnt", "factor_a": "A"}, {"model": "poisson"})])
def test_a_group_of_zeros_is_not_reported_as_no_difference(method: str, columns: dict, params: dict) -> None:
    """0 из 20 во всех повторах: Вальд давал P = 0.9999 для пары при полном различии (эффект Хаука — Доннера)."""
    result = _run(method, columns, "factorial", "separated", **params)
    warning = next(w for w in result["warnings"] if w["code"] == "estimate_unbounded")
    assert warning["params"] == {"terms": "a0"}
    levels = {p["level"]: p for p in result["parameters"]["factor_predictions"]}
    assert levels["a0"]["natural"] == 0 and levels["a0"]["natural_upper"] is None
    assert 0 < levels["a1"]["natural_lower"] < levels["a1"]["natural"] < levels["a1"]["natural_upper"]
    pairs = {c["pair"]: c for c in result["parameters"]["comparisons"]}
    assert pairs["a1 − a0"]["p"] < 1e-8 and pairs["a1 − a0"]["lr_test"] and pairs["a2 − a0"]["difference"] is None
    assert 0 < pairs["a2 − a1"]["p"] < 1 and pairs["a2 − a1"]["se"] < 5 and "lr_test" not in pairs["a2 − a1"]
    assert all(w["lr_test"] and w["p"] < 1e-8 for w in result["parameters"].get("wald_terms", []))


def _g2(successes: list[int], n: int) -> float:
    """Отношение правдоподобия «доли равны» для групп по n испытаний."""
    k = np.array(successes, float)

    def loglik(p: np.ndarray) -> float:
        return float((special.xlogy(k, p) + special.xlogy(n - k, 1 - p)).sum())

    return 2 * (loglik(k / n) - loglik(np.full(len(k), k.mean() / n)))


def test_pairs_with_a_group_of_zeros_match_the_closed_form() -> None:
    """Один фактор: ограничение затрагивает только две группы, и LR пары — обычный G² таблицы 2 × 2."""
    from core.stats.glm import glm_analysis

    dead, group = [0, 0, 1, 2, 9, 12, 20, 20], [g for g in "abcd" for _ in range(2)]
    result = glm_analysis(dead, factor_a=group, trials=[20.0] * 8, dispersion_method="fixed")
    pairs = {c["pair"]: c for c in result.parameters["comparisons"]}
    for pair, counts in (("b − a", [0, 3]), ("c − a", [0, 21]), ("d − a", [0, 40]), ("d − c", [21, 40])):
        lr = _g2(counts, 40)
        assert pairs[pair]["statistic"] ** 2 == pytest.approx(lr, rel=1e-6), pair
        assert pairs[pair]["p"] == pytest.approx(stats.chi2.sf(lr, 1), rel=1e-5), pair
    assert pairs["d − a"]["statistic"] > 0
    few = next(w for w in result.warnings if w.code == "pair_lr_few")
    assert few.params == {"pairs": "b − a", "min": 5}


def test_se_of_ordinary_groups_is_exact_next_to_a_group_of_zeros() -> None:
    """Почти вырожденная информация портила и конечные SE: 0.4459 на Linux, 0.4472 на Windows вместо 1/√5."""
    from core.stats.counts import count_regression
    from core.stats.glm import glm_analysis

    counts, group = [0, 0, 0, 0, 1, 2, 0, 2, 5, 7, 6, 3], [g for g in "zab" for _ in range(4)]
    totals = {"a": 5, "b": 21}
    for result in (count_regression(counts, factor_a=group, model="poisson"),
                   glm_analysis(counts, factor_a=group, distribution="poisson", dispersion_method="fixed")):
        levels = {p["level"]: p for p in result.parameters["factor_predictions"]}
        for name, total in totals.items():
            assert levels[name]["se"] == pytest.approx(total ** -0.5, rel=1e-9)
        pair = next(c for c in result.parameters["comparisons"] if c["pair"] == "b − a")
        assert pair["se"] == pytest.approx((1 / 5 + 1 / 21) ** 0.5, rel=1e-9)


@pytest.mark.parametrize("model", ["poisson", "negbin", "zip"])
def test_a_group_of_zeros_does_not_change_the_rest_of_a_count_model(model: str) -> None:
    """Группа нулей ничего не говорит о других группах: их SE те же, что без неё, и от порядка строк не зависят."""
    from core.stats.counts import count_regression

    rng = np.random.default_rng(4)
    rest = [int(v) for v in rng.negative_binomial(1.2, 1.2 / (1.2 + np.repeat([3.0, 8.0], 20)))]
    group = ["a"] * 20 + ["b"] * 20
    turn = rng.permutation(50)
    values, names = np.array([0] * 10 + rest), np.array(["z"] * 10 + group)
    runs = [count_regression(rest, factor_a=group, model=model),
            count_regression(values.tolist(), factor_a=names.tolist(), model=model),
            count_regression(values[turn].tolist(), factor_a=names[turn].tolist(), model=model)]
    se = [next(c["se"] for c in r.parameters["comparisons"] if c["pair"] == "b − a") for r in runs]
    assert se == pytest.approx([se[0]] * 3, rel=1e-5)


def test_ld50_of_a_group_of_zeros_is_empty() -> None:
    from core.stats.glm import glm_analysis

    dose = [1.0, 2.0, 3.0, 4.0] * 3
    dead = [0] * 4 + [2, 6, 13, 18] + [5, 11, 16, 19]
    result = glm_analysis(dead, factor_a=[g for g in "zab" for _ in range(4)], covariate=dose, trials=[20.0] * 12,
                          dose_for_p="0.5", x_predict="2", interactions="no")
    doses = {d["group"]: d["dose"] for d in result.parameters["doses"]}
    assert doses["z"] is None and 1 < doses["b"] < doses["a"] < 4
    assert "curve" not in result.parameters and result.parameters["predictions"][0]["natural"] is None


def test_infinity_minus_infinity_is_not_called_equal() -> None:
    """Доза, усреднённая по вариантам, один из которых — одни нули: P = 1 скрыл бы явное различие доз."""
    from core.stats.glm import glm_analysis

    treat, dose = [t for t in "abc" for _ in range(6)], ["low", "low", "low", "high", "high", "high"] * 3
    dead = [0] * 6 + [3, 4, 5, 15, 16, 14] * 2
    result = glm_analysis(dead, factor_a=treat, factor_b=dose, trials=[20.0] * 18)
    pairs = {(c["factor"], c["pair"]): c for c in result.parameters["comparisons"]}
    doses = next(v for (f, _), v in pairs.items() if f == "B")
    zeros = next(v for (f, p), v in pairs.items() if f == "A.B" and p.count("a ×") == 2)
    assert doses["p"] is None and doses["statistic"] is None
    assert zeros["p"] == 1 and zeros["statistic"] == 0
    means = {p["level"]: p for p in result.parameters["factor_predictions"]}
    assert means["low"]["natural"] is None and means["a"]["natural"] == 0  # обратное от «среднего с −∞» — шум итераций
    assert means["low"]["mean_after"] == pytest.approx(24 / 180)
    assert next(w for w in result.warnings if w.code == "estimate_unbounded").params["terms"].startswith("a, a ×")
    additive = glm_analysis(dead, factor_a=treat, factor_b=dose, trials=[20.0] * 18, interactions="no")
    dose_pair = next(c for c in additive.parameters["comparisons"] if c["factor"] == "B")
    assert dose_pair["p"] < 1e-10 and dose_pair["se"] is not None


def test_ordinary_proportions_and_far_covariates_stay_finite() -> None:
    """Год как ковариата далеко от нуля даёт большую SE константы — это не бесконечная оценка."""
    from core.stats.glm import glm_analysis

    rng = np.random.default_rng(4)
    year = np.repeat(np.arange(2000, 2020), 3).astype(float)
    dead = rng.binomial(20, 1 / (1 + np.exp(-0.2 * (year - 2010)))).astype(float)
    result = glm_analysis(dead.tolist(), trials=[20.0] * 60, covariate=year.tolist())
    assert "estimate_unbounded" not in [w.code for w in result.warnings]
    assert result.parameters["parameter_tests"][0]["se"] > 20


def test_a_curve_parameter_the_data_do_not_determine_has_no_interval() -> None:
    """Экспонента на данных без изгиба: ДИ показателя был ±3·10⁹ без единого слова."""
    columns = {"value": "y", "x": "x", "block": "b"}
    result = _run("nonlinear_in_blocks", columns, "factorial", "normal")
    assert "nonlinear_undetermined" in [w["code"] for w in result["warnings"]]
    row = next(r for r in result["parameters"]["parameter_tests"] if r["term"] == "gamma")
    assert row["se"] is None and row["ci_upper"] is None and row["estimate"] is not None


def test_h2_cullis_outside_its_range_is_not_shown() -> None:
    """REML на границе (σ²ge < 0, пропуски): H² = 1.37 на компьютере и −24.5 в браузере."""
    columns = {"value": "y", "factor_a": "A", "factor_b": "B", "block": "b"}
    result = _run("heritability", columns, "factorial", "missing")
    assert "reml_not_converged" in [w["code"] for w in result["warnings"]] and result["statistics"]["h2_cullis"] is None


def test_a_group_without_events_is_judged_by_the_log_rank_test() -> None:
    """У одной группы ни одного события: робастный Вальд давал χ² = 2540, а автопилот падал с KeyError «p_adjusted»."""
    roles = {"value": "tm", "event": "ev", "group": "A"}
    cox = _run("cox_regression", {**roles, "unit": "wp"}, "factorial", "no_events")
    assert "cox_infinite" in [w["code"] for w in cox["warnings"]]
    assert cox["p_value"] is None and cox["parameters"]["term_tests"][0]["chi2"] is None
    report = run(_table("factorial", "no_events"), "survival", roles, {"event_value": "1"})
    codes = {c["code"]: c["params"] for c in report["conclusions"]}
    assert "sv_differ_logrank" in codes and codes["sv_pairs"]["total"] == 3 and codes["sv_pairs"]["significant"] > 0


def test_binned_residuals_do_not_depend_on_the_last_digit_of_equal_shares() -> None:
    y, m = np.arange(12.0) % 5, np.full(12, 10.0)
    p = np.full(12, 0.3)
    noise = p * (1 + np.array([1, -1] * 6) * 2e-16)
    assert binned_residuals(y, m, p)["bins"] == [pytest.approx(b) for b in binned_residuals(y, m, noise)["bins"]]


@pytest.mark.parametrize("model", ["poisson", "negbin", "zip"])
def test_newton_steps_are_not_taken_next_to_a_group_of_zeros(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """В браузере шаг Ньютона с почти вырожденным гессианом давал NaN или «Singular matrix», и модель отказывала."""
    import statsmodels.api as sm

    from core.stats.counts import count_regression

    counts, group = [0] * 6 + [1, 0, 2, 0, 7, 3, 9, 0, 14, 2, 5, 21], [g for g in "zab" for _ in range(6)]
    expected = count_regression(counts, factor_a=group, model=model).to_dict()["parameters"]["comparisons"]
    fit = sm.Poisson.fit

    def fragile(self: sm.Poisson, *args: object, **kwargs: object) -> object:
        if np.linalg.cond(self.hessian(np.asarray(kwargs["start_params"]))) > 1e9:
            raise np.linalg.LinAlgError("Singular matrix")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(sm.Poisson, "fit", fragile)
    result = count_regression(counts, factor_a=group, model=model).to_dict()
    assert result["parameters"]["comparisons"] == expected
