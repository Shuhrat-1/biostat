"""Метаморфные проверки: смена единиц отклика или x и порядок строк не меняют F, P и R².

Ковариата в КОЕ/мл (1e9) или в молях (1e-9) рядом со свободным членом теряла ранг: регрессия по
группам давала R²adj = −0.01 вместо 0.73, полином по «году» — R² = 0.84 вместо 0.96, ANCOVA и
регрессия в блоках — неверные t. Предупреждений не было.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from core.runner import run_method
from core.stats.frequency import frequency_table
from core.stats.hypothesis import wilcoxon
from core.stats.nonlinear import nonlinear_regression
from core.stats.reml import reml_fit
from core.stats.scott_knott import scott_knott
from tests.bridge_runner import CASES, errors, run, table
from tests.test_tobit import _table

_FREE = re.compile(r"^(p|p_.*|.*_p|F|F_.*|t|chi2|r_squared|adj_r_squared|W|z)$")
_Y = {"ylin", "ycurve", "y"}
_BY_X = ["simple_linear_regression", "polynomial_regression", "nonlinear_regression", "multiple_regression",
         "regression_with_groups", "blocked_regression", "ancova", "curve_in_blocks", "nonlinear_in_blocks",
         "partial_correlation", "censored_regression", "cox_regression", "serial_regression",
         "glm_analysis", "beta_regression", "ordinal_regression"]


def _free_numbers(node: object, path: str = "") -> dict[str, float]:
    """Безразмерные числа результата: F, t, P, R² — из статистик и таблиц."""
    out: dict[str, float] = {}
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else []
    for key, value in items:
        if key == "plots":
            continue
        if isinstance(value, float) and _FREE.match(str(key)) and math.isfinite(value):
            out[f"{path}.{key}"] = value
        elif isinstance(value, (dict, list)):
            out |= _free_numbers(value, f"{path}.{key}")
    return out


def _same(base: dict, res: dict) -> None:
    first, second = _free_numbers([base["statistics"], base["parameters"]]), _free_numbers([res["statistics"], res["parameters"]])
    assert first and second == pytest.approx(first, rel=1e-4, abs=1e-7)
    assert {w["code"] for w in res["warnings"]} == {w["code"] for w in base["warnings"]}


@pytest.mark.parametrize("factor", [1e9, 1e-9])
@pytest.mark.parametrize("method", _BY_X)
def test_units_of_x_do_not_matter(method: str, factor: float) -> None:
    cols = table(method)
    _same(run(method, cols), run(method, {**cols, "x": [v * factor for v in cols["x"]]}))


@pytest.mark.parametrize("factor", [1e9, 1e-9])
@pytest.mark.parametrize("method", [m for m in _BY_X if _Y & set(CASES[m][1].values()) and m not in (
    "censored_regression", "partial_correlation")] + ["mixed_model", "mean_comparisons", "wilcoxon", "gge_biplot"])
def test_units_of_the_response_do_not_matter(method: str, factor: float) -> None:
    cols = table(method)
    _same(run(method, cols), run(method, {k: [x * factor for x in v] if k in _Y | {"pre", "post"} else v for k, v in cols.items()}))


@pytest.mark.parametrize("degree", [1, 2, 4, 6])
def test_polynomial_over_calendar_years(degree: int) -> None:
    """x = 2000.5–2010: F, R², предсказания — как у x − 2000; коэффициенты при степенях «года» точные."""
    cols = table("polynomial_regression")
    base = run("polynomial_regression", cols, kwargs={"degree": degree, "x_predict": "5"})
    res = run("polynomial_regression", {**cols, "x": [v + 2000 for v in cols["x"]]}, kwargs={"degree": degree, "x_predict": "2005"})
    for key in ("F_model", "p_model", "r_squared", "ms_resid"):
        assert res["statistics"][key] == pytest.approx(base["statistics"][key], rel=1e-8)
    one, two = (r["parameters"]["predictions"][0] for r in (base, res))
    assert [two["fitted"], two["se_mean"]] == pytest.approx([one["fitted"], one["se_mean"]], rel=1e-7)
    top = [r["parameters"]["raw_parameters"][-1] for r in (base, res)]
    assert [top[1]["estimate"], top[1]["se"]] == pytest.approx([top[0]["estimate"], top[0]["se"]], rel=1e-7)


@pytest.mark.parametrize("basis", ["raw", "centred", "orthogonal"])
def test_polynomial_matches_a_direct_fit_when_it_is_well_conditioned(basis: str) -> None:
    """Пересчёт из ортогонального базиса = прямой МНК по степеням; VIF — по корреляционной матрице."""
    cols = table("polynomial_regression")
    x, y = np.array(cols["x"], float), np.array(cols["ycurve"], float)
    res = run("polynomial_regression", cols, kwargs={"degree": 3, "basis": basis})
    v = x - x.mean() if basis == "centred" else x
    design = np.vander(v, 4, increasing=True)
    if basis != "orthogonal":
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        s2 = float(((y - design @ beta) ** 2).sum() / (len(y) - 4))
        rows = res["parameters"]["parameter_tests"]
        assert [r["estimate"] for r in rows] == pytest.approx(beta, rel=1e-8)
        assert [r["se"] for r in rows] == pytest.approx(np.sqrt(s2 * np.diag(np.linalg.inv(design.T @ design))), rel=1e-6)
    vif = np.diag(np.linalg.inv(np.corrcoef(design[:, 1:], rowvar=False))) if basis != "orthogonal" else np.ones(3)
    assert [r["vif"] for r in res["parameters"]["vif"]] == pytest.approx(vif, rel=1e-6)


def test_a_curve_far_from_zero_gets_advice() -> None:
    """β экспоненты относится к x = 0: при x = «год» — совет отсчитывать x от начала опыта."""
    x = np.linspace(2001, 2010, 30)
    y = 5 + 10 * np.exp(-0.4 * (x - 2001)) + np.random.default_rng(1).normal(0, 0.1, 30)
    codes = {w.code for w in nonlinear_regression(x.tolist(), y.tolist(), model="exponential").warnings}
    near = {w.code for w in nonlinear_regression((x - 2001).tolist(), y.tolist(), model="exponential").warnings}
    assert "nonlinear_far_origin" in codes and "nonlinear_far_origin" not in near


def test_equal_differences_share_a_rank() -> None:
    """20.3 − 19.1 и 5.7 − 4.5 — одинаковые 1.2, хотя в двоичных числах отличаются последним знаком."""
    after, before = [20.3, 5.7, 3.0, 8.1], [19.1, 4.5, 5.5, 8.0]
    assert 20.3 - 19.1 != 5.7 - 4.5
    res = wilcoxon(after, before)
    assert (res.statistics["r_plus"], res.statistics["r_minus"]) == (1 + 2.5 + 2.5, 4.0)


def test_small_responses_do_not_stop_reml_at_the_start() -> None:
    """Порог сходимости был абсолютным: при y ~ 1e-9 первая же точка считалась ответом."""
    rng = np.random.default_rng(3)
    z = np.kron(np.eye(8), np.ones((4, 1)))[: 29]
    y, x, vs = z @ rng.normal(size=8) * 2 + rng.normal(size=29), np.ones((29, 1)), [z @ z.T, np.eye(29)]
    assert reml_fit(y * 1e-9, x, vs)["theta"] * 1e18 == pytest.approx(reml_fit(y, x, vs)["theta"], rel=1e-6)


def test_scott_knott_and_classes_in_small_units() -> None:
    means, n = np.array([10.0, 10.2, 14.0, 14.1, 14.3]), np.full(5, 4)
    one, two = (scott_knott(list("abcde"), means * f, n, 0.2 * f * f, 15, 0.05)["letters"] for f in (1, 1e-9))
    assert one == two and len(set(one.values())) == 2
    values = np.random.default_rng(2).uniform(1, 9, 60).round(3)
    counts = [[r["f"] for r in frequency_table((values * f).tolist()).parameters["table"]] for f in (1, 1e-9)]
    assert counts[0] == counts[1] and len(counts[0]) > 5


@pytest.mark.parametrize(("x_factor", "y_factor"), [(1e9, 1.0), (1e-9, 1.0), (1.0, 1e-9)])
def test_response_surface_in_other_units(x_factor: float, y_factor: float) -> None:
    """Доза в КОЕ/мл: F поверхности был −670 вместо 164."""
    cols, kwargs = table("response_surface"), {"variables": "x, x2", "error_df": 30}
    base = run("response_surface", cols, kwargs=kwargs | {"error_ms": 1.0})
    res = run("response_surface", {**cols, "x": [v * x_factor for v in cols["x"]], "ylin": [v * y_factor for v in cols["ylin"]]},
              kwargs=kwargs | {"error_ms": y_factor ** 2})
    _same(base, res)


def test_discriminant_functions_do_not_depend_on_units() -> None:
    """Отклик в 1e9 раз крупнее соседнего: раньше — ложный отказ «матрица вырождена»."""
    rng = np.random.default_rng(4)
    group = np.resize(["a", "b", "c"], 60)
    v = [(rng.normal(size=60) + (group == "b") * j).tolist() for j in range(3)]
    res = [run_method(_table({"g": group.tolist(), "p": v[0], "q": [x * f + s for x in v[1]], "r": v[2]}), "discriminant_analysis",
                      {"group": "g"}, {}, module="core.stats.lda", kind="batch").to_dict() for f, s in ((1, 0), (1e9, 0), (1, 1e6))]
    assert not any(errors(r) for r in res)
    for other in res[1:]:
        assert [f["eigenvalue"] for f in other["parameters"]["functions"]] == pytest.approx(
            [f["eigenvalue"] for f in res[0]["parameters"]["functions"]], rel=1e-6)
        assert other["parameters"]["loo_correct"] == res[0]["parameters"]["loo_correct"]
