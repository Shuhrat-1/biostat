"""Путевой анализ (core/stats/path_analysis.py): МНК на стандартизованных колонках — statsmodels,
тождества разложения, расчёт по средним сортов, коллинеарность и отказы."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from core.runner import run_method
from core.stats.path_analysis import path_analysis
from core.stats.plotsummary import summary_plots
from core.validation.parser import parse_file
from tests.book_ch12_data import TRITICUM

NAMES = ["длина", "твёрдость", "влажность"]


def _table(df: pd.DataFrame):
    return parse_file(df.to_csv(index=False, sep=";").encode())


@pytest.fixture(scope="module")
def seeds() -> pd.DataFrame:
    return pd.DataFrame([row[1:] for row in TRITICUM], columns=["масса", "длина", "диаметр", "влажность", "твёрдость"])


@pytest.fixture(scope="module")
def result(seeds) -> dict:
    return path_analysis(_table(seeds), "масса", variables=", ".join(NAMES)).to_dict()


def _codes(res: dict) -> list[str]:
    return [w["code"] for w in res["warnings"]]


def test_direct_effects_are_standardized_regression(seeds, result) -> None:
    z = (seeds - seeds.mean()) / seeds.std()
    fit = sm.OLS(z["масса"], sm.add_constant(z[NAMES])).fit()
    rows = result["parameters"]["effects"]
    ci = fit.conf_int()
    for r in rows:
        v = r["variable"]
        assert r["direct"] == pytest.approx(fit.params[v]) and r["p"] == pytest.approx(fit.pvalues[v])
        assert (r["ci_lower"], r["ci_upper"]) == pytest.approx(tuple(ci.loc[v]))
    st = result["statistics"]
    assert st["r_squared"] == pytest.approx(fit.rsquared) and st["F"] == pytest.approx(fit.fvalue)
    assert st["residual_effect"] == pytest.approx(np.sqrt(1 - fit.rsquared))
    assert result["p_value"] == pytest.approx(fit.f_pvalue)


def test_paths_add_up_to_the_correlation(seeds, result) -> None:
    par = result["parameters"]
    for i, r in enumerate(par["effects"]):
        assert sum(par["paths"][i]) == pytest.approx(seeds["масса"].corr(seeds[r["variable"]]))
        assert par["paths"][i][i] == pytest.approx(r["direct"])
        assert r["direct"] + r["indirect"] == pytest.approx(r["r"])
    assert par["paths"][0][1] == pytest.approx(seeds["длина"].corr(seeds["твёрдость"]) * par["effects"][1]["direct"])


def test_same_tests_as_multiple_regression(seeds, result) -> None:
    res = run_method(_table(seeds), "multiple_regression", {"y": "масса"}, {"variables": ", ".join(NAMES)},
                     module="core.stats.multiple_regression", kind="multi").to_dict()
    p = {r["term"]: r["p"] for r in res["parameters"]["parameter_tests"]}
    assert {r["variable"]: r["p"] for r in result["parameters"]["effects"]} == pytest.approx({n: p[n] for n in NAMES})


def test_collinear_traits_are_named(seeds) -> None:
    """Длина и диаметр семян почти повторяют друг друга (VIF ≈ 538, Welham, стр. 363)."""
    res = path_analysis(_table(seeds), "масса").to_dict()
    assert res["parameters"]["variables"] == ["длина", "диаметр", "влажность", "твёрдость"]
    warning = next(w for w in res["warnings"] if w["code"] == "path_collinear_severe")
    assert "длина" in warning["params"]["names"] and "диаметр" in warning["params"]["names"]
    assert "твёрдость" not in warning["params"]["names"]


def test_replicated_genotypes_are_averaged() -> None:
    rng = np.random.default_rng(5)
    g = np.repeat([f"G{i:02d}" for i in range(12)], 3)
    base = np.repeat(rng.normal(size=(12, 3)), 3, axis=0) + rng.normal(0, 0.4, (36, 3))
    df = pd.DataFrame({"сорт": g, "урожай": base[:, 0] + base[:, 1], "x1": base[:, 1], "x2": base[:, 2]}).round(4)
    res = path_analysis(_table(df), "урожай", "сорт").to_dict()
    means = df.groupby("сорт").mean()
    assert res["n"] == 12 and "path_means" in _codes(res) and res["parameters"]["averaged"]
    assert [r["r"] for r in res["parameters"]["effects"]] == pytest.approx([means["урожай"].corr(means[v]) for v in ("x1", "x2")])
    assert "path_means" not in _codes(path_analysis(_table(df), "урожай").to_dict())


def test_suppression_is_reported() -> None:
    rng = np.random.default_rng(2)
    a = rng.normal(size=80)
    b = 0.9 * a + rng.normal(0, 0.45, 80)
    df = pd.DataFrame({"y": 2 * a - b + rng.normal(0, 0.3, 80), "a": a, "b": b}).round(5)
    res = path_analysis(_table(df), "y").to_dict()
    row = res["parameters"]["effects"][1]
    assert row["r"] > 0 > row["direct"]
    assert next(w for w in res["warnings"] if w["code"] == "path_suppression")["params"]["names"] == "b"


@pytest.mark.parametrize(("change", "code"), [
    ("one", "path_few_variables"), ("few", "path_few_rows"), ("flat", "path_constant"), ("copy", "perfect_collinearity")])
def test_refusals(seeds, change: str, code: str) -> None:
    df, variables = seeds.copy(), ", ".join(NAMES)
    if change == "one":
        variables = "длина"
    elif change == "few":
        df = df.head(5)
    elif change == "flat":
        df["влажность"] = 11.5
    else:
        df["влажность"] = 2 * df["длина"]
    res = path_analysis(_table(df), "масса", variables=variables).to_dict()
    assert code in _codes(res) and "effects" not in res["parameters"]


def test_response_cannot_be_a_cause(seeds) -> None:
    with pytest.raises(ValueError, match="Отклик"):
        path_analysis(_table(seeds), "масса", variables="масса, длина, влажность")


def test_runner_and_plots(seeds, result) -> None:
    res = run_method(_table(seeds), "path_analysis", {"y": "масса"}, {"variables": ", ".join(NAMES)},
                     module="core.stats.path_analysis", kind="path").to_dict()
    assert res["parameters"]["effects"] == result["parameters"]["effects"]
    plots = summary_plots("path_analysis", res)
    assert plots["path"]["direct"] == [r["direct"] for r in res["parameters"]["effects"]]
    assert [i["label"] for i in plots["coefficients"]["items"]] == NAMES
