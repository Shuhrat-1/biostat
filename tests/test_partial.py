"""Частная корреляция: эталоны (регрессия, формула по трём r, Спирмен по рангам), группы, отказы, сообщения, карта."""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.formula.api as smf
from scipy import stats

from core.runner import run_method
from core.stats.partial import adjusted_r, partial_correlation, r_test
from core.stats.plotsummary import summary_plots
from core.validation.recognize import recognize
from tests.partial_example import worm_columns
from tests.test_tobit import _table

WORMS = {"x": "черви", "y": "урожай"}


def _sites(seed: int, k: int = 4, m: int = 10, inside: float = -0.8) -> dict[str, list]:
    """k участков по m точек: внутри участка наклон inside, между участками x и y растут вместе."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(k), m)
    u = rng.normal(0, 1, k * m)
    x, z = 10 + 4 * g + u, rng.normal(5, 1, k * m)
    y = 20 + 5 * g + inside * u + 0.4 * z + rng.normal(0, 0.6, k * m)
    return {"x": x.round(3), "y": y.round(3), "z": z.round(3), "g": [f"уч{i + 1}" for i in g]}


def _codes(res) -> set[str]:
    return {w.code for w in res.warnings}


def test_first_order_formula() -> None:
    d = {k: np.array(v, dtype=float) for k, v in worm_columns().items()}
    r = np.corrcoef([d["черви"], d["урожай"], d["органика"]])
    want = (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    res = partial_correlation(_table(worm_columns()), **WORMS, covariates="органика")
    assert res.statistics["r_partial"] == pytest.approx(want, abs=1e-12)
    assert res.statistics["df"] == 33 and res.n == 36
    pearson = stats.pearsonr(d["черви"], d["урожай"])
    assert res.statistics["r_simple"] == pytest.approx(pearson.statistic) and res.statistics["p_simple"] == pytest.approx(pearson.pvalue)
    ci = pearson.confidence_interval()
    simple = res.parameters["comparison"][0]
    assert (simple["ci_lower"], simple["ci_upper"]) == pytest.approx((ci.low, ci.high))


@pytest.mark.parametrize("group,cov,formula", [(None, "z", "y ~ x + z"), ("g", "", "y ~ x + C(g)"), ("g", "z", "y ~ x + z + C(g)")])
def test_same_test_as_the_regression_coefficient(group, cov, formula) -> None:
    d = _sites(3)
    res = partial_correlation(_table(d), "x", "y", group, cov)
    fit = smf.ols(formula, d).fit()
    assert res.statistics["t"] == pytest.approx(fit.tvalues["x"]) and res.p_value == pytest.approx(fit.pvalues["x"], rel=1e-8)
    assert res.statistics["df"] == fit.df_resid
    assert res.statistics["r_partial"] == pytest.approx(fit.tvalues["x"] / np.sqrt(fit.tvalues["x"] ** 2 + fit.df_resid))


def test_spearman_is_partial_of_ranks() -> None:
    d = _sites(5)
    res = partial_correlation(_table(d), "x", "y", covariates="z", coefficient="spearman")
    ranks = {k: stats.rankdata(d[k]) for k in "xyz"}
    r = np.corrcoef([ranks["x"], ranks["y"], ranks["z"]])
    want = (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    assert res.statistics["r_partial"] == pytest.approx(want) and res.statistics["df"] == 37
    assert res.statistics["r_simple"] == pytest.approx(stats.spearmanr(d["x"], d["y"]).statistic)
    row = res.parameters["comparison"][1]
    assert np.arctanh(row["ci_upper"]) - np.arctanh(want) == pytest.approx(1.959964 * np.sqrt(1.06 / 36), rel=1e-6)


def test_ranks_ignore_monotone_scale() -> None:
    d = _sites(6)
    a = partial_correlation(_table(d), "x", "y", covariates="z", coefficient="spearman")
    b = partial_correlation(_table(d | {"x": np.exp(d["x"] / 5)}), "x", "y", covariates="z", coefficient="spearman")
    assert a.statistics == pytest.approx(b.statistics)


def test_example_vanishes_and_sites_flip() -> None:
    res = partial_correlation(_table(worm_columns()), **WORMS, covariates="органика")
    assert res.statistics["p_simple"] < 0.001 and res.p_value > 0.5 and "partial_vanishes" in _codes(res)
    flip = partial_correlation(_table(_sites(1)), "x", "y", "g")
    assert flip.statistics["r_simple"] > 0.8 and flip.statistics["r_partial"] < -0.5 and "partial_sign" in _codes(flip)


def test_revealed_by_a_control() -> None:
    rng = np.random.default_rng(2)
    z, u = rng.normal(0, 3, 40), rng.normal(0, 1, 40)
    d = {"x": u + z, "y": u - z * 0.1 + rng.normal(0, 0.3, 40), "z": z}
    res = partial_correlation(_table(d), "x", "y", covariates="z")
    assert "partial_revealed" in _codes(res) and res.p_value < 1e-6


def test_controls_table() -> None:
    d = _sites(4)
    rows = partial_correlation(_table(d), "x", "y", "g", "z").parameters["controls"]
    assert [r["control"] for r in rows] == ["z", "g"] and [r["df_used"] for r in rows] == [1, 3]
    assert rows[0]["link_y"] == pytest.approx(np.corrcoef(d["z"], d["y"])[0, 1])
    assert rows[1]["link_x"] == pytest.approx(np.sqrt(smf.ols("x ~ C(g)", d).fit().rsquared))
    assert rows[1]["r_alone"] == pytest.approx(partial_correlation(_table(d), "x", "y", "g").statistics["r_partial"])
    part = partial_correlation(_table(d), "x", "y", "g", "z").parameters
    assert part["explained"][1] == pytest.approx(smf.ols("y ~ z + C(g)", d).fit().rsquared)


def test_collinear_controls_count_once() -> None:
    d = _sites(4)
    d |= {"z2": d["z"] * 2 + 1, "flat": [3] * 40}
    one, two = (partial_correlation(_table(d), "x", "y", covariates=c).statistics for c in ("z", "z; z2; flat"))
    assert two["n_controlled"] == 1 and two["r_partial"] == pytest.approx(one["r_partial"]) and two["df"] == one["df"]


@pytest.mark.parametrize("extra,kw,code", [
    ({}, {}, "partial_no_controls"),
    ({"flat": [1] * 40}, {"covariates": "flat"}, "partial_flat_controls"),
    ({"y": [7] * 40}, {"covariates": "z"}, "partial_constant"),
    ({"g": [f"s{i}" for i in range(40)]}, {"group": "g"}, "partial_few"),
    ({"g": [f"s{i // 2}" for i in range(4)] + [""] * 36}, {"group": "g", "covariates": "z"}, "partial_few"),
])
def test_refusals(extra, kw, code) -> None:
    res = partial_correlation(_table(_sites(4) | extra), "x", "y", **kw)
    assert res.p_value is None and _codes(res) == {code}


def test_control_that_determines_y() -> None:
    d = _sites(4)
    res = partial_correlation(_table(d | {"z": d["y"] * 3 - 2}), "x", "y", covariates="z")
    assert _codes(res) == {"partial_determined"} and not res.statistics


def test_same_column_and_bad_coefficient() -> None:
    assert _codes(partial_correlation(_table(_sites(4)), "x", "x", covariates="z")) == {"partial_same"}
    with pytest.raises(ValueError):
        partial_correlation(_table(_sites(4)), "x", "y", covariates="z", coefficient="kendall")


def test_missing_rows_are_left_out() -> None:
    d = {k: [str(v) for v in col] for k, col in _sites(4).items()}
    d["z"][3], d["g"][7] = "", ""
    res = run_method(_table(d), "partial_correlation", {"x": "x", "y": "y", "group": "g"}, {"covariates": "z"},
                     module="core.stats.partial", kind="by_table")
    assert res.n == 38 and [w.params["n"] for w in res.warnings if w.code == "missing_dropped"] == [2]


def test_size_and_coverage() -> None:
    """x и y связаны только через z: ошибка I рода около 5%, ДИ накрывает ноль; простая r «находит» связь почти всегда."""
    rng, hits, simple, n = np.random.default_rng(11), 0, 0, 1500
    covered = 0
    for _ in range(n):
        z = rng.normal(0, 1, (25, 2))
        x, y = z.sum(axis=1) + rng.normal(0, 1, 25), z @ [1.0, 0.5] + rng.normal(0, 1, 25)
        t = r_test(*(adjusted_r(x, y, z)[0], 25, 2, "pearson", 0.05))
        hits, covered = hits + (t["p"] < 0.05), covered + (t["ci_lower"] < 0 < t["ci_upper"])
        simple += stats.pearsonr(x, y).pvalue < 0.05
    assert 0.035 < hits / n < 0.065 and 0.935 < covered / n < 0.965 and simple / n > 0.6


def test_map_hints_at_a_common_cause() -> None:
    fired = {f["id"]: f for f in recognize(_table(worm_columns()), WORMS)["fired"]}
    assert fired["A0.1"]["strength"] == "hint" and fired["A0.1"]["message"]["params"]["z"] == "органика"
    sites = _sites(2, inside=0.0)
    del sites["z"]
    hint = {f["id"]: f for f in recognize(_table(sites), {"x": "x", "y": "y"})["fired"]}["A0.1"]
    assert hint["message"]["params"]["z"] == "g"


def test_map_is_silent_when_the_link_stays_or_x_is_set() -> None:
    rng = np.random.default_rng(5)
    x, z = rng.normal(0, 1, 40), rng.normal(0, 1, 40)
    kept = {"x": x, "y": x + rng.normal(0, 0.5, 40), "z": z}
    assert "A0.1" not in {f["id"] for f in recognize(_table(kept), {"x": "x", "y": "y"})["fired"]}
    dose = np.repeat([0, 1, 2, 3], 10)  # дозы заданы опытом: z — следствие, а не общая причина
    z = dose + rng.normal(0, 0.2, 40)
    trial = {"x": dose, "y": z + rng.normal(0, 0.3, 40), "z": z}
    assert "A0.1" not in {f["id"] for f in recognize(_table(trial), {"x": "x", "y": "y"})["fired"]}


def test_plots() -> None:
    for kw, key in (({"covariates": "z"}, "z"), ({"group": "g"}, "groups")):
        res = partial_correlation(_table(_sites(4)), "x", "y", **kw).to_dict()
        plot = summary_plots("partial_correlation", res)["partial"]
        assert len(plot["x"]) == len(plot["ex"]) == len(plot[key]) == 40 and plot["r"] == pytest.approx(
            [res["statistics"]["r_simple"], res["statistics"]["r_partial"]])
