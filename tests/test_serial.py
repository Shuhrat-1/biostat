"""Регрессия с AR(1): плотный обобщённый МНК с явной матрицей, Дарбин–Уотсон, даты и пропуски, отказы, карта, графики."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from core.runner import run_method
from core.stats.plotsummary import summary_plots
from core.stats.serial import _imhof, gls, serial_regression, time_values
from core.validation.recognize import recognize
from tests.serial_example import yearly_columns
from tests.test_tobit import _codes, _table


def _run(columns: dict[str, list], value: str = "y", **kw) -> dict:
    return serial_regression(_table({k: [str(v) for v in c] for k, c in columns.items()}), value, **kw).to_dict()


def _notes(res: dict) -> set[str]:
    return set(_codes(res))


def _ar(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    e = np.zeros(n)
    e[0] = rng.normal()
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho ** 2) * rng.normal()
    return e


def _plots(gaps: bool = False, seed: int = 4) -> dict[str, list]:
    """Четыре ряда по 15 моментов, фактор на ряд и ковариата; gaps — пропущены несколько моментов."""
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {"t": [], "s": [], "g": [], "x": [], "y": []}
    for i in range(4):
        e, x = _ar(15, 0.6, rng), rng.normal(10, 2, 15)
        for t in range(15):
            if not (gaps and rng.random() < 0.2):
                row = (t + 1, f"ряд{i}", "АБ"[i % 2], round(x[t], 3), round(5 + 0.1 * t + (i % 2) + 0.3 * x[t] + e[t], 4))
                for k, v in zip(out, row):
                    out[k].append(v)
    return out


def _dense(y: np.ndarray, x: np.ndarray, t: np.ndarray, s: np.ndarray, rho: float) -> dict:
    """Обобщённый МНК по определению: corr = ρ^|tᵢ − tⱼ| внутри ряда, REML log L по полной матрице."""
    r = np.where(s[:, None] == s[None, :], float(rho) ** np.abs(t[:, None] - t[None, :]), 0.0)
    w, (n, p) = np.linalg.inv(r), x.shape
    info = x.T @ w @ x
    beta = np.linalg.solve(info, x.T @ w @ y)
    e = y - x @ beta
    s2 = float(e @ w @ e) / (n - p)
    logl = -0.5 * ((n - p) * np.log(2 * np.pi * s2) + (n - p) + np.linalg.slogdet(r)[1] + np.linalg.slogdet(info)[1])
    return {"beta": beta, "se": np.sqrt(np.diag(s2 * np.linalg.inv(info))), "loglik": logl, "sigma": np.sqrt(s2)}


@pytest.mark.parametrize("gaps", [False, True])
def test_estimates_match_the_dense_definition(gaps: bool) -> None:
    d = _plots(gaps)
    res = _run(d, time="t", group="g", unit="s", covariates="x")
    par, st = res["parameters"], res["statistics"]
    f = pd.DataFrame(d)
    x = np.column_stack([np.ones(len(f)), f["g"] == "Б", f["t"], f["x"]]).astype(float)
    args = f["y"].to_numpy(), x, f["t"].to_numpy(), f["s"].to_numpy()
    ref = _dense(*args, st["autocorrelation"])
    rows = par["coefficients_table"]
    assert [r["term"] for r in rows] == ["intercept", "Б − А", "t", "x"]
    assert [r["estimate"] for r in rows] == pytest.approx(ref["beta"]) and [r["se"] for r in rows] == pytest.approx(ref["se"])
    assert (st["loglik"], st["sigma"]) == pytest.approx((ref["loglik"], ref["sigma"]))
    assert all(_dense(*args, st["autocorrelation"] + h)["loglik"] < ref["loglik"] for h in (-0.01, 0.01))
    auto = par["autocorrelation"]
    drop = stats.chi2.ppf(0.95, 1) / 2
    for end in ("ci_lower", "ci_upper"):
        assert ref["loglik"] - _dense(*args, auto[end])["loglik"] == pytest.approx(drop, abs=1e-6)
    assert auto["chi2"] == pytest.approx(2 * (ref["loglik"] - _dense(*args, 0.0)["loglik"]))


def test_ordinary_columns_are_ordinary_regression() -> None:
    d = yearly_columns()
    res = _run(d, "урожай", time="год")
    y, x = np.array(d["урожай"], float), np.array(d["год"], float)
    ref = sm.OLS(y, sm.add_constant(x)).fit()
    rows = res["parameters"]["coefficients_table"]
    assert [r["ols_se"] for r in rows] == pytest.approx(ref.bse) and [r["ols_p"] for r in rows] == pytest.approx(ref.pvalues)
    e = ref.resid
    assert res["statistics"]["durbin_watson"] == pytest.approx(np.sum(np.diff(e) ** 2) / np.sum(e ** 2))


def test_example_shows_a_false_trend_of_ordinary_regression() -> None:
    res = _run(yearly_columns(), "урожай", time="год")
    slope = res["parameters"]["coefficients_table"][1]
    assert slope["ols_p"] < 0.05 < slope["p"] and slope["se"] > 1.5 * slope["ols_se"]
    assert _notes(res) == {"serial_effective"}


def test_durbin_watson_p_matches_simulation_and_the_symmetric_case() -> None:
    d = yearly_columns(3)
    auto = _run(d, "урожай", time="год")["parameters"]["autocorrelation"]
    n, x = 40, sm.add_constant(np.arange(40.0))
    q, _ = np.linalg.qr(x)
    e = np.random.default_rng(1).normal(size=(200_000, n))
    e -= (e @ q) @ q.T
    dw = np.sum(np.diff(e, axis=1) ** 2, axis=1) / np.sum(e ** 2, axis=1)
    low = np.mean(dw < auto["dw"])
    assert auto["dw_exact"] and auto["dw_p"] == pytest.approx(2 * min(low, 1 - low), abs=0.004)
    assert _imhof(np.array([1.0, -1.0])) == pytest.approx(0.5)
    assert _imhof(np.array([1.0, 1.0, -2.0])) == pytest.approx(  # (χ²₂ / 2) / χ²₁ < 1 — распределение F(2, 1)
        stats.f.cdf(1, 2, 1), abs=1e-7)


def test_ljung_box_on_whitened_residuals() -> None:
    res = _run(yearly_columns(), "урожай", time="год")
    box, acf = res["parameters"]["ljung_box"], res["parameters"]["acf"]
    n, r = res["n"], np.array(acf["after"])
    assert box["q"] == pytest.approx(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, len(r) + 1))))
    e = np.random.default_rng(0).normal(size=30)
    from core.stats.serial import _ljung_box
    ref = acorr_ljungbox(e - e.mean(), lags=[7], model_df=1)
    assert (_ljung_box(e, 7)["q"], _ljung_box(e, 7)["p"]) == pytest.approx((ref["lb_stat"].iloc[0], ref["lb_pvalue"].iloc[0]))


def test_units_of_time() -> None:
    assert time_values(["2020-05-01", "2021-05-01"], ".")[1] == "year"
    months, unit, fmt = time_values(["01.12.2020", "01.01.2021", "01.02.2021"], ".")
    assert (unit, fmt) == ("month", "%d.%m.%Y") and np.diff(months).tolist() == [1, 1]
    days, unit, _ = time_values(["2024-02-28", "2024-02-29", "", "2024-03-01"], ".")
    assert unit == "day" and np.diff(days[[0, 1, 3]]).tolist() == [1, 1] and np.isnan(days[2])
    assert time_values(["1", "2,5"], ",")[0].tolist() == [1, 2.5]
    with pytest.raises(ValueError, match="числом или датой"):
        time_values(["весна", "лето"], ".")


def test_dates_count_from_the_first_one_and_far_numbers_do_not_look_dependent() -> None:
    d = _plots()
    days = [f"2024-0{3 + t // 31}-{t % 31 + 1:02d}" for t in d["t"]]
    kw = {"group": "g", "unit": "s", "covariates": "x"}
    a, b = _run(d | {"t": days}, time="t", **kw), _run(d | {"t": [45_000 + t for t in d["t"]]}, time="t", **kw)
    want = _run(d, time="t", **kw)["parameters"]["coefficients_table"]
    for res in (a, b):
        rows = res["parameters"]["coefficients_table"]
        assert [r["se"] for r in rows[1:]] == pytest.approx([r["se"] for r in want[1:]], rel=1e-6)
    assert a["parameters"]["fitted_table"][0]["time"] == "2024-03-02"
    points = summary_plots("serial_regression", a)["serial"]["series"][0]["points"]
    assert points[1][0] - points[0][0] == 1 and points[0][0] == pd.Timestamp("2024-03-02").toordinal()
    monthly = _run({"t": [f"01.{m:02d}.{y}" for y in (2022, 2023) for m in range(1, 13)], "y": [i % 7 for i in range(24)]}, time="t")
    assert monthly["parameters"]["fitted_table"][11]["time"] == "2022-12" and monthly["parameters"]["time_origin"] == 12 * 2022 + 1


def test_order_of_rows_does_not_matter_when_time_is_assigned() -> None:
    d = yearly_columns()
    order = np.random.default_rng(2).permutation(40)
    mixed = {k: [v[i] for i in order] for k, v in d.items()}
    a, b = _run(d, "урожай", time="год"), _run(mixed, "урожай", time="год")
    assert a["p_value"] == pytest.approx(b["p_value"]) and a["statistics"]["autocorrelation"] == pytest.approx(b["statistics"]["autocorrelation"])
    rows = _run(d, "урожай")  # без колонки времени: порядок строк, модель без тренда
    assert "serial_row_order" in _notes(rows) and rows["parameters"]["trend"] == "none" and rows["p_value"] is None


def test_missing_moments_count_as_longer_gaps() -> None:
    d = yearly_columns()
    keep = [i for i in range(40) if i not in (5, 6, 20)]
    res = _run({k: [v[i] for i in keep] for k, v in d.items()}, "урожай", time="год")
    assert res["parameters"]["regular"] and "ljung_box" not in res["parameters"] and "serial_uneven" not in _notes(res)
    uneven = _run({"t": np.cumsum(np.random.default_rng(1).uniform(1, 2, 40)).round(3), "y": d["урожай"]}, time="t")
    assert not uneven["parameters"]["regular"] and "serial_uneven" in _notes(uneven) and uneven["statistics"]["autocorrelation"] >= 0


def test_strongly_negative_rho() -> None:
    e = _ar(60, -0.7, np.random.default_rng(5)).round(4)
    res = _run({"t": range(60), "y": e}, time="t")
    auto = res["parameters"]["autocorrelation"]
    assert -0.95 < auto["ci_lower"] < auto["rho"] < auto["ci_upper"] < -0.3 and auto["dw"] > 2.5
    assert "serial_effective" not in _notes(res)


@pytest.mark.parametrize(("columns", "kw", "code"), [
    ({"t": [1, 1, 2, 2, 3, 3, 4, 4], "y": [1, 2, 3, 1, 2, 3, 4, 1]}, {"time": "t"}, "serial_same_time"),
    ({"t": range(6), "y": [1, 3, 2, 5, 4, 4]}, {"time": "t"}, "serial_too_short"),
    ({"t": range(20), "y": range(20)}, {"time": "t"}, "serial_no_error"),
    ({"t": range(20), "x": range(20), "y": [i % 7 for i in range(20)]}, {"time": "t", "covariates": "x"}, "perfect_collinearity"),
    ({"t": range(20), "s": [f"s{i}" for i in range(20)], "y": [i % 7 for i in range(20)]}, {"time": "t", "unit": "s"}, "serial_no_pairs"),
])
def test_refusals(columns: dict, kw: dict, code: str) -> None:
    res = _run(columns, **kw)
    assert _notes(res) >= {code} and "coefficients_table" not in res["parameters"]


def test_notes() -> None:
    rng = np.random.default_rng(8)
    walk = _run({"t": range(60), "y": np.cumsum(rng.normal(size=60)).round(4)}, time="t")
    assert "serial_near_one" in _notes(walk)
    white = _run({"t": range(12), "y": rng.normal(size=12).round(4)}, time="t")
    assert {"serial_short", "serial_not_found"} <= _notes(white)
    season = np.tile([3, 1, -2, -3, 0, 1], 10) + rng.normal(size=60)
    assert "serial_left" in _notes(_run({"t": range(60), "y": season.round(4)}, time="t"))


def test_false_positives_without_and_with_rho() -> None:
    """40 лет, ρ = 0.6, тренда нет: обычная регрессия находит его в каждом третьем ряду, AR(1) — примерно в каждом десятом."""
    from core.stats.serial import Series, fit_ar1

    rng, n, hits = np.random.default_rng(7), 40, np.zeros(2)
    x, gap = sm.add_constant(np.arange(40.0)), np.array([np.nan] + [1.0] * 39)
    for _ in range(300):
        d = Series(_ar(n, 0.6, rng), x, gap, ["t"], [("t", [1])], True)
        for k, fit in enumerate((gls(d, 0.0), fit_ar1(d))):
            hits[k] += 2 * stats.t.sf(abs(fit["beta"][1]) / np.sqrt(fit["cov"][1, 1]), n - 2) < 0.05
    ordinary, serial = hits / 300
    assert 0.24 < ordinary < 0.42 and 0.03 < serial < 0.16


def test_map_leads_from_regression_to_the_method_and_names_the_time_column() -> None:
    table = _table(yearly_columns())
    got = recognize(table, {"x": "год", "y": "урожай"}, method="simple_linear_regression")
    fired = {f["id"]: f for f in got["fired"]}
    assert fired["DIAG.2"]["message"]["params"]["t"] == "год"


def test_plots_and_runner() -> None:
    table = _table({k: [str(v) for v in c] for k, c in _plots().items()})
    columns = {"value": "y", "time": "t", "group": "g", "unit": "s"}
    res = run_method(table, "serial_regression", columns, {"covariates": "x"}, module="core.stats.serial", kind="by_table")
    plots = summary_plots("serial_regression", res.to_dict())
    serial = plots["serial"]
    assert [s["name"] for s in serial["series"]] == ["ряд0", "ряд1", "ряд2", "ряд3"] and len(serial["series"][0]["points"]) == 15
    assert len(serial["acf"]["before"]) == len(serial["acf"]["after"]) == len(serial["acf"]["lags"])


def test_missing_cells_drop_the_row() -> None:
    d = _plots()
    d["x"][3], d["g"][7], d["t"][9] = "", "", ""
    assert _run(d, time="t", group="g", unit="s", covariates="x")["n"] == 57
