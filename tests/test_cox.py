"""Регрессия Кокса (core/stats/cox.py): опубликованный пример, statsmodels, связки, страты, кластеры, отказы."""

import numpy as np
import pytest
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

from core.runner import run_method
from core.stats.cox import cox_regression, fit_model, score_residuals
from core.stats.cox import Design
from core.stats.plotsummary import summary_plots
from core.validation.parser import parse_file
from core.validation.recognize import recognize
from tests.cox_data import beetle_columns
from tests.survival_data import aml_columns, gehan_columns

BEETLES = {"value": "дни", "event": "погиб", "group": "обработка"}


def _table(columns: dict[str, list]):
    rows = zip(*[[str(v) for v in col] for col in columns.values()])
    return parse_file(("\n".join(";".join(r) for r in [columns, *rows]) + "\n").encode())


def _beetles(**kw) -> dict:
    return cox_regression(_table(beetle_columns()), **BEETLES, covariates="масса", **kw).to_dict()


def _codes(res: dict) -> list[str]:
    return [w["code"] for w in res["warnings"]]


def _arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c = beetle_columns()
    g = np.array(c["обработка"])
    x = np.column_stack([g == "препарат А", g == "препарат Б", c["масса"]]).astype(float)
    return np.array(c["дни"], float), np.array(c["погиб"]), x, np.array(c["чашка"])


def test_published_leukemia_hazard_ratio() -> None:
    """coxph(Surv(time, cens) ~ treat, gehan): β = 1.572, SE = 0.412, HR = 4.82, LR = 16.35, C = 0.69."""
    res = cox_regression(_table(gehan_columns()), "недели", "событие", "группа").to_dict()
    row, st = res["parameters"]["hazard_ratios"][0], res["statistics"]
    assert row["term"] == "плацебо / 6-MP"
    assert (row["coef"], row["se"], row["hr"]) == pytest.approx((1.572, 0.412, 4.817), abs=5e-4)
    assert (row["ci_lower"], row["ci_upper"]) == pytest.approx((2.147, 10.81), abs=5e-3)
    assert (st["chi2"], st["concordance"]) == pytest.approx((16.35, 0.690), abs=5e-3)


@pytest.mark.parametrize("strata", [False, True])
def test_estimates_match_statsmodels(strata: bool) -> None:
    time, event, x, _ = _arrays()
    columns = beetle_columns() | {"ряд": [f"r{i % 4}" for i in range(len(time))]}
    ref = PHReg(time, x, status=event, ties="efron", strata=np.array(columns["ряд"]) if strata else None).fit()
    res = cox_regression(_table(columns), **BEETLES, block="ряд" if strata else None, covariates="масса").to_dict()
    rows = res["parameters"]["hazard_ratios"]
    assert [r["coef"] for r in rows] == pytest.approx(list(ref.params), rel=1e-7)
    assert [r["se"] for r in rows] == pytest.approx(list(ref.bse), rel=1e-7)
    assert [r["p"] for r in rows] == pytest.approx(list(ref.pvalues), rel=1e-6)
    assert res["statistics"]["loglik"] == pytest.approx(ref.llf, rel=1e-9)


def test_robust_errors_match_statsmodels_without_ties() -> None:
    """Со связками statsmodels берёт остатки Бреслоу, поэтому сравнение — на разных временах."""
    time, event, x, dish = _arrays()
    time = time + np.random.default_rng(1).permutation(len(time)) * 1e-3
    codes = np.unique(dish, return_inverse=True)[1]
    ref = PHReg(time, x, status=event).fit(groups=codes)
    columns = beetle_columns() | {"дни": time.round(4).tolist()}
    res = cox_regression(_table(columns), **BEETLES, unit="чашка", covariates="масса").to_dict()
    assert [r["se"] for r in res["parameters"]["hazard_ratios"]] == pytest.approx(list(ref.bse), rel=1e-6)


def _design() -> Design:
    time, event, x, dish = _arrays()
    scale = x.std(axis=0)
    names = ["А", "Б", "масса"]
    return Design((x - x.mean(axis=0)) / scale, time, event, np.array([d[-1] in "01234" for d in dish]).astype(str), scale,
                  names, [(n, [i]) for i, n in enumerate(names)])


def test_score_residuals_with_ties_are_weight_derivatives() -> None:
    """Сумма остатков — ноль; удвоение строки сдвигает оценку в сторону I⁻¹·остаток."""
    d = _design()
    fit = fit_model(d, [0, 1, 2])
    resid = score_residuals(d, fit)
    assert np.abs(resid.sum(axis=0)).max() < 1e-8
    shift = resid @ np.linalg.inv(fit["info"])
    moved = []
    for i in range(0, len(d.time), 9):
        again = [np.concatenate([a, a[i:i + 1]]) for a in (d.x, d.time, d.event, d.strata)]
        moved.append(fit_model(Design(*again, d.scale, d.names, d.terms), [0, 1, 2])["beta"] - fit["beta"])
    assert np.corrcoef(np.ravel(moved), np.ravel(shift[::9]))[0, 1] > 0.99


def test_dishes_widen_the_interval_but_keep_the_ratio() -> None:
    plain, dishes = _beetles()["parameters"], _beetles(unit="чашка")["parameters"]
    a, b = plain["hazard_ratios"], dishes["hazard_ratios"]
    assert [r["hr"] for r in a] == pytest.approx([r["hr"] for r in b])
    assert b[0]["se"] > 1.3 * a[0]["se"] and dishes["n_clusters"] == 21 and dishes["overall_test"] == "wald"


def test_factor_test_and_pairs() -> None:
    time, event, x, _ = _arrays()
    par = _beetles()["parameters"]
    small = PHReg(time, x[:, 2:], status=event, ties="efron").fit()
    full = PHReg(time, x, status=event, ties="efron").fit()
    test = par["term_tests"][0]
    assert test["chi2"] == pytest.approx(2 * (full.llf - small.llf)) and test["df"] == 2
    assert test["p"] == pytest.approx(stats.chi2.sf(test["chi2"], 2))
    pair, v = par["pairwise"][-1], full.cov_params()
    diff = full.params[1] - full.params[0]
    p = 2 * stats.norm.sf(diff / np.sqrt(v[0, 0] + v[1, 1] - 2 * v[0, 1]))
    assert (pair["group1"], pair["group2"]) == ("препарат А", "препарат Б")
    assert (pair["hr"], pair["p"]) == pytest.approx((np.exp(diff), p))


def test_control_is_the_reference_unless_set() -> None:
    assert _beetles()["parameters"]["reference"] == "контроль"
    other = _beetles(reference="препарат Б")["parameters"]
    assert other["hazard_ratios"][0]["term"] == "контроль / препарат Б"
    with pytest.raises(ValueError, match="нет в данных"):
        _beetles(reference="препарат В")


def test_proportional_hazards_test_detects_a_fading_effect() -> None:
    rng = np.random.default_rng(8)
    g = np.repeat([0, 1], 200)
    early = rng.exponential(np.where(g == 1, 4, 20))  # в первые 5 дней риск впятеро выше
    time = np.where(early < 5, early, 5 + rng.exponential(20, 400)).round(3)
    columns = {"t": time.tolist(), "event": [1] * 400, "g": [f"g{v}" for v in g]}
    res = cox_regression(_table(columns), "t", "event", "g").to_dict()
    assert res["parameters"]["proportional_hazards"][0]["p"] < 1e-4 and "cox_nonproportional" in _codes(res)
    assert "cox_nonproportional" not in _codes(_beetles())


def test_proportional_hazards_equals_a_time_varying_term() -> None:
    """Тест счёта — удвоенный прирост правдоподобия второго порядка: x·g(t) добавлен вручную."""
    d = _design()
    d = Design(d.x[:, :1], d.time, d.event, np.full(len(d.time), ""), d.scale[:1], ["А"], [("А", [0])])
    from core.stats.cox import proportional_hazards
    chi2 = proportional_hazards(d, fit_model(d, [0]))[0]["chi2"]
    order = np.unique(d.time)
    surv = np.cumprod([1 - d.event[d.time == t].sum() / (d.time >= t).sum() for t in order])
    left = dict(zip(order, 1 - np.concatenate([[1], surv[:-1]])))

    def loglik(b: float, theta: float) -> float:
        total = 0.0
        for t in np.unique(d.time[d.event == 1]):
            eta = d.x[:, 0] * (b + theta * left[t])
            risk, dead = np.exp(eta) * (d.time >= t), (d.time == t) & (d.event == 1)
            m = dead.sum()
            total += eta[dead].sum() - sum(np.log(risk.sum() - k / m * risk[dead].sum()) for k in range(m))
        return total

    from scipy.optimize import minimize
    best = -minimize(lambda q: -loglik(*q), [0.0, 0.0], method="BFGS").fun
    null = -minimize(lambda q: -loglik(q[0], 0.0), [0.0], method="BFGS").fun
    assert chi2 == pytest.approx(2 * (best - null), rel=0.05, abs=0.02)


def test_group_without_events_is_reported_not_estimated() -> None:
    columns = {"t": list(range(1, 25)), "event": [1, 0, 1] * 4 + [0] * 12, "g": ["a"] * 12 + ["b"] * 12}
    res = cox_regression(_table(columns), "t", "event", "g").to_dict()
    row = res["parameters"]["hazard_ratios"][0]
    assert row["hr"] is None and row["direction"] == "down" and "cox_infinite" in _codes(res)
    assert res["p_value"] < 0.05 and "proportional_hazards" not in res["parameters"]  # отношение правдоподобия верно и здесь


def test_notes_about_events_clusters_and_repeated_labels() -> None:
    d = aml_columns() | {"x": [i % 7 + i / 50 for i in range(23)], "dish": [str(i % 4) for i in range(23)]}
    codes = _codes(cox_regression(_table(d), "time", "status", "arm", unit="dish", covariates="x").to_dict())
    assert {"cox_few_events", "cox_few_clusters", "cox_shared_units"} <= set(codes)


@pytest.mark.parametrize(("kw", "code"), [
    ({}, "cox_no_terms"), ({"covariates": "flat"}, "cox_constant"), ({"covariates": "x; x2"}, "perfect_collinearity"),
    ({"group": "one"}, "cox_one_group")])
def test_refusals(kw: dict, code: str) -> None:
    n = 12
    d = {"t": list(range(1, n + 1)), "event": [1, 0, 1] * 4, "x": [v ** 2 % 7 + 0.5 for v in range(n)], "flat": [3] * n}
    d |= {"x2": [2 * v for v in d["x"]], "one": ["a"] * n}
    res = cox_regression(_table(d), "t", "event", **kw).to_dict()
    assert code in _codes(res) and res["p_value"] is None and "hazard_ratios" not in res["parameters"]


def test_missing_covariate_rows_are_dropped() -> None:
    d = beetle_columns()
    d["масса"] = ["", *d["масса"][1:]]
    res = run_method(_table(d), "cox_regression", BEETLES, {"covariates": "масса"}, module="core.stats.cox", kind="by_table").to_dict()
    assert res["n"] == 167 and next(w for w in res["warnings"] if w["code"] == "missing_dropped")["params"]["n"] == 1


def test_runner_and_plots() -> None:
    res = run_method(_table(beetle_columns()), "cox_regression", BEETLES | {"unit": "чашка"}, {"covariates": "масса"},
                     module="core.stats.cox", kind="by_table").to_dict()
    plots = summary_plots("cox_regression", res)
    assert plots["differences"]["kind"] == "ratio" and len(plots["differences"]["items"]) == 3
    events = res["statistics"]["n_events"]
    assert [len(p["points"]) for p in plots["schoenfeld"]] == [events] * 3
    for panel in plots["schoenfeld"]:  # остатки Шёнфельда в сумме дают ноль
        assert np.mean([p[1] for p in panel["points"]]) == pytest.approx(panel["level"], abs=1e-8)


def test_map_offers_cox_for_free_numeric_columns() -> None:
    fired = {f["id"]: f for f in recognize(_table(beetle_columns()), BEETLES)["fired"]}
    assert set(fired) == {"R2.15", "R2.16"} and fired["R2.16"]["message"]["params"]["c"] == "масса"
    assert "R2.16" not in {f["id"] for f in recognize(_table(gehan_columns()), {"value": "недели", "event": "событие"})["fired"]}
