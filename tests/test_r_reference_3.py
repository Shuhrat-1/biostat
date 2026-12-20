"""Сверка с R, часть 3: методы, сверенные ранее только с книгой (biofolder/r-check3).

Эталоны — tests/data/r_refs3/refs3.json (R 4.4.1, emmeans 2.0.5, leaps 3.2); данные — CSV в
той же папке, книжные наборы тестов методов (Witte; Welham, гл. 8, 10, 12–15, 17, 19).
Где BioStat следует книге в иной шкале (поверхность отклика — по средним вариантов с ResMS
книги), пересчёт к шкале R указан в докстринге.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.stats.ancova import blocked_regression
from core.stats.contrasts import treatment_contrasts
from core.stats.curve_designs import curve_in_blocks
from core.stats.curves import polynomial_regression, trigonometric_regression, x_transform_regression
from core.stats.frequency import frequency_table
from core.stats.goodness_of_fit import chi2_goodness_of_fit
from core.stats.group_summary import describe_by_group
from core.stats.linear_regression import regression_details
from core.stats.multiple_regression import regression_subsets, stepwise_selection
from core.stats.nonlinear import curve_comparison, nonlinear_regression
from core.stats.power import equivalence_test
from core.stats.power_plan import replication_plan
from core.stats.proportions import one_proportion
from core.stats.regression_checks import regression_diagnostics
from core.stats.regression_groups import regression_with_groups
from core.stats.response_surface import response_surface
from core.stats.sampling import sampling_scheme_power

DATA = Path(__file__).parent / "data" / "r_refs3"
REF = json.loads((DATA / "refs3.json").read_text(encoding="utf-8"))


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name)


def _rows(seq: list[dict], key: str = "term") -> dict[str, dict]:
    return {r[key]: r for r in seq}


def test_describe_by_group_matches_r() -> None:
    """mean, median, var, sd, min, max, SS — как в R; квартили — тип 7 stats::quantile (по умолчанию)."""
    d = _csv("witte_dists.csv")
    s = describe_by_group(d["y"].tolist(), d["group"].tolist()).parameters["summary"]
    for g, ref in REF["describe_by_group"].items():
        got = s[g]
        for ours, theirs in (("mean", "mean"), ("median", "median"), ("variance", "var"),
                             ("std", "sd"), ("min", "min"), ("max", "max"), ("ss", "ss")):
            assert got[ours] == pytest.approx(ref[theirs], abs=1e-12), (g, ours)
        assert (got["q1"], got["q3"]) == pytest.approx((ref["q25"][6], ref["q75"][6])), g


def test_chi2_goodness_of_fit_matches_chisq_test() -> None:
    """stats::chisq.test(x, p): χ², df, P, ожидаемые, остатки Пирсона и скорректированные (stdres)."""
    ref = REF["chi2_goodness_of_fit"]
    d = _csv("blood.csv")
    res = chi2_goodness_of_fit(d["category"].tolist(), d["count"].tolist(),
                               proportions="O=.44; A=.41; B=.10; AB=.05")
    st, cells = res.statistics, _rows(res.parameters["cells"], "category")
    assert (st["chi2"], st["df"], st["p"]) == pytest.approx((ref["chi2"], ref["df"], ref["p"]))
    got = [cells[c] for c in ref["category"]]
    assert [c["expected"] for c in got] == pytest.approx(ref["expected"])
    assert [c["std_residual"] for c in got] == pytest.approx(ref["residuals"])
    assert [c["adjusted_residual"] for c in got] == pytest.approx(ref["stdres"])


def test_frequency_table_matches_cut_table() -> None:
    """base::table(base::cut(w, 129.5…249.5 шагом 10)): частоты, доли, накопленные частоты."""
    ref = REF["frequency_table"]
    res = frequency_table([str(v) for v in _csv("witte_weights.csv")["weight"]])
    rows = res.parameters["table"]
    assert [r["f"] for r in rows] == ref["f"]
    assert [r["proportion"] for r in rows] == pytest.approx(ref["proportion"])
    assert [r["cumulative_f"] for r in rows] == ref["cumulative_f"]


def test_one_proportion_matches_binom_and_prop_test() -> None:
    """stats::binom.test: точный P и ДИ Клоппера–Пирсона; prop.test(correct = FALSE): χ² = z², P и ДИ
    Уилсона."""
    ref = REF["one_proportion"]
    st = one_proportion(["yes", "no"], [960, 540], success="yes").statistics
    assert st["binomial_p"] == pytest.approx(ref["p_exact"], rel=1e-9)
    assert [st["exact_ci_lower"], st["exact_ci_upper"]] == pytest.approx(ref["ci_exact"], rel=1e-9)
    assert st["z"] ** 2 == pytest.approx(ref["chi2"], rel=1e-12)
    assert st["p_score"] == pytest.approx(ref["p_chi2"], rel=1e-9)
    assert [st["ci_lower"], st["ci_upper"]] == pytest.approx(ref["ci_wilson"], rel=1e-9)


def test_treatment_contrast_matches_emmeans() -> None:
    """emmeans::contrast(F1 + F4 vs F2 + F3, коэффициенты ±½) в модели блок + вариант:
    оценка, SE, t, P; SS контраста = L²/(Σc²/n)."""
    ref = REF["treatment_contrasts"]
    d = _csv("potato.csv")
    res = treatment_contrasts(d["y"].tolist(), d["trt"].tolist(), block=d["blk"].astype(str).tolist(),
                              contrasts="AvB: F1+F4 vs F2+F3")
    c = res.parameters["contrasts"][0]
    assert (c["estimate"], c["se"], c["t"], c["p"]) == pytest.approx(
        (ref["estimate"], ref["se"], ref["t"], ref["p"]), rel=1e-9)
    rows = _rows(res.parameters["anova_table"])
    assert rows["AvB"]["ss"] == pytest.approx(ref["ss_contrast"], rel=1e-9)


def test_equivalence_matches_emmeans_vs_control() -> None:
    """Разности с контролем S 200 60, SED и 90 % ДИ (TOST, α = 0.05) — emmeans trt.vs.ctrl."""
    ref = REF["equivalence_test"]
    b = _csv("biomass.csv")
    res = equivalence_test(b["y"].tolist(), b["size"].tolist(),
                           factor_b=b["weight"].astype(str).tolist(),
                           factor_c=b["time"].astype(str).tolist(), control="S 200 60",
                           margin=110)
    assert res.statistics["ms_resid"] == pytest.approx(ref["ms_resid"], rel=1e-12)
    got = {r["level"].replace(" × ", " "): r for r in res.parameters["equivalence"]}
    for i, contrast in enumerate(ref["contrast"]):
        row = got[contrast.split(" - ")[0]]
        want = (ref["estimate"][i], ref["sed"][i], ref["lower90"][i], ref["upper90"][i])
        assert (row["difference"], row["sed"], row["ci_lower"], row["ci_upper"]) == pytest.approx(
            want, rel=1e-7), contrast  # квантили t scipy и R расходятся в 9-м знаке


def test_regression_details_matches_lm() -> None:
    """stats::lm(y ~ x): β, SE, t, P, ANOVA, R²; predict: доверительный и прогнозный интервалы;
    lm(y ~ 0 + x) — через начало координат."""
    ref = REF["regression_details"]
    s = _csv("seeds.csv")
    res = regression_details(s["x"].tolist(), s["y"].tolist(), x_predict="2.5; 3; 3.5")
    pt = res.parameters["parameter_tests"]
    assert [p["estimate"] for p in pt] == pytest.approx(ref["coef"]["estimate"], rel=1e-12)
    assert [p["se"] for p in pt] == pytest.approx(ref["coef"]["se"], rel=1e-10)
    assert [p["p"] for p in pt] == pytest.approx(ref["coef"]["p"], rel=1e-7)
    assert res.statistics["adj_r_squared"] == pytest.approx(ref["stats"]["adj_r_squared"])
    pred = res.parameters["predictions"]
    assert [p["fitted"] for p in pred] == pytest.approx(ref["fit"], rel=1e-12)
    conf = [v for p in pred for v in (p["mean_lower"], p["mean_upper"])]
    new = [v for p in pred for v in (p["new_lower"], p["new_upper"])]
    assert conf == pytest.approx(np.ravel(ref["conf"]), rel=1e-8)
    assert new == pytest.approx(np.ravel(ref["pred"]), rel=1e-8)
    origin = regression_details(s["x"].tolist(), s["y"].tolist(), through_origin="yes")
    slope = origin.parameters["parameter_tests"][-1]
    # toJSON(auto_unbox = TRUE): у модели с одним коэффициентом — скаляры
    assert (slope["estimate"], slope["se"]) == pytest.approx(
        (ref["origin"]["estimate"], ref["origin"]["se"]), rel=1e-10)


def test_regression_diagnostics_match_influence_measures() -> None:
    """stats::hatvalues, rstandard, rstudent, cooks.distance — ELISA, x = log10(c + 1)."""
    ref = REF["regression_diagnostics"]
    e = _csv("elisa.csv")
    obs = regression_diagnostics(e["conc"].tolist(), e["abs"].tolist(), x_transform="log10",
                                 x_offset=1).parameters["observations"]
    for ours, theirs in (("leverage", "hat"), ("std_residual", "rstandard"),
                         ("deletion_residual", "rstudent"), ("cook_d", "cooks")):
        assert [o[ours] for o in obs] == pytest.approx(ref[theirs], rel=1e-9), ours


def _check_coefs(rows: list[dict], ref: dict, order: list[int] | None = None) -> None:
    order = order or list(range(len(ref["estimate"])))
    assert [r["estimate"] for r in rows] == pytest.approx([ref["estimate"][i] for i in order],
                                                          rel=1e-9)
    assert [r["se"] for r in rows] == pytest.approx([ref["se"][i] for i in order], rel=1e-8)


def test_curves_match_lm_and_nls() -> None:
    """stats::lm и stats::nls: log10(x), кубический полином (последовательные SS), гармоника
    с периодом 12, экспонента."""
    ref, o = REF["curves"], _csv("olsen.csv")
    x, y = o["x"].tolist(), o["y"].tolist()
    _check_coefs(x_transform_regression(x, y, "log10").parameters["parameter_tests"],
                 ref["log10"]["coef"])
    cub = polynomial_regression(x, y, 3)
    _check_coefs(cub.parameters["parameter_tests"], ref["poly3"]["coef"])
    seq = cub.parameters["anova_table"]
    assert [r["ss"] for r in seq[:4]] == pytest.approx(ref["poly3"]["anova"]["ss"], rel=1e-10)
    tm = _csv("temperature.csv")
    trig = trigonometric_regression(tm["month"].tolist(), tm["temp"].tolist(), 12)
    _check_coefs(trig.parameters["parameter_tests"], ref["trig"]["coef"], [0, 2, 1])  # sin, cos
    ex = nonlinear_regression(x, y, "exponential")
    rows = ex.parameters["parameter_tests"]
    # оптимизаторы останавливаются по разным допускам: γ различается в 6-м знаке
    assert [r["estimate"] for r in rows] == pytest.approx(ref["exponential"]["estimate"], rel=1e-5)
    assert [r["se"] for r in rows] == pytest.approx(ref["exponential"]["se"], rel=1e-4)


def test_curve_comparison_matches_r_fits() -> None:
    """RSS шести моделей — как stats::lm и stats::nls; AIC и SBC BioStat (книжные, без констант) отличаются от
    AIC/BIC R на одну и ту же константу для всех моделей."""
    ref = REF["curve_comparison"]
    o = _csv("olsen.csv")
    res = curve_comparison(o["x"].tolist(), o["y"].tolist(),
                           "log10, poly2, poly3, poly8, exponential, inverse_linear")
    rows = _rows(res.parameters["models_table"], "model")
    models = list(ref)
    ms = [rows[m]["ms_resid"] for m in models]
    assert ms == pytest.approx([ref[m]["rss"] / ref[m]["df_resid"] for m in models], rel=1e-6)
    for ours, theirs in (("aic", "aic"), ("sbc", "bic")):
        diff = [rows[m][ours] - ref[m][theirs] for m in models]
        assert np.ptp(diff) == pytest.approx(0.0, abs=1e-5), ours


def test_regression_subsets_match_leaps() -> None:
    """leaps::regsubsets: RSS, скорректированный R² и Cp Мэллоуса всех семи подмножеств."""
    ref = REF["regression_subsets"]
    w = _csv("wheat.csv")
    cols = {k: w[k].tolist() for k in w}
    res = regression_subsets(cols["Weight"], cols, "Weight", variables="Length, Hardness, Moisture")
    rows = {frozenset(r["terms"]): r for r in res.parameters["subsets"]}
    for i, terms in enumerate(ref["which"]):
        row = rows[frozenset([terms] if isinstance(terms, str) else terms)]
        assert row["adj_r_squared"] == pytest.approx(ref["adjr2"][i], rel=1e-9), terms
        assert row["cp"] == pytest.approx(ref["cp"][i], rel=1e-9), terms


def test_stepwise_f_selection_matches_add1_drop1() -> None:
    """Тот же отбор, проведённый в R через stats::add1/drop1(test = "F") по правилу Fin = 2, Fout = 4:
    шаги, их F, итоговая модель, зацикливание на MarRain, β и SE итоговой модели."""
    ref = REF["stepwise_selection"]
    d = _csv("examine.csv")
    cols = {k: d[k].tolist() for k in d}
    res = stepwise_selection(cols["JDay"], cols, "JDay", strategy="forward_stepwise")
    steps = res.parameters["steps"]
    assert [(s["action"], s["variable"]) for s in steps] == [
        (s["action"], s["variable"]) for s in ref["steps"]]
    assert [s["F"] for s in steps] == pytest.approx([s["F"] for s in ref["steps"]], rel=1e-9)
    assert res.parameters["selected"] == ref["selected"]
    assert res.parameters["cycling"] == [ref["cycling"]]
    _check_coefs(res.parameters["parameter_tests"], ref["coef"])


def test_stepwise_aic_matches_r_step() -> None:
    """Критерий AIC: тот же итоговый состав, что stats::step(direction = "both") в R."""
    d = _csv("examine.csv")
    cols = {k: d[k].tolist() for k in d}
    res = stepwise_selection(cols["JDay"], cols, "JDay", strategy="forward_stepwise",
                             criterion="AIC")
    assert set(res.parameters["selected"]) == set(REF["stepwise_selection"]["aic_selected"])


def test_response_surface_matches_lm_on_means() -> None:
    """BioStat, как книга (Table 17.8), берёт 25 средних как отдельные наблюдения (replicates = 1)
    с внешним ResMS 174 на 75 df; в R — stats::lm(…, weights = 4). Поэтому SS BioStat = SS R / 4,
    F = MS/174; оценки те же, SE = SE R·√(174/s²), s² = остаточный MS R / 4."""
    ref = REF["response_surface"]["interaction"]
    c = _csv("cotton.csv")
    cols = {k: c[k].tolist() for k in c}
    res = response_surface(cols["Weight"], cols, "Weight", "H, I", "interaction", "none", "none",
                           174, 75)
    seq = res.parameters["sequential"]
    ss_r = np.array(ref["anova"]["ss"]) / 4
    assert [r["ss"] for r in seq[:4]] == pytest.approx(ss_r, rel=1e-9)
    assert [r["F"] for r in seq[:3]] == pytest.approx(ss_r[:3] / 174, rel=1e-9)
    s2 = ref["anova"]["ms"][3] / 4
    rows = res.parameters["parameter_tests"]
    assert [r["estimate"] for r in rows] == pytest.approx(ref["coef"]["estimate"], rel=1e-9)
    assert [r["se"] for r in rows] == pytest.approx(
        np.array(ref["coef"]["se"]) * np.sqrt(174 / s2), rel=1e-9)


def test_groups_blocks_and_curve_in_blocks_match_anova() -> None:
    """Последовательные SS stats::anova(lm): logSD ~ logQD * Type; y ~ Block + N + factor(N);
    y ~ Block + N + N² + factor(N)."""
    ref = REF["groups_and_blocks"]
    f = _csv("forest.csv")
    cols = {"logSD": np.log(f["SD"]).tolist(), "logQD": np.log(f["QD"]).tolist()}
    g = regression_with_groups(cols["logSD"], cols, f["Type"].tolist(), "logSD",
                               column_names={"group": "Type"})
    seq = [r for r in g.parameters["sequential"] if r["term"].startswith("+")]
    assert [r["ss"] for r in seq] == pytest.approx(ref["regression_with_groups"]["anova"]["ss"][:3],
                                                   rel=1e-9)
    fo = _csv("forage.csv")
    y, x, blk = fo["y"].tolist(), fo["N"].tolist(), fo["Block"].astype(str).tolist()
    b = blocked_regression(y, x, blk, column_names={"x": "N", "block": "Block"})
    ss = [r["ss"] for r in b.parameters["sequential"] if r["term"] != "Total"]
    assert ss == pytest.approx(ref["blocked_regression"]["anova"]["ss"], rel=1e-9)
    q = curve_in_blocks(y, x, block=blk, degree=2, column_names={"x": "N", "block": "Block"})
    ss = [r["ss"] for r in q.parameters["sequential"] if r["term"] != "Total"]
    assert ss == pytest.approx(ref["curve_in_blocks_quadratic"]["anova"]["ss"], rel=1e-9)


def test_sampling_scheme_matches_monte_carlo_and_noncentral_t() -> None:
    """Дисперсии страт BioStat — в пределах 4 SE от средних MS 300 смоделированных опытов;
    мощность — нецентральное t R (stats::pt) при тех же SED и df."""
    ref = REF["sampling_scheme_power"]
    s = sampling_scheme_power("Rep=0.0050; Unit=0.0046; Branch=0.0031; Pod=0.0017", "60 3 2 2",
                              delta=0.16).parameters["schemes"][0]
    strata = _rows(s["strata"], "stratum")
    for ours, theirs in (("Unit", "unit"), ("Branch", "branch"), ("Pod", "pod")):
        assert abs(strata[ours]["variance"] - ref["mean_ms"][theirs]) <= 4 * ref["se_ms"][theirs]
    assert s["df_unit"] == ref["df_unit"]
    assert s["power"] == pytest.approx(ref["power_from_r"], rel=1e-9)


def test_replication_plan_matches_noncentral_t() -> None:
    """SED, LSD и мощность для n = 2…20 (CRD, t = 4, s² = 75, δ = 10) — stats::qt и stats::pt."""
    rows = {r["n"]: r for r in replication_plan(4, "crd", "s2", 75, delta=10,
                                                n_max=20).parameters["replication_table"]}
    for ref in REF["replication_plan"]["rows"]:
        got = rows[ref["n"]]
        assert (got["df"], got["sed"], got["lsd"], got["power"]) == pytest.approx(
            (ref["df"], ref["sed"], ref["lsd"], ref["power"]), rel=1e-7), ref["n"]
