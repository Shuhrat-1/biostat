"""Сверка GLM для непрерывного отклика и бета-регрессии с R (biofolder/glm-families-refs.R).

Эталоны — tests/data/r_glm_families_refs.json (R 4.4.1, statmod 1.5.1, tweedie 3.0.19,
betareg 3.2.4); данные — CSV рядом. Параметризация уровней в R та же (первый уровень — база),
кроме ReadingSkills: там у dyslexia контрасты-суммы, и β BioStat = 2·β R.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from core.stats.beta_regression import beta_regression
from core.stats.glm import glm_analysis
from core.stats.glm_continuous import phi_ml, tweedie_loglik, tweedie_profile

DATA = Path(__file__).parent / "data"
REF = json.loads((DATA / "r_glm_families_refs.json").read_text(encoding="utf-8"))
CLOT_U = [5, 10, 15, 20, 30, 40, 60, 80, 100] * 2
CLOT_LOT = ["lot1"] * 9 + ["lot2"] * 9
CLOT_TIME = [118, 58, 42, 35, 27, 25, 21, 19, 18, 69, 35, 26, 21, 18, 16, 13, 12, 12]


def _clotting(distribution: str, link: str, interactions: str):
    return glm_analysis(CLOT_TIME, factor_a=CLOT_LOT, covariate=CLOT_U, distribution=distribution,
                        link=link, covariate_transform="ln", interactions=interactions)


@pytest.mark.parametrize("key, distribution, link, interactions", [
    ("gamma_inverse", "gamma", "inverse", "yes"),
    ("gamma_log", "gamma", "log", "yes"),
    ("invgauss_log", "inverse_gaussian", "log", "yes"),
    ("invgauss_canonical", "inverse_gaussian", "inverse_squared", "no"),
])
def test_clotting_matches_r_glm(key: str, distribution: str, link: str, interactions: str) -> None:
    """R stats::glm(time ~ log(u) * lot) (McCullagh & Nelder 1989, §8.4.2): β, SE, φ (Пирсон),
    девианс и последовательные F anova(fit, test = "F")."""
    ref, res = REF[key], _clotting(distribution, link, interactions)
    rows = res.parameters["parameter_tests"]
    assert [r["estimate"] for r in rows] == pytest.approx(ref["coef"], rel=1e-4)
    assert [r["se"] for r in rows] == pytest.approx(ref["se"], rel=1e-4)
    assert res.statistics["phi"] == pytest.approx(ref["dispersion"], rel=1e-4)
    assert res.statistics["deviance"] == pytest.approx(ref["deviance"], rel=1e-6)
    assert res.statistics["null_deviance"] == pytest.approx(ref["null_deviance"], rel=1e-9)
    seq = res.parameters["sequential"]
    assert [r["F"] for r in seq] == pytest.approx([a["F"] for a in ref["anova"][1:]], rel=1e-4)
    assert [r["p"] for r in seq] == pytest.approx([a["Pr(>F)"] for a in ref["anova"][1:]], rel=1e-3)


@pytest.fixture(scope="module")
def plots() -> pd.DataFrame:
    return pd.read_csv(DATA / "r_tweedie_plots.csv")


def test_tweedie_glm_at_fixed_power_matches_r(plots: pd.DataFrame) -> None:
    """R statmod::tweedie(var.power = 1.5, link.power = 0): β, SE, φ, девианс, F; log L по
    tweedie::dtweedie при φ Пирсона."""
    ref = REF["tweedie_glm"]
    res = glm_analysis(plots["yield"].tolist(), factor_a=plots["trt"].tolist(),
                       distribution="tweedie", var_power=1.5)
    rows = res.parameters["parameter_tests"]
    assert [r["estimate"] for r in rows] == pytest.approx(ref["coef"], abs=1e-8)
    assert [r["se"] for r in rows] == pytest.approx(ref["se"], rel=1e-5)
    assert res.statistics["phi"] == pytest.approx(ref["dispersion"], rel=1e-5)
    assert res.statistics["F_model"] == pytest.approx(ref["anova"][1]["F"], rel=1e-5)
    y = plots["yield"].to_numpy(float)
    mu = np.array(res.parameters["plots"]["residual_vs_fitted"]["fitted"])
    assert tweedie_loglik(y, mu, 1.5, ref["dispersion"]) == pytest.approx(REF["tweedie_loglik_p15"],
                                                                           abs=1e-8)


def _fit_at(plots: pd.DataFrame):
    y = plots["yield"].to_numpy(float)
    x = np.column_stack([np.ones(len(y))] + [(plots["trt"] == t).to_numpy(float) for t in "BCD"])

    def fit_at(p: float) -> np.ndarray:
        fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
        return sm.GLM(y, x, family=fam).fit().fittedvalues
    return y, fit_at


def test_tweedie_profile_points_match_r(plots: pd.DataFrame) -> None:
    """tweedie::tweedie.profile(method = "series"): log L и φ по МП в каждой точке p."""
    ref = REF["tweedie_profile"]
    y, fit_at = _fit_at(plots)
    for p, L, phi in zip(ref["p"], ref["L"], ref["phi"]):
        got_phi, got_ll = phi_ml(y, fit_at(p), p)
        assert got_ll == pytest.approx(L, abs=1e-4), p
        assert got_phi == pytest.approx(phi, rel=1e-4), p


def test_tweedie_power_and_interval_match_r(plots: pd.DataFrame) -> None:
    """p̂ и ДИ: R сглаживает профиль сплайном по сетке 0.05, BioStat ищет максимум точно и
    интерполирует границы линейно — совпадение до ~0.005."""
    ref = REF["tweedie_profile"]
    y, fit_at = _fit_at(plots)
    prof = tweedie_profile(fit_at, y)
    assert prof["p_hat"] == pytest.approx(ref["p_max"], abs=5e-3)
    assert prof["phi_ml"] == pytest.approx(ref["phi_max"], rel=1e-3)
    assert prof["ci"] == pytest.approx(ref["ci"], abs=5e-3)


def test_betareg_gasoline_yield() -> None:
    """betareg(yield ~ batch + temp, GasolineYield) (Cribari-Neto & Zeileis 2010): база R —
    batch 10, поэтому сверяются log L, ν, псевдо-R², β и SE температуры и разности партий."""
    gy = pd.read_csv(DATA / "betareg_gasoline.csv", dtype={"batch": str})
    ref = REF["beta_gasoline"]
    res = beta_regression(gy["yield"].tolist(), factor_a=gy["batch"].tolist(),
                          covariate=gy["temp"].tolist(), interactions="no")
    assert res.statistics["loglik"] == pytest.approx(ref["loglik"], abs=1e-6)
    assert res.statistics["precision"] == pytest.approx(ref["precision"]["(phi)"], rel=1e-6)
    assert res.statistics["pseudo_r2"] == pytest.approx(ref["pseudo_r2"], abs=1e-8)
    rows = {r["term"]: r for r in res.parameters["parameter_tests"]}
    assert rows["x"]["estimate"] == pytest.approx(ref["mean"]["temp"], rel=1e-6)
    assert rows["x"]["se"] == pytest.approx(ref["se_mean"]["temp"], rel=1e-5)
    # BioStat: база — партия 1; эффект партии k = β_k(R) − β_1(R), партии 10 — −β_1(R)
    b1 = ref["mean"]["batch1"]
    for k in range(2, 10):
        assert rows[f"A {k}"]["estimate"] == pytest.approx(ref["mean"][f"batch{k}"] - b1, abs=1e-6)
    assert rows["A 10"]["estimate"] == pytest.approx(-b1, abs=1e-6)


@pytest.mark.parametrize("link, key", [("logit", "beta_reading"), ("loglog", "beta_reading_loglog")])
def test_betareg_reading_skills(link: str, key: str) -> None:
    """betareg(accuracy ~ dyslexia * iq, ReadingSkills): у R контрасты-суммы dyslexia (no = −1, yes = +1),
    у BioStat — индикатор «yes», поэтому β и SE при dyslexia удваиваются."""
    rs = pd.read_csv(DATA / "betareg_readingskills.csv")
    ref = REF[key]
    res = beta_regression(rs["accuracy"].tolist(), factor_a=rs["dyslexia"].tolist(),
                          covariate=rs["iq"].tolist(), interactions="yes", link=link)
    assert res.statistics["loglik"] == pytest.approx(ref["loglik"], abs=1e-6)
    assert res.statistics["precision"] == pytest.approx(ref["precision"]["(phi)"], rel=1e-5)
    assert res.statistics["pseudo_r2"] == pytest.approx(ref["pseudo_r2"], abs=1e-7)
    rows = {r["term"]: r for r in res.parameters["parameter_tests"]}
    m, se = ref["mean"], ref["se_mean"]
    assert rows["A yes"]["estimate"] == pytest.approx(2 * m["dyslexia"], abs=1e-5)
    assert rows["A yes"]["se"] == pytest.approx(2 * se["dyslexia"], rel=1e-4)
    assert rows["x.A yes"]["estimate"] == pytest.approx(2 * m["dyslexia:iq"], abs=1e-5)
    assert rows["x.A yes"]["se"] == pytest.approx(2 * se["dyslexia:iq"], rel=1e-4)
