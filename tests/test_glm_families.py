"""GLM для непрерывного отклика (core/stats/glm.py + glm_continuous.py): гамма, обратное
гауссовское, Твиди; сверка с R (?glm, clotting) и с прямым МП (scipy); правила карты R2.4,
R2.7, R2.13, R2.14.
"""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import optimize, stats

from core.stats.glm import glm_analysis
from core.stats.glm_continuous import (
    continuous_cdf, mean_variance, tweedie_loglik, tweedie_profile, zero_mass,
)

# McCullagh & Nelder (1989, стр. 300), пример ?glm в R: время свёртывания плазмы.
CLOT_U = [5, 10, 15, 20, 30, 40, 60, 80, 100]
CLOT_LOT1 = [118, 58, 42, 35, 27, 25, 21, 19, 18]
CLOT_LOT2 = [69, 35, 26, 21, 18, 16, 13, 12, 12]


def _tweedie_sample(seed: int = 7) -> tuple[np.ndarray, list[str]]:
    """Сложное пуассоново-гамма (p = 1.5, φ = 1.2): 4 варианта по 15, средние 2–4.5."""
    rng = np.random.default_rng(seed)
    mu = np.repeat([2.0, 3.0, 4.5, 3.5], 15)
    p, phi = 1.5, 1.2
    lam = mu ** (2 - p) / (phi * (2 - p))
    shape, scale = (2 - p) / (p - 1), phi * (p - 1) * mu ** (p - 1)
    y = [rng.gamma(shape * n, s) if n else 0.0 for n, s in zip(rng.poisson(lam), scale)]
    return np.round(y, 3), list(np.repeat(list("ABCD"), 15))


def test_gamma_inverse_link_matches_r_glm_example() -> None:
    """R: glm(lot1 ~ log(u), family = Gamma) → −0.0165544, 0.0153431; dispersion 0.002446."""
    res = glm_analysis(CLOT_LOT1, covariate=CLOT_U, distribution="gamma", link="inverse",
                       covariate_transform="ln")
    est = [r["estimate"] for r in res.parameters["parameter_tests"]]
    assert est == pytest.approx([-0.0165544, 0.0153431], abs=5e-8)
    assert res.statistics["phi"] == pytest.approx(0.002446, abs=5e-7)
    assert res.statistics["cv"] == pytest.approx(np.sqrt(res.statistics["phi"]))


def test_gamma_log_link_gives_ratios_of_means_and_f_tests() -> None:
    y, x = CLOT_LOT1 + CLOT_LOT2, CLOT_U + CLOT_U
    lot = ["1"] * 9 + ["2"] * 9
    res = glm_analysis(y, factor_a=lot, covariate=x, distribution="gamma",
                       covariate_transform="ln", interactions="no")
    assert res.parameters["link"] == "log" and res.parameters["dispersion"]["source"] == "pearson"
    cmp = res.parameters["comparisons"][0]
    assert cmp["ratio_kind"] == "ratio" and 0.55 < cmp["ratio"] < 0.7  # лот 2 свёртывается быстрее
    assert all("F" in r for r in res.parameters["marginal"])
    assert not {w.code for w in res.warnings} & {"glm_overdispersion", "glm_non_integer"}


def test_inverse_gaussian_runs_and_canonical_link_failure_is_explained() -> None:
    res = glm_analysis(CLOT_LOT1, covariate=CLOT_U, distribution="inverse_gaussian",
                       covariate_transform="ln")
    assert res.p_value < 0.001
    # прямая, уходящая ниже нуля: тождественная связь даёт μ ≤ 0
    bad = glm_analysis([100, 20, 4, 1, 0.2, 0.05], covariate=[1, 2, 3, 4, 5, 6],
                       distribution="gamma", link="identity")
    assert "glm_link_failed" in {w.code for w in bad.warnings}


def test_positive_response_is_required_for_gamma() -> None:
    res = glm_analysis([0.0, 1.2, 2.3, 0.5, 3.1, 2.2], factor_a=list("aabbcc"),
                       distribution="gamma")
    assert {w.code for w in res.warnings} >= {"glm_positive_response"}
    assert "parameter_tests" not in res.parameters


def test_tweedie_density_is_exact() -> None:
    """P(0) = exp(−μ^(2−p)/(φ(2−p))), плотность на (0, ∞) интегрируется до 1 − P(0)."""
    mu, p, phi = 3.0, 1.4, 0.8
    cdf = continuous_cdf("tweedie", np.array([mu]), phi, p)
    assert cdf(np.array([0.0]))[0] == pytest.approx(zero_mass(np.array([mu]), p, phi)[0])
    assert cdf(np.array([60.0]))[0] == pytest.approx(1.0, abs=1e-3)


def test_tweedie_profile_equals_joint_maximum_likelihood() -> None:
    """p̂ и φ̂ профиля совпадают с совместным МП по (β, p, φ) — прямо через scipy."""
    y, trt = _tweedie_sample()
    res = glm_analysis(y.tolist(), factor_a=trt, distribution="tweedie")
    prof = res.parameters["tweedie_profile"]
    x = np.column_stack([np.ones(60)] + [(np.array(trt) == k).astype(float) for k in "BCD"])

    def nll(th: np.ndarray) -> float:
        p = 1 + 1 / (1 + np.exp(-th[4]))
        v = tweedie_loglik(y, np.exp(x @ th[:4]), p, float(np.exp(th[5])))
        return -v if np.isfinite(v) else 1e10
    start = np.r_[np.log(y[:15].mean()), np.zeros(3), 0.0, 0.0]
    best = optimize.minimize(nll, start, method="Nelder-Mead",
                             options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
    assert prof["p_hat"] == pytest.approx(1 + 1 / (1 + np.exp(-best.x[4])), abs=2e-3)
    assert prof["loglik"] == pytest.approx(-best.fun, abs=1e-4)
    assert prof["ci_lower"] < prof["p_hat"] < prof["ci_upper"]
    assert res.statistics["var_power"] == pytest.approx(prof["p_hat"])
    diag = res.parameters["plots"]["glm_diagnostics"]
    assert {"quantile_qq", "zero_share", "mean_variance"} <= set(diag)


def test_tweedie_profile_drops_non_finite_points() -> None:
    """Ряд плотности расходится при малом p: такие точки не выигрывают максимум."""
    y, trt = _tweedie_sample()
    x = np.column_stack([np.ones(60)] + [(np.array(trt) == k).astype(float) for k in "BCD"])

    def fit_at(p: float) -> np.ndarray:
        fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
        return sm.GLM(y, x, family=fam).fit().fittedvalues

    prof = tweedie_profile(fit_at, y)
    assert prof["ok"] and 1.2 < prof["p_hat"] < 1.8 and not prof["at_edge"]


def test_tweedie_manual_power_and_warnings() -> None:
    y, trt = _tweedie_sample()
    res = glm_analysis(y.tolist(), factor_a=trt, distribution="tweedie", var_power=1.6)
    assert res.statistics["var_power"] == 1.6 and "tweedie_profile" not in res.parameters
    assert "glm_tweedie_zeros" in {w.code for w in res.warnings}
    positive = glm_analysis([v + 1 for v in y], factor_a=trt, distribution="tweedie", var_power=1.5)
    assert "glm_tweedie_no_zeros" in {w.code for w in positive.warnings}
    with pytest.raises(ValueError):
        glm_analysis(y.tolist(), factor_a=trt, distribution="tweedie", var_power=2.5)


def test_quantile_residuals_of_a_correct_gamma_model_are_normal() -> None:
    rng = np.random.default_rng(5)
    trt = list(np.repeat(list("abcd"), 25))
    mu = np.repeat([2.0, 4.0, 8.0, 16.0], 25)
    y = rng.gamma(5, mu / 5)
    res = glm_analysis(y.tolist(), factor_a=trt, distribution="gamma")
    r = res.parameters["plots"]["glm_diagnostics"]["quantile_qq"]["sample_quantiles"]
    assert stats.shapiro(r).pvalue > 0.01
    assert res.statistics["taylor_slope"] == pytest.approx(2.0, abs=0.5)
    assert "glm_taylor_mismatch" not in {w.code for w in res.warnings}


def test_mean_variance_slope() -> None:
    cells = [c for c in "abcde" for _ in range(4)]
    y = np.array([m * f for m in (1, 2, 4, 8, 16) for f in (0.5, 0.8, 1.2, 1.5)])
    mv = mean_variance(y, cells)
    assert mv["slope"] == pytest.approx(2.0, abs=1e-9)


def test_glmm_keeps_only_binomial_and_poisson() -> None:
    from core.stats.glmm import glmm_analysis

    with pytest.raises(ValueError):
        glmm_analysis([1.0, 2.0, 3.0, 4.0], stratum_1=list("aabb"), distribution="gamma")


def test_bridge_draws_profile_taylor_and_zeros() -> None:
    import tests.bridge_runner as br

    y, trt = _tweedie_sample()
    cols = {"y": y.tolist(), "trt": trt}
    roles = {"value": "y", "factor_a": "trt"}
    res = br.run("glm_analysis", cols, roles=roles, kwargs={"distribution": "tweedie"})
    assert not br.errors(res)
    plots = br.plots("glm_analysis", roles=roles)
    assert {"tweedie_profile", "mean_variance", "zero_share", "quantile_qq"} <= set(plots)


# --- Карта ------------------------------------------------------------------------------

def _fired(cols: dict, **roles) -> dict:
    from core.validation.parser import parse_file
    from core.validation.recognize import recognize

    import tests.bridge_runner as br

    out = recognize(parse_file(br.to_csv(cols)), roles)
    return {f["id"]: f for f in out["fired"]}


def test_percent_without_trials_points_to_beta_regression() -> None:
    rng = np.random.default_rng(1)
    cols = {"g": list("abc") * 10, "cover %": list(np.round(rng.uniform(5, 60, 30), 1))}
    fired = _fired(cols, value="cover %", group="g")
    assert fired["R2.4"]["message"]["params"] == {"variant": "beta"}
    frac = {"g": list("abc") * 10, "k": [3] * 30, "m": [10] * 30,
            "p": list(np.round(rng.uniform(0.1, 0.6, 30), 3))}
    assert _fired(frac, value="p", group="g", trials="m")["R2.4"]["message"]["params"] == \
        {"variant": "trials"}


def test_skewed_continuous_points_also_to_gamma() -> None:
    rng = np.random.default_rng(2)
    y = list(np.round(rng.lognormal(1, 0.9, 40), 3))
    params = _fired({"y": y}, value="y")["R2.7"]["message"]["params"]
    assert params["also"] == "G3.gamma" and params["variant"] == "gamma"
    counts = list(rng.poisson(2, 40) + 1) + [30, 40]
    assert "also" not in _fired({"y": counts}, value="y")["R2.7"]["message"]["params"]


def test_taylor_power_law_signal() -> None:
    rng = np.random.default_rng(4)
    g = [c for c in "abcde" for _ in range(6)]
    mu = np.repeat([2.0, 4.0, 8.0, 16.0, 32.0], 6)
    y = list(np.round(rng.gamma(6, mu / 6), 3))
    fired = _fired({"g": g, "y": y}, value="y", group="g")
    assert fired["R2.13"]["message"]["params"]["variant"] == "gamma"
    normal = list(np.round(50 + rng.normal(0, 2, 30), 2))
    assert "R2.13" not in _fired({"g": g, "y": normal}, value="y", group="g")


def test_zeros_among_fractions_point_to_tweedie_not_detection_limit() -> None:
    y, trt = _tweedie_sample()
    fired = _fired({"trt": trt, "y": y.tolist()}, value="y", group="trt")
    assert "R2.14" in fired and "R2.8" not in fired
