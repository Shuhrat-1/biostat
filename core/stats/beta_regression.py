"""Бета-регрессия для долей и процентов без числа испытаний.

Отклик y ∈ (0, 1) ~ Beta(μν, (1 − μ)ν): g(μ) = Xβ, Var(y) = μ(1 − μ)/(1 + ν),
ν — точность, постоянная (Ferrari & Cribari-Neto 2004; Cribari-Neto & Zeileis 2010,
R betareg). Связи: logit (exp β — отношение шансов), probit, cloglog, loglog.

- Доли 0 и 1: сжатие y′ = (y(n − 1) + 0.5)/n (Smithson & Verkuilen 2006) с
  предупреждением — оценки зависят от сжатия, при многих 0/1 нужна другая модель.
- Члены — тесты отношения правдоподобия (исключение члена с учётом маргинальности),
  модель против нулевой; псевдо-R² = corr(g(y), η̂)² (Ferrari & Cribari-Neto).
- Предсказанные доли по уровням с ДИ (на шкале η, обратно через связь), сравнения
  уровней — разности η и отношения шансов; рандомизация не нужна: квантильные
  остатки Φ⁻¹(F_Beta(y)) точны (Dunn & Smyth 1996).

Оценивание — statsmodels BetaModel (максимальное правдоподобие).
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import special, stats
from statsmodels.othermod.betareg import BetaModel

from core.report.schema import Estimate, Severity, StatResult
from core.stats.ancova import Terms, _label
from core.stats.basis import orthonormal
from core.stats.factorial import _new_result
from core.stats.glm import (
    _check_terms, _collect, _curve, _names, _raw_covariate, comparisons, covariate_predictions,
    eligible, factor_predictions, model_terms, note_confounded,
)
from core.stats.guards import refuse_constant
from core.stats.linear_regression import parse_numbers
from core.stats.mixed import _column_label, fixed_design
from core.stats.plotdata import qq_standard_normal
from core.stats.regression_checks import _transform_column

_LINKS = {"logit": sm.families.links.Logit, "probit": sm.families.links.Probit,
          "cloglog": sm.families.links.CLogLog, "loglog": sm.families.links.LogLog}
_SCALES = ("auto", "unit", "percent")
_YES_NO = ("yes", "no")
_FIXED = {"phi": 1.0, "estimated": False}  # интерфейс GLM: множитель ковариации 1, z-тесты


class BetaFit:
    """Члены модели и подгонка BetaModel по набору членов (кэш)."""

    def __init__(self, frame: pd.DataFrame, factors: list[str], variates: list[str],
                 link: str) -> None:
        self.terms = Terms(frame, factors, variates)
        self.frame, self.link_name, self.lof_x = frame, link, {}
        self.family = SimpleNamespace(link=_LINKS[link]())
        self._cache: dict[tuple, dict] = {}

    def fit(self, terms: list[tuple[str, ...]]) -> dict:
        key = tuple(terms)
        if key not in self._cache:
            x, info = fixed_design(self.terms, terms)
            self._cache[key] = {**_beta_fit(self.frame["y"].to_numpy(float), x,
                                            self.family.link), "info": info,
                                "terms": list(terms)}
        return self._cache[key]


def _beta_fit(y: np.ndarray, x: np.ndarray, link: sm.families.links.Link) -> dict:
    """МП-оценки: β среднего, ln ν; ковариация — обратная информация Фишера (как betareg);
    log L; μ̂. BFGS, затем уточнение Ньютоном."""
    z, back = orthonormal(x)
    model = BetaModel(y, z, link=link)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        # Ньютон от стартовой точки statsmodels уходит в NaN или в чужой экстремум
        # (ReadingSkills, связи logit и loglog) — сначала BFGS, затем Ньютон от его оценок.
        first = model.fit(method="bfgs", maxiter=2000, disp=False)
        res = model.fit(start_params=first.params, method="newton", maxiter=100, disp=False)
        if not _fit_ok(res) or res.llf < first.llf - 1e-8:
            res = first
    k = x.shape[1]
    params = np.asarray(res.params)
    eta = z @ params[:k]
    mu = np.clip(np.asarray(link.inverse(eta)), 1e-12, 1 - 1e-12)
    cov = np.linalg.pinv(fisher_information(z, mu, float(np.exp(params[k])), link))
    return {"beta": back @ params[:k], "cov1": back @ cov[:k, :k] @ back.T, "log_nu": float(params[k]),
            "log_nu_se": float(np.sqrt(cov[k, k])), "llf": float(res.llf), "k": k,
            "df": len(y) - k - 1, "x": x, "eta": eta, "mu": mu,
            "converged": _fit_ok(res)}


def _fit_ok(res: object) -> bool:
    """Сошлось и все оценки и log L конечны."""
    return bool(res.mle_retvals.get("converged", False) and np.isfinite(res.llf)
                and np.all(np.isfinite(res.params)))


def fisher_information(x: np.ndarray, mu: np.ndarray, nu: float,
                       link: sm.families.links.Link) -> np.ndarray:
    """Ожидаемая информация по (β, ln ν) при постоянной точности (Ferrari & Cribari-Neto
    2004, разд. 2): K_ββ = ν X′WX, K_βν = X′Tc, K_νν = Σd; переход к ln ν — множитель ν."""
    t1, t2, t0 = (special.polygamma(1, a) for a in (mu * nu, (1 - mu) * nu, nu))
    dmu = 1 / np.asarray(link.deriv(mu))  # dμ/dη
    w = nu * (t1 + t2) * dmu ** 2
    c = nu * (t1 * mu - t2 * (1 - mu)) * dmu
    d = t1 * mu ** 2 + t2 * (1 - mu) ** 2 - t0
    k = x.shape[1]
    info = np.empty((k + 1, k + 1))
    info[:k, :k] = nu * (x.T * w) @ x
    info[:k, k] = info[k, :k] = (x.T @ c) * nu
    info[k, k] = d.sum() * nu ** 2
    return info


# --- Подготовка отклика -------------------------------------------------------------


def prepare_response(y: np.ndarray, scale: str, result: StatResult) -> np.ndarray | None:
    """Шкала 0–1 или проценты; доли 0 и 1 — сжатие Смитсона–Веркейлена."""
    if scale == "auto":
        scale = "unit" if y.max() <= 1 else "percent"
        if scale == "percent":
            result.add_warning("beta_percent", "Значения больше 1 — приняты за проценты и "
                               "поделены на 100.", Severity.INFO)
    y = y / 100 if scale == "percent" else y
    if np.any(y < 0) or np.any(y > 1):
        result.add_warning("beta_bad_scale", "Доли должны быть в [0, 1] (или проценты в "
                           "[0, 100]).", Severity.ERROR)
        return None
    n0, n1 = int(np.sum(y == 0)), int(np.sum(y == 1))
    if n0 or n1:
        n = y.size
        y = (y * (n - 1) + 0.5) / n
        result.add_warning("beta_squeezed", f"Доли 0 ({n0}) и 1 ({n1}) сжаты: y′ = (y(n − 1) + "
                           "0.5)/n (Smithson & Verkuilen 2006). Оценки зависят от сжатия; при "
                           "многих 0/1 — биномиальная GLM с числом испытаний.", Severity.WARNING,
                           params={"zeros": n0, "ones": n1})
    result.parameters["response_scale"] = scale
    return y


# --- Тесты и таблицы ----------------------------------------------------------------


def lr_tests(model: BetaFit, terms: list[tuple[str, ...]], names: dict[str, str]) -> list[dict]:
    """Тест отношения правдоподобия для исключения каждого допустимого члена."""
    full, rows = model.fit(terms), []
    for t in eligible(terms):
        reduced = model.fit([o for o in terms if o != t])
        df = full["k"] - reduced["k"]
        if df > 0:
            lr = max(2 * (full["llf"] - reduced["llf"]), 0.0)
            rows.append({"term": "- " + _label(t, names), "lr": lr, "df": df,
                         "p": float(stats.chi2.sf(lr, df))})
    return rows


def parameter_rows(model: BetaFit, fit: dict, names: dict[str, str], alpha: float) -> list[dict]:
    """β среднего (шкала связи) с SE, z, P, ДИ; последняя строка — ν с ДИ через ln ν."""
    z = float(stats.norm.ppf(1 - alpha / 2))
    info = fit["info"]
    labels = ["[1]"] + [_column_label(model.terms, info["owner"][j], j, info, names)
                        for j in info["keep"][1:]]
    rows = []
    for lab, b, v in zip(labels, fit["beta"], np.diag(fit["cov1"])):
        se = float(np.sqrt(v))
        rows.append({"term": lab, "estimate": float(b), "se": se, "statistic": float(b / se),
                     "p": float(2 * stats.norm.sf(abs(b / se))), "ci_lower": float(b - z * se),
                     "ci_upper": float(b + z * se)})
    return rows


def precision(fit: dict, alpha: float) -> dict:
    """ν = exp(ln ν̂) с ДИ exp(ln ν̂ ± z·SE)."""
    z = float(stats.norm.ppf(1 - alpha / 2))
    lp, se = fit["log_nu"], fit["log_nu_se"]
    return {"nu": float(np.exp(lp)), "ci_lower": float(np.exp(lp - z * se)),
            "ci_upper": float(np.exp(lp + z * se)), "log_nu": lp, "log_nu_se": se}


def pseudo_r2(y: np.ndarray, fit: dict, link: sm.families.links.Link) -> float:
    """Квадрат корреляции g(y) и η̂ (Ferrari & Cribari-Neto 2004, разд. 3)."""
    gy = np.asarray(link(y))
    return float(np.corrcoef(gy, fit["eta"])[0, 1] ** 2) if np.ptp(fit["eta"]) > 0 else 0.0


def quantile_residuals(y: np.ndarray, mu: np.ndarray, nu: float) -> np.ndarray:
    """Φ⁻¹(F_Beta(y; μν, (1 − μ)ν)) — при верной модели N(0, 1)."""
    u = stats.beta.cdf(y, mu * nu, (1 - mu) * nu)
    return stats.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))


# --- Метод каталога -------------------------------------------------------------------


def beta_regression(
    values: list[float],
    factor_a: list[str] | None = None,
    factor_b: list[str] | None = None,
    covariate: list | None = None,
    block: list[str] | None = None,
    link: str = "logit",
    response_scale: str = "auto",
    covariate_transform: str = "none",
    covariate_offset: float = 0.0,
    interactions: str = "yes",
    x_predict: str = "",
    alpha: float = 0.05,
    column_names: dict[str, str] | None = None,
) -> StatResult:
    """Бета-регрессия доли (0–1 или %) с постоянной точностью ν: LR-тесты, предсказания."""
    if link not in _LINKS or response_scale not in _SCALES or interactions not in _YES_NO \
            or not 0 < alpha < 1:
        raise ValueError(f"link ∈ {tuple(_LINKS)}, response_scale ∈ {_SCALES}")
    slots = {"blk": block, "A": factor_a, "B": factor_b, "x": covariate}
    frame, dropped = _collect([float(v) if v not in ("", None) else np.nan for v in values],
                              slots, None, 0)
    factors = [k for k in ("blk", "A", "B") if slots[k] is not None]
    variates = ["x"] if covariate is not None else []
    names = _names(column_names, factors, variates)
    result = _new_result("beta_regression", frame, {"alpha": alpha, "transform_kind": "none",
                                                    "offset": 0.0},
                         link=link, column_names=names)
    if dropped:
        result.add_warning("missing_dropped", f"Удалено строк с пропусками: {dropped}",
                           Severity.INFO)
    if refuse_constant(result, frame["y"]):  # пустая таблица — тоже отказ
        return result
    y = prepare_response(frame["y"].to_numpy(float), response_scale, result)
    if y is None or not _check_terms(frame, factors, variates, result) or (
            variates and not _transform_column(frame, "x", covariate_transform,
                                               covariate_offset, result)):
        return result
    frame["y"] = y
    spec = {"terms": model_terms(factors, variates, interactions == "yes"),
            "transform": (covariate_transform, covariate_offset), "x_predict": x_predict,
            "raw_x": _raw_covariate(covariate, frame)}
    _analyse(BetaFit(frame, factors, variates, link), spec, names, result)
    return result


def _analyse(model: BetaFit, spec: dict, names: dict[str, str], result: StatResult) -> None:
    """Подгонка полной модели, тесты, предсказания, остатки и статистики."""
    alpha, terms = result.parameters["alpha"], spec["terms"]
    full, null = model.fit(terms), model.fit([])
    if not full["converged"]:
        result.add_warning("beta_not_converged", "Оценивание не сошлось: возможно, доли "
                           "почти постоянны в целой группе.", Severity.WARNING)
    note_confounded(full, names, result)
    lr = max(2 * (full["llf"] - null["llf"]), 0.0)
    df = full["k"] - null["k"]
    preds = factor_predictions(model, full, _FIXED, names, alpha)
    result.parameters.update({
        "terms": [_label(t, names) for t in terms], "term_tests": lr_tests(model, terms, names),
        "parameter_tests": parameter_rows(model, full, names, alpha),
        "precision": precision(full, alpha),
        "factor_predictions": [{k: v for k, v in p.items() if k != "row"} for p in preds],
        "comparisons": comparisons(preds, full, _FIXED, model.link_name, alpha)})
    _covariate_outputs(model, full, spec, result)
    _residuals_and_stats(model, full, null, {"lr": lr, "df": df,
                                             "p": float(stats.chi2.sf(lr, df))}, result)


def _covariate_outputs(model: BetaFit, fit: dict, spec: dict, result: StatResult) -> None:
    """Кривая доли по исходной ковариате и предсказания в заданных точках."""
    if not any("x" in t for t in fit["terms"]):
        return
    alpha = result.parameters["alpha"]
    points = parse_numbers(spec["x_predict"])
    result.parameters["predictions"] = covariate_predictions(model, fit, _FIXED, points,
                                                             spec["transform"], alpha)
    result.parameters["curve"] = _curve(model, fit, _FIXED, spec["raw_x"], spec["transform"],
                                        alpha)
    result.parameters["points"] = {"x": spec["raw_x"].tolist(),
                                   "y": model.frame["y"].tolist()}


def _residuals_and_stats(model: BetaFit, fit: dict, null: dict, test: dict,
                         result: StatResult) -> None:
    """Квантильные остатки (Q-Q, против μ̂), ν, псевдо-R², log L, AIC, оценки."""
    y = model.frame["y"].to_numpy(float)
    prec = result.parameters["precision"]
    r = quantile_residuals(y, fit["mu"], prec["nu"])
    qq = qq_standard_normal(r.tolist())
    result.parameters["plots"] = {
        "residual_vs_fitted": {"fitted": fit["mu"].tolist(), "residuals": r.tolist()},
        "glm_diagnostics": {"quantile_qq": qq} if qq else {}}
    result.p_value = test["p"]
    result.statistics.update({
        "precision": prec["nu"], "pseudo_r2": pseudo_r2(y, fit, model.family.link),
        "loglik": fit["llf"], "null_loglik": null["llf"],
        "aic": 2 * (fit["k"] + 1) - 2 * fit["llf"],
        "lr_model": test["lr"], "df_model": test["df"], "p_model": test["p"]})
    alpha = result.parameters["alpha"]
    for row in result.parameters["parameter_tests"]:
        result.estimates.append(Estimate(name=row["term"], value=row["estimate"],
                                         ci_lower=row["ci_lower"], ci_upper=row["ci_upper"],
                                         ci_level=1 - alpha, std_error=row["se"]))
