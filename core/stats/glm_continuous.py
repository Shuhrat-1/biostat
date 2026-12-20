"""GLM для непрерывного отклика: гамма, обратное гауссовское, Твиди.

- Дисперсия Var(Y) = φ·V(μ): гамма V = μ² (постоянный CV), обратное гауссовское
  V = μ³, Твиди V = μ^p, 1 < p < 2 — сложное пуассоново-гамма распределение с массой
  в нуле P(Y = 0) = exp(−μ^(2−p)/(φ(2−p))) [предл.: McCullagh & Nelder 1989, гл. 8;
  Jørgensen 1997; Dunn & Smyth 2018, гл. 11–12].
- Степень p Твиди — по профилю правдоподобия: для каждого p — подгонка GLM и φ по
  максимуму правдоподобия; плотность — ряд Дана–Смита (statsmodels, функция Райта
  scipy). Точки, где ряд не сошёлся (±∞, NaN — при малом p), отбрасываются
  [предл.: Dunn & Smyth 2005; R tweedie::tweedie.profile].
- Квантильные остатки r = Φ⁻¹(F(y; μ̂, φ̂)): точные для гаммы и обратного
  гауссовского, у Твиди в нуле — рандомизированные [предл.: Dunn & Smyth 1996].
- Выбор семейства — закон Тейлора: lg s² = a + b·lg ȳ по ячейкам; b ≈ 1, 2, 3
  [предл.: Taylor 1961; Welham стр. 115].
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import statsmodels.api as sm
from scipy import optimize, stats

from core.stats.glm_plots import QUANTILE_SEED
from core.stats.plotdata import qq_standard_normal

CONTINUOUS = ("gamma", "inverse_gaussian", "tweedie")
P_GRID = tuple(round(1.05 + 0.05 * k, 2) for k in range(19))  # 1.05 … 1.95
_PHI_BOUNDS = (-12.0, 12.0)  # ln φ
MIN_CELL = 3  # наблюдений в ячейке для закона Тейлора


def tweedie_family(p: float, link: Any) -> sm.families.Family:
    return sm.families.Tweedie(var_power=p, link=link)


def tweedie_loglik(y: np.ndarray, mu: np.ndarray, p: float, phi: float) -> float:
    """Логарифм правдоподобия Твиди (точная плотность, не EQL); ±∞/NaN — ряд не сошёлся."""
    ll = tweedie_family(p, sm.families.links.Log()).loglike_obs(y, mu, scale=phi)
    return float(np.sum(ll))


def phi_ml(y: np.ndarray, mu: np.ndarray, p: float) -> tuple[float, float]:
    """φ по максимуму правдоподобия при данных μ и p: (φ, log L)."""
    def nll(lp: float) -> float:
        value = tweedie_loglik(y, mu, p, float(np.exp(lp)))
        return -value if np.isfinite(value) else 1e300
    best = optimize.minimize_scalar(nll, bounds=_PHI_BOUNDS, method="bounded",
                                    options={"xatol": 1e-6})
    phi = float(np.exp(best.x))
    return phi, tweedie_loglik(y, mu, p, phi)


def _profile_point(fit_at: Callable[[float], np.ndarray], y: np.ndarray, p: float) -> dict:
    mu = fit_at(p)
    phi, ll = phi_ml(y, mu, p)
    return {"p": p, "loglik": ll, "phi": phi}


def tweedie_profile(fit_at: Callable[[float], np.ndarray], y: np.ndarray,
                    level: float = 0.95) -> dict:
    """Профиль log L по сетке p, уточнение максимума и ДИ по χ²₁ (отношение правдоподобий).

    fit_at(p) — μ̂ полной модели при степени p. Возвращает p̂, φ̂ (МП), ДИ, точки профиля,
    число отброшенных точек и признак «максимум на краю сетки».
    """
    points = [_profile_point(fit_at, y, p) for p in P_GRID]
    good = [pt for pt in points if np.isfinite(pt["loglik"]) and pt["loglik"] < 1e290]
    if len(good) < 3:
        return {"ok": False, "dropped": len(points) - len(good)}
    k = int(np.argmax([pt["loglik"] for pt in good]))
    lo, hi = good[max(k - 1, 0)]["p"], good[min(k + 1, len(good) - 1)]["p"]
    best = optimize.minimize_scalar(lambda p: -_safe(_profile_point(fit_at, y, p)["loglik"]),
                                    bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    top = _profile_point(fit_at, y, float(best.x))
    if not np.isfinite(top["loglik"]) or top["loglik"] < good[k]["loglik"]:
        top = good[k]
    cut = top["loglik"] - stats.chi2.ppf(level, 1) / 2
    return {"ok": True, "p_hat": top["p"], "phi_ml": top["phi"], "loglik": top["loglik"],
            "ci": _profile_ci(good, top, cut), "cut": cut, "level": level,
            "points": [{"var_power": pt["p"], "loglik": pt["loglik"]} for pt in good],
            "dropped": len(points) - len(good),
            "at_edge": top["p"] <= good[0]["p"] + 1e-9 or top["p"] >= good[-1]["p"] - 1e-9}


def _safe(v: float) -> float:
    return v if np.isfinite(v) and v < 1e290 else -1e300


def _profile_ci(good: list[dict], top: dict, cut: float) -> list[float | None]:
    """Границы ДИ: линейная интерполяция профиля через уровень cut по обе стороны от p̂."""
    pts = sorted(good + [top], key=lambda pt: pt["p"])
    ps, ll = np.array([pt["p"] for pt in pts]), np.array([pt["loglik"] for pt in pts])
    i = int(np.argmin(np.abs(ps - top["p"])))
    return [_crossing(ps[:i + 1][::-1], ll[:i + 1][::-1], cut), _crossing(ps[i:], ll[i:], cut)]


def _crossing(ps: np.ndarray, ll: np.ndarray, cut: float) -> float | None:
    """Первое пересечение уровня cut, идя от максимума; None — профиль не опустился до cut."""
    for j in range(1, len(ps)):
        if ll[j] < cut <= ll[j - 1]:
            return float(ps[j - 1] + (ps[j] - ps[j - 1]) * (ll[j - 1] - cut) / (ll[j - 1] - ll[j]))
    return None


# --- Квантильные остатки ------------------------------------------------------------


def continuous_cdf(distribution: str, mu: np.ndarray, phi: float, p: float | None = None
                   ) -> Callable[[np.ndarray], np.ndarray]:
    """F(y) для каждого наблюдения: гамма (форма 1/φ), обратное гауссовское (Var = φμ³),
    Твиди — P(0) + ∫₀^y f численно."""
    mu = np.asarray(mu, dtype=float)
    if distribution == "gamma":
        return lambda y: stats.gamma.cdf(y, a=1 / phi, scale=mu * phi)
    if distribution == "inverse_gaussian":
        return lambda y: stats.invgauss.cdf(y, mu=mu * phi, scale=1 / phi)
    return lambda y: _tweedie_cdf(np.asarray(y, dtype=float), mu, float(p), phi)


def _tweedie_cdf(y: np.ndarray, mu: np.ndarray, p: float, phi: float) -> np.ndarray:
    """Сложное пуассоново-гамма: Y = G₁ + … + G_N, N ~ Pois(λ), G ~ Gamma(α, γ);
    F(y) = Σₙ Pois(n; λ)·F_Gamma(y; nα, γ) — ряд обрезан, где хвост Пуассона < 1e-12."""
    lam = mu ** (2 - p) / (phi * (2 - p))
    shape, scale = (2 - p) / (p - 1), phi * (p - 1) * mu ** (p - 1)
    top = int(np.max(lam + 12 * np.sqrt(lam) + 30))
    n = np.arange(1, top + 1)[:, None]
    weights = stats.poisson.pmf(n, lam[None, :])
    gam = stats.gamma.cdf(np.maximum(y, 0)[None, :], n * shape, scale=scale[None, :])
    out = stats.poisson.pmf(0, lam) + np.sum(weights * gam, axis=0)
    return np.clip(np.where(y < 0, 0.0, out), 0.0, 1.0)


def continuous_quantile_residuals(y: np.ndarray, cdf: Callable[[np.ndarray], np.ndarray],
                                  zero_mass: np.ndarray | None = None) -> np.ndarray:
    """Φ⁻¹(F(y)); в нуле Твиди u ~ U(0, P(0)) — с фиксированным зерном."""
    y = np.asarray(y, dtype=float)
    u = cdf(y)
    if zero_mass is not None and np.any(y == 0):
        rng = np.random.default_rng(QUANTILE_SEED)
        zeros = y == 0
        u = np.where(zeros, rng.uniform(size=y.size) * zero_mass, u)
    return stats.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))


def zero_mass(mu: np.ndarray, p: float, phi: float) -> np.ndarray:
    return np.exp(-np.asarray(mu, dtype=float) ** (2 - p) / (phi * (2 - p)))


# --- Закон Тейлора и нули ---------------------------------------------------------


def mean_variance(y: np.ndarray, cells: list[str]) -> dict[str, Any] | None:
    """lg s² против lg ȳ по ячейкам (≥ 3 наблюдений, ȳ > 0, s² > 0) и наклон b с 95 % ДИ."""
    y, cells = np.asarray(y, dtype=float), np.asarray(cells)
    rows = []
    for c in dict.fromkeys(cells.tolist()):
        v = y[cells == c]
        if v.size >= MIN_CELL and v.mean() > 0 and v.var(ddof=1) > 0:
            rows.append({"cell": str(c), "n": int(v.size), "mean": float(v.mean()),
                         "variance": float(v.var(ddof=1))})
    if len(rows) < 3:
        return None
    lx = np.log10([r["mean"] for r in rows])
    ly = np.log10([r["variance"] for r in rows])
    if np.ptp(lx) <= 0:
        return None
    fit = stats.linregress(lx, ly)
    t = stats.t.ppf(0.975, len(rows) - 2) if len(rows) > 2 else float("nan")
    return {"cells": rows, "slope": float(fit.slope), "intercept": float(fit.intercept),
            "slope_lower": float(fit.slope - t * fit.stderr),
            "slope_upper": float(fit.slope + t * fit.stderr)}


def zero_shares(y: np.ndarray, cells: list[str], p0: np.ndarray) -> list[dict]:
    """Доля нулей по ячейкам: наблюдаемая и средняя P(Y = 0) по модели."""
    y, cells = np.asarray(y, dtype=float), np.asarray(cells)
    out = []
    for c in dict.fromkeys(cells.tolist()):
        m = cells == c
        out.append({"cell": str(c), "n": int(m.sum()), "observed": float(np.mean(y[m] == 0)),
                    "expected": float(np.mean(p0[m]))})
    return out


def family_hint(slope: float | None) -> str | None:
    """Ближайшее семейство по наклону закона Тейлора: 1 — счёты, 2 — гамма, 3 — обратное
    гауссовское."""
    if slope is None or not np.isfinite(slope):
        return None
    options = (("poisson", 1.0), ("gamma", 2.0), ("inverse_gaussian", 3.0))
    return min(options, key=lambda kv: abs(kv[1] - slope))[0]


def continuous_plots(distribution: str, y: np.ndarray, mu: np.ndarray, phi: float,
                     cells: list[str] | None, p: float | None) -> dict[str, Any]:
    """Q-Q квантильных остатков, закон Тейлора (если есть ячейки), доля нулей (Твиди)."""
    out: dict[str, Any] = {}
    p0 = zero_mass(mu, p, phi) if distribution == "tweedie" else None
    r = continuous_quantile_residuals(y, continuous_cdf(distribution, mu, phi, p), p0)
    if qq := qq_standard_normal(r.tolist()):
        out["quantile_qq"] = qq
    if cells is not None:
        if mv := mean_variance(y, cells):
            out["mean_variance"] = mv
        if p0 is not None:
            out["zero_share"] = {"cells": zero_shares(y, cells, p0)}
    return out
