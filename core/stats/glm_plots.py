"""Диагностика моделей для счётов и долей, где обычные остатки малоинформативны.

- Висячая ротограмма (Kleiber & Zeileis 2016): √ наблюдённых частот каждого
  значения 0, 1, 2, … подвешены к √ ожидаемых по модели — видны избыток нулей
  и сверхдисперсия.
- Остатки по интервалам (binned residuals, Gelman & Hill 2007, гл. 5.6): для
  долей и 0/1 — средний остаток в группах близких предсказаний с ±2 SE.
- Рандомизированные квантильные остатки (Dunn & Smyth 1996): при верной
  модели в точности N(0, 1) для любого распределения — Q-Q с полосой читается
  как у линейной модели (идея DHARMa, Hartig).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import stats

from core.stats.plotdata import qq_standard_normal

MAX_COUNT = 60      # больше — ротограмма нечитаема, частоты по одному значению малы
QUANTILE_SEED = 20261213
Cdf = Callable[[np.ndarray], np.ndarray]


def count_distribution(mu: np.ndarray, nb_alpha: float | None = None,
                       zero_pi: float = 0.0) -> tuple[Cdf, Cdf]:
    """pmf(k) и cdf(k) для каждого наблюдения: Пуассон или NB2 (Var = μ + αμ²),
    с раздуванием нулей π. k — массив той же длины, что μ (или скаляр)."""
    if nb_alpha and nb_alpha > 0:
        n = 1.0 / nb_alpha
        base_pmf = lambda k: stats.nbinom.pmf(k, n, n / (n + mu))  # noqa: E731
        base_cdf = lambda k: stats.nbinom.cdf(k, n, n / (n + mu))  # noqa: E731
    else:
        base_pmf = lambda k: stats.poisson.pmf(k, mu)  # noqa: E731
        base_cdf = lambda k: stats.poisson.cdf(k, mu)  # noqa: E731
    if zero_pi <= 0:
        return base_pmf, base_cdf
    return (lambda k: zero_pi * (np.asarray(k) == 0) + (1 - zero_pi) * base_pmf(k),
            lambda k: np.where(np.asarray(k) < 0, 0.0, zero_pi + (1 - zero_pi) * base_cdf(k)))


def binomial_distribution(p: np.ndarray, m: np.ndarray) -> tuple[Cdf, Cdf]:
    return (lambda k: stats.binom.pmf(k, m, p), lambda k: stats.binom.cdf(k, m, p))


def rootogram(y: np.ndarray, pmf: Cdf) -> dict[str, Any] | None:
    """Наблюдённые и ожидаемые частоты значений 0…max(y) (+1 за краем)."""
    y = np.asarray(y, dtype=float)
    if y.size == 0 or np.any(y != np.round(y)) or y.max() > MAX_COUNT:
        return None
    ks = np.arange(0, int(y.max()) + 2)
    observed = [int((y == k).sum()) for k in ks]
    expected = [float(np.sum(pmf(np.full(y.size, k)))) for k in ks]
    return {"k": ks.tolist(), "observed": observed, "expected": expected}


def quantile_residuals(y: np.ndarray, cdf: Cdf) -> np.ndarray:
    """r = Φ⁻¹(u), u ~ U(F(y − 1), F(y)); фиксированное зерно — картинка не
    меняется от запуска к запуску."""
    y = np.asarray(y, dtype=float)
    lo, hi = cdf(y - 1), cdf(y)
    u = lo + np.random.default_rng(QUANTILE_SEED).uniform(size=y.size) * (hi - lo)
    return stats.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))


def quantile_qq(y: np.ndarray, cdf: Cdf) -> dict[str, Any] | None:
    """Q-Q квантильных остатков против N(0, 1): линия y = x (не по выборке)."""
    return qq_standard_normal(quantile_residuals(y, cdf).tolist())


def binned_residuals(y: np.ndarray, m: np.ndarray, p: np.ndarray) -> dict[str, Any] | None:
    """Группы по возрастанию предсказанной доли (≈ √n групп, 3–20): средняя
    доля-остаток y/m − p и граница ±2 SE; при верной модели ~95 % внутри."""
    y, m, p = (np.asarray(a, dtype=float) for a in (y, m, p))
    n = y.size
    if n < 12:
        return None
    k = int(np.clip(round(np.sqrt(n)), 3, 20))
    order = np.argsort(np.round(p, 10), kind="stable")  # равные доли расходятся в последнем знаке: порядок — строк файла
    bins = []
    for idx in np.array_split(order, k):
        trials = m[idx].sum()
        if trials <= 0:
            continue
        resid = float((y[idx] - m[idx] * p[idx]).sum() / trials)
        se = float(np.sqrt((m[idx] * p[idx] * (1 - p[idx])).sum()) / trials)
        bins.append([float(np.average(p[idx], weights=m[idx])), resid, 2 * se, int(idx.size)])
    return {"bins": bins} if len(bins) >= 3 else None


def count_plots(y: np.ndarray, mu: np.ndarray, nb_alpha: float | None = None,
                zero_pi: float = 0.0) -> dict[str, Any]:
    """Ротограмма и Q-Q квантильных остатков для счётов."""
    pmf, cdf = count_distribution(np.asarray(mu, dtype=float), nb_alpha, zero_pi)
    out: dict[str, Any] = {}
    if root := rootogram(y, pmf):
        out["rootogram"] = root
    if qq := quantile_qq(y, cdf):
        out["quantile_qq"] = qq
    return out


def binomial_plots(y: np.ndarray, m: np.ndarray, mu: np.ndarray) -> dict[str, Any]:
    """Остатки по интервалам и Q-Q квантильных остатков для долей (μ — в счётах)."""
    m = np.asarray(m, dtype=float)
    p = np.clip(np.asarray(mu, dtype=float) / m, 1e-12, 1 - 1e-12)
    out: dict[str, Any] = {}
    if binned := binned_residuals(y, m, p):
        out["binned"] = binned
    if qq := quantile_qq(y, binomial_distribution(p, m)[1]):
        out["quantile_qq"] = qq
    return out
