"""log f(y | η) и производные для связей GLMM — без потери точности в хвостах.

Через вероятность p формулы у p ≈ 0 и 1 делят ноль на ноль: у cloglog и probit подгонка расходилась или
останавливалась в случайной точке. Здесь всё выражено через отношения Миллса r₁ = d ln F/dη и r₀ = −d ln(1 − F)/dη.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats


def constant(family: str, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Часть log f(y | η), не зависящая от η."""
    if family == "poisson":
        return -special.gammaln(y + 1)
    return special.gammaln(m + 1) - special.gammaln(y + 1) - special.gammaln(m - y + 1)


def loglik(link: str, y: np.ndarray, m: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """log f(y | η) без константы: Пуассон (log) или биномиальное."""
    if link == "log":
        return y * eta - np.exp(np.clip(eta, -700, 300))
    if link == "logit":
        return y * special.log_expit(eta) + (m - y) * special.log_expit(-eta)
    if link == "probit":
        return y * special.log_ndtr(eta) + (m - y) * special.log_ndtr(-eta)
    t = np.exp(np.clip(eta, -700, 50))
    return y * np.log(-np.expm1(-t)) - (m - y) * t


def derivatives(link: str, y: np.ndarray, m: np.ndarray, eta: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """∂log f/∂η, вес Фишера W, наблюдаемая информация D = −∂²log f/∂η² (≥ 0: связи лог-вогнуты) и dW/dη."""
    if link == "log":
        mu = np.exp(np.clip(eta, -700, 300))
        return y - mu, mu, mu, mu
    if link == "logit":
        p, rest = special.expit(eta), special.expit(-eta)
        w = m * p * rest
        return y * rest - (m - y) * p, w, w, w * (rest - p)
    if link == "probit":
        density = stats.norm.logpdf(eta)
        up, down = np.exp(density - special.log_ndtr(eta)), np.exp(density - special.log_ndtr(-eta))
        w = m * up * down
        return (y * up - (m - y) * down, w, y * up * (eta + up) + (m - y) * down * (down - eta),
                w * (down - up - 2 * eta))
    t = np.exp(np.clip(eta, -700, 50))
    up = t / np.expm1(np.minimum(t, 700.0))
    w = m * up * t
    return y * up - (m - y) * t, w, y * up * (t + up - 1) + (m - y) * t, w * (2 - t - up)
