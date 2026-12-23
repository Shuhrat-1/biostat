"""Стьюдентизированный размах (Тьюки, Геймс–Хауэлл) сразу для всех пар.

scipy.stats.studentized_range считает двойной интеграл для каждой пары отдельно, ~5 мс:
100 сортов — 4950 пар — полминуты, в браузере втрое дольше. Здесь интеграл по
положению наименьшего среднего берётся один раз на k и хранится многочленами
Чебышёва, а интеграл по s = χ_df/√df — квадратурой Гаусса–Лежандра для всех пар сразу:

    P(Q > q) = ∫ f(s)·R(q·s) ds,
    R(w) = k·∫ φ(z)·[Φ(−z)^(k−1) − (Φ(−z) − Φ(−z − w))^(k−1)] dz.

R — вероятность, что размах k стандартных нормальных величин больше w; через хвосты Φ
малые P не теряют знаков. Точность проверяют тесты: k = 2 — точная формула через t,
остальное — scipy.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import optimize, special, stats

_WIDTH, _PIECES, _DEGREE = 1.0, 40, 15  # R(w) на [0, 40]: отрезки длины 1, многочлены степени 15
_Z = np.linspace(-24.0, 9.0, 661)  # трапеции с шагом 0.05: для гладкой φ погрешность ниже 1e-15
_X, _W = np.polynomial.legendre.leggauss(128)
_TAIL = 1e-17  # какая часть распределения s отбрасывается с каждой стороны
_FEW_DF = 12
_MAX_NODES, _NEWTON, _STEP = 48, 60, 1e-5
_CHUNK = 4096  # пар за один проход: память 4096 × 128 чисел


def _log_range_sf(w: np.ndarray, k: int) -> np.ndarray:
    """ln R(w) для размаха k независимых N(0, 1)."""
    upper = special.log_ndtr(-_Z)
    ratio = np.exp(special.log_ndtr(-(_Z + w[:, None])) - upper)
    with np.errstate(divide="ignore"):  # w = 0: доля равна 1, логарифм −∞, R = 1
        beyond = -np.expm1((k - 1) * np.log1p(-np.minimum(ratio, 1.0)))
    weight = np.exp(stats.norm.logpdf(_Z) + (k - 1) * upper)
    return np.log(k * (_Z[1] - _Z[0]) * (beyond @ weight))


@lru_cache(maxsize=64)
def _pieces(k: int) -> np.ndarray:
    """Коэффициенты Чебышёва ln R: столбец — отрезок по w."""
    nodes = np.cos(np.pi * (np.arange(_DEGREE + 1) + 0.5) / (_DEGREE + 1))
    w = (np.arange(_PIECES)[:, None] + (nodes + 1) / 2) * _WIDTH
    values = _log_range_sf(w.ravel(), k).reshape(w.shape).T
    return np.linalg.solve(np.polynomial.chebyshev.chebvander(nodes, _DEGREE), values)


def _range_sf_normal(w: np.ndarray, k: int) -> np.ndarray:
    """R(w) по таблице; за её краем вероятность меньше 1e-150."""
    coef = _pieces(k)
    piece = np.minimum((w / _WIDTH).astype(int), _PIECES - 1)
    x = 2 * (w / _WIDTH - piece) - 1
    now, after = np.zeros_like(w), np.zeros_like(w)
    for c in coef[:0:-1]:  # схема Кленшоу: у каждой точки коэффициенты своего отрезка
        now, after = 2 * x * now - after + c[piece], now
    return np.where(w < _PIECES * _WIDTH, np.exp(np.minimum(x * now - after + coef[0][piece], 0.0)), 0.0)


def _chunk_sf(q: np.ndarray, k: int, df: np.ndarray) -> np.ndarray:
    """P(Q > q) для пар с конечными q > 0 и df."""
    root = np.sqrt(df)
    low = stats.chi.ppf(_TAIL, df) / root
    high = np.minimum(stats.chi.isf(_TAIL, df) / root, _PIECES * _WIDTH / q)  # дальше R = 0
    span, u = np.maximum(high - low, 0.0), (_X + 1) / 2
    bend = np.where(df < _FEW_DF, 4, 1)[:, None]  # s ~ u⁴: при малых df плотность s^(df − 1) негладкая у нуля
    s = low[:, None] + span[:, None] * u ** bend
    density = stats.chi.pdf(s * root[:, None], df[:, None]) * root[:, None]
    return span / 2 * ((density * bend * u ** (bend - 1) * _range_sf_normal(q[:, None] * s, k)) @ _W)


def range_sf(q: np.ndarray | float, k: int, df: np.ndarray | float) -> np.ndarray:
    """P(Q > q) — стьюдентизированный размах k средних; q и df — по парам (df может быть общим)."""
    q, df = np.broadcast_arrays(np.asarray(q, float), np.asarray(df, float))
    out = np.where(np.isnan(q) | ~(df > 0), np.nan, np.where(q > 0, 0.0, 1.0))
    todo = np.flatnonzero((np.isfinite(q) & (q > 0) & (df > 0)).ravel())
    flat_q, flat_df, flat = q.ravel(), df.ravel(), out.ravel()
    for start in range(0, todo.size, _CHUNK):
        part = todo[start:start + _CHUNK]
        flat[part] = np.clip(_chunk_sf(flat_q[part], k, flat_df[part]), 0.0, 1.0)
    return flat.reshape(q.shape)


@lru_cache(maxsize=256)
def q_critical(alpha: float, k: int, df: float) -> float:
    """q_{1−α}(k, df): верхняя α-квантиль стьюдентизированного размаха k средних.

    Корень ищется в скобке √2·t(1 − α/2) ≤ q ≤ √2·t(1 − α/(k(k − 1))) [предл.: Hochberg &
    Tamhane 1987, гл. 2 — Тьюки не консервативнее Бонферрони и не либеральнее одиночного t].
    """
    if k < 2 or not 0 < alpha < 1 or not df > 0:
        raise ValueError("k ≥ 2, alpha ∈ (0, 1), df > 0")
    lo = np.sqrt(2) * stats.t.ppf(1 - alpha / 2, df)
    if k == 2:
        return float(lo)
    hi = np.sqrt(2) * stats.t.ppf(1 - alpha / (k * (k - 1)), df)
    return float(optimize.brentq(lambda q: float(range_sf(q, k, df)) - alpha,
                                 lo * (1 - 1e-9), hi * (1 + 1e-9), xtol=1e-10, rtol=1e-12))


def q_criticals(alpha: float, k: int, df: np.ndarray) -> np.ndarray:
    """q_{1−α}(k, df) для каждой пары со своим df (Геймс–Хауэлл).

    Когда разных df много, q считается в узлах Чебышёва по 1/df и интерполируется:
    q от 1/df гладкая, расхождение с прямым счётом меньше 1e-8.
    """
    df = np.asarray(df, float)
    own, where = np.unique(df, return_inverse=True)
    if own.size <= _MAX_NODES:
        return _solve(alpha, k, own)[where].reshape(df.shape)
    low, high = 1 / own[-1], 1 / own[0]
    x = np.cos(np.pi * (np.arange(_MAX_NODES) + 0.5) / _MAX_NODES)
    values = np.log(_solve(alpha, k, 1 / (low + (high - low) * (x + 1) / 2)))
    coef = np.polynomial.chebyshev.chebfit(x, values, _MAX_NODES - 1)
    at = 2 * (1 / df - low) / (high - low) - 1
    return np.exp(np.polynomial.chebyshev.chebval(at, coef))


def _solve(alpha: float, k: int, df: np.ndarray) -> np.ndarray:
    """Ньютон по ln P для всех df сразу; шаг за скобку, которая сужается на каждом шаге, — деление пополам."""
    low = np.sqrt(2) * stats.t.ppf(1 - alpha / 2, df)
    if k == 2:
        return low
    high = np.sqrt(2) * stats.t.ppf(1 - alpha / (k * (k - 1)), df)
    q = high
    for _ in range(_NEWTON):
        gap = np.log(range_sf(q, k, df)) - np.log(alpha)
        low, high = np.where(gap > 0, q, low), np.where(gap > 0, high, q)
        slope = (np.log(range_sf(q * (1 + _STEP), k, df)) - np.log(alpha) - gap) / (q * _STEP)
        step = q - gap / slope
        after = np.where((step >= low) & (step <= high), step, (low + high) / 2)
        if np.all(np.abs(after - q) <= 1e-12 * q):
            break
        q = after
    return q
