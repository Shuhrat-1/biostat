"""τ Кендалла и прямая Тейла–Сена (решение 22.12.2026, этап 5).

τ-b = S / √(N_x·N_y): S — согласованные пары точек минус несогласованные, N_x и N_y — пары, различные по x и по y
[предл.: Kendall 1938; Kendall 1945]. Когда x — время, это тест Манна–Кендалла на тренд [предл.: Mann 1945].

- P точный, если хотя бы в одной переменной нет совпадений (n ≤ 100) или n ≤ 9; иначе нормальное приближение
  с поправкой на совпадения;
- ДИ τ — дисперсия по самим данным (доли согласия каждой точки) [предл.: Daniels & Kendall 1947], шкала Фишера
  и квантиль t с n − 2 df: по симуляции накрывает 94–98%, формула Филлера при совпадениях — 87–90% [BioStat];
- наклон Тейла–Сена — медиана наклонов всех пар, ДИ — обращение того же теста [предл.: Theil 1950; Sen 1968].
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats import rank_exact
from core.stats.correlation import _ALTERNATIVES, _guard
from core.stats.regression import _clean_xy

_MAX_SLOPES_N = 2000  # точек больше — наклонов всех пар слишком много для памяти браузера [BioStat]


def kendall_correlation(x: np.ndarray | list[float], y: np.ndarray | list[float], alternative: str = "two-sided",
                        ci_level: float = 0.95) -> StatResult:
    """τ-b Кендалла с P и ДИ, наклон Тейла–Сена; пары с пропуском удаляются."""
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative ∈ {_ALTERNATIVES}")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level должен быть в (0, 1)")
    cx, cy, n_dropped = _clean_xy(x, y)
    result = StatResult(method="kendall_correlation", n=cx.size, parameters={"alternative": alternative, "ci_level": ci_level})
    if n_dropped:
        result.add_warning("missing_dropped", f"Удалено пар с пропусками: {n_dropped}", Severity.INFO)
    if not _guard(cx, cy, result):
        return result
    _fill(result, cx, cy)
    return result


def _fill(result: StatResult, x: np.ndarray, y: np.ndarray) -> None:
    par = result.parameters
    parts = concordance(x, y)
    tau = tau_b(parts)
    exact = rank_exact.kendall_p(x, y, par["alternative"])
    result.p_value = float(stats.kendalltau(x, y, method="asymptotic", alternative=par["alternative"]).pvalue) if exact is None else exact
    n, c, d = x.size, _pairs(parts["agree"]), _pairs(parts["differ"])
    lower, upper = tau_ci(parts, tau, par["ci_level"])
    result.statistics = {"tau_b": tau, "n_concordant": c, "n_discordant": d, "n_tied": n * (n - 1) // 2 - c - d}
    par.update({"p_method": "exact" if exact is not None else "normal" if n > rank_exact.MAX_RANK_SUM_N else "ties", "tau": {"estimate": tau, "ci_lower": lower, "ci_upper": upper},
                "x": x.tolist(), "y": y.tolist()})
    if n <= _MAX_SLOPES_N:
        par["line"] = sen_line(x, y, par["ci_level"])
        result.statistics["sen_slope"] = par["line"]["slope"]
    else:
        result.add_warning("kendall_many", f"Точек больше {_MAX_SLOPES_N}: прямая Тейла–Сена не строится", Severity.INFO,
                           params={"n": n, "limit": _MAX_SLOPES_N})
    if lower is not None and par["alternative"] == "two-sided" and (result.p_value < 1 - par["ci_level"]) == (lower <= 0 <= upper):
        result.add_warning("kendall_ci_differs", "P и ДИ τ у границы расходятся: P предполагает независимость, ДИ — нет", Severity.INFO)
    result.add_warning("kendall_monotonic", "τ измеряет монотонную связь; корреляция не означает причинности", Severity.INFO)


# --- τ -------------------------------------------------------------------------------


def concordance(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Для каждой точки: с каким числом других она согласована, не согласована, различается по x и по y."""
    out = {k: np.zeros(x.size) for k in ("agree", "differ", "x", "y")}
    for i in range(x.size):  # построчно: матрица всех пар не нужна
        dx, dy = np.sign(x - x[i]), np.sign(y - y[i])
        out["agree"][i], out["differ"][i] = np.sum(dx * dy > 0), np.sum(dx * dy < 0)
        out["x"][i], out["y"][i] = np.sum(dx != 0), np.sum(dy != 0)
    return out


def _pairs(counts: np.ndarray) -> int:
    """Число пар по числу партнёров каждой точки."""
    return int(round(counts.sum() / 2))


def tau_b(parts: dict[str, np.ndarray]) -> float:
    return float((parts["agree"] - parts["differ"]).sum() / np.sqrt(parts["x"].sum() * parts["y"].sum()))


def tau_ci(parts: dict[str, np.ndarray], tau: float, level: float) -> tuple[float | None, float | None]:
    """ДИ τ-b: вклад каждой точки в S, N_x и N_y → SE, дальше artanh и t; None — |τ| = 1 или точек меньше 5."""
    n = parts["x"].size
    if n < 5 or abs(tau) > 1 - 1e-12:
        return None, None
    h, hx, hy = ((v / (n - 1)) for v in (parts["agree"] - parts["differ"], parts["x"], parts["y"]))
    part = h / np.sqrt(hx.mean() * hy.mean()) - tau / 2 * (hx / hx.mean() + hy / hy.mean())
    se = 2 * float(part.std(ddof=1)) / np.sqrt(n)
    if se < 1e-12:
        return None, None
    half = stats.t.ppf(0.5 + level / 2, n - 2) * se / (1 - tau**2)
    return float(np.tanh(np.arctanh(tau) - half)), float(np.tanh(np.arctanh(tau) + half))


# --- Прямая Тейла–Сена ------------------------------------------------------------------


def sen_line(x: np.ndarray, y: np.ndarray, level: float) -> dict[str, float | None]:
    """Медиана наклонов пар с разными x, свободный член — медиана y − b·x, ДИ наклона — k-й с краёв."""
    i, j = np.triu_indices(x.size, 1)
    dx = x[j] - x[i]
    keep = dx != 0
    slopes = np.sort((y[j] - y[i])[keep] / dx[keep])
    b, k = float(np.median(slopes)), _outer(x, slopes.size, level)
    lower, upper = (float(slopes[k - 1]), float(slopes[-k])) if k >= 1 else (None, None)
    return {"slope": b, "intercept": float(np.median(y - b * x)), "ci_lower": lower, "ci_upper": upper, "k": k, "n_slopes": slopes.size}


def _outer(x: np.ndarray, m: int, level: float) -> int:
    """k: вероятность, что несогласованных пар меньше k, не больше (1 − level)/2; точно при n ≤ 100."""
    sizes = np.unique(x, return_counts=True)[1]
    if x.size <= rank_exact.MAX_RANK_SUM_N:
        below = np.cumsum(rank_exact.discordant_distribution(sizes.tolist()))
        return int(np.searchsorted(below, (1 - level) / 2, side="right"))
    v = lambda t: t * (t - 1) * (2 * t + 5)  # noqa: E731
    spread = np.sqrt((v(x.size) - v(sizes).sum()) / 18)
    return max(0, int(np.floor((m - stats.norm.ppf(0.5 + level / 2) * spread) / 2)))
