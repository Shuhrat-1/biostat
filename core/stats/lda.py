"""Канонический дискриминантный анализ (LDA): комбинации откликов, лучше всего разделяющие группы.

Решается обобщённая задача Hv = w·S_w·v, где H — межгрупповая SSCP, S_w = E/(N − t) —
общая внутригрупповая ковариация; v нормированы так, что внутригрупповая дисперсия счетов
равна 1 (как scaling в MASS::lda). Собственные значения E⁻¹H — ℓ = w/(N − t); доля следа —
ℓₖ/Σℓ, каноническая корреляция — √(ℓ/(1 + ℓ)). Значимость функций — последовательный
χ² Бартлетта для Λ = Π(1/(1 + ℓᵢ)) по функциям k…s [предл.: Fisher 1936; Bartlett 1947].

Стандартизованные коэффициенты — v·sd_w (вклад отклика при прочих), структурные —
корреляции откликов со счетами по всей выборке (как candisc). Знак функции произволен:
наибольший по модулю стандартизованный коэффициент делается положительным.
Классификация — по скользящему исключению (каждая строка — по правилу без неё; априорные
вероятности — доли групп), как MASS::lda(CV = TRUE) [предл.: Lachenbruch & Mickey 1968].
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import linalg, stats

from core.report.schema import Severity, StatResult

MAX_SCORES = 3


def discriminant_analysis(table: Any, group: str, block: str | None = None, responses: str = "",
                          alpha: float = 0.05) -> StatResult:
    """Канонические функции, их значимость, коэффициенты, центроиды и классификация (ЛОО)."""
    from core.stats.batch import _responses
    from core.stats.manova import _complete, _sscp

    result = StatResult(method="discriminant_analysis")
    names = _responses(table, responses, {group})
    if len(names) < 2:
        result.add_warning("lda_few_responses", "Нужно хотя бы 2 отклика.", Severity.ERROR)
        return result
    y, g, _ = _complete(table, names, group, None)
    levels = list(dict.fromkeys(g))
    n, p, t = len(y), len(names), len(levels)
    if t < 2 or min(int(np.sum(g == lv)) for lv in levels) < 2:
        result.add_warning("lda_small_groups", "Нужно хотя бы 2 группы по 2 строки.", Severity.ERROR)
        return result
    h, e, _, df_e = _sscp(y, g, None)
    size = np.sqrt(np.where(np.diag(e) > 0, np.diag(e), 1.0))  # единицы откликов не важны
    if df_e < p or np.linalg.matrix_rank(e / np.outer(size, size)) < p:
        result.add_warning("lda_singular", f"Внутригрупповая матрица вырождена: строк {n}, откликов {p} "
                           "(или отклики линейно связаны).", Severity.ERROR, params={"n": n, "p": p})
        return result
    _fill(result, y, g, levels, names, h, e, alpha)
    return result


def _fill(result: StatResult, y: np.ndarray, g: np.ndarray, levels: list[str], names: list[str],
          h: np.ndarray, e: np.ndarray, alpha: float) -> None:
    n, p, t = len(y), len(names), len(levels)
    s = min(p, t - 1)
    sd_w = np.sqrt(np.diag(e / (n - t)))
    unit = np.outer(sd_w, sd_w)
    w, v = linalg.eigh(h / unit, e / (n - t) / unit)
    v = v / sd_w[:, None]
    order = np.argsort(w)[::-1][:s]
    ell, v = w[order] / (n - t), v[:, order]
    std = v * sd_w[:, None]
    flip = np.sign(std[np.argmax(np.abs(std), axis=0), np.arange(s)])
    v, std = v * flip, std * flip
    scores = (y - y.mean(axis=0)) @ v
    lds = [f"LD{k + 1}" for k in range(s)]
    structure = np.array([[np.corrcoef(y[:, j], scores[:, k])[0, 1] for k in range(s)] for j in range(p)])
    result.n = n
    result.parameters.update({
        "variables": names, "levels": levels, "sizes": {lv: int(np.sum(g == lv)) for lv in levels},
        "alpha": alpha, "functions": _functions(ell, n, p, t),
        "standardized": _rows(names, std, lds), "structure": _rows(names, structure, lds),
        "raw": _rows(names, v, lds),
        "centroids": [{"group": lv, **{c: float(scores[g == lv, k].mean()) for k, c in enumerate(lds)}}
                      for lv in levels],
        "scores": [{"group": str(gi), **{c: float(scores[i, k]) for k, c in enumerate(lds[:MAX_SCORES])}}
                   for i, gi in enumerate(g)],
    })
    result.parameters.update(_loo((y - y.mean(axis=0)) / sd_w, g, levels))
    fn = result.parameters["functions"]
    result.p_value = fn[0]["p"]
    result.statistics.update({"n_functions": s, "pct_ld1": fn[0]["percent"], "cancor_1": fn[0]["cancor"],
                              "loo_accuracy": result.parameters["loo_accuracy"]})


def _rows(names: list[str], m: np.ndarray, lds: list[str]) -> list[dict]:
    return [{"variable": nm, **{c: float(m[j, k]) for k, c in enumerate(lds)}} for j, nm in enumerate(names)]


def _functions(ell: np.ndarray, n: int, p: int, t: int) -> list[dict]:
    """Функции: ℓ, доля следа, каноническая r и последовательный χ² Бартлетта (функции k…s)."""
    rows = []
    for k in range(len(ell)):
        lam = float(np.prod(1 / (1 + ell[k:])))
        chi2 = -(n - 1 - (p + t) / 2) * np.log(lam)
        df = (p - k) * (t - k - 1)
        rows.append({"function": f"LD{k + 1}", "eigenvalue": float(ell[k]),
                     "percent": float(100 * ell[k] / ell.sum()), "cancor": float(np.sqrt(ell[k] / (1 + ell[k]))),
                     "wilks": lam, "chi2": float(chi2), "df": float(df), "p": float(stats.chi2.sf(chi2, df))})
    return rows


def _loo(y: np.ndarray, g: np.ndarray, levels: list[str]) -> dict:
    """Классификация по скользящему исключению: линейное правило с общей ковариацией без строки i."""
    n, t, own = len(y), len(levels), np.array([levels.index(x) for x in g])
    sizes = np.bincount(own, minlength=t)
    means = np.array([y[own == k].mean(axis=0) for k in range(t)])
    dev = y - means[own]
    inv = np.linalg.inv(dev.T @ dev)
    # Без строки i: среднее её группы сдвигается, а W теряет c·e·eᵀ, c = n_g/(n_g − 1) — формула Шермана–Моррисона.
    c = sizes[own] / (sizes[own] - 1)
    gaps = means[None, :, :] - y[:, None, :]
    gaps[np.arange(n), own] = -c[:, None] * dev
    turned = dev @ inv
    shrink = c / (1 - c * np.einsum("ij,ij->i", turned, dev))
    distance = np.einsum("ikj,jl,ikl->ik", gaps, inv, gaps, optimize=True) + shrink[:, None] * np.einsum("ikj,ij->ik", gaps, turned) ** 2
    score = -0.5 * (n - 1 - t) * distance + np.log(sizes / n)
    table = np.zeros((t, t), dtype=int)
    np.add.at(table, (own, np.argmax(score, axis=1)), 1)
    correct = int(np.trace(table))
    return {"confusion": {"levels": levels, "counts": table.tolist()}, "loo_correct": correct,
            "loo_accuracy": correct / n}
