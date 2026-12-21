"""Метод главных компонент (PCA): структура многих числовых откликов без деления на группы.

Расчёт — SVD центрированной (по умолчанию и стандартизованной) матрицы X (n × p):
X = U·S·Vᵀ, собственные значения λₖ = sₖ² / (n − 1), счета — U·S, собственные векторы — V,
нагрузки (корреляции переменной с компонентой при стандартизации) — Vₖ·√λₖ / sd.
Совпадает с ``prcomp(X, scale. = TRUE)`` в R; знак компоненты произволен, поэтому он
фиксируется: наибольшая по модулю координата собственного вектора — положительная.

Число компонент — два правила: Кайзер (λ > среднего λ; при стандартизации это λ > 1)
и сломанная трость (доля λₖ больше ожидаемой при случайном делении: Σᵢ₌ₖᵖ 1/i / p)
[предл.: Kaiser 1960; Jackson 1993]. Группы в расчёт не входят — только цвет точек.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from core.report.schema import Severity, StatResult

SCALES = ("correlation", "covariance")
MAX_SCORES = 6  # счета наблюдений в результате (выгрузка) — первые компоненты



def constant_columns(x: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Постоянные колонки с допуском на округление: среднее одинаковых чисел даёт SD ~1e-15, не 0."""
    return sd <= 1e-12 * np.maximum(1.0, np.abs(x).max(axis=0))

def principal_components(table: Any, group: str | None = None, variables: str = "",
                         scale: str = "correlation") -> StatResult:
    """PCA выбранных числовых колонок (пусто — все числовые, кроме группы)."""
    from core.stats.batch import _responses

    if scale not in SCALES:
        raise ValueError(f"scale ∈ {', '.join(SCALES)}")
    result = StatResult(method="principal_components")
    names = _responses(table, variables, {group})
    if len(names) < 2:
        result.add_warning("pca_few_variables", "Нужно хотя бы 2 числовые колонки.", Severity.ERROR)
        return result
    x, labels = _complete_rows(table, names, group)
    n, p = x.shape
    if n < 3:
        result.add_warning("pca_few_rows", f"Полных строк {n}: нужно хотя бы 3.", Severity.ERROR,
                           params={"n": n, "p": p})
        return result
    if n <= p:
        result.add_warning("pca_wide", f"Строк ({n}) не больше, чем колонок ({p}): компонент не больше"
                           f" {n - 1}, оценки нагрузок неустойчивы.", Severity.WARNING, params={"n": n, "p": p})
    sd = x.std(axis=0, ddof=1)
    flat = constant_columns(x, sd)
    if flat.any():
        const = [nm for nm, f in zip(names, flat) if f]
        result.add_warning("pca_constant", f"Постоянные колонки: {', '.join(const)}.", Severity.ERROR,
                           params={"columns": ", ".join(const)})
        return result
    _fill(result, x, sd, names, labels, scale)
    return result


def _complete_rows(table: Any, names: list[str], group: str | None) -> tuple[np.ndarray, list[str] | None]:
    """Строки без пропусков во всех колонках (и в группе, если она задана)."""
    from core.validation.parser import is_missing

    x = np.array(table.aligned_numeric(names), dtype=float).T
    keep = ~np.isnan(x).any(axis=1)
    labels = None
    if group:
        raw = table.column_values(group)
        keep &= np.array([not is_missing(v) for v in raw])
        labels = [str(v).strip() for v, k in zip(raw, keep) if k]
    return x[keep], labels


def _fill(result: StatResult, x: np.ndarray, sd: np.ndarray, names: list[str],
          labels: list[str] | None, scale: str) -> None:
    n, p = x.shape
    z = (x - x.mean(axis=0)) / (sd if scale == "correlation" else 1.0)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    m = min(p, n - 1)  # ранг центрированной матрицы
    u, s, vt = u[:, :m], s[:m], vt[:m]
    eig = s**2 / (n - 1)
    total = float(np.sum(z**2) / (n - 1))  # сумма дисперсий переменных (p при стандартизации)
    flip = np.sign(vt[np.arange(len(vt)), np.argmax(np.abs(vt), axis=1)])
    vt, u = vt * flip[:, None], u * flip[None, :]
    scores = u * s
    pct = 100 * eig / total
    stick = 100 * np.array([sum(1 / i for i in range(k, p + 1)) / p for k in range(1, m + 1)])
    kaiser = eig > total / p
    by_stick = _leading(pct > stick)
    comps = [f"PC{k + 1}" for k in range(m)]
    # Нагрузки: корреляция переменной с компонентой = vₖⱼ·√λₖ / sdⱼ (на шкале анализа sd = 1).
    load = vt.T * np.sqrt(eig)[None, :] / (1.0 if scale == "correlation" else sd[:, None])
    result.n = n
    result.parameters.update({
        "variables": names, "scale": scale,
        "eigen": [{"component": c, "eigenvalue": float(e), "percent": float(q), "cumulative": float(cq),
                   "broken_stick": float(b), "kaiser": bool(kk), "stick": bool(k < by_stick)}
                  for k, (c, e, q, cq, b, kk) in enumerate(zip(comps, eig, pct, np.cumsum(pct), stick, kaiser))],
        "loadings": [{"variable": nm, **{c: float(load[j, k]) for k, c in enumerate(comps)}}
                     for j, nm in enumerate(names)],
        "eigenvectors": [{"variable": nm, **{c: float(vt[k, j]) for k, c in enumerate(comps)}}
                         for j, nm in enumerate(names)],
        "scores": [{**({"group": labels[i]} if labels else {}),
                    **{c: float(scores[i, k]) for k, c in enumerate(comps[:MAX_SCORES])}} for i in range(n)],
    })
    if labels:
        result.parameters["group_scores"] = _group_means(scores, labels)
    result.statistics.update({"n_variables": p, "n_kaiser": int(kaiser.sum()), "n_broken_stick": by_stick,
                              "pct_pc1": float(pct[0]), "pct_pc1_pc2": float(pct[:2].sum())})


def _leading(flags: np.ndarray) -> int:
    """Число первых компонент подряд, выше сломанной трости."""
    k = 0
    while k < len(flags) and flags[k]:
        k += 1
    return k


def _group_means(scores: np.ndarray, labels: list[str]) -> list[dict]:
    """Средние счета PC1 и PC2 по группам в порядке первого появления."""
    arr = np.array(labels)
    return [{"group": g, "n": int((arr == g).sum()), "PC1": float(scores[arr == g, 0].mean()),
             "PC2": float(scores[arr == g, 1].mean())} for g in dict.fromkeys(labels)]
