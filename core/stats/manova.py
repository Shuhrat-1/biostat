"""MANOVA: различаются ли группы по набору откликов совместно; тест Бокса для ковариаций.

Модель Y = [1, блоки, группы]·B + E (блоки — по желанию). Матрицы SSCP:
H = Yᵀ(P_полная − P_без групп)Y (группы после блоков, последовательно, как manova() в R),
E = Yᵀ(I − P_полная)Y. Собственные значения λ матрицы E⁻¹H дают четыре статистики;
их F-приближения — те же формулы, что summary.manova в R (Pillai, Wilks — Rao,
Hotelling–Lawley, Roy — верхняя граница). Основная — след Пиллаи: устойчивее других
при неравных ковариациях и n [предл.: Olson 1974].

Тест Бокса M — равенство ковариационных матриц групп, χ²-приближение (Box 1949);
он очень чувствителен, поэтому порог 0.001 и только диагностика: метод не меняется.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from core.report.schema import Severity, StatResult

BOX_ALPHA = 0.001
TESTS = ("pillai", "wilks", "hotelling_lawley", "roy")


def manova(table: Any, group: str, block: str | None = None, responses: str = "",
           alpha: float = 0.05) -> StatResult:
    """MANOVA группы (после блока) по выбранным откликам; четыре статистики и Бокс M."""
    from core.stats.batch import _responses

    result = StatResult(method="manova")
    names = _responses(table, responses, {group, block})
    if len(names) < 2:
        result.add_warning("manova_few_responses", "Нужно хотя бы 2 отклика.", Severity.ERROR)
        return result
    y, g, b = _complete(table, names, group, block)
    levels = list(dict.fromkeys(g))
    if len(levels) < 2:
        result.add_warning("manova_one_group", "Нужно хотя бы 2 группы.", Severity.ERROR)
        return result
    h, e, df_h, df_e = _sscp(y, g, b)
    p = len(names)
    if df_e < p:
        result.add_warning("manova_few_df", f"Остаточных df ({df_e}) меньше числа откликов ({p}): "
                           "матрица ошибок вырождена.", Severity.ERROR, params={"df": df_e, "p": p})
        return result
    eig = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(e, h))))[::-1]
    eig = np.clip(eig[:min(p, df_h)], 0, None)
    rows = [_test(name, eig, p, df_h, df_e) for name in TESTS]
    pillai = rows[0]
    result.n, result.p_value = len(y), pillai["p"]
    result.parameters.update({"variables": names, "group": group, "block": block, "levels": levels,
                              "sizes": {lv: int(np.sum(g == lv)) for lv in levels}, "tests": rows,
                              "alpha": alpha, "box": _box(y, g, levels, result)})
    s = min(p, df_h)
    result.statistics.update({"pillai": pillai["value"], "F": pillai["F"], "df1": pillai["df1"],
                              "df2": pillai["df2"], "eta2_mult": pillai["value"] / s, "s": s,
                              "df_hypothesis": df_h, "df_error": df_e})
    return result


def _complete(table: Any, names: list[str], group: str, block: str | None):
    """Строки без пропусков в откликах, группе и блоке."""
    from core.validation.parser import is_missing

    y = np.array(table.aligned_numeric(names), dtype=float).T
    keep = ~np.isnan(y).any(axis=1)
    labels = {}
    for col in (c for c in (group, block) if c):
        raw = table.column_values(col)
        keep &= np.array([not is_missing(v) for v in raw])
        labels[col] = np.array([str(v).strip() for v in raw])
    g = labels[group][keep]
    b = labels[block][keep] if block else None
    return y[keep], g, b


def _dummies(labels: np.ndarray) -> np.ndarray:
    """Индикаторы уровней без первого (контрасты лечения, как в R)."""
    levels = list(dict.fromkeys(labels))
    return np.column_stack([labels == lv for lv in levels[1:]]).astype(float)


def _basis(x: np.ndarray) -> np.ndarray:
    """Ортонормированный базис столбцов плана: проекция — Q(Qᵀy), без матрицы n × n."""
    q, r = np.linalg.qr(x)
    keep = np.abs(np.diag(r)) > 1e-10 * max(1.0, np.abs(np.diag(r)).max())
    return q[:, keep]


def _sscp(y: np.ndarray, g: np.ndarray, b: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, int, int]:
    """H (группы после блоков) и E (остаток полной модели) с их df."""
    n, y = len(y), y - y.mean(axis=0)  # отклик вроде 1000000.5 терял знаки в произведениях
    reduced = np.ones((n, 1)) if b is None else np.column_stack([np.ones(n), _dummies(b)])
    full = np.column_stack([reduced, _dummies(g)])
    q_red, q_full = _basis(reduced), _basis(full)
    by_red, by_full = q_red.T @ y, q_full.T @ y
    resid = y - q_full @ by_full
    return by_full.T @ by_full - by_red.T @ by_red, resid.T @ resid, q_full.shape[1] - q_red.shape[1], n - q_full.shape[1]


def _test(name: str, eig: np.ndarray, p: int, q: int, df_res: int) -> dict:
    """Статистика и её F-приближение по формулам summary.manova (R, пакет stats)."""
    s, m, n = min(p, q), 0.5 * (abs(p - q) - 1), 0.5 * (df_res - p - 1)
    if name == "pillai":
        v = float(np.sum(eig / (1 + eig)))
        t1, t2 = 2 * m + s + 1, 2 * n + s + 1
        f, d1, d2 = (t2 / t1 * v) / (s - v), s * t1, s * t2
    elif name == "wilks":
        v = float(np.prod(1 / (1 + eig)))
        t1, t2 = df_res - 0.5 * (p - q + 1), (p * q - 2) / 4
        t3 = p * p + q * q - 5
        t3 = np.sqrt(((p * q) ** 2 - 4) / t3) if t3 > 0 else 1.0
        d1, d2 = p * q, t1 * t3 - 2 * t2
        f = (v ** (-1 / t3) - 1) * d2 / d1
    elif name == "hotelling_lawley":
        v = float(np.sum(eig))
        t1, t2 = 2 * m + s + 1, 2 * (s * n + 1)
        f, d1, d2 = (t2 * v) / s / s / t1, s * t1, t2
    else:
        v = float(eig[0])
        t1 = max(p, q)
        d1, d2 = t1, df_res - t1 + q
        f = d2 * v / t1
    return {"test": name, "value": v, "F": float(f), "df1": float(d1), "df2": float(d2),
            "p": float(stats.f.sf(f, d1, d2))}


def _box(y: np.ndarray, g: np.ndarray, levels: list[str], result: StatResult) -> dict | None:
    """Бокс M: χ²-приближение; группа с n ≤ p — тест невозможен (матрица вырождена)."""
    p, k = y.shape[1], len(levels)
    sizes = [int(np.sum(g == lv)) for lv in levels]
    if min(sizes) <= p:
        result.add_warning("manova_box_skipped", f"Тест Бокса не считается: в группе {min(sizes)} строк при"
                           f" {p} откликах (нужно больше строк, чем откликов).", Severity.INFO,
                           params={"n": min(sizes), "p": p})
        return None
    covs = [np.cov(y[g == lv], rowvar=False) for lv in levels]
    n_tot = sum(sizes)
    pooled = sum((ni - 1) * c for ni, c in zip(sizes, covs)) / (n_tot - k)
    m = (n_tot - k) * np.linalg.slogdet(pooled)[1] - sum((ni - 1) * np.linalg.slogdet(c)[1]
                                                          for ni, c in zip(sizes, covs))
    c1 = (sum(1 / (ni - 1) for ni in sizes) - 1 / (n_tot - k)) * (2 * p * p + 3 * p - 1) / (6 * (p + 1) * (k - 1))
    chi2, df = float(m * (1 - c1)), p * (p + 1) * (k - 1) / 2
    pv = float(stats.chi2.sf(chi2, df))
    if pv < BOX_ALPHA:
        result.add_warning("manova_box_unequal", "Тест Бокса: ковариационные матрицы групп различаются"
                           f" (P < {BOX_ALPHA}). Поэтому основная статистика — Пиллаи: она устойчивее"
                           " остальных; Бокс очень чувствителен при большом n и к ненормальности.",
                           Severity.INFO, params={"alpha": BOX_ALPHA})
    return {"M": float(m), "chi2": chi2, "df": df, "p": pv, "alpha": BOX_ALPHA}
