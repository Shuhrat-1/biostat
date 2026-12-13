"""Обзор файла графиками для сводной описательной статистики.

Распределения, корреляции и пропуски всех колонок сразу: этап «Данные»
(Witte, гл. 2–6; Welham, гл. 2, 11.5). Ядро отдаёт числа, фронт рисует.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats

from core.stats.plotdata import boxplot_data, histogram_data

MAX_SCATTER_POINTS = 400  # точек в одной клетке матрицы рассеяния — дальше случайный отбор
MISSING_BINS = 100        # строк в карте пропусков — дальше полосы по нескольку строк
MAX_LEVELS = 15           # столбиков в частотах категории — остальные в «другие»
OTHER = "…"          # метка «остальные уровни» (переводит фронт)


def _clean(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[~np.isnan(arr)]


def histograms(columns: dict[str, list[float]]) -> list[dict[str, Any]]:
    """Гистограмма каждой колонки с отметками среднего и медианы (Witte, стр. 53–54)."""
    out = []
    for name, values in columns.items():
        arr = _clean(values)
        if arr.size < 2:
            continue
        out.append({"name": name, **histogram_data(arr.tolist()),
                    "mean": float(arr.mean()), "median": float(np.median(arr))})
    return out


def z_boxes(columns: dict[str, list[float]]) -> dict[str, Any] | None:
    """Коробки на общей оси z = (x − x̄)/s: формы и выбросы сравнимы при разных единицах.

    ``scale`` — среднее и SD каждой колонки, чтобы фронт показывал исходные значения.
    """
    groups, scale = {}, {}
    for name, values in columns.items():
        arr = _clean(values)
        if arr.size < 2 or arr.std(ddof=1) == 0:
            continue
        mean, sd = float(arr.mean()), float(arr.std(ddof=1))
        groups[name] = ((arr - mean) / sd).tolist()
        scale[name] = [mean, sd]
    if not groups:
        return None
    return {**boxplot_data(groups), "scale": scale}


def _pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = ~(np.isnan(x) | np.isnan(y))
    return x[keep], y[keep]


def correlations(names: list[str], aligned: list[list[float]]) -> dict[str, Any] | None:
    """Пирсон и Спирмен по парам полных наблюдений; без P — это обзор, не тест.

    Клетка — ``[i, j, r, n]`` для нижнего треугольника (i > j); r = None,
    если у пары меньше 3 наблюдений или одна колонка постоянна.
    """
    if len(names) < 2:
        return None
    cols = [np.asarray(c, dtype=float) for c in aligned]
    cells: dict[str, list] = {"pearson": [], "spearman": []}
    for j, i in combinations(range(len(names)), 2):
        x, y = _pair(cols[i], cols[j])
        ok = x.size >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
        r_p = float(np.corrcoef(x, y)[0, 1]) if ok else None
        r_s = float(stats.spearmanr(x, y).statistic) if ok else None
        cells["pearson"].append([i, j, r_p, int(x.size)])
        cells["spearman"].append([i, j, r_s, int(x.size)])
    return {"names": names, **cells}


def scatter_matrix(names: list[str], aligned: list[list[float]],
                   seed: int = 1) -> dict[str, Any] | None:
    """Точки каждой пары колонок (нижний треугольник), не больше MAX_SCATTER_POINTS на клетку.

    Отбор случайный с фиксированным зерном: тот же файл — тот же график.
    """
    if len(names) < 2:
        return None
    rng = np.random.default_rng(seed)
    cols = [np.asarray(c, dtype=float) for c in aligned]
    panels = []
    for j, i in combinations(range(len(names)), 2):
        x, y = _pair(cols[j], cols[i])
        if x.size > MAX_SCATTER_POINTS:
            pick = np.sort(rng.choice(x.size, MAX_SCATTER_POINTS, replace=False))
            x, y = x[pick], y[pick]
        panels.append({"i": i, "j": j, "points": np.column_stack([x, y]).tolist(),
                       **_pair_fits(*_pair(cols[j], cols[i]), x, y)})
    return {"names": names, "panels": panels}


SMOOTH_MIN = 10  # меньше точек — сглаживание неустойчиво


def _pair_fits(x_all: np.ndarray, y_all: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Прямая МНК (по всем парам) и loess (по показанным точкам, f = 2/3):
    расхождение кривой и прямой — признак нелинейной связи, когда r занижает
    силу монотонной зависимости (тогда ρ Спирмена заметно больше |r|)."""
    out: dict[str, Any] = {}
    if x_all.size >= 3 and np.ptp(x_all) > 0:
        slope, intercept = np.polyfit(x_all, y_all, 1)
        out["line"] = [float(intercept), float(slope)]
    if x.size >= SMOOTH_MIN and np.ptp(x) > 0:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        curve = lowess(y, x, frac=2 / 3, it=1)
        step = max(1, len(curve) // 40)  # 40 точек кривой хватает
        out["smooth"] = [[float(a), float(b)] for a, b in curve[::step]]
    return out


def missing_map(raw: dict[str, list[bool]], n_rows: int) -> dict[str, Any] | None:
    """Доля пропусков по полосам строк × колонкам; None, если пропусков нет.

    Полоса — ceil(n / MISSING_BINS) строк подряд; ``rows`` — первая строка
    полосы по номеру файла (заголовок — строка 1).
    """
    if n_rows == 0 or not any(any(flags) for flags in raw.values()):
        return None
    step = max(1, -(-n_rows // MISSING_BINS))
    starts = list(range(0, n_rows, step))
    cells = []
    for col, flags in enumerate(raw.values()):
        arr = np.asarray(flags, dtype=bool)
        for row, start in enumerate(starts):
            share = float(arr[start:start + step].mean())
            if share > 0:
                cells.append([col, row, round(share, 3)])
    totals = {name: int(sum(flags)) for name, flags in raw.items()}
    return {"columns": list(raw), "rows": [s + 2 for s in starts], "step": step,
            "cells": cells, "totals": totals}


def category_counts(columns: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Частоты уровней каждой категориальной колонки, без маркеров пропуска.

    Уровни — в порядке первого появления в файле, а не по частоте: у порядковых
    категорий так сохраняется естественный порядок (Witte, стр. 31). Редкие
    сверх MAX_LEVELS — одной группой в конце.
    """
    from core.validation.types import is_missing

    out = []
    for name, values in columns.items():
        counts = Counter(v for v in values if not is_missing(v))
        if not counts:
            continue
        keep = {k for k, _ in counts.most_common(MAX_LEVELS)}
        order = list(dict.fromkeys(v for v in values if v in keep))
        rest = [(k, n) for k, n in counts.items() if k not in keep]
        items = [{"label": str(k), "count": counts[k]} for k in order]
        if rest:
            items.append({"label": OTHER, "count": sum(n for _, n in rest), "levels": len(rest)})
        out.append({"name": name, "items": items})
    return out


def overview(table: Any) -> dict[str, Any]:
    """Весь обзор по разобранному файлу: типы колонок — как их задал пользователь."""
    from core.validation.types import is_missing

    numeric = [p.name for p in table.profiles if p.detected_type.value == "numeric"]
    categorical = [p.name for p in table.profiles if p.detected_type.value == "categorical"]
    aligned = table.aligned_numeric(numeric)
    columns = dict(zip(numeric, aligned))
    raw = {p.name: [is_missing(v) for v in table.column_values(p.name)]
           for p in table.profiles if p.detected_type.value != "empty"}
    return {
        "histograms": histograms(columns),
        "z_boxes": z_boxes(columns),
        "correlations": correlations(numeric, aligned),
        "scatter_matrix": scatter_matrix(numeric, aligned),
        "missing": missing_map(raw, table.n_rows),
        "categories": category_counts({n: table.column_values(n) for n in categorical}),
    }
