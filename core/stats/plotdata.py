"""Подготовка числовых рядов для графиков (гл. 2, 5 книги).

Ядро готовит данные, фронтенд (ECharts) рисует. Такое разделение держит
статистические модули чистыми и позволяет считать бины гистограммы в
numpy, а не в JS.

Каждая функция возвращает словарь, готовый к JSON-сериализации и передаче
в конкретный тип графика.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


MIN_CLASSES, MAX_CLASSES = 5, 20


def nice_edges(arr: np.ndarray) -> np.ndarray:
    """Границы классов «удобные» (Witte, стр. 25, 27): ширина 1 / 2 / 5 × 10^k,
    границы кратны ширине. Число классов — по правилу numpy «auto», в пределах
    5–20 (у Witte ~10 для ручных таблиц; на больших выборках классов больше).
    """
    lo, hi = float(arr.min()), float(arr.max())
    if hi == lo:
        return np.array([lo - 0.5, lo + 0.5])
    k = np.clip(np.histogram_bin_edges(arr, bins="auto").size - 1, MIN_CLASSES, MAX_CLASSES)
    raw = (hi - lo) / k
    mag = 10.0 ** np.floor(np.log10(raw))
    width = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw - 1e-12 * mag)
    start = np.floor(lo / width) * width
    n = int(np.floor((hi - start) / width + 1e-9)) + 1  # класс, куда попадает max
    return np.round(start + width * np.arange(n + 1), 12)


def histogram_data(values: list[float], bins: str | int = "nice") -> dict[str, Any]:
    """Данные гистограммы: границы классов, частоты, нормальная кривая.

    По умолчанию классы «удобные» (:func:`nice_edges`); ``bins`` — число или
    правило numpy, если нужна прежняя разбивка.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"bin_edges": [], "bin_centers": [], "counts": [], "normal_curve": None}

    counts, edges = np.histogram(arr, bins=nice_edges(arr) if bins == "nice" else bins)
    centers = (edges[:-1] + edges[1:]) / 2
    return {
        "bin_edges": edges.tolist(),
        "bin_centers": centers.tolist(),
        "counts": counts.tolist(),
        "normal_curve": _normal_curve(arr, float(edges[1] - edges[0])),
    }


def _normal_curve(arr: np.ndarray, bin_width: float) -> dict[str, list] | None:
    """Плотность нормального распределения в масштабе частот (× n × ширина класса)."""
    if arr.size < 2 or arr.std(ddof=1) == 0:
        return None
    mean, std = float(arr.mean()), float(arr.std(ddof=1))
    xs = np.linspace(float(arr.min()), float(arr.max()), 100)
    ys = stats.norm.pdf(xs, mean, std) * arr.size * bin_width
    return {"x": xs.tolist(), "y": ys.tolist()}


def boxplot_data(groups: dict[str, list[float]],
                 rows: dict[str, list[int]] | None = None) -> dict[str, Any]:
    """Данные боксплота по группам: квартили, усы, выбросы, средние.

    Границы усов — по правилу 1.5*IQR (Тьюки), точки за ними помечаются
    как выбросы. Формат совпадает с тем, что ждёт боксплот ECharts.
    ``means`` — среднее группы (пунктир на коробке): медиана и среднее рядом
    показывают асимметрию (Witte, стр. 53). ``points`` — все значения, если
    в каждой группе их не больше MAX_POINTS (Weissgerber et al. 2015);
    ``rows`` — номера строк файла для подсказки.
    """
    labels = []
    boxes = []
    outliers = []
    means = []

    for i, (label, values) in enumerate(groups.items()):
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            continue

        q1, median, q3 = np.percentile(arr, [25, 50, 75])
        iqr = q3 - q1
        low_fence = q1 - 1.5 * iqr
        high_fence = q3 + 1.5 * iqr
        inside = arr[(arr >= low_fence) & (arr <= high_fence)]
        whisker_low = float(inside.min()) if inside.size else float(arr.min())
        whisker_high = float(inside.max()) if inside.size else float(arr.max())

        labels.append(label)
        # Порядок ECharts: [min, Q1, median, Q3, max].
        boxes.append([whisker_low, float(q1), float(median), float(q3), whisker_high])
        means.append(float(arr.mean()))
        for value in arr[(arr < low_fence) | (arr > high_fence)]:
            outliers.append([i, float(value)])

    out: dict[str, Any] = {"labels": labels, "boxes": boxes, "outliers": outliers, "means": means}
    if (points := strip_points(groups, rows, labels)) is not None:
        out["points"] = points
    return out


MAX_POINTS = 50       # больше значений в группе — точки сливаются, хватает коробки
STRIP_WIDTH = 0.15    # полуширина полосы точек в долях шага категории
GOLDEN = (5 ** 0.5 - 1) / 2


def swarm_offsets(values: np.ndarray) -> np.ndarray:
    """Сдвиги по x для полосы точек: соседние по величине значения расходятся
    по последовательности золотого сечения (квазислучайный джиттер). В отличие
    от случайного разброса картинка не меняется от запуска к запуску."""
    order = np.argsort(values, kind="stable")
    offsets = np.empty(values.size)
    offsets[order] = ((np.arange(values.size) * GOLDEN) % 1 - 0.5) * 2 * STRIP_WIDTH
    return offsets


def strip_points(groups: dict[str, list[float]], rows: dict[str, list[int]] | None,
                 labels: list[str]) -> list[list[float]] | None:
    """Все значения групп точками [x, y, строка]; None, если в какой-то группе
    больше MAX_POINTS (одинаковый вид для всех групп одного графика)."""
    clean = {k: np.asarray(v, dtype=float) for k, v in groups.items() if k in labels}
    if not clean or max(int(np.isfinite(a).sum()) for a in clean.values()) > MAX_POINTS:
        return None
    out: list[list[float]] = []
    for i, label in enumerate(labels):
        arr = clean[label]
        keep = np.isfinite(arr)
        nums = (rows or {}).get(label)
        row_of = np.asarray(nums if nums and len(nums) == arr.size else [0] * arr.size)[keep]
        vals = arr[keep]
        for v, off, row in zip(vals, swarm_offsets(vals), row_of):
            out.append([round(i + float(off), 4), float(v), int(row)])
    return out


def scatter_regression_data(
    x: list[float], y: list[float], slope: float, intercept: float
) -> dict[str, Any]:
    """Данные scatter-графика с линией регрессии.

    Точки плюс две крайние точки линии (по min и max x) — этого хватает
    ECharts, чтобы провести прямую.
    """
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    mask = ~(np.isnan(ax) | np.isnan(ay))
    ax, ay = ax[mask], ay[mask]
    if ax.size == 0:
        return {"points": [], "line": []}

    x_min, x_max = float(ax.min()), float(ax.max())
    line = [
        [x_min, intercept + slope * x_min],
        [x_max, intercept + slope * x_max],
    ]
    points = [[float(xv), float(yv)] for xv, yv in zip(ax, ay)]
    return {"points": points, "line": line}


def bar_means_data(
    groups: dict[str, list[float]], ci_level: float = 0.95, pooled: bool = False,
    rows: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Средние по группам со стандартной ошибкой — для графика «среднее ± SE».

    Рисуется точками с планками, не столбцами (Witte 2.11, Fig. 14.5).
    Дополняет боксплот: боксплот — про разброс данных, точки — про точность
    оценки среднего. ``pooled`` — SE = √(MS остатка / n_j), как в таблице оценок
    однофакторного ANOVA и treatment_means (Welham, стр. 85); иначе SE группы.
    ``points`` — сами значения за средними (как у боксплота).
    """
    labels = []
    means = []
    errors = []

    for label, values in groups.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            continue
        labels.append(label)
        means.append(float(arr.mean()))
        errors.append(float(stats.sem(arr)) if arr.size >= 2 else 0.0)

    out: dict[str, Any] = {"labels": labels, "means": means, "errors": errors}
    if (points := strip_points(groups, rows, labels)) is not None:
        out["points"] = points
    clean = [np.asarray(v, dtype=float) for v in groups.values()]
    clean = [a[~np.isnan(a)] for a in clean if np.isfinite(a).any()]
    df = sum(a.size for a in clean) - len(clean)
    if pooled and df > 0:
        s2 = sum(float(((a - a.mean()) ** 2).sum()) for a in clean) / df
        out["errors"] = [float(np.sqrt(s2 / a.size)) for a in clean]
        out["pooled"] = True
    return out


def qq_data(values: list[float]) -> dict[str, Any] | None:
    """Нормальный Q-Q: позиции Блома против стандартизованных значений.

    Та же шкала, что у Q-Q остатков моделей (опорная линия y = x): точки на
    линии — нормальность; дуга — асимметрия; S-образность — тяжёлые хвосты.
    Главная проверка нормальности по Welham (гл. 5.2), тест Шапиро — дополнение.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size < 3 or arr.std(ddof=1) == 0:
        return None
    n = arr.size
    blom = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    z = np.sort((arr - arr.mean()) / arr.std(ddof=1))
    return {"theoretical_quantiles": blom.tolist(), "sample_quantiles": z.tolist()}


QQ_SIMS = 1000        # симуляций для подбора уровня полосы Q-Q
QQ_MAX_N = 2000       # больше — полоса уже толщины точки, не считаем
QQ_SEED = 20260613


def _beta_band(n: int, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Поточечные границы i-й порядковой статистики: U(i) ~ Beta(i, n + 1 − i)."""
    i = np.arange(1, n + 1)
    return (stats.norm.ppf(stats.beta.ppf(gamma / 2, i, n + 1 - i)),
            stats.norm.ppf(stats.beta.ppf(1 - gamma / 2, i, n + 1 - i)))


def qq_band(n: int, level: float = 0.95,
            standardized: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    """Одновременная полоса нормального Q-Q для стандартизованной выборки
    размера n — tail-sensitive полоса Aldor-Noiman et al. (2013): поточечные
    границы порядковых статистик по бета-распределению, общий уровень γ
    подобран симуляцией так, чтобы целиком внутри лежали ``level`` выборок.
    В хвостах полоса шире — как и разброс крайних значений."""
    if n < 3 or n > QQ_MAX_N:
        return None
    sims = np.random.default_rng(QQ_SEED).standard_normal((QQ_SIMS, n))
    if standardized:  # среднее и SD оценены по самой выборке
        sims = (sims - sims.mean(axis=1, keepdims=True)) / sims.std(axis=1, ddof=1, keepdims=True)
    sims.sort(axis=1)
    lo_g, hi_g = 1e-5, 0.5  # при малых n стандартизация сжимает хвосты: γ может быть > 1 − level
    for _ in range(18):  # бисекция по поточечному уровню γ
        gamma = (lo_g + hi_g) / 2
        lower, upper = _beta_band(n, gamma)
        inside = np.mean(np.all((sims >= lower) & (sims <= upper), axis=1))
        lo_g, hi_g = (lo_g, gamma) if inside < level else (gamma, hi_g)
    return _beta_band(n, lo_g)


def qq_with_band(qq: dict[str, Any]) -> dict[str, Any]:
    """Q-Q с опорной линией среднее + SD·z и 95 % полосой в шкале выборки.

    Линия по самой выборке, а не y = x: часть методов отдаёт остатки
    не в стандартизованной шкале, и y = x для них неверна."""
    sample = np.asarray(qq["sample_quantiles"], dtype=float)
    if sample.size < 3 or not np.all(np.isfinite(sample)):
        return qq
    m, s = float(sample.mean()), float(sample.std(ddof=1))
    if s == 0:
        return qq
    out = {**qq, "line": {"intercept": m, "slope": s}}
    if (band := qq_band(sample.size)) is not None:
        out["band"] = {"lower": (m + s * band[0]).tolist(), "upper": (m + s * band[1]).tolist()}
    return out


SMOOTH_MIN_N = 10


def qq_standard_normal(sample: list[float]) -> dict[str, Any] | None:
    """Q-Q против N(0, 1) без оценки среднего и SD: линия y = x и полоса для
    известных параметров. Для квантильных остатков: сверхдисперсия видна как
    наклон круче 1 — подгонка линии по выборке её бы спрятала."""
    r = np.sort(np.asarray(sample, dtype=float))
    n = r.size
    if n < 3 or not np.all(np.isfinite(r)):
        return None
    blom = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))
    out: dict[str, Any] = {"theoretical_quantiles": blom.tolist(), "sample_quantiles": r.tolist(),
                           "line": {"intercept": 0.0, "slope": 1.0}}
    if (band := qq_band(n, standardized=False)) is not None:
        out["band"] = {"lower": band[0].tolist(), "upper": band[1].tolist()}
    return out


def residual_smooth(fitted: list[float], residuals: list[float]) -> list[list[float]] | None:
    """Loess остатков по предсказанным (f = 2/3, 3 робастные итерации, как
    plot.lm): кривизна — пропущенный член модели, а не случайность."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    x, y = np.asarray(fitted, dtype=float), np.asarray(residuals, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size < SMOOTH_MIN_N or np.ptp(x) == 0:
        return None
    curve = lowess(y, x, frac=2 / 3, it=3)
    return [[float(a), float(b)] for a, b in curve]


# Методы, у которых порядок остатков не совпадает с порядком строк файла
# (агрегация, перестановка) — номера строк им не даются. Пополняется по тесту.
ROWS_UNVERIFIED = frozenset({"rcbd_anova", "rcbd_subsampling_anova"})
# Графики «по наблюдению» в порядке остатков: к точкам добавляется строка.
PER_ROW_SCATTERS = frozenset({"residual_vs_x", "abs_residual_vs_fitted", "leverage_vs_x",
                              "cook_vs_fitted", "observed_vs_fitted", "discrepancy_vs_x"})


def rows_by_keys(table: Any, columns: list[str], keys: list[list[str]],
                 used: list[int] | None = None) -> list[list[int]]:
    """Строки Excel каждой делянки по её ключу (значения колонок ключа)."""
    numbers = table._row_numbers or list(range(2, table.n_rows + 2))
    values = [table.column_values(c) for c in columns]
    allowed = set(used) if used else None
    index: dict[tuple[str, ...], list[int]] = {}
    for i, number in enumerate(numbers):
        if allowed is None or number in allowed:
            index.setdefault(tuple(v[i].strip() for v in values), []).append(number)
    return [index.get(tuple(str(x) for x in k), []) for k in keys]


MAX_FIELD = 60  # больше рядов или колонок — клетки нечитаемы


def field_map(table: Any, row_col: str, col_col: str, rows: list[int],
              residuals: list[float], label_cols: list[str]) -> dict[str, Any] | None:
    """Карта остатков на поле: клетка — делянка (ряд × колонка), цвет —
    остаток, подпись — вариант. Два остатка в одной клетке или нет координат —
    карты нет (расположение задано неоднозначно)."""
    from core.stats.levels import natural_key
    from core.validation.types import is_missing

    numbers = table._row_numbers or list(range(2, table.n_rows + 2))
    pos = {n: i for i, n in enumerate(numbers)}
    fr, fc = table.column_values(row_col), table.column_values(col_col)
    labels = [table.column_values(c) for c in label_cols]
    cells, seen = [], set()
    for row, r in zip(rows, residuals):
        i = pos.get(row)
        if i is None or is_missing(fr[i]) or is_missing(fc[i]) or not np.isfinite(r):
            return None
        where = (fr[i].strip(), fc[i].strip())
        if where in seen:
            return None
        seen.add(where)
        cells.append([*where, float(r), " · ".join(v[i].strip() for v in labels), row])
    row_levels = sorted({c[0] for c in cells}, key=natural_key)
    col_levels = sorted({c[1] for c in cells}, key=natural_key)
    if not cells or len(row_levels) > MAX_FIELD or len(col_levels) > MAX_FIELD:
        return None
    ri, ci = {v: k for k, v in enumerate(row_levels)}, {v: k for k, v in enumerate(col_levels)}
    return {"rows": row_levels, "cols": col_levels, "row_name": row_col, "col_name": col_col,
            "cells": [[ci[c[1]], ri[c[0]], round(c[2], 4), c[3], c[4]] for c in cells]}
