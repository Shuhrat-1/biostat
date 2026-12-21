"""Иерархический кластерный анализ: Уорд (ward.D2), средняя (UPGMA) или полная связь.

Объекты — строки; если задана колонка меток с повторами (сорт × повторности), объект —
средние колонок по метке. Расстояние — евклидово на стандартизованных колонках (по
умолчанию) или как есть. Число кластеров — наибольшая средняя ширина силуэта при
k = 2…10 или заданное [предл.: Rousseeuw 1987]. Кофенетическая корреляция — насколько
дендрограмма передаёт исходные расстояния. Кластеры против известных групп — таблица и
скорректированный индекс Рэнда [предл.: Hubert & Arabie 1985].

Нумерация кластеров — по первому появлению объекта, как cutree() в R. Это описание, а не
тест: кластеры найдутся и в однородных данных.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.special import comb

from core.report.schema import Severity, StatResult

LINKAGES = {"ward": "ward", "average": "average", "complete": "complete"}
SCALES = ("correlation", "covariance")
K_MAX, MAX_OBJECTS = 10, 3000


def cluster_analysis(table: Any, label: str | None = None, group: str | None = None, variables: str = "",
                     scale: str = "correlation", linkage: str = "ward", k: int | str = 0) -> StatResult:
    """Дендрограмма, выбор k по силуэту, размеры и средние кластеров, сравнение с группами."""
    from core.stats.batch import _responses

    if linkage not in LINKAGES or scale not in SCALES:
        raise ValueError(f"linkage ∈ {', '.join(LINKAGES)}; scale ∈ {', '.join(SCALES)}")
    result = StatResult(method="cluster_analysis")
    names = _responses(table, variables, {label, group})
    if not names:
        result.add_warning("cluster_no_columns", "Нет числовых колонок.", Severity.ERROR)
        return result
    x, objects, groups = _objects(table, names, label, group, result)
    n = len(x)
    if n < 3 or n > MAX_OBJECTS:
        result.add_warning("cluster_size", f"Объектов {n}: нужно от 3 до {MAX_OBJECTS}.", Severity.ERROR,
                           params={"n": n, "max": MAX_OBJECTS})
        return result
    x, names, sd = _drop_constant(x, names, result)
    if not names:
        return result
    z = (x - x.mean(axis=0)) / sd if scale == "correlation" else x
    _fill(result, x, z, names, objects, groups, linkage, scale, int(k))
    return result


def _drop_constant(x: np.ndarray, names: list[str], result: StatResult):
    """Убирает постоянные колонки (часто — после усреднения по метке): в расстояние они ничего
    не вносят, а стандартизовать их нельзя. Все постоянные — отказ."""
    from core.stats.pca import constant_columns

    sd = x.std(axis=0, ddof=1)
    flat = constant_columns(x, sd)
    if flat.all():
        result.add_warning("cluster_constant", "Все колонки постоянны: различать объекты не по чему.",
                           Severity.ERROR)
        return x, [], sd
    if flat.any():
        const = [nm for nm, f in zip(names, flat) if f]
        result.add_warning("cluster_constant_dropped", f"Постоянные колонки исключены: {', '.join(const)}.",
                           Severity.WARNING, params={"columns": ", ".join(const)})
    keep = ~flat
    return x[:, keep], [nm for nm, k in zip(names, keep) if k], sd[keep]


def _objects(table: Any, names: list[str], label: str | None, group: str | None, result: StatResult):
    """Полные строки; при повторах меток — средние по метке (группа должна быть постоянной в метке)."""
    from core.validation.parser import is_missing

    x = np.array(table.aligned_numeric(names), dtype=float).T
    keep = ~np.isnan(x).any(axis=1)
    cols = {}
    for col in (c for c in (label, group) if c):
        raw = table.column_values(col)
        keep &= np.array([not is_missing(v) for v in raw])
        cols[col] = np.array([str(v).strip() for v in raw])
    rows = np.flatnonzero(keep) + 1
    x = x[keep]
    labels = cols[label][keep] if label else np.array([str(r) for r in rows])
    groups = cols[group][keep] if group else None
    if not label or len(set(labels)) == len(labels):
        return x, list(labels), list(groups) if groups is not None else None
    order = list(dict.fromkeys(labels))
    means = np.array([x[labels == lv].mean(axis=0) for lv in order])
    result.add_warning("cluster_means_by_label", f"Метки повторяются: кластеризуются средние по метке "
                       f"({len(order)} объектов из {len(labels)} строк).", Severity.INFO,
                       params={"objects": len(order), "rows": len(labels)})
    if groups is None:
        return means, order, None
    per = [set(groups[labels == lv]) for lv in order]
    if any(len(s) > 1 for s in per):
        result.add_warning("cluster_group_varies", "Группа меняется внутри метки: сравнение с группами"
                           " не делается.", Severity.INFO)
        return means, order, None
    return means, order, [next(iter(s)) for s in per]


def _fill(result: StatResult, x: np.ndarray, z: np.ndarray, names: list[str], objects: list[str],
          groups: list[str] | None, method: str, scale: str, k_asked: int) -> None:
    n = len(z)
    d = pdist(z)
    tree = linkage(d, method=LINKAGES[method])
    widths = {k: _silhouette(squareform(d), _cut(tree, k)) for k in range(2, min(K_MAX, n - 1) + 1)}
    k_auto = max(widths, key=widths.get) if widths else 1
    k = min(max(k_asked, 2), n - 1) if k_asked else k_auto
    lab = _cut(tree, k)
    result.n = n
    result.parameters.update({
        "variables": names, "objects": objects, "method": method, "scale": scale, "k": k, "k_auto": k_auto,
        "silhouette": [{"k": kk, "width": float(w)} for kk, w in widths.items()],
        "heights": [float(h) for h in tree[:, 2]],
        "sizes": {str(c): int(np.sum(lab == c)) for c in range(1, k + 1)},
        "means": _means(z, lab, k, names), "means_raw": _means(x, lab, k, names),
        "membership": [{"object": o, "cluster": int(c), **({"group": g} if groups else {})}
                       for o, c, g in zip(objects, lab, groups or [None] * n)],
        "dendrogram": _dendro(tree, objects),
    })
    stats = {"k": k, "silhouette": float(widths.get(k, _silhouette(squareform(d), lab))),
             "cophenetic": float(cophenet(tree, d)[0]), "n_objects": n}
    if groups:
        result.parameters["crosstab"] = _crosstab(groups, lab, k)
        stats["ari"] = _ari(groups, lab)
    result.statistics.update(stats)


def _cut(tree: np.ndarray, k: int) -> np.ndarray:
    """Кластеры на k групп с номерами по первому появлению объекта (как cutree в R)."""
    raw = fcluster(tree, k, criterion="maxclust")
    order = {c: i + 1 for i, c in enumerate(dict.fromkeys(raw))}
    return np.array([order[c] for c in raw])


def _silhouette(dm: np.ndarray, lab: np.ndarray) -> float:
    """Средняя ширина силуэта; у одиночного кластера s = 0 (как cluster::silhouette)."""
    s = np.zeros(len(lab))
    for i in range(len(lab)):
        same = lab == lab[i]
        if same.sum() == 1:
            continue
        a = dm[i, same].sum() / (same.sum() - 1)
        b = min(dm[i, lab == c].mean() for c in set(lab) if c != lab[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def _means(m: np.ndarray, lab: np.ndarray, k: int, names: list[str]) -> list[dict]:
    return [{"cluster": c, "n": int(np.sum(lab == c)),
             **{nm: float(m[lab == c, j].mean()) for j, nm in enumerate(names)}} for c in range(1, k + 1)]


def _crosstab(groups: list[str], lab: np.ndarray, k: int) -> dict:
    levels = list(dict.fromkeys(groups))
    g = np.array(groups)
    return {"levels": levels, "clusters": list(range(1, k + 1)),
            "counts": [[int(np.sum((g == lv) & (lab == c))) for c in range(1, k + 1)] for lv in levels]}


def _ari(groups: list[str], lab: np.ndarray) -> float:
    """Скорректированный индекс Рэнда (Hubert & Arabie 1985): 1 — полное совпадение, ~0 — случай."""
    g = np.array(groups)
    table = np.array([[np.sum((g == a) & (lab == b)) for b in sorted(set(lab))] for a in dict.fromkeys(groups)])
    pairs = comb(table, 2).sum()
    rows, cols, n = comb(table.sum(axis=1), 2).sum(), comb(table.sum(axis=0), 2).sum(), comb(len(lab), 2)
    expected = rows * cols / n
    top = (rows + cols) / 2
    return float((pairs - expected) / (top - expected)) if top != expected else 1.0


def _dendro(tree: np.ndarray, objects: list[str]) -> dict:
    """Отрезки дендрограммы (x — позиция листа, y — высота) и порядок листьев."""
    dn = dendrogram(tree, no_plot=True, labels=objects)
    return {"icoord": [[float(v) for v in seg] for seg in dn["icoord"]],
            "dcoord": [[float(v) for v in seg] for seg in dn["dcoord"]], "leaves": list(dn["ivl"])}
