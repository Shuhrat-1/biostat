"""Q Кокрена: «да/нет» у одних и тех же объектов в трёх и более условиях (решение 22.12.2026, этап 5).

Q = (k − 1)·(k·ΣGⱼ² − T²) / (k·T − ΣLᵢ²): Gⱼ — «да» в условии, Lᵢ — «да» у объекта, T — всего
[предл.: Cochran 1950]. Объекты, у которых везде «да» или везде «нет», о различии условий не говорят.

- P точный, если его можно посчитать: внутри объекта «да» одинаково вероятно стоят в любых условиях, перебор
  всех расстановок — свёрткой по объектам; иначе χ² с k − 1 df;
- пары условий — точный Мак-Немар с поправкой Холма, разность долей с ДИ [предл.: Bonett & Price 2012];
- доля в условии — ДИ Уилсона.
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.levels import natural_key
from core.validation.types import is_missing

_MAX_STATES, _MAX_WORK = 300_000, 60_000_000  # ячеек таблицы сумм и сложений: больше — P по χ²


def cochran_q(table: Any, response: str, condition: str, subject: str, success: str = "", alpha: float = 0.05) -> StatResult:
    """response — исход с двумя уровнями, condition — условие, subject — объект (каждый во всех условиях)."""
    from core.stats.proportions import success_level

    result = StatResult(method="cochran_q", parameters={"alpha": alpha})
    frame = _frame(table, response, condition, subject)
    levels = sorted(set(frame["y"]), key=natural_key)
    if not _two_levels(levels, success, result):
        return result
    level = success_level(levels, success, result)
    if level is None or (wide := _matrix(frame, level, result)) is None:
        return result
    y, conditions, objects = wide
    result.n = len(y)
    result.parameters.update({"success": level, "conditions": conditions})
    _fill(result, y, conditions, objects, alpha)
    return result


def _frame(table: Any, response: str, condition: str, subject: str) -> pd.DataFrame:
    frame = pd.DataFrame({k: ["" if is_missing(v) else str(v).strip() for v in table.column_values(c)]
                          for k, c in (("y", response), ("c", condition), ("s", subject))})
    return frame[(frame != "").all(axis=1)]


def _two_levels(levels: list[str], success: str, result: StatResult) -> bool:
    """Ровно два исхода; один — если второй назван в поле «успех» или встретился только он."""
    if len(levels) > 2:
        result.add_warning("cochran_levels", f"Нужен исход «да/нет»: уровней {len(levels)}", Severity.ERROR, params={"k": len(levels)})
    elif not levels:
        result.add_warning("cochran_few", "Нет полных строк", Severity.ERROR, params={"n": 0, "k": 0})
    return 1 <= len(levels) <= 2


def _matrix(frame: pd.DataFrame, level: str, result: StatResult) -> tuple[np.ndarray, list[str], list[str]] | None:
    """Объект × условие из 0 и 1; объекты с пропуском исключаются; порядок условий — числа по величине, слова как в файле."""
    if (double := frame.duplicated(["s", "c"])).any():
        s, c = frame.loc[double, ["s", "c"]].iloc[0]
        result.add_warning("cochran_duplicates", f"Объект «{s}» встречается в условии «{c}» несколько раз", Severity.ERROR,
                           params={"s": s, "c": c})
        return None
    conditions = list(dict.fromkeys(frame["c"]))
    if all(natural_key(c)[0] == 0 for c in conditions):
        conditions.sort(key=natural_key)
    wide = frame.assign(y=(frame["y"] == level).astype(float)).pivot(index="s", columns="c", values="y")
    wide = wide.loc[list(dict.fromkeys(frame["s"])), conditions]
    full = wide.dropna()
    if lost := len(wide) - len(full):
        result.add_warning("cochran_incomplete", f"Объектов не во всех условиях: {lost}, исключены", Severity.WARNING, params={"n": lost})
    if len(full) < 2 or len(conditions) < 2:
        result.add_warning("cochran_few", f"Полных объектов {len(full)}, условий {len(conditions)}", Severity.ERROR,
                           params={"n": len(full), "k": len(conditions)})
        return None
    return full.to_numpy(int), conditions, list(full.index)


# --- Расчёт ---------------------------------------------------------------------------


def q_statistic(y: np.ndarray) -> float:
    k, g, rows = y.shape[1], y.sum(axis=0), y.sum(axis=1)
    total = int(y.sum())
    base = k * total - int(np.sum(rows ** 2))
    return (k - 1) * (k * int(np.sum(g ** 2)) - total ** 2) / base if base else 0.0


def exact_p(y: np.ndarray) -> float | None:
    """P(Q ≥ наблюдённого) по всем расстановкам «да» внутри объектов; None — перебор слишком велик."""
    k, rows = y.shape[1], y.sum(axis=1)
    rows = rows[(rows > 0) & (rows < k)]
    size = (len(rows) + 1) ** (k - 1)
    if size > _MAX_STATES or size * sum(comb(k, int(r)) for r in rows) > _MAX_WORK:
        return None
    chance = np.zeros((len(rows) + 1,) * (k - 1))  # P сумм первых k − 1 условий; последняя следует из общей
    chance[(0,) * (k - 1)] = 1.0
    for done, r in enumerate(rows):
        chance = _add_object(chance, k, int(r), done)
    sums = np.indices(chance.shape).reshape(k - 1, -1)
    last = int(rows.sum()) - sums.sum(axis=0)
    g = y[(y.sum(axis=1) > 0) & (y.sum(axis=1) < k)].sum(axis=0)
    far = (sums ** 2).sum(axis=0) + last ** 2 >= int(np.sum(g ** 2))
    return float(min(1.0, chance.ravel()[far].sum()))


def _add_object(chance: np.ndarray, k: int, r: int, done: int) -> np.ndarray:
    """Свёртка с ещё одним объектом: r «да» в любых r из k условий; done — объектов уже учтено."""
    out, weight = np.zeros_like(chance), 1 / comb(k, r)
    for places in combinations(range(k), r):
        shift = [int(j in places) for j in range(k - 1)]
        out[tuple(slice(s, done + 1 + s) for s in shift)] += weight * chance[(slice(0, done + 1),) * (k - 1)]
    return out


def _holm(p: list[float]) -> np.ndarray:
    """Поправка Холма (multipletests из statsmodels зовёт сборку мусора — 20 мс на вызов)."""
    order, m = np.argsort(p), len(p)
    out = np.empty(m)
    out[order] = np.minimum(1, np.maximum.accumulate(np.array(p)[order] * np.arange(m, 0, -1)))
    return out


def compare_pairs(y: np.ndarray, conditions: list[str], alpha: float) -> list[dict]:
    """Точный Мак-Немар, P по Холму; разность долей (вторая − первая) с ДИ Бонетта–Прайса на уровне α / числа пар."""
    pairs, n = list(combinations(range(len(conditions)), 2)), len(y)
    z = float(stats.norm.ppf(1 - alpha / len(pairs) / 2))
    rows = []
    for i, j in pairs:
        up, down = int(np.sum(y[:, j] > y[:, i])), int(np.sum(y[:, j] < y[:, i]))
        p = float(stats.binomtest(min(up, down), up + down).pvalue) if up + down else 1.0
        a, b = (up + 1) / (n + 2), (down + 1) / (n + 2)
        half = z * np.sqrt((a + b - (a - b) ** 2) / (n + 2))
        rows.append({"group1": conditions[i], "group2": conditions[j], "n_up": up, "n_down": down, "difference": (up - down) / n,
                     "ci_lower": float(max(-1.0, a - b - half)), "ci_upper": float(min(1.0, a - b + half)), "p": p})
    for row, p in zip(rows, _holm([r["p"] for r in rows])):
        row.update({"p_adj": float(p), "reject": bool(p < alpha)})
    return rows


# --- Результат ----------------------------------------------------------------------------


def _fill(result: StatResult, y: np.ndarray, conditions: list[str], objects: list[str], alpha: float) -> None:
    from core.stats.cld import compact_letters

    n, k = y.shape
    rows = y.sum(axis=1)
    useful = int(np.sum((rows > 0) & (rows < k)))
    q = q_statistic(y)
    p_chi2, p_exact = float(stats.chi2.sf(q, k - 1)), exact_p(y) if useful else 1.0
    result.p_value = p_chi2 if p_exact is None else p_exact
    result.statistics.update({"Q": q, "df": k - 1, "p_chi2": p_chi2, "n_informative": useful})
    if p_exact is not None:
        result.statistics["p_exact"] = p_exact
    pairs = compare_pairs(y, conditions, alpha)
    letters = compact_letters(conditions, y.mean(axis=0).tolist(), pairs) or {}
    result.parameters["shares"] = []
    for j, name in enumerate(conditions):
        ci = stats.binomtest(int(y[:, j].sum()), n).proportion_ci(1 - alpha, method="wilson")
        result.parameters["shares"].append({"condition": name, "n_yes": int(y[:, j].sum()), "proportion": float(y[:, j].mean()),
                                            "ci_lower": float(ci.low), "ci_upper": float(ci.high), "letters": letters.get(name, "")})
    result.parameters["pairwise"] = pairs
    result.parameters["answers"] = {"objects": objects, "values": y.tolist()}
    _notes(result, useful, k)


def _notes(result: StatResult, useful: int, k: int) -> None:
    n = result.n
    if useful == 0:
        result.add_warning("cochran_no_change", "У каждого объекта ответ во всех условиях один: различий нет, P = 1", Severity.INFO)
    elif useful < n / 2:
        result.add_warning("cochran_few_changes", f"Ответ меняется только у {useful} объектов из {n}", Severity.INFO,
                           params={"k": useful, "n": n})
    if k == 2:
        result.add_warning("cochran_two", "Условий два: это тест Мак-Немара", Severity.INFO)
