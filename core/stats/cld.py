"""Буквенные обозначения средних (compact letter display, CLD).

Алгоритм insert-absorb (Piepho 2004, JCGS 13:456–466): средние с общей буквой
попарно не различаются на уровне α той же процедуры, что дала сравнения.
Различие пары — ДИ разности не содержит 0 (как на графике разностей), поэтому
буквы совпадают с forest-графиком: с поправкой у Тьюки и «Сравнений средних»,
без поправки у НСР.

Общая буква значит «различие не доказано», а не «равны» (Piepho 2004;
виньетка emmeans «Re-engineering CLDs»).
"""

from __future__ import annotations

import math
import string
from typing import Any

LETTERS = string.ascii_lowercase


def _differs(c: dict[str, Any]) -> bool | None:
    """Пара различается: ДИ разности не содержит 0; нет ДИ — по reject/significant."""
    lo, hi = c.get("ci_lower"), c.get("ci_upper")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) \
            and math.isfinite(lo) and math.isfinite(hi):
        return lo > 0 or hi < 0
    flag = c.get("reject", c.get("significant"))
    return bool(flag) if isinstance(flag, bool) else None


def _insert_absorb(n: int, pairs: list[tuple[int, int]]) -> list[set[int]]:
    """Столбцы букв: начать с одной общей; каждую различающуюся пару, попавшую
    в один столбец, расщепить на два (без i и без j), затем поглотить столбцы,
    вложенные в другие.

    Столбец — целое число, бит k — средняя k. До расщепления столбцы не вложены друг
    в друга, поэтому поглотиться могут только новые половины."""
    columns = [(1 << n) - 1]
    for i, j in pairs:
        both = (1 << i) | (1 << j)
        if not any(col & both == both for col in columns):
            continue
        split: list[tuple[int, bool]] = []  # (столбец, новая ли половина)
        for col in columns:
            halves = [(col & ~(1 << i), True), (col & ~(1 << j), True)]
            split += halves if col & both == both else [(col, False)]
        columns = [c for k, (c, fresh) in enumerate(split) if c and not (fresh and any(
            c & o == c and (c != o or m < k) for m, (o, _) in enumerate(split)))]
    return [{k for k in range(n) if col >> k & 1} for col in columns]


def _letters_suffice(n: int, pairs: list[tuple[int, int]]) -> bool:
    """Хватит ли алфавита. Столбцы — максимальные наборы средних без различающихся пар
    (Брон–Кербош с опорной вершиной); перебор обрывается, как только их больше, чем букв:
    при сотнях средних расщепление столбцов длилось бы минуты впустую."""
    near = [((1 << n) - 1) & ~(1 << k) for k in range(n)]
    for i, j in pairs:
        near[i] &= ~(1 << j)
        near[j] &= ~(1 << i)
    found, stack = 0, [((1 << n) - 1, 0)]  # (кем дополнить, кем уже дополняли)
    while stack and found <= len(LETTERS):
        free, used = stack.pop()
        if not free:
            found += not used
            continue
        pivot = max(_bits(free | used), key=lambda k: (near[k] & free).bit_count())
        for k in _bits(free & ~near[pivot]):
            stack.append((free & near[k], used & near[k]))
            free, used = free & ~(1 << k), used | (1 << k)
    return found <= len(LETTERS)


def _bits(mask: int) -> list[int]:
    """Номера единичных битов."""
    out = []
    while mask:
        out.append((mask & -mask).bit_length() - 1)
        mask &= mask - 1
    return out


def compact_letters(labels: list[str], means: list[float],
                    comparisons: list[dict[str, Any]]) -> dict[str, str] | None:
    """Буквы по меткам; «a» — у наибольшего среднего. None — сравнений не хватает
    (нет пары или у пары нет ни ДИ, ни решения)."""
    index = {lab: k for k, lab in enumerate(labels)}
    pairs: list[tuple[int, int]] = []
    seen: set[frozenset[int]] = set()
    for c in comparisons:
        a, b = index.get(str(c.get("group1"))), index.get(str(c.get("group2")))
        decision = _differs(c)
        if a is None or b is None or decision is None:
            return None
        seen.add(frozenset((a, b)))
        if decision:
            pairs.append((a, b))
    if len(seen) != len(labels) * (len(labels) - 1) // 2:
        return None
    if not _letters_suffice(len(labels), pairs):
        return None
    columns = _insert_absorb(len(labels), pairs)
    rank = sorted(range(len(labels)), key=lambda k: -means[k])
    position = {k: r for r, k in enumerate(rank)}
    columns.sort(key=lambda col: min(position[k] for k in col))
    return {lab: "".join(LETTERS[c] for c, col in enumerate(columns) if k in col)
            for lab, k in index.items()}


# Методы со всеми попарными сравнениями средних одного фактора.
CLD_METHODS = frozenset({
    "tukey_hsd", "scheffe_test", "welch_anova", "treatment_means", "rcbd_anova",
    "rcbd_subsampling_anova", "bibd_anova", "mean_comparisons", "rm_anova", "kruskal_wallis",
})


def _relative_means(labels: list[str], comparisons: list[dict[str, Any]]) -> list[float] | None:
    """Средние с точностью до константы из разностей пар (group2 − group1):
    буквам нужен только порядок, а не все методы отдают сами средние."""
    known = {labels[0]: 0.0} if labels else {}
    for _ in labels:
        for c in comparisons:
            a, b = str(c.get("group1")), str(c.get("group2"))
            d = c.get("mean_diff", c.get("rank_diff"))  # Данн: порядок по средним рангам
            if not isinstance(d, (int, float)) or not math.isfinite(d):
                continue
            if a in known and b not in known:
                known[b] = known[a] + d
            elif b in known and a not in known:
                known[a] = known[b] - d
        if len(known) == len(labels):
            break
    return [known[lab] for lab in labels] if len(known) == len(labels) else None


def _adjusted(comparisons: list[dict[str, Any]], params: dict[str, Any]) -> bool:
    procedure = params.get("procedure")
    if isinstance(procedure, str):
        return procedure != "lsd"
    return any(k in c for c in comparisons for k in ("p_adj", "p_adjusted", "reject"))


def _letters_for(labels: list[str], comparisons: list[dict[str, Any]],
                 params: dict[str, Any]) -> dict[str, Any] | None:
    means = _relative_means(labels, comparisons)
    letters = compact_letters(labels, means, comparisons) if means else None
    return {"letters": letters, "adjusted": _adjusted(comparisons, params)} if letters else None


def attach_letters(method: str, params: dict[str, Any]) -> None:
    """Буквы к сравнениям метода. Один фактор: ``params["letters"]`` (метка →
    буквы, по убыванию среднего) и ``params["letters_adjusted"]``; таблицы
    средних членов модели: поле ``letters`` в каждой строке и
    ``letters_adjusted`` в таблице. Поля плоские — их без доработки показывают
    и выгружают общие таблицы."""
    for table in params.get("tables") or []:
        comps, rows = table.get("comparisons") or [], table.get("rows") or []
        if comps and rows:
            labels = [str(r.get("label")) for r in rows]
            if cld := _letters_for(labels, comps, params):
                for row, lab in zip(rows, labels):
                    row["letters"] = cld["letters"][lab]
                table["letters_adjusted"] = cld["adjusted"]
    comps = params.get("comparisons") or []
    if method in CLD_METHODS and comps:
        order = [str(x) for x in params.get("labels") or []]
        seen = [str(c.get(k)) for c in comps for k in ("group1", "group2")]
        labels = order if order and set(seen) <= set(order) else list(dict.fromkeys(seen))
        if cld := _letters_for(labels, comps, params):
            means = _relative_means(labels, comps) or []
            ranked = sorted(zip(labels, means), key=lambda lm: -lm[1])
            params["letters"] = {lab: cld["letters"][lab] for lab, _ in ranked}
            params["letters_adjusted"] = cld["adjusted"]
