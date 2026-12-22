"""Значения ниже предела обнаружения: чтение колонки с «<0.05», признаком или числовым пределом (22.12.2026).

Известно только, что концентрация меньше предела: наблюдение цензурировано слева. Подстановка нуля или
половины предела смещает средние и разброс [предл.: Helsel 2012]; здесь такие значения остаются цензурой.

Предел берётся (по порядку): из самой ячейки «<0.05»; из строки, где колонка-признак отмечает «ниже
предела» (в ячейке значения записан предел); из заданного числа LOD — для «н/о», «nd» и для чисел ≤ LOD.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.report.schema import Severity, StatResult
from core.stats.levels import natural_key
from core.stats.linear_regression import parse_numbers
from core.stats.survival import _EVENT_WORDS, _NO_EVENT_WORDS
from core.validation.types import below_limit, is_missing, parse_number

_NOT_DETECTED = frozenset({"nd", "n.d.", "n.d", "bdl", "bql", "<lod", "<loq", "<mdl", "lod", "loq", "н/о", "н.о.", "но", "нпо",
                           "не обнаружено", "не обнаружен", "не обнаружена", "ниже предела", "not detected",
                           "não detetado"})
_FLAG_BELOW = _EVENT_WORDS | {"<", "≤", "<lod", "<loq", "nd", "u", "bdl", "censored", "below", "ниже", "abaixo"}
_FLAG_ABOVE = _NO_EVENT_WORDS | {"=", "detected", "above", "выше", "acima", "ok"}
_DETECTED_NAMES = ("обнаруж", "найден", "detect", "quantif", "detet")  # «обнаружено: да» — наоборот


@dataclass
class Censored:
    """Отклик по строкам таблицы: число или предел, признак «ниже предела»; NaN — значения нет."""

    value: np.ndarray
    below: np.ndarray


def read_censored(table: Any, value: str, below: str | None, lod: str, below_value: str,
                  result: StatResult) -> Censored | None:
    """Разобрать отклик; None — отказ с причиной в предупреждениях."""
    decimal = table.dialect.decimal
    cells = [str(v).strip() for v in table.column_values(value)]
    limits = parse_numbers(lod) if lod.strip() else []
    if len(limits) > 1 or (limits and limits[0] <= 0):
        raise ValueError("Предел обнаружения — одно положительное число")
    limit = limits[0] if limits else float("nan")
    flags = _flags(table.column_values(below), below, below_value, result) if below else np.zeros(len(cells), bool)
    if flags is None:
        return None
    number = np.full(len(cells), np.nan)
    censored, unread = flags.copy(), []
    for i, cell in enumerate(cells):
        own = below_limit(cell, decimal)
        plain = None if is_missing(cell) else parse_number(cell, decimal)
        if own is not None:
            number[i], censored[i] = own, True
        elif plain is not None:
            low = not flags[i] and plain <= limit
            number[i], censored[i] = (limit, True) if low else (plain, flags[i])
        elif cell.lower() in _NOT_DETECTED or flags[i]:
            number[i], censored[i] = limit, True
        elif not is_missing(cell):
            unread.append(cell)
    if np.isnan(number[censored]).any():
        result.add_warning("censored_no_limit", "Есть значения «не обнаружено» без числа: задайте предел обнаружения",
                           Severity.ERROR)
        return None
    if unread:
        shown = ", ".join(dict.fromkeys(unread[:5]))
        result.add_warning("censored_unread", f"Не удалось прочитать: {shown}. Эти строки не вошли в расчёт",
                           Severity.WARNING, params={"n": len(unread), "examples": shown})
    return Censored(number, censored)


def _flags(raw: list, column: str, asked: str, result: StatResult) -> np.ndarray | None:
    """Колонка-признак: какие строки «ниже предела»; пустая ячейка — обычное измерение."""
    labels = ["" if v is None else str(v).strip() for v in raw]
    levels = sorted({v for v in labels if v and not is_missing(v)}, key=natural_key)
    level = _flag_level(levels, column, asked)
    if level is None:
        listed = ", ".join(levels[:6]) or "—"
        result.add_warning("censored_flag_unknown", f"По значениям {listed} не понять, какое значит «ниже предела»: "
                           "укажите его в параметрах", Severity.ERROR, params={"levels": listed})
        return None
    result.parameters["below_value"] = level
    if not asked.strip():
        result.add_warning("censored_flag_value", f"«Ниже предела» — строки, где в колонке признака «{level}»", Severity.INFO,
                           params={"level": level})
    return np.array([v == level for v in labels])


def _flag_level(levels: list[str], column: str, asked: str) -> str | None:
    """Заданное значение или однозначное: 1 из {0, 1}, «<», «да»; колонка «обнаружено» читается наоборот."""
    if asked.strip():
        found = next((lv for lv in levels if lv.lower() == asked.strip().lower()), None)
        if found is None:
            raise ValueError(f"Значения «{asked}» в колонке признака нет: {', '.join(levels[:6])}")
        return found
    if not levels or len(levels) > 2:
        return None
    inverted = any(w in column.lower() for w in _DETECTED_NAMES)
    codes = {lv: parse_number(lv) for lv in levels}
    if set(codes.values()) <= {0.0, 1.0}:
        pick = 0.0 if inverted else 1.0
        return next((lv for lv, n in codes.items() if n == pick), f"{pick:g}")
    yes, no = ([lv for lv in levels if lv.lower() in words] for words in (_FLAG_BELOW, _FLAG_ABOVE))
    if inverted and not {"<", "≤"} & set(levels):
        yes, no = no, yes
    if len(yes) == 1:
        return yes[0]
    rest = [lv for lv in levels if lv not in no]
    return rest[0] if len(no) == 1 and len(rest) == 1 else None


def note_counts(result: StatResult, value: np.ndarray, below: np.ndarray, dropped: int) -> None:
    """Сколько значений ниже предела, какие пределы и сколько строк выпало."""
    k, n = int(below.sum()), len(value)
    limits = sorted(set(value[below].tolist()))
    listed = ", ".join(f"{v:g}" for v in limits[:6]) + (", …" if len(limits) > 6 else "")
    result.statistics.update({"n_below": k, "share_below": k / n if n else 0.0})
    if k:
        result.add_warning("censored_counts", f"Ниже предела {k} из {n} значений; пределы: {listed}", Severity.INFO,
                           params={"k": k, "n": n, "limits": listed})
    else:
        result.add_warning("censored_none", "Значений ниже предела нет", Severity.INFO)
    if dropped:
        result.add_warning("censored_dropped", f"Не вошло в расчёт строк: {dropped} (пропуски и нечитаемые ячейки)", Severity.INFO,
                           params={"n": dropped})
