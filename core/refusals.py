"""Почему метод не посчитался: сбой внутри расчёта → понятная причина по данным.

Методы проверяют свои данные сами. Здесь — страховка для сочетаний, которых проверка не ждала
(пустая колонка, одно значение, фактор с номерами строк): вместо «float division by zero»
пользователь видит, что не так с его колонками.
"""

from __future__ import annotations

import re
from typing import Any

from core.report.schema import Severity, StatResult
from core.validation.parser import is_missing

_FEW_ROWS = 10
_TEXTS = {
    "column_empty": "В колонке «{column}» нет значений.",
    "too_few_complete_rows": "Строк без пропусков во всех выбранных колонках: {n}. Для расчёта этого мало.",
    "column_constant": "В колонке «{column}» во всех строках одно и то же значение: сравнивать нечего.",
    "column_all_different": "В колонке «{column}» у каждой строки своё значение: это номера или измерения, а не группы.",
    "columns_nested": "Значение в колонке «{inner}» полностью определяется колонкой «{outer}»: их влияние не разделить.",
    "calc_failed": "Расчёт на этих данных не удался ({detail}). Проверьте выбранные колонки: повторы, пропуски, "
                   "одинаковые значения.",
}


def told_to_user(error: Exception) -> bool:
    """Ошибка поднята самим ядром с текстом для пользователя (а не numpy или pandas внутри него)."""
    trace = error.__traceback__
    while trace is not None and trace.tb_next is not None:
        trace = trace.tb_next
    raised_in = trace.tb_frame.f_globals.get("__name__", "") if trace else ""
    return type(error) is ValueError and raised_in.startswith("core.")


def refusal(error: Exception, method: str, table: Any, columns: dict[str, str], params: dict[str, Any]) -> StatResult:
    """Результат с одной ошибкой: причина по данным или, если её не видно, вид сбоя."""
    code, values = _reason(table, _columns_used(table, columns, params), _response(columns)) or ("calc_failed", {"detail": type(error).__name__})
    result = StatResult(method=method)
    result.add_warning(code, _TEXTS[code].format(**values), Severity.ERROR, params=values)
    return result


def _columns_used(table: Any, columns: dict[str, str], params: dict[str, Any]) -> list[str]:
    """Колонки ролей и переменные, названные в параметрах текстом («x, x2»)."""
    if table is None:
        return []
    listed = [part.strip() for v in params.values() if isinstance(v, str) for part in re.split(r"[;,|+\n]", v)]
    return [c for c in dict.fromkeys([*columns.values(), *listed]) if c in table.header]


def _response(columns: dict[str, str]) -> str | None:
    """Колонка отклика: она вправе зависеть от остальных."""
    return next((columns[slot] for slot in ("value", "y", "response") if columns.get(slot)), None)


def _reason(table: Any, names: list[str], response: str | None) -> tuple[str, dict[str, Any]] | None:
    """Первая причина по порядку: пусто, мало полных строк, одно значение, все разные, вложенность."""
    data = {name: [None if is_missing(v) else str(v).strip() for v in table.column_values(name)] for name in names}
    for name, values in data.items():
        if all(v is None for v in values):
            return "column_empty", {"column": name}
    rows = [row for row in zip(*data.values()) if None not in row]
    if names and len(rows) < 3:
        return "too_few_complete_rows", {"n": len(rows)}
    full = {name: [row[i] for row in rows] for i, name in enumerate(names)}
    for name, values in full.items():
        if len(set(values)) == 1:
            return "column_constant", {"column": name}
    labels = [name for name in names if not table.numeric_column(name)]
    for name in labels:
        if len(set(full[name])) == len(rows):
            return "column_all_different", {"column": name}
    nested = _nested(full, labels, [name for name in names if name != response])
    return nested or (("too_few_complete_rows", {"n": len(rows)}) if names and len(rows) < _FEW_ROWS else None)


def _nested(full: dict[str, list[str]], labels: list[str], inside: list[str]) -> tuple[str, dict[str, Any]] | None:
    """Колонка меток, по которой однозначно определяется другая (метки или число)."""
    for outer in labels:
        for inner in inside:
            pairs = set(zip(full[outer], full[inner]))
            if inner != outer and len(pairs) == len(set(full[outer])):
                return "columns_nested", {"inner": inner, "outer": outer}
    return None
