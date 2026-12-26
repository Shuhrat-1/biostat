"""Запуск метода по таблице и ролям — один код для сайта, тестов и выгруженного скрипта.

Мост (`web/src/pyodide/bridge.ts`) определяет модуль метода и вид вызова (`kind`) по своим
наборам методов и передаёт их сюда. Выгруженный скрипт вызывает ту же функцию с теми же
аргументами, поэтому числа совпадают с сайтом.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

from core.level_limits import refuse_many_levels, refuse_reserved_names
from core.report.schema import StatResult

FIELD_SLOTS = ("field_row", "field_col")  # только для карты остатков, в расчёт не идут
NUMBER_SLOTS = ("value", "count", "covariate", "trials", "exposure")  # числа, которые идут в метод по строкам
NO_TABLE_KINDS = ("summary", "planning")
_LONG_MESSAGE = 300


def _numbers_as_text(table: Any, slots: list[str], columns: list[list[str]]) -> list[list[str]]:
    """Числовые слоты среди меток — в виде «1234.5»: метод не знает десятичного знака файла («1.234» = 1234)."""
    from core.numtext import parse_cell

    out = []
    for slot, cells in zip(slots, columns):
        if slot in NUMBER_SLOTS:
            numbers = [parse_cell(c, table.dialect.decimal) for c in cells]
            cells = [c if v is None else repr(v) for c, v in zip(cells, numbers)]
        out.append(cells)
    return out


def _many_groups(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    groups = table.groups_by(cols["value"], cols["group"])
    if len(groups) < 2:
        raise ValueError("Нужно минимум 2 группы в выбранной колонке")
    return fn(*groups.values(), labels=list(groups.keys()), **kw)


def _two_groups(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    groups = table.groups_by(cols["value"], cols["group"])
    keys = list(groups.keys())
    if len(keys) != 2:
        raise ValueError(f"Нужно ровно 2 группы, найдено {len(keys)}: {', '.join(keys)}")
    return fn(groups[keys[0]], groups[keys[1]], **kw)


def _blocked(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    keys = ["group", "block"] + (["unit"] if "unit" in cols else [])
    values, factors = table.factor_columns(cols["value"], [cols[k] for k in keys])
    return fn(values, *factors, **kw)


def _structured(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    slots = [k for k, v in cols.items() if k != "value" and v]
    values, factors = table.factor_columns(cols["value"], [cols[k] for k in slots])
    factors = _numbers_as_text(table, slots, factors)
    if method in ("glm_analysis", "glmm_analysis") and all(v != v for v in values):
        # Отклик — метки («да/нет»): метод сам переводит две метки в 1/0 (параметр success).
        values = table.column_values(cols["value"])
    return fn(values, **dict(zip(slots, factors)), column_names={k: cols[k] for k in slots}, **kw)


def _categorical(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Все слоты — колонки меток по строкам.
    slots = [k for k, v in cols.items() if v]
    _, factors = table.factor_columns(cols[slots[0]], [cols[k] for k in slots])
    factors = _numbers_as_text(table, slots, factors)
    return fn(**dict(zip(slots, factors)), column_names={k: cols[k] for k in slots}, **kw)


def _multi(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    names = list(table.numeric_columns_all())
    columns = dict(zip(names, table.aligned_numeric(names)))
    return fn(columns[cols["y"]], columns, response_name=cols["y"], **kw)


def _multi_group(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Колонка групп не участвует как x, даже если она числовая.
    names = [n for n in table.numeric_columns_all() if n != cols["group"]]
    columns = dict(zip(names, table.aligned_numeric(names)))
    _, (group,) = table.factor_columns(cols["y"], [cols["group"]])
    return fn(columns[cols["y"]], columns, group, response_name=cols["y"],
              column_names={"group": cols["group"]}, **kw)


def _xy(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Пары по строкам: пропуск → NaN, неполные строки удаляет метод.
    x, y = table.aligned_numeric([cols["x"], cols["y"]])
    return fn(x, y, **kw)


def _paired(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    before, after = table.paired_columns(cols["before"], cols["after"])
    return fn(before, after, **kw)


def _single(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    return fn(table.numeric_column(cols["value"]), **kw)


def _summary(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    return fn(table.numeric_columns_all(), **kw)


def _batch(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Одна группировка × много откликов: метод сам берёт колонки откликов из таблицы.
    more = {k: cols[k] for k in ("factor_b", "whole_plot") if cols.get(k)}
    return fn(table, cols["group"], cols.get("block"), **more, **kw)


def _multivariate(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Много числовых колонок сразу (PCA): метод берёт их из таблицы, группа — по желанию.
    return fn(table, cols.get("group"), **kw)


def _clusters(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Кластеры: метки объектов и группы для сравнения — по желанию.
    return fn(table, cols.get("label"), cols.get("group"), **kw)


def _path(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Путевой анализ: отклик, сорт — по желанию; признаки метод берёт из таблицы.
    return fn(table, cols["y"], cols.get("group"), **kw)


def _by_table(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Регрессия Кокса: слоты — именами колонок, числовые переменные метод берёт из таблицы.
    return fn(table, **{k: v for k, v in cols.items() if v}, **kw)


def _planning(fn: Callable, table: Any, cols: dict, kw: dict, method: str) -> StatResult:
    # Планирование без данных: только параметры (гл. 19).
    return fn(**kw)


CALLS: dict[str, Callable[..., StatResult]] = {
    "many_groups": _many_groups, "two_groups": _two_groups, "blocked": _blocked,
    "structured": _structured, "categorical": _categorical, "multi": _multi,
    "multi_group": _multi_group, "xy": _xy, "paired": _paired, "single": _single,
    "summary": _summary, "planning": _planning, "batch": _batch, "multivariate": _multivariate,
    "clusters": _clusters, "path": _path, "by_table": _by_table,
}


def run_method(table: Any, method: str, columns: dict[str, str], params: dict[str, Any],
               module: str, kind: str) -> StatResult:
    """Результат метода ``module.method``: таблица → роли (слот → колонка) → вызов вида ``kind``.

    После расчёта — заметка о строках, выпавших из-за пропусков, и буквы CLD к сравнениям,
    как на сайте.
    """
    if kind not in CALLS:
        raise ValueError(f"Неизвестный вид вызова: {kind}")
    fn = getattr(importlib.import_module(module), method)
    cols = {k: v for k, v in columns.items() if k not in FIELD_SLOTS}
    if (refused := refuse_many_levels(table, method, cols) or refuse_reserved_names(method, cols)) is not None:
        return refused
    try:
        result = CALLS[kind](fn, table, cols, dict(params), method)
    except (ArithmeticError, LookupError, TypeError, ValueError) as error:  # LinAlgError — ValueError
        from core.refusals import refusal, told_to_user

        if told_to_user(error):
            if len(str(error)) > _LONG_MESSAGE:  # «найдено 2502: h0, h1, …» — список на всю страницу
                error.args = (str(error)[:_LONG_MESSAGE] + "…",)
            raise
        return refusal(error, method, table, cols, params)
    if kind not in NO_TABLE_KINDS:
        from core.validation.missing import note_dropped_rows

        note_dropped_rows(result, table, cols)
        _letters(method, result)
    return result


def _letters(method: str, result: StatResult) -> None:
    """Буквы (CLD) к попарным сравнениям средних — для таблиц, графиков и выгрузки."""
    try:
        from core.stats.cld import attach_letters

        attach_letters(method, result.parameters)
    except Exception:  # noqa: BLE001 — буквы необязательны, расчёт не должен падать
        pass


def rows_used(table: Any, columns: dict[str, str], result: StatResult, kind: str) -> list | None:
    """Строки Excel, вошедшие в расчёт, — для подсказок и графиков остатков по порядку."""
    if kind in NO_TABLE_KINDS:
        return None
    from core.validation.missing import used_rows

    cols = {k: v for k, v in columns.items() if k not in FIELD_SLOTS}
    try:
        return used_rows(table, cols, result, grouped=kind in ("many_groups", "two_groups"))
    except Exception:  # noqa: BLE001 — номера строк необязательны
        return None
