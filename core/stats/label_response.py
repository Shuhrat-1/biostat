"""Отклик из двух меток («да/нет», «живое/погибло») для GLM и GLMM: перевод в 1/0.

Правило карты R2.1 (variant labels) ведёт такой отклик в ветку «Доля»; биномиальная модель
считает по числам, поэтому метки переводятся в 1 («успех») и 0 тем же правилом выбора
уровня, что у методов долей (proportions.success_level).
"""

from __future__ import annotations

from core.report.schema import Severity, StatResult
from core.stats.proportions import _label, _natural, _to_float, success_level


def is_label_response(values: list) -> bool:
    """Есть непустое значение, которое не читается как число."""
    labels = [_label(v) for v in values]
    numbers = _to_float(labels)
    return any(lab and numbers[i] != numbers[i] for i, lab in enumerate(labels))


def binary_from_labels(values: list, success: str, result: StatResult) -> list[float] | None:
    """Метки → 1.0 («успех») / 0.0, пропуск → NaN; меток не две — ошибка в отчёте и None."""
    labels = [_label(v) for v in values]
    levels = _natural([lab for lab in labels if lab])
    if len(levels) != 2:
        result.add_warning("glm_label_levels", f"Отклик-метки: для доли нужны ровно две метки, "
                           f"найдено {len(levels)}: {', '.join(levels[:10])}.",
                           Severity.ERROR, params={"k": len(levels), "levels": ", ".join(levels[:10])})
        return None
    level = success_level(levels, success, result)
    if level is None:
        return None
    result.parameters.update({"success": level, "levels": levels})
    return [1.0 if lab == level else 0.0 if lab else float("nan") for lab in labels]


def label_values(method: str, values: list, success: str, binomial_m1: bool,
                 ) -> tuple[list[float] | None, StatResult | None]:
    """Числа отклика для модели; при ошибке — готовый результат с объяснением.

    binomial_m1 — биномиальная модель без колонки испытаний (m = 1): только для неё метки
    имеют смысл (исход каждого объекта — «да» или «нет»).
    """
    if not is_label_response(values):
        return [float(v) for v in _to_float([_label(v) for v in values])], None
    result = StatResult(method=method, parameters={})
    if not binomial_m1:
        result.add_warning("glm_label_binary_only", "Отклик-метки («да/нет») — только для "
                           "биномиальной модели без колонки испытаний (m = 1).", Severity.ERROR)
        return None, result
    numbers = binary_from_labels(values, success, result)
    return (numbers, result) if numbers is not None else (None, result)


def merge_notes(notes: StatResult | None, result: StatResult) -> None:
    """Перенести в результат модели сведения о метках: уровень «успех» и пометку о выборе."""
    if notes is None:
        return
    result.warnings[:0] = notes.warnings
    result.parameters.update(notes.parameters)
