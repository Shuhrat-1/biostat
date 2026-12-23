"""Проверки ролей до запуска: число уровней фактора и служебные имена колонок.

Уровней больше предела — метод не запускается: пар или столбцов матрицы столько, что расчёт длился бы минуты
или не хватило бы памяти. Обычно так бывает, когда вместо групп выбраны номера или измерения.
Предел выбран по замеру: у самого медленного метода группы — около 10 с в CPython.
"""

from __future__ import annotations

from typing import Any

from core.report.schema import Severity, StatResult

_FACTOR_SLOTS = ("group", "factor_a", "factor_b", "factor_c", "condition")
_BLOCK_SLOTS = ("block", "whole_plot", "row", "column")
_MAX_BLOCKS = 1000
_BLOCKS_AS_FACTOR = ("blocked_regression", "curve_in_blocks", "nonlinear_in_blocks")  # своя линия у каждого блока
_MAX_LEVELS = {
    **dict.fromkeys(("welch_anova", "tukey_hsd", "scheffe_test", "kruskal_wallis", "treatment_means",
                     "transformed_means", "equivalence_test", "rcbd_anova", "rcbd_subsampling_anova", "bibd_anova",
                     "alpha_lattice_anova", "mean_comparisons", "treatment_contrasts", "polynomial_contrasts",
                     "replication_power", "latin_square_anova", "factorial_anova", "strip_plot_anova", "split_plot_anova",
                     "nested_anova", "ancova", "anova_permutation_test", "partial_correlation", "blocked_regression",
                     "curve_in_blocks", "nonlinear_in_blocks", "count_regression", "censored_regression", "regression_with_groups",
                     "serial_regression", "rm_anova", "friedman", "cochran_q", "batch_group_comparison",
                     "manova", "discriminant_analysis"), 300),
    **dict.fromkeys(("glm_analysis", "beta_regression", "mixed_model", "simple_effects",
                     "unbalanced_anova", "kaplan_meier", "censored_km", "cox_regression"), 100),
    **dict.fromkeys(("glmm_analysis", "ordinal_regression"), 40),
}


def refuse_many_levels(table: Any, method: str, cols: dict[str, str]) -> StatResult | None:
    """Отказ, если уровней фактора или блоков больше предела метода."""
    limit = _MAX_LEVELS.get(method)
    if table is None or limit is None:
        return None
    blocks = _MAX_LEVELS[method] if method in _BLOCKS_AS_FACTOR else _MAX_BLOCKS
    for slot, column in cols.items():
        most = limit if slot in _FACTOR_SLOTS else blocks if slot in _BLOCK_SLOTS else None
        if most is None or not column or column not in table.header:
            continue
        levels = len(set(table.column_values(column)) - {""})
        if levels > most:
            result = StatResult(method=method)
            result.add_warning(
                "too_many_levels", f"В колонке «{column}» {levels} разных значений, метод рассчитан не больше чем на "
                f"{most}. Проверьте, что выбраны группы, а не номера или измерения.", Severity.ERROR,
                params={"column": column, "levels": levels, "max": most})
            return result
    return None


# Строки таблицы анализа держатся под именами: фактор «Residual» затирал остаток, «Block» — блоки.
_RESERVED = {
    **dict.fromkeys(("factorial_anova", "split_plot_anova", "strip_plot_anova", "treatment_contrasts", "mean_comparisons",
                     "replication_power", "polynomial_contrasts", "equivalence_test", "bibd_anova", "nested_anova",
                     "unbalanced_anova", "mixed_model", "alpha_lattice_anova", "ancova"), ("Residual", "Block", "Total")),
    "latin_square_anova": ("Residual", "Row", "Column", "Total"),
}


def refuse_reserved_names(method: str, cols: dict[str, str]) -> StatResult | None:
    """Отказ, если фактор назван как служебная строка таблицы анализа; колонке блоков «Block» — можно."""
    for slot, column in cols.items():
        if slot in _FACTOR_SLOTS + ("stratum_1", "stratum_2", "stratum_3") and column in _RESERVED.get(method, ()):
            if column == "Block" and slot.startswith("stratum"):
                continue
            result = StatResult(method=method)
            result.add_warning("reserved_name", f"Колонка фактора называется «{column}» — так же, как строка таблицы "
                               "анализа, и их числа смешались бы. Переименуйте колонку в файле.", Severity.ERROR,
                               params={"column": column})
            return result
    return None
