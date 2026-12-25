"""Неудобные данные: метод отвечает понятной причиной, а не «float division by zero».

До 23.12.2026 пустая колонка, постоянный отклик, фактор с номерами строк и вложенные факторы
в ~25 методах показывали пользователю сырую ошибку Python.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.refusals import _TEXTS
from tests.bridge_runner import errors, run, table

MESSAGES = (Path(__file__).resolve().parents[1] / "web" / "src" / "coreMessages.tsx").read_text(encoding="utf-8")


def _changed(method: str, **columns: object) -> dict:
    """Таблица метода, где колонка заменена: значением, функцией от номера строки или копией другой."""
    cols = table(method)
    n = len(next(iter(cols.values())))
    for name, new in columns.items():
        cols[name] = [new(i) for i in range(n)] if callable(new) else [new] * n
    return cols


@pytest.mark.parametrize(("method", "column", "value", "code"), [
    ("nested_anova", "ngrp", None, "column_empty"),
    ("latin_square_anova", "row", None, "column_empty"),
    ("multiple_regression", "ylin", None, "column_empty"),
    ("serial_regression", "y", None, "column_empty"),
    ("mean_comparisons", "blk", "b1", "column_constant"),
    ("cohen_kappa", "yn", "yes", "column_constant"),
])
def test_a_crash_becomes_a_reason(method: str, column: str, value: object, code: str) -> None:
    res = run(method, _changed(method, **{column: value}))
    assert errors(res) == [code]
    assert res["warnings"][0]["params"]["column"] == column


@pytest.mark.parametrize(("method", "column"), [("ancova", "y"), ("blocked_regression", "ylin")])
def test_a_constant_response_is_refused_by_the_method_itself(method: str, column: str) -> None:
    assert errors(run(method, _changed(method, **{column: 0}))) == ["no_variation"]


def test_nested_factors_are_named() -> None:
    """Ковариата с одним значением на группу: её влияние от группы не отделить."""
    res = run("ancova", _changed("ancova", x=lambda i: i % 2))
    assert errors(res) == ["columns_nested"]
    assert res["warnings"][0]["params"] == {"inner": "x", "outer": "trt"}


@pytest.mark.parametrize("method", ["glm_analysis", "count_regression", "beta_regression", "glmm_analysis", "ordinal_regression"])
def test_row_numbers_as_a_factor_are_refused_before_the_fit(method: str) -> None:
    res = run(method, {k: v[:36] for k, v in _changed(method, A=lambda i: f"L{i}").items()})
    assert errors(res) == ["model_saturated"]
    many = errors(run(method, _changed(method, A=lambda i: f"L{i}")))
    assert many == ["model_saturated" if method == "count_regression" else "too_many_levels"]


@pytest.mark.parametrize(("method", "column", "value"), [
    ("anova_permutation_test", "y", 53.123), ("replication_power", "y", 53.123), ("equivalence_test", "y", 53.123),
    ("count_regression", "count", 0), ("glm_analysis", "k", 0), ("glm_analysis", "k", 20)])
def test_a_constant_response_gives_no_p_value(method: str, column: str, value: float) -> None:
    """Перестановочный тест на одинаковых числах отвечал P = 0.001."""
    res = run(method, _changed(method, **{column: value}))
    assert errors(res) and res["p_value"] is None


def test_an_exact_fit_in_path_analysis_is_refused() -> None:
    cols = table("path_analysis")
    cols["ylin"] = [2 * v + 1 for v in cols["x2"]]
    assert errors(run("path_analysis", cols)) == ["no_residual_variation"]


def test_every_reason_is_translated_with_the_same_params() -> None:
    for code, text in _TEXTS.items():
        block = re.search(rf"\n  {code}: \{{(.*?)\n  \}},", MESSAGES, re.S)
        assert block, code
        for lang in ("ru", "en", "pt"):
            line = re.search(rf"{lang}: `([^`]*)`", block[1])
            assert line and set(re.findall(r"\{\w+\}", line[1])) == set(re.findall(r"\{\w+\}", text)), (code, lang)
