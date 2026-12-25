"""Числа из текста (core/numtext.py): читается только то, что читается единственным образом.

Найдено ревью 23.12.2026: «1_2» (блок 1, делянка 2) сайт читал как 12, «1.5» в файле с десятичной
запятой — как 15, «1 5» — как 15, а метку «Inf» — как бесконечность; в поле «Точки предсказания»
«3.5, 12» давало ошибку, а «x1=3,5, x2=2» не разбиралось.
"""

from __future__ import annotations

import math

import pytest

from core.numtext import parse_assignments, parse_cell, parse_numbers, plain_number, split_names, to_floats
from core.runner import run_method
from core.stats.contrasts import parse_contrasts
from core.stats.levels import natural_key
from core.stats.sampling import parse_schemes
from core.validation.dialect import detect_header
from core.validation.parser import parse_file


@pytest.mark.parametrize(("text", "decimal", "value"), [
    ("1.5", ".", 1.5), ("-3", ".", -3), ("+4", ".", 4), (".5", ".", 0.5), ("1e-5", ".", 1e-5), ("5.", ".", 5),
    ("1,5", ",", 1.5), ("1,5E-05", ",", 1.5e-5), ("−2,5", ",", -2.5), ("–2.5", ".", -2.5), ('"7"', ".", 7),
    ("1 200,5", ",", 1200.5), ("1\u202f200", ".", 1200), ("1.234,5", ",", 1234.5), ("1.234", ",", 1234), ("1,234.5", ".", 1234.5),
])
def test_cells_that_are_numbers(text: str, decimal: str, value: float) -> None:
    assert parse_cell(text, decimal) == value


@pytest.mark.parametrize(("text", "decimal"), [
    ("1_2", "."), ("1 5", "."), ("1.5", ","), ("0.123", ","), ("1,5", "."), ("1,234", "."), ("Inf", "."), ("nan", "."), ("1E400", "."),
    ("٣", "."), ("0x10", "."), ("12-3", "."), ("", "."), ("1.2.3", ","), ("5 %", "."),
])
def test_cells_that_are_not_numbers(text: str, decimal: str) -> None:
    assert parse_cell(text, decimal) is None


def test_plot_codes_are_labels() -> None:
    table = parse_file("делянка\tурожай\n1_1\t10\n1_2\t11\n1_10\t12\n2_1\t13\n".encode())
    assert [p.detected_type.value for p in table.profiles] == ["categorical", "numeric"]
    assert sorted(["1_10", "2_1", "1_2", "1_1"], key=natural_key) == ["1_1", "1_2", "1_10", "2_1"]


def _codes(raw: str, column: str) -> set[str]:
    return {i["code"] for p in parse_file(raw.encode()).profiles if p.name == column for i in p.issues}


def test_a_dot_in_a_comma_file_is_named_not_multiplied_by_ten() -> None:
    rows = "".join(f"{k},5;{k},1\n" for k in range(1, 12))
    table = parse_file(f"x;y\n{rows}3,5;1.5\n".encode())
    assert 15 not in table.numeric_column("y") and len(table.numeric_column("y")) == 11
    assert "other_decimal_mark" in _codes(f"x;y\n{rows}3,5;1.5\n", "y")


def test_dots_read_as_thousands_are_reported() -> None:
    raw = "x;y;z\n1.234;2,5;1,1\n2.500;1,5;2,2\n3.250;4,1;3,3\n"
    assert parse_file(raw.encode()).numeric_column("x") == [1234, 2500, 3250]
    assert "dot_as_thousands" in _codes(raw, "x")


def test_header_named_inf_is_a_header() -> None:
    assert detect_header("Inf\tNaN\n1\t2\n3\t4\n", "\t")


@pytest.mark.parametrize(("text", "values"), [
    ("3,5; 12", [3.5, 12]), ("3.5, 12", [3.5, 12]), ("3,5 12", [3.5, 12]), ("3,12", [3.12]), ("1, 2, 3", [1, 2, 3]),
    ("100; 1 200", [100, 1200]), ("−2,5", [-2.5]), ("0,5\n0,9", [0.5, 0.9]), ("", []),
])
def test_number_lists(text: str, values: list[float]) -> None:
    assert parse_numbers(text) == values


@pytest.mark.parametrize("text", ["3.5,12", "1,2,3", "abc", "1_2", "nan", "5; x"])
def test_ambiguous_lists_are_refused_with_a_hint(text: str) -> None:
    with pytest.raises(ValueError, match="точкой с запятой"):
        parse_numbers(text)


@pytest.mark.parametrize(("text", "pairs"), [
    ("A=0,5, B=-0,5", [("A", 0.5), ("B", -0.5)]), ("0=1,40=-1", [("0", 1), ("40", -1)]), ("0=0,5,40=-0,5", [("0", 0.5), ("40", -0.5)]),
    ("длина, мм=3,5, ширина=2", [("длина, мм", 3.5), ("ширина", 2)]), ("x1=3.5; x2=2", [("x1", 3.5), ("x2", 2)]),
])
def test_assignments(text: str, pairs: list[tuple[str, float]]) -> None:
    assert parse_assignments(text) == pairs


@pytest.mark.parametrize("text", ["a", "a=", "a=1, b", "=2", "a=b=1"])
def test_broken_assignments_are_refused(text: str) -> None:
    with pytest.raises(ValueError, match="имя=значение"):
        parse_assignments(text)


def test_contrast_coefficients_take_a_decimal_comma() -> None:
    (_, coefs), = parse_contrasts("0=0,5, 40=0,5, 80=-1", ["0", "40", "80"])
    assert coefs.tolist() == [0.5, 0.5, -1]


def test_fractional_scheme_is_refused_not_truncated() -> None:
    with pytest.raises(ValueError):
        parse_schemes("60 3 2.5 2", 2)


def test_counts_with_thousands_reach_the_method() -> None:
    """Частоты «1.234» и «1 200» шли в метод текстом: первая читалась как 1.234, вторая пропадала."""
    table = parse_file("исход;n;вес\nда;1.234;1,5\nнет;1 200;2,5\n".encode())
    result = run_method(table, "chi2_goodness_of_fit", {"response": "исход", "count": "n"}, {},
                        module="core.stats.goodness_of_fit", kind="categorical").to_dict()
    assert result["statistics"]["n"] == 2434 if "n" in result["statistics"] else result["n"] == 2434


def test_missing_and_text_become_nan() -> None:
    values = to_floats([None, "", "x", "1,5", 2])
    assert [math.isnan(v) for v in values] == [True, True, True, False, False] and values[3:] == [1.5, 2]
    assert plain_number("1,234.5") == 1234.5


@pytest.mark.parametrize(("text", "names"), [
    ("азот, кг/га", ["азот, кг/га"]), ("азот, кг/га\nвода", ["азот, кг/га", "вода"]),
    ("вода, азот, кг/га", ["вода", "азот, кг/га"]), ("азот; вода", ["азот", "вода"]),
    ("нет такой, вода", ["нет такой", "вода"]), (" , ;\n", []), ("", []),
])
def test_column_names_with_commas_are_kept_whole(text: str, names: list[str]) -> None:
    assert split_names(text, ["азот", "азот, кг/га", "вода"]) == names


@pytest.mark.parametrize("picked", [["N, кг/га", "P, кг/га"], ["N, кг/га", "вода"], ["вода", "NH4+"]])
@pytest.mark.parametrize("method", ["multiple_regression", "regression_subsets", "stepwise_selection", "response_surface"])
def test_a_choice_of_variables_reaches_the_regression_as_the_site_sends_it(method: str, picked: list[str]) -> None:
    """Чипы сайта шлют имена по строкам; до 25.12.2026 ядро ждало запятые, и любой неполный выбор был отказом."""
    head = ["y", "N, кг/га", "P, кг/га", "вода", "NH4+"]
    rows = [[f"{(i * k) % 17 + 0.3 * i:.1f}" for k in (3, 5, 7, 11, 13)] for i in range(24)]
    table = parse_file("\n".join(";".join(r) for r in [head, *rows]).encode())
    module = "core.stats.response_surface" if method == "response_surface" else "core.stats.multiple_regression"

    def run(**params: str) -> dict:
        return run_method(table, method, {"y": "y"}, params, module=module, kind="multi").to_dict()["parameters"]

    assert run(variables="\n".join(picked))["variables"] == picked
    if method == "multiple_regression":
        assert run(submodel=picked[0])["submodel_test"][0]["model"].count(picked[0]) == 1
        models = run_method(table, "model_cross_validation", {"y": "y"}, {"models": f"{' + '.join(picked)} | {picked[1]}"},
                            module=module, kind="multi").to_dict()["parameters"]["models"]
        assert [m["terms"] for m in models] == [picked, picked[1:]]
