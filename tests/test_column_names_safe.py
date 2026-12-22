"""Имена колонок не влияют на числа. Найдено 22.12.2026: объясняющая колонка «y» (координата) затирала отклик."""

import re
from pathlib import Path

import numpy as np
import pytest

from core.runner import run_method
from core.validation.parser import parse_file

BRIDGE = (Path(__file__).resolve().parents[1] / "web/src/pyodide/bridge.ts").read_text(encoding="utf-8")
RNG = np.random.default_rng(3)
XS = [RNG.uniform(0, 10, 40).round(2) for _ in range(3)]
RESPONSE = (3 + 0.5 * XS[0] - 0.3 * XS[1] + RNG.normal(0, 0.5, 40)).round(3)
CASES = [("multiple_regression", "multi", {"variables": "{0}, {1}, {2}", "submodel": "{0}"}),
         ("regression_subsets", "multi", {"variables": "{0}, {1}, {2}"}), ("stepwise_selection", "multi", {"variables": "{0}, {1}, {2}"}),
         ("model_cross_validation", "multi", {"models": "{0} + {1} | {0}"}), ("regression_with_groups", "multi_group", {"variables": "{0}, {1}"}),
         ("response_surface", "multi", {"variables": "{0}, {1}", "error_ms": 0.25, "error_df": 20})]


def _run(method: str, kind: str, params: dict, names: tuple[str, ...]) -> dict:
    head = ",".join([*names, "урожай", "сорт"])
    rows = [",".join(map(str, row)) for row in zip(*XS, RESPONSE, list("abcd") * 10)]
    table = parse_file("\n".join([head, *rows]).encode())
    kwargs = {k: v.format(*names) if isinstance(v, str) else v for k, v in params.items()}
    columns = {"y": "урожай"} | ({"group": "сорт"} if kind == "multi_group" else {})
    module = re.search(rf'\n  {method}: "([\w.]+)"', BRIDGE).group(1)
    return run_method(table, method, columns, kwargs, module=module, kind=kind).to_dict()


@pytest.mark.parametrize("names", [("x", "y", "row"), ("y", "x", "grp"), ("row", "grp", "y")])
@pytest.mark.parametrize("method, kind, params", CASES, ids=[c[0] for c in CASES])
def test_reserved_looking_names_change_nothing(method: str, kind: str, params: dict, names: tuple[str, ...]) -> None:
    plain, renamed = _run(method, kind, params, ("east", "north", "soil")), _run(method, kind, params, names)
    assert renamed["statistics"] == pytest.approx(plain["statistics"])
    assert [e["value"] for e in renamed["estimates"]] == pytest.approx([e["value"] for e in plain["estimates"]])
    assert "\0" not in str(renamed) and "\\x00" not in repr(renamed)


def test_influential_rows_are_file_rows_even_with_a_column_named_row() -> None:
    result = _run("multiple_regression", "multi", {"variables": "{0}, {1}"}, ("x", "row", "z"))
    plain = _run("multiple_regression", "multi", {"variables": "{0}, {1}"}, ("x", "q", "z"))
    rows = lambda r: [w["params"].get("rows") for w in r["warnings"]]  # noqa: E731
    assert rows(result) == rows(plain)
