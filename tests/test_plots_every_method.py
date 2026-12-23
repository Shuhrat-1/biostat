"""Графики каждого эталонного прогона: строгий JSON, ни одного проглоченного исключения, точки на месте.

Ревью 23.12.2026: у ANCOVA с отдельными линиями исключение гасилось молча (не было ни линий, ни средних),
а группа из одного наблюдения давала бесконечный остаток — пропадали сразу все графики результата.
"""

from __future__ import annotations

import builtins
import json
import math
import re
from typing import Any

import numpy as np
import pytest

from core.runner import rows_used, run_method
from core.stats import plotsummary
from core.stats.residuals import standardized
from tests import bridge_runner as br
from tools import r_check

BRIDGE = r_check._BRIDGE.read_text(encoding="utf-8")


def _bundle(table: Any, run: dict, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, dict]:
    """Результат и данные графиков; сбой summary_plots, который мост гасит, здесь — ошибка теста."""
    module = re.search(rf'\n  {run["method"]}: "([\w.]+)"', BRIDGE)[1]
    result = run_method(table, run["method"], run["columns"], run["params"], module=module, kind=run["kind"])
    plotsummary.summary_plots(run["method"], result.to_dict())
    for name, value in (("table", table), ("last", result), ("rows", rows_used(table, run["columns"], result, run["kind"]))):
        monkeypatch.setattr(builtins, f"__biostat_{name}", value, raising=False)
    return result.to_dict(), br.plots(run["method"], run["columns"])


@pytest.mark.parametrize("name", r_check.names())
def test_plots_are_built_for_every_golden_run(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    case = r_check.load(name)
    table = r_check._table(case["columns"])
    for run in case["runs"]:
        result, plots = _bundle(table, run, monkeypatch)
        if any(w["severity"] == "error" for w in result["warnings"]):
            continue
        for key in ("group_curves", "scatter"):
            if plots.get(key) and run["method"] != "regression_cross_validation":
                assert len(plots[key]["points"]) == result["n"], (run["method"], key)
        for item in (plots.get("means_ci") or {}).get("items", []):
            assert item["lower"] <= item["mean"] <= item["upper"], (run["method"], item)


SINGLE = {"value": "y", "group": "g"}


@pytest.mark.parametrize(("method", "columns", "params", "kind"), [
    ("mean_comparisons", SINGLE, {}, "structured"), ("treatment_contrasts", SINGLE, {"contrasts": "A vs B"}, "structured"),
    ("ancova", {**SINGLE, "covariate": "x"}, {}, "structured"), ("regression_details", {"x": "far", "y": "y"}, {}, "xy"),
    ("regression_diagnostics", {"x": "far", "y": "y"}, {}, "xy"), ("simple_linear_regression", {"x": "far", "y": "y"}, {}, "xy"),
])
def test_an_observation_the_model_fits_exactly_does_not_break_the_page(
        method: str, columns: dict, params: dict, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Группа D из одного наблюдения; единственная точка с другим x."""
    rng = np.random.default_rng(3)
    n = 24
    table = r_check._table({"g": ["A", "B", "C"] * 7 + ["A", "B", "D"], "x": [f"{v:.2f}" for v in rng.normal(5, 1, n)],
                            "y": [f"{v:.2f}" for v in rng.normal(10, 1, n)], "far": ["1"] * (n - 1) + ["5"]})
    result, plots = _bundle(table, {"method": method, "columns": columns, "params": params, "kind": kind}, monkeypatch)
    residuals = plots["residual_vs_fitted"]["residuals"]
    assert abs(residuals[-1]) < 1e-12 and all(math.isfinite(r) and abs(r) < 5 for r in residuals)
    if method != "simple_linear_regression":
        assert "leverage_one" in {w["code"] for w in result["warnings"]}
    flagged = result["statistics"].get("n_abs_std_residual_gt_2")
    assert flagged is None or flagged == sum(abs(r) > 2 for r in residuals)


def test_standardized_is_zero_at_leverage_one() -> None:
    r = standardized(np.array([1e-16, 1.0]), np.array([1.0, 0.5]), 2.0)
    assert r.tolist() == [0.0, 1.0]


def test_ancova_lines_pass_through_the_adjusted_means(monkeypatch: pytest.MonkeyPatch) -> None:
    case = r_check.load("e_ancova")
    run = case["runs"][0]
    result, plots = _bundle(r_check._table(case["columns"]), run, monkeypatch)
    x = result["statistics"]["covariate_mean"]
    for row in result["parameters"]["adjusted_means"]:
        (x0, y0), (x1, y1) = next(c["line"] for c in plots["group_curves"]["curves"] if c["name"] == row["group"])
        assert y0 + (y1 - y0) * (x - x0) / (x1 - x0) == pytest.approx(row["mean"])


@pytest.mark.parametrize(("method", "scaled"), [("mean_comparisons", True), ("rcbd_anova", False)])
def test_axes_name_the_scale_of_the_numbers(method: str, scaled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    case = r_check.load("h_rcbd")
    run = next(r for r in case["runs"] if r["method"] == method)
    run = {**run, "params": {**run["params"], "transform_kind": "ln", "offset": 1}}
    _, plots = _bundle(r_check._table(case["columns"]), run, monkeypatch)
    assert plots["axis_names"]["y_model"] == "ln(урожай + 1)"
    assert plots["means_ci"].get("scale") == ("ln(урожай + 1)" if scaled else None)  # RCBD возвращает исходную шкалу
    json.dumps(plots, allow_nan=False)
