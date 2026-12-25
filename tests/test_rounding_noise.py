"""Числа, которые складываются из ошибок округления, показывать нельзя: на другом процессоре они другие.

Найдено 25.12.2026 прогоном всех методов в браузере и на компьютере: у постоянного отклика регрессия с блоками
давала P = 3e-11 на компьютере и P = 1 в браузере.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from core.autopilot import run
from core.runner import run_method
from core.stats.glm_plots import binned_residuals
from core.validation.catalog import CATALOG
from tests import edge_tables as edge

SPECS = {s.method: s for s in CATALOG if s.slots}
MODULES = edge.modules()
VARIANCES = ("ms_resid", "ms_error", "rss", "s2")


@lru_cache
def _table(layout: str, variant: str) -> object:
    return edge.table(layout, variant)


@lru_cache
def _kinds() -> dict[str, str]:
    """Метод → вид вызова: из эталонов R, там есть каждый метод каталога."""
    cases = (json.loads(p.read_text(encoding="utf-8")) for p in (Path(__file__).parent / "golden").glob("*.json"))
    return {run["method"]: run["kind"] for case in cases for run in case["runs"]}


def _run(method: str, columns: dict, layout: str, variant: str) -> dict:
    return run_method(_table(layout, variant), method, columns, edge.settings(SPECS[method])[1],
                      module=MODULES[method], kind=_kinds()[method]).to_dict()


@pytest.mark.parametrize("method", SPECS)
@pytest.mark.parametrize("variant", ["constant", "exact"])
def test_no_method_reports_an_f_made_of_rounding_errors(method: str, variant: str) -> None:
    """Постоянный отклик и модель без остатков: отказ с причиной, а не F = 1e30 или P из 1e-31."""
    for layout in edge.LAYOUTS:
        for columns in edge.role_sets(SPECS[method]):
            try:
                result = _run(method, columns, layout, variant)
            except ValueError as error:
                assert not re.search(r"alpha ∈|df > 0", str(error)), (layout, columns, str(error))
                continue
            assert "calc_failed" not in [w["code"] for w in result["warnings"]], (layout, columns)
            numbers = {k: v for k, v in result["statistics"].items() if isinstance(v, float)}
            assert not [k for k, v in numbers.items() if k.startswith("F") and abs(v) > 1e10], (layout, columns, numbers)
            assert not [k for k in VARIANCES if 0 < abs(numbers.get(k, 0)) < 1e-20], (layout, columns, numbers)


def test_collinear_variables_are_named_in_the_regression_with_groups() -> None:
    result = _run("regression_with_groups", {"y": "y", "group": "A"}, "factorial", "collinear")
    assert [(w["code"], w["params"]) for w in result["warnings"]] == [("perfect_collinearity", {"groups": "x, x2; x, x3"})]


def test_poisson_limit_of_the_negative_binomial_is_an_answer_not_a_failure() -> None:
    """Счёты ровнее пуассоновских: α → 0, log L равен пуассоновскому — «не сошлось» зависело от процессора."""
    result = _run("count_regression", {"value": "cnt", "factor_a": "A"}, "factorial", "normal")
    assert [w["code"] for w in result["warnings"]] == ["count_poisson_sufficient"]
    assert abs(result["statistics"]["lr_vs_poisson"]) < 1e-3


def test_h2_cullis_outside_its_range_is_not_shown() -> None:
    """REML на границе (σ²ge < 0, пропуски): H² = 1.37 на компьютере и −24.5 в браузере."""
    columns = {"value": "y", "factor_a": "A", "factor_b": "B", "block": "b"}
    result = _run("heritability", columns, "factorial", "missing")
    assert "reml_not_converged" in [w["code"] for w in result["warnings"]] and result["statistics"]["h2_cullis"] is None


def test_a_group_without_events_is_judged_by_the_log_rank_test() -> None:
    """У одной группы ни одного события: робастный Вальд давал χ² = 2540, а автопилот падал с KeyError «p_adjusted»."""
    roles = {"value": "tm", "event": "ev", "group": "A"}
    cox = _run("cox_regression", {**roles, "unit": "wp"}, "factorial", "no_events")
    assert "cox_infinite" in [w["code"] for w in cox["warnings"]]
    assert cox["p_value"] is None and cox["parameters"]["term_tests"][0]["chi2"] is None
    report = run(_table("factorial", "no_events"), "survival", roles, {"event_value": "1"})
    codes = {c["code"]: c["params"] for c in report["conclusions"]}
    assert "sv_differ_logrank" in codes and codes["sv_pairs"]["total"] == 3 and codes["sv_pairs"]["significant"] > 0


def test_binned_residuals_do_not_depend_on_the_last_digit_of_equal_shares() -> None:
    y, m = np.arange(12.0) % 5, np.full(12, 10.0)
    p = np.full(12, 0.3)
    noise = p * (1 + np.array([1, -1] * 6) * 2e-16)
    assert binned_residuals(y, m, p)["bins"] == [pytest.approx(b) for b in binned_residuals(y, m, noise)["bins"]]
