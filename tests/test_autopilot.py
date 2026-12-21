"""Автопилот (core/autopilot.py): путь по дереву, спутники, проверка, выводы, ограничения.

Критерий этапа 1: на книжных примерах автопилот идёт по листу, к которому ведёт книга
(с решением «Уэлч по умолчанию» для групп без блоков), и числа совпадают с ручным режимом.
"""

import json
import re
from pathlib import Path

import pytest

from core.autopilot import LEAVES, METHODS, prepare, run
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = (ROOT / "web" / "src" / "pyodide" / "bridge.ts").read_text(encoding="utf-8")
TREE = {n["id"]: n for n in json.loads((ROOT / "web" / "src" / "decisionTree.json").read_text(encoding="utf-8"))["nodes"]}


def _example(name: str):
    d = json.loads((ROOT / "content" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    return parse_file("\n".join(["\t".join(d["columns"])] + ["\t".join(r) for r in d["rows"]]).encode())


def _codes(items: list[dict]) -> list[str]:
    return [x["code"] for x in items]


def _step(report: dict, method: str) -> dict:
    return next(s for s in report["steps"] if s["method"] == method)


def test_modules_and_leaves_match_the_site() -> None:
    for method, (module, _kind) in METHODS.items():
        assert re.search(rf'\n  {method}: "{re.escape(module)}"', BRIDGE), method
    for method, leaf in LEAVES.items():
        assert TREE[leaf]["method"] == method


CALCIUM = {"value": "длина", "group": "кальций"}


def test_one_factor_book_example_goes_to_welch_with_book_anova_as_diagnostics() -> None:
    """Книга: Table 4.5 (стр. 83) — F = 10.753 у классического ANOVA (спутник-диагностика)."""
    r = run(_example("welham_calcium"), "compare", CALCIUM)
    assert [s["method"] for s in r["steps"]] == ["welch_anova", "one_way_anova"]
    assert _codes(r["decisions"]) == ["block_none", "levels", "welch_anova", "pairs_games_howell"]
    assert _step(r, "one_way_anova")["result"]["statistics"]["F"] == pytest.approx(10.753, abs=5e-4)
    assert _codes(r["checks"]) == ["normality", "variances"]
    assert r["conclusions"][0]["code"] == "differ"
    assert r["conclusions"][1]["code"] == "pairs" and r["conclusions"][1]["params"]["total"] == 6


def test_rcbd_book_example_finds_the_blocks_and_matches_table_7_4() -> None:
    """Книга: Table 7.4 (стр. 137), картофель 5 × 4 (сценарий S13); блок найден картой (B1.8)."""
    table = _example("scenario_s13")
    roles = {"value": "yield", "group": "treatment"}
    assert prepare(table, "compare", roles) == {"block": "block", "block_source": "B1.8",
                                                "control": "Control", "levels": 5}
    r = run(table, "compare", roles)
    assert [s["method"] for s in r["steps"]] == ["rcbd_anova", "mean_comparisons"]
    assert _step(r, "rcbd_anova")["leaf"] == "B4b.rcbd"
    assert _step(r, "mean_comparisons")["params"]["procedure"] == "tukey"
    concl = r["conclusions"][0]["params"]
    assert (concl["df1"], concl["df2"]) == (4, 12) and concl["F"] == pytest.approx(9.5763, abs=1e-4)
    assert {"low_df", "outliers", "control_dunnett"} <= set(_codes(r["limitations"]))


def test_rcbd_with_control_in_the_plan_uses_dunnett() -> None:
    r = run(_example("scenario_s13"), "compare", {"value": "yield", "group": "treatment"},
            {"comparisons": "control"})
    pairs = _step(r, "mean_comparisons")
    assert pairs["params"] == {"procedure": "dunnett", "control": "Control", "alpha": 0.05}
    assert "control_dunnett" not in _codes(r["limitations"])


def test_block_can_be_switched_off_before_the_run() -> None:
    r = run(_example("scenario_s13"), "compare", {"value": "yield", "group": "treatment"}, {"use_block": False})
    assert r["steps"][0]["method"] == "welch_anova" and r["decisions"][0]["code"] == "block_none"


def test_regression_book_example_adds_lack_of_fit_for_repeated_x() -> None:
    """Книга: Table 12.3 (стр. 299) — F = 663.117; x повторяется (A2.1) → неадекватность прямой."""
    r = run(_example("welham_triticum"), "relate", {"y": "масса", "x": "длина"})
    assert [s["method"] for s in r["steps"]] == [
        "simple_linear_regression", "regression_diagnostics", "regression_details"]
    details = _step(r, "regression_details")["result"]["statistics"]
    assert details["F_model"] == pytest.approx(663.117, abs=1e-3)
    assert r["conclusions"][0]["code"] == "slope_up"
    assert {"causality", "extrapolation", "not_straight"} <= set(_codes(r["limitations"]))


def test_two_groups_use_welch_t() -> None:
    r = run(_example("welham_beetles"), "compare", {"value": "яйца", "group": "вид"})
    assert r["steps"][0]["params"] == {"variant": "welch"}
    assert r["conclusions"][0]["params"]["df"] == pytest.approx(33.605, abs=1e-3)
    assert r["limitations"] == []  # 38 остаточных df ≥ 20


def test_report_is_json_and_goal_is_checked() -> None:
    json.dumps(run(_example("welham_calcium"), "compare", CALCIUM))
    with pytest.raises(ValueError):
        run(_example("welham_calcium"), "describe", CALCIUM)
