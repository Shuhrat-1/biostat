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
    assert [m["se_basis"] for m in r["means"]] == ["group"] * 4 and all(m["letter"] for m in r["means"])


def test_rcbd_book_example_finds_the_blocks_and_matches_table_7_4() -> None:
    """Книга: Table 7.4 (стр. 137), картофель 5 × 4 (сценарий S13); блок найден картой (B1.8)."""
    table = _example("scenario_s13")
    roles = {"value": "yield", "group": "treatment"}
    assert prepare(table, "compare", roles) == {"block": "block", "block_source": "B1.8", "block_named": True,
                                                "control": "Control", "levels": 5, "factors": []}
    r = run(table, "compare", roles)
    assert [s["method"] for s in r["steps"]] == ["rcbd_anova", "mean_comparisons"]
    assert _step(r, "rcbd_anova")["leaf"] == "B4b.rcbd"
    assert _step(r, "mean_comparisons")["params"]["procedure"] == "tukey"
    concl = r["conclusions"][0]["params"]
    assert (concl["df1"], concl["df2"]) == (4, 12) and concl["F"] == pytest.approx(9.5763, abs=1e-4)
    assert {"low_df", "outliers", "control_dunnett"} <= set(_codes(r["limitations"]))
    control = next(m for m in r["means"] if m["level"] == "Control")
    assert control["se_basis"] == "model" and control["se"] == pytest.approx(29.51, abs=5e-3)
    assert control["mean"] == pytest.approx(404.5) and control["letter"] == "b"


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
    assert _codes(r["limitations"]) == ["other_factors"]  # 38 остаточных df ≥ 20; «скрещивание» — ещё один фактор


def test_report_is_json_and_goal_is_checked() -> None:
    json.dumps(run(_example("welham_calcium"), "compare", CALCIUM))
    with pytest.raises(ValueError):
        run(_example("welham_calcium"), "describe", CALCIUM)


I18N = (ROOT / "web" / "src" / "i18n.tsx").read_text(encoding="utf-8")
PANEL = (ROOT / "web" / "src" / "AutopilotPanel.tsx").read_text(encoding="utf-8")
CORE = (ROOT / "core" / "autopilot.py").read_text(encoding="utf-8")


def _keys_for_core_codes() -> set[str]:
    """Каждый код ядра → ключ текста сайта (развилки ap.d., проверки ap.c., выводы ap.r., ограничения ap.l.)."""
    keys = set()
    for fn, prefix in (("plan_compare", "ap.d."), ("_pairs_step", "ap.d."), ("plan_relate", "ap.d."),
                       ("_checks", "ap.c."), ("_limitations", "ap.l."), ("_df_notes", "ap.l."),
                       ("_assumption_notes", "ap.l.")):
        body = CORE[CORE.index(f"def {fn}("):]
        end = body.find("\ndef ", 1)
        body = body if end < 0 else body[:end]
        keys |= {prefix + code for code in re.findall(r'_note\("(\w+)"', body)}
    keys |= {f"ap.r.{c}_{v}" for c in ("differ", "no_difference") for v in ("F", "t")}
    keys |= {f"ap.r.{c}" for c in ("pairs", "slope_up", "slope_down", "no_slope", "refused")}
    return keys


def test_every_core_code_has_text_in_every_language() -> None:
    keys = _keys_for_core_codes() | set(re.findall(r't\("(ap\.[\w.]+)"\)', PANEL))
    keys |= {f"ap.tab.{m}" for m in ("auto", "manual")} | {f"ap.src.{s}" for s in ("role", "B1.8", "B1.1")}
    assert len(keys) > 50
    for key in sorted(keys):
        assert I18N.count(f'"{key}":') == 3, key


def _bridge_code(fn_marker: str) -> str:
    """Первый Python-шаблон (между обратными кавычками) после маркера в bridge.ts."""
    body = BRIDGE[BRIDGE.index(fn_marker):]
    start = body.index("`") + 1
    return body[start:body.index("`", start)]


def _exec(code: str, scope: dict):
    lines = code.strip().splitlines()
    exec("\n".join(lines[:-1]), scope)  # noqa: S102 — шаблон моста из репозитория
    return eval(lines[-1], scope)  # noqa: S307


@pytest.mark.parametrize(("name", "goal", "roles", "kinds"), [
    ("welham_calcium", "compare", CALCIUM, {"welch_anova": "bar_means", "one_way_anova": "bar_means"}),
    ("scenario_s13", "compare", {"value": "yield", "group": "treatment"}, {"rcbd_anova": "residual_vs_fitted"}),
    ("welham_triticum", "relate", {"y": "масса", "x": "длина"}, {"simple_linear_regression": "scatter"}),
    ("field_trial", "mcompare", {"group": "сорт"}, {"discriminant_analysis": "lda"}),
    ("welham_triticum_traits", "structure", {}, {"principal_components": "pca", "cluster_analysis": "cluster"}),
])
def test_report_plots_come_from_the_manual_plot_code(name: str, goal: str, roles: dict, kinds: dict) -> None:
    """Шаблоны моста: runAutopilot хранит объекты шагов; графики шага — код getPlotData,
    «последний результат» ручного режима после графиков возвращается на место."""
    import builtins

    from tests.bridge_runner import bench_methods
    builtins.__biostat_table = _example(name)
    builtins.__biostat_last, builtins.__biostat_rows = "manual", "rows"
    report = json.loads(_exec(bench_methods.template("runAutopilot"), {
        "__goal": goal, "__roles_json": json.dumps(roles), "__opts_json": "{}"}))
    prep, restore = (_bridge_code(m) for m in ("async function plotsOfStep", "} finally {"))
    plot = bench_methods.template("getPlotData")
    for i, step in enumerate(report["steps"]):
        _exec(prep, {"__i": str(i), "__cols": json.dumps(step["columns"]), "__kind": step["kind"]})
        bundle = json.loads(_exec(plot.replace("${JSON.stringify(method)}", json.dumps(step["method"])),
                                  {"__columns_json": json.dumps(step["columns"])}))
        _exec(restore, {})
        if step["method"] in kinds:
            assert any(kinds[step["method"]] in key for key in bundle), (step["method"], list(bundle))
    assert set(kinds) <= {s["method"] for s in report["steps"]}
    assert (builtins.__biostat_last, builtins.__biostat_rows) == ("manual", "rows")


# --- Несколько откликов: сводная таблица (пакетный режим) ---------------------------------------


def _field_with_blocks():
    d = json.loads((ROOT / "content" / "examples" / "field_trial.json").read_text(encoding="utf-8"))
    rows = [[*r, str(i % 6 + 1)] for i, r in enumerate(d["rows"])]  # каждый сорт по разу в блоке
    return parse_file("\n".join(["\t".join([*d["columns"], "блок"])] + ["\t".join(r) for r in rows]).encode())


def test_several_responses_run_the_batch_table_and_a_check_per_response() -> None:
    from core.runner import run_method

    table = _example("field_trial")
    r = run(table, "compare", {"value": "урожай", "group": "сорт"}, {"responses": ["высота", "урожай", "сорт"]})
    main = r["steps"][0]
    assert main["method"] == "batch_group_comparison" and main["params"]["test"] == "welch"
    assert main["params"]["responses"] == "урожай\nвысота" and r["options"]["responses"] == ["урожай", "высота"]
    assert [s["method"] for s in r["steps"][1:]] == ["one_way_anova"] * 2
    assert _codes(r["decisions"]) == ["block_none", "levels", "batch_welch", "batch_holm"]
    single = run_method(table, "one_way_anova", {"value": "высота", "group": "сорт"}, {},
                        module="core.stats.anova", kind="many_groups").to_dict()["statistics"]
    check = next(c["params"] for c in r["checks"] if c["params"]["response"] == "высота")
    assert check["normality"] == pytest.approx(single["shapiro_p_residuals"]) and check["outliers"] >= 0
    assert r["conclusions"][0]["code"] == "batch_all" and r["conclusions"][0]["params"]["m"] == 2
    assert "not_multivariate" in _codes(r["limitations"]) and r["means"] == []
    assert "высота" not in r["data"]["unused_numeric"]


def test_one_response_keeps_the_single_report() -> None:
    r = run(_example("field_trial"), "compare", {"value": "урожай", "group": "сорт"}, {"responses": ["урожай"]})
    assert r["steps"][0]["method"] == "welch_anova"


def test_found_blocks_make_every_row_a_block_anova_with_model_residuals() -> None:
    table = _field_with_blocks()
    roles = {"value": "урожай", "group": "сорт"}
    r = run(table, "compare", roles, {"responses": ["высота"]})
    main = r["steps"][0]
    assert main["result"]["parameters"]["test"] == "rcbd" and main["columns"]["block"] == "блок"
    assert [s["method"] for s in r["steps"][1:]] == ["rcbd_anova"] * 2
    assert all(c["params"]["normality"] is not None for c in r["checks"])
    off = run(table, "compare", roles, {"responses": ["высота"], "use_block": False})
    assert off["steps"][0]["result"]["parameters"]["test"] == "welch"
