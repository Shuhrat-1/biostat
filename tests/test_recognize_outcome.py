"""Правила итога (этап «Что дальше»): итог метода → следующий шаг на карте.

Путь — как в браузере: файл → метод через шаблон моста → recognize(cls="outcome")
с результатом. Эталоны поведения: значимый и незначимый ANOVA (с блоками и без,
с контролем и без) и milho (полная модель → отбор → сравнение с полной).
"""

from __future__ import annotations

import builtins
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_methods  # noqa: E402

from core.validation import recognizers  # noqa: E402, F401
from core.validation.parser import parse_file  # noqa: E402
from core.validation.recognize import COMPUTED, OUTCOME, REGISTRY, recognize  # noqa: E402

MILHO = (ROOT / "tests" / "data" / "milho.tsv").read_bytes()
XS = ",".join(f"x{i}" for i in range(1, 10))


def _csv(levels: list[str], values: list[float], blocks: list[str] | None = None) -> bytes:
    head = "сорт;урожай" + (";блок" if blocks else "")
    rows = [f"{g};{v}" + (f";{b}" if blocks else "") for g, v, b in
            zip(levels, values, blocks or [""] * len(values))]
    return ("\n".join([head, *rows]) + "\n").encode()


def _run(data: bytes, method: str, roles: dict, kwargs: dict | None = None) -> tuple[dict, dict]:
    """Результат метода и сработавшие правила итога для него."""
    builtins.__biostat_table = parse_file(data)
    bench_methods.exec_method(method, roles, kwargs or {})
    result = json.loads(json.dumps(builtins.__biostat_last.to_dict()))
    out = recognize(builtins.__biostat_table, roles, cls=OUTCOME, method=method, result=result)
    return result, {f["id"]: f for f in out["fired"]}


GROUPS = ["A"] * 4 + ["B"] * 4 + ["C"] * 4
DIFFERENT = [4.1, 4.3, 3.9, 4.2, 5.6, 5.8, 5.5, 5.9, 7.0, 7.2, 6.9, 7.3]
SAME = [4.1, 5.3, 3.9, 4.9, 4.6, 4.0, 5.1, 4.4, 4.8, 4.2, 5.0, 4.3]
ANOVA_ROLES = {"value": "урожай", "group": "сорт"}


def test_significant_anova_leads_to_tukey() -> None:
    res, fired = _run(_csv(GROUPS, DIFFERENT), "one_way_anova", ANOVA_ROLES)
    assert res["p_value"] < 0.001
    assert fired["O.1"]["strength"] == "strong"
    assert fired["O.1"]["message"]["params"] == {"p": "< 0.001", "variant": "pairs"}
    assert "O.2" not in fired


def test_control_level_adds_dunnett_and_blocks_use_the_blocked_tukey() -> None:
    levels = [g.replace("A", "контроль") for g in GROUPS]
    _, fired = _run(_csv(levels, DIFFERENT), "one_way_anova", ANOVA_ROLES)
    assert fired["O.1"]["message"]["params"]["variant"] == "pairs_control"
    blocks = ["I", "II", "III", "IV"] * 3
    roles = {**ANOVA_ROLES, "block": "блок"}
    _, fired = _run(_csv(GROUPS, DIFFERENT, blocks), "rcbd_anova", roles)
    assert fired["O.1"]["message"]["params"]["variant"] == "blocks"


def test_non_significant_anova_points_to_equivalence_and_power() -> None:
    res, fired = _run(_csv(GROUPS, SAME), "one_way_anova", ANOVA_ROLES)
    assert res["p_value"] > 0.05
    assert fired["O.2"]["strength"] == "hint" and "O.1" not in fired
    assert fired["O.2"]["message"]["params"]["p"] == f"= {res['p_value']:.3f}"


def test_outcome_rules_need_the_result_of_the_open_method() -> None:
    """Результат ANOVA, а в форме — Краскел–Уоллис: правила итога молчат."""
    builtins.__biostat_table = parse_file(_csv(GROUPS, DIFFERENT))
    bench_methods.exec_method("one_way_anova", ANOVA_ROLES, {})
    result = json.loads(json.dumps(builtins.__biostat_last.to_dict()))
    table = builtins.__biostat_table
    other = recognize(table, ANOVA_ROLES, cls=OUTCOME, method="kruskal_wallis", result=result)
    assert other["fired"] == []
    plain = recognize(table, ANOVA_ROLES, method="one_way_anova", result=result)
    assert not [f for f in plain["fired"] if f["cls"] == OUTCOME]  # без cls — только данные


def test_milho_full_model_suggests_reducing_it() -> None:
    _, fired = _run(MILHO, "multiple_regression", {"y": "y"}, {"variables": XS})
    assert fired["O.3"]["strength"] == "hint"
    assert fired["O.3"]["message"]["params"] == {"k": 8, "q": 9, "variant": "subsets"}


def test_milho_selection_leads_back_to_the_full_model() -> None:
    _, fired = _run(MILHO, "stepwise_selection", {"y": "y"},
                    {"variables": XS, "strategy": "backward", "criterion": "AIC"})
    assert fired["O.4"]["message"]["params"] == {"x": "x1, x2, x6, x9"}
    _, fired = _run(MILHO, "regression_subsets", {"y": "y"}, {"variables": XS})
    assert fired["O.4"]["message"]["params"] == {"x": "x1, x2, x6, x9"}  # лучшая по AIC


def test_selection_keeping_every_x_is_silent() -> None:
    _, fired = _run(MILHO, "stepwise_selection", {"y": "y"},
                    {"variables": "x1,x6", "strategy": "backward", "criterion": "AIC"})
    assert "O.4" not in fired


# --- Партия 2: факторный ANOVA и GLM ------------------------------------------------

SORTS, DOSES = ["a", "b", "c"], ["N0", "N1"]
CROSSING = {("a", "N0"): 3.0, ("a", "N1"): 5.0, ("b", "N0"): 5.0, ("b", "N1"): 3.0,
            ("c", "N0"): 4.0, ("c", "N1"): 4.0}  # средние по сортам и дозам равны: чистое A×B
NOISE = [0.2, -0.1, 0.0, -0.1]
FACTORIAL_ROLES = {"value": "урожай", "factor_a": "сорт", "factor_b": "доза"}


def _factorial(additive: bool = False, blocks: bool = False, third: bool = False) -> bytes:
    head = ["сорт", "доза", "урожай"] + (["блок"] if blocks else []) + (["полив"] if third else [])
    rows, cell = [], 0
    for a in SORTS:
        for b in DOSES:
            cell += 1  # шум сдвинут по ячейкам: иначе блок поглотит его целиком
            for i in range(len(NOISE)):
                e = NOISE[(i + cell) % len(NOISE)]
                mean = 4.0 + (a == "b") + (b == "N1") if additive else CROSSING[(a, b)]
                for c in (("w0", "w1") if third else ("",)):
                    row = [a, b, f"{mean + e + (0.3 if c == 'w1' else 0):.2f}"]
                    rows.append(row + ([f"I{i + 1}"] if blocks else []) + ([c] if third else []))
    return ("\n".join(";".join(r) for r in [head, *rows]) + "\n").encode()


def test_significant_interaction_leads_to_simple_effects() -> None:
    res, fired = _run(_factorial(), "factorial_anova", FACTORIAL_ROLES)
    table = {r["term"]: r.get("p") for r in res["parameters"]["anova_table"]}
    assert table["сорт.доза"] < 0.001 and table["сорт"] > 0.05
    assert fired["O.5"]["strength"] == "strong"
    assert fired["O.5"]["message"]["params"] == {"term": "сорт × доза", "p": "< 0.001",
                                                 "variant": "pair"}


def test_interaction_with_blocks_or_a_third_factor_points_to_the_table_of_means() -> None:
    blocked = {**FACTORIAL_ROLES, "block": "блок"}
    _, fired = _run(_factorial(blocks=True), "factorial_anova", blocked)
    assert fired["O.5"]["strength"] == "hint"
    assert fired["O.5"]["message"]["params"]["variant"] == "pair_blocks"
    _, fired = _run(_factorial(third=True), "factorial_anova",
                    {**FACTORIAL_ROLES, "factor_c": "полив"})
    assert fired["O.5"]["message"]["params"]["variant"] == "table"
    assert fired["O.5"]["message"]["params"]["term"] == "сорт × доза"


def test_additive_factors_are_silent() -> None:
    res, fired = _run(_factorial(additive=True), "factorial_anova", FACTORIAL_ROLES)
    assert {r["term"]: r.get("p") for r in res["parameters"]["anova_table"]}["сорт.доза"] > 0.05
    assert "O.5" not in fired


SPREAD = [0, 3, 12, 1, 25, 2, 0, 9, 30, 4, 1, 18, 40, 2, 7, 55, 0, 12]
CALM = [5, 6, 4, 5, 7, 6, 9, 10, 8, 11, 9, 10, 14, 13, 15, 12, 16, 14]


def _counts(values: list[int]) -> bytes:
    rows = [f"{'abc'[i // 6]};{v}" for i, v in enumerate(values)]
    return ("\n".join(["вариант;число", *rows]) + "\n").encode()


def test_overdispersed_poisson_glm_suggests_negative_binomial_or_glmm() -> None:
    roles, kwargs = {"value": "число", "factor_a": "вариант"}, {"distribution": "poisson"}
    res, fired = _run(_counts(SPREAD), "glm_analysis", roles, kwargs)
    disp = res["parameters"]["dispersion"]
    assert disp["estimated"] and disp["phi"] > 3
    assert fired["O.6"]["message"]["params"] == {"phi": f"{disp['phi']:.2f}", "p": "< 0.001",
                                                 "variant": "poisson"}
    _, fired = _run(_counts(CALM), "glm_analysis", roles, kwargs)
    assert "O.6" not in fired
    fixed = {**kwargs, "dispersion_method": "fixed"}
    _, fired = _run(_counts(SPREAD), "glm_analysis", roles, fixed)
    assert "O.6" not in fired  # φ = 1 по выбору: об этом предупреждает сам метод


def _merge_on_the_map(fired: list[dict], outcome: list[dict]) -> list[str]:
    """`mergeOutcome` из web/src/outcome.ts настоящим Node (22.6+), как карта."""
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("нужен Node 22.6+ для запуска web/src/outcome.ts")
    src = (ROOT / "web" / "src" / "outcome.ts").as_uri()
    script = (f"import({json.dumps(src)}).then((m) => process.stdout.write(JSON.stringify("
              f"m.mergeOutcome({json.dumps(fired)}, {json.dumps(outcome)}).map((f) => f.id))))")
    run = subprocess.run([exe, "--experimental-strip-types", "--no-warnings", "-e", script],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(run.stdout)


def test_after_the_glm_run_the_map_keeps_the_outcome_not_the_pre_run_warning() -> None:
    """G.1 «оцените φ» (до запуска) и O.6 «φ уже оценён» о том же: после расчёта — одно."""
    roles, kwargs = {"value": "число", "factor_a": "вариант"}, {"distribution": "poisson"}
    _, outcome = _run(_counts(SPREAD), "glm_analysis", roles, kwargs)
    computed = recognize(builtins.__biostat_table, roles, cls=COMPUTED, method="glm_analysis")
    assert "G.1" in {f["id"] for f in computed["fired"]}
    assert outcome["O.6"]["supersedes"] == ["G.1"]
    merged = _merge_on_the_map(computed["fired"], list(outcome.values()))
    assert "O.6" in merged and "G.1" not in merged


# --- Партия 3: две группы, пары, устойчивые тесты ---------------------------------------

TWO = ["A"] * 6 + ["B"] * 6
CLOSE = [4.1, 4.3, 3.9, 4.6, 4.2, 4.4, 4.2, 4.5, 4.0, 4.3, 4.4, 4.1]
TREE = json.loads((ROOT / "web" / "src" / "decisionTree.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("method", ["two_sample_t", "mann_whitney"])
def test_non_significant_two_groups_lead_to_the_two_group_equivalence(method: str) -> None:
    """Кн. стр. 253: незначимое различие не доказывает равенства. Цель — лист своей ветки."""
    res, fired = _run(_csv(TWO, CLOSE), method, ANOVA_ROLES)
    assert res["p_value"] > 0.05 and fired["O.7"]["strength"] == "hint"
    parent = {n["id"]: n.get("parent") for n in TREE["nodes"]}
    assert TREE["targets"]["after_two_ns"] == ["B4a.tost", "P.replication"]
    assert parent["B4a.tost"] == "B4a"  # не через «Три и больше групп»
    _, fired = _run(_csv(TWO, CLOSE[:6] + [v + 3 for v in CLOSE[6:]]), method, ANOVA_ROLES)
    assert "O.7" not in fired


PAIRS = "до;после\n" + "".join(f"{a};{b}\n" for a, b in zip(
    [5, 6, 7, 5, 6, 7, 6, 5], [5.2, 5.8, 7.1, 5.1, 6.2, 6.8, 6.1, 5.0]))


@pytest.mark.parametrize("method", ["paired_t", "wilcoxon"])
def test_non_significant_pairs_point_to_the_ci_of_the_difference(method: str) -> None:
    res, fired = _run(PAIRS.encode(), method, {"before": "до", "after": "после"})
    assert res["p_value"] > 0.05
    assert fired["O.8"]["message"]["params"] == {"p": f"= {res['p_value']:.3f}"}
    assert TREE["targets"]["after_paired_ns"] == []  # метода эквивалентности для пар нет


def test_welch_and_kruskal_wallis_do_not_lead_to_the_anova_comparisons() -> None:
    res, fired = _run(_csv(GROUPS, DIFFERENT), "welch_anova", ANOVA_ROLES)
    assert fired["O.9"]["message"]["params"]["variant"] == "welch" and "O.1" not in fired
    res, fired = _run(_csv(GROUPS, DIFFERENT), "kruskal_wallis", ANOVA_ROLES)
    assert fired["O.9"]["message"]["params"] == {"p": f"= {res['p_value']:.3f}", "variant": "ranks"}
    assert TREE["targets"]["after_robust#ranks"] == ["B4b.transform.means"]
    _, fired = _run(_csv(GROUPS, SAME), "kruskal_wallis", ANOVA_ROLES)
    assert "O.9" not in fired


@pytest.mark.parametrize("rid", ["O.1", "O.2", "O.3", "O.4", "O.5", "O.6", "O.7", "O.8", "O.9"])
def test_outcome_rules_are_registered_as_their_own_class(rid: str) -> None:
    rec = next(r for r in REGISTRY if r.id == rid)
    assert rec.cls == OUTCOME and rec.fn is not None
