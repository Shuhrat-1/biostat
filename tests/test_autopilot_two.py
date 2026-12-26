"""Автопилот с двумя факторами и «Простые эффекты» с блоками и крупными делянками."""

import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

from core.autopilot import prepare, run
from core.autopilot_two import fallback
from core.export_r import r_script
from core.runner import run_method
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
Y, A, B, BLOCK = "урожай, т/га", "сорт", "доза N", "блок"
ROLES = {"value": Y, "group": A}
SORTS, DOSES = ("Заря", "Нива", "Рассвет"), (0, 60, 120)
MODULES = {"factorial_anova": "factorial", "split_plot_anova": "designs", "mixed_model": "mixed",
           "simple_effects": "simple_effects", "unbalanced_anova": "unbalanced"}


def _text(years: int = 1, lost: tuple[int, ...] = (), twist: float = 0.0, blocks: int = 4,
          skip: tuple[str, int] | None = None) -> str:
    rng, rows = random.Random(7), [f"год;{BLOCK};{A};{B};{Y}"]
    for year in range(years):
        for b in range(1, blocks + 1):
            for i, sort in enumerate(SORTS):
                for dose in DOSES:
                    y = 3.5 + 0.4 * i + (0.015 + twist * i) * dose + 0.25 * b + rng.gauss(0, 0.25)
                    if skip != (sort, dose):
                        rows.append(f"{2024 + year};Б{b};{sort};{dose};" + ("н/д" if len(rows) in lost else f"{y:.2f}"))
    return "\n".join(rows).replace(".", ",")


def _trial(**options: object) -> object:
    return parse_file(_text(**options).encode())


def _run(table: object, method: str, columns: dict, **params: str) -> dict:
    return run_method(table, method, columns, params, module=f"core.stats.{MODULES[method]}", kind="structured").to_dict()


def _two(table: object, **options: object) -> dict:
    return run(table, "compare", ROLES, {"factor_b": B, **options})


def _codes(items: list[dict]) -> list[str]:
    return [x["code"] for x in items]


FACTORS = {"value": Y, "factor_a": A, "factor_b": B}


# --- «Простые эффекты» с блоками --------------------------------------------------------------------


def test_with_complete_blocks_everything_uses_the_factorial_anova_error() -> None:
    """Ошибка — остаток «блок + сочетание» (Welham, стр. 172): те же s², df и F, что у ANOVA с блоками."""
    table = _trial()
    mine, anova = _run(table, "simple_effects", {**FACTORS, "block": BLOCK}), _run(table, "factorial_anova", {**FACTORS, "block": BLOCK})
    st, other = mine["statistics"], anova["statistics"]
    assert (st["ms_within"], st["df_within"]) == pytest.approx((other["ms_resid"], other["df_resid"]))
    assert st["F_interaction"] == pytest.approx(other[f"F_{A}.{B}"])
    assert [m["F"] for m in mine["parameters"]["margins"]] == pytest.approx([other[f"F_{A}"], other[f"F_{B}"]])


@pytest.mark.parametrize("whole", [A, B])
def test_reml_error_equals_the_split_plot_anova(whole: str) -> None:
    """Полный split-plot: REML повторяет ANOVA страт (Welham, стр. 220) — F и df обоих факторов и взаимодействия."""
    table, other = _trial(), B if whole == A else A
    mine = _run(table, "simple_effects", {**FACTORS, "block": BLOCK, "whole_plot": whole})
    anova = _run(table, "split_plot_anova", {"value": Y, "factor_a": whole, "factor_b": other, "block": BLOCK})["statistics"]
    margins = {m["factor"]: m for m in mine["parameters"]["margins"]}
    assert mine["parameters"]["error"] == "reml"
    assert margins[whole]["F"] == pytest.approx(anova[f"F_{whole}"], rel=1e-5) and margins[whole]["ddf"] == pytest.approx(6, rel=1e-4)
    assert margins[other]["F"] == pytest.approx(anova[f"F_{other}"], rel=1e-5) and margins[other]["ddf"] == pytest.approx(18, rel=1e-4)
    assert mine["statistics"]["F_interaction"] == pytest.approx(anova[f"F_{whole}.{other}"], rel=1e-5)


def test_lost_plots_and_repeated_rows_match_the_mixed_model() -> None:
    for table, params in ((_trial(lost=(5, 20)), {}), (_trial(years=2, lost=(3,)), {"cell_unit": "yes"})):
        mine = _run(table, "simple_effects", {**FACTORS, "block": BLOCK})
        mixed = _run(table, "mixed_model", {**FACTORS, "stratum_1": BLOCK}, **params)["parameters"]
        assert mine["statistics"]["F_interaction"] == pytest.approx(mixed["marginal"][0]["F"], rel=1e-6)
        assert mine["statistics"]["ddf_interaction"] == pytest.approx(mixed["marginal"][0]["ddf"], rel=1e-6)
        cells = {f"{c['a']} × {c['b']}": c["mean"] for c in mine["parameters"]["cell_means"]}
        assert cells == pytest.approx({p["cell"]: p["mean"] for p in mixed["predictions"]}, rel=1e-6)


def test_repeated_rows_of_a_cell_are_not_replicates() -> None:
    """По две строки на сочетание в блоке: F и df — как у анализа средних этих ячеек."""
    table = _trial(years=2)
    cells: dict[tuple[str, str, str], list[float]] = {}
    for b, s, d, y in zip(*(table.column_values(c) for c in (BLOCK, A, B)), table.numeric_column(Y)):
        cells.setdefault((b, s, d), []).append(y)
    means = parse_file("\n".join([f"{BLOCK};{A};{B};{Y}", *(";".join([*k, repr(float(np.mean(v)))]) for k, v in cells.items())]).encode())
    rows, avg = (_run(t, "simple_effects", {**FACTORS, "block": BLOCK})["statistics"] for t in (table, means))
    assert (rows["F_interaction"], rows["ddf_interaction"]) == pytest.approx((avg["F_interaction"], avg["df_within"]), rel=1e-4)


def test_cell_letters_agree_with_the_tukey_pairs() -> None:
    par = _run(_trial(), "simple_effects", {**FACTORS, "block": BLOCK})["parameters"]
    letters = {(c["a"], c["b"]): set(c["letters"]) for c in par["cell_means"]}
    for pair in (p for p in par["comparisons"] if p["family"] == f"{A} | {B}"):
        one, two = ((p.split(" @ ")[0], pair["level"]) for p in (pair["group1"], pair["group2"]))
        assert bool(letters[one] & letters[two]) != pair["reject"]


# --- Автопилот ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("table", "options", "method", "why"), [
    (_trial(), {}, "factorial_anova", ["two_blocks"]),
    (_trial(), {"use_block": False}, "factorial_anova", ["two_even"]),
    (_trial(lost=(5,)), {"use_block": False}, "unbalanced_anova", ["two_uneven"]),
    (_trial(lost=(5,)), {}, "mixed_model", ["cells_empty", "mixed"]),
    (_trial(years=2), {}, "mixed_model", ["cells_many", "mixed"]),
    (_trial(), {"whole_plot": B}, "split_plot_anova", ["two_whole", "two_split"]),
    (_trial(lost=(5,)), {"whole_plot": A}, "mixed_model", ["two_whole", "cells_empty", "mixed"]),
])
def test_layout_decides_the_method(table: object, options: dict, method: str, why: list[str]) -> None:
    r = _two(table, **options)
    assert [s["method"] for s in r["steps"]] == [method, "simple_effects"] and all(s["leaf"] for s in r["steps"])
    assert _codes(r["decisions"])[2:-1] == why
    assert _codes(r["conclusions"])[0] in ("two_parallel", "two_depends") and r["checks"]
    assert ("two_random" in _codes(r["limitations"])) == (options.get("use_block", True) and "whole_plot" not in options)
    json.dumps(r, allow_nan=False)


def test_an_interaction_switches_the_conclusions_to_levels_of_the_second_factor() -> None:
    plain, twisted = _two(_trial()), _two(_trial(twist=0.01))
    assert _codes(plain["conclusions"]) == ["two_parallel", "two_main", "two_main"]
    assert _codes(twisted["conclusions"])[0] == "two_depends"
    assert [c["params"]["at"] for c in twisted["conclusions"][1:]] == ["0", "60", "120"]
    assert {c["params"]["m"] for c in twisted["conclusions"][1:]} == {3}


def test_other_factors_of_the_file_are_named_only_when_averaged_over() -> None:
    r = _two(_trial(years=2))
    assert next(x for x in r["limitations"] if x["code"] == "two_other")["params"] == {"factors": "год"}
    assert "two_other" not in _codes(_two(_trial())["limitations"])


def test_single_rows_use_the_second_factor_as_a_block() -> None:
    """Одна строка на сочетание: взаимодействие и ошибка неразличимы (Welham, стр. 58)."""
    r = _two(_trial(blocks=1))
    assert [s["method"] for s in r["steps"]] == ["rcbd_anova", "mean_comparisons"]
    assert _codes(r["decisions"])[:2] == ["two_single", "block_used"] and r["steps"][0]["columns"]["block"] == B


def test_absent_combinations_fall_back_to_one_factor_with_the_reason() -> None:
    r = _two(_trial(skip=("Нива", 60)))
    assert r["decisions"][0] == {"code": "two_missing", "params": {"n": 1, "b": B}}
    assert r["steps"][0]["method"] == "mixed_model" and "factor_b" not in r["steps"][0]["columns"]
    assert r["limitations"][0] == {"code": "two_unadjusted", "params": {"a": A, "b": B}}
    assert "two_unadjusted" not in _codes(_two(_trial(blocks=1))["limitations"])
    assert fallback(_trial(), ROLES | {"factor_b": B}, {"factor_b": B, "use_block": True}) is None


def test_prepare_offers_crossed_columns_and_does_not_take_the_second_factor_for_a_block() -> None:
    assert prepare(_trial(), "compare", ROLES)["factors"] == [B]
    found = prepare(_trial(blocks=1), "compare", ROLES)
    assert found["block"] == B and not found["block_named"]  # доза, угаданная блоком: форма предложит её вторым фактором
    assert prepare(_trial(), "compare", ROLES)["block_named"]
    assert prepare(_trial(blocks=1), "compare", ROLES | {"factor_b": B})["block"] != B


@pytest.mark.parametrize(("table", "options"), [
    (_trial(), {}), (_trial(lost=(5,)), {"use_block": False}), (_trial(years=2, lost=(5,)), {}), (_trial(), {"whole_plot": A})])
def test_r_script_covers_every_layout(table: object, options: dict) -> None:
    text = r_script(table, None, _two(table, **options)["steps"], {}, "ru")
    assert "нет шаблона" not in text and "f$pair" in text and f"{A}: F" in text


def _many(**options: object) -> object:
    """Второй отклик «масса» — урожай без взаимодействия и с шумом; третий, «оценка», — только шум."""
    rng, lines = random.Random(5), _text(**options).split("\n")
    out = [lines[0] + ";масса;оценка"]
    for line in lines[1:]:
        sort = line.split(";")[2]
        out.append(f"{line};{str(round(30 + 3 * SORTS.index(sort) + rng.gauss(0, 0.8), 2)).replace('.', ',')};{rng.randint(1, 9)}")
    return parse_file("\n".join(out).encode())


def test_several_responses_with_two_factors_give_one_table_and_a_check_of_each() -> None:
    r = _two(_many(twist=0.01), responses=["масса", "оценка"])
    main, *single = r["steps"]
    assert main["method"] == "batch_group_comparison" and main["leaf"]
    assert main["columns"] == {"group": A, "factor_b": B, "block": BLOCK} and main["params"]["responses"].split("\n") == [Y, "масса", "оценка"]
    assert [s["method"] for s in single] == ["factorial_anova"] * 3 and {s["role"] for s in single} == {"diagnostics"}
    assert _codes(r["decisions"]) == ["block_used", "two_levels", "tb_model", "tb_holm"]
    assert [c["params"]["response"] for c in r["checks"]] == [Y, "масса", "оценка"]
    assert _codes(r["conclusions"]) == ["tb_depends", "tb_main", "tb_main_none"]
    assert r["conclusions"][0]["params"]["responses"] == Y and r["conclusions"][1]["params"] == {"c": A, "k": 1, "m": 2, "responses": "масса"}
    assert {"not_multivariate", "two_random"} <= set(_codes(r["limitations"]))
    json.dumps(r, allow_nan=False)


def test_several_responses_lost_plot_whole_plots_and_fallback() -> None:
    lost = _two(_many(lost=(5,)), responses=["масса"])
    assert [s["method"] for s in lost["steps"][1:]] == ["mixed_model", "factorial_anova"]
    assert next(d for d in lost["decisions"] if d["code"] == "batch_mixed")["params"] == {"responses": Y}
    whole = _two(_many(), responses=["масса"], whole_plot=A)
    assert whole["steps"][1]["method"] == "split_plot_anova" and "two_whole" in _codes(whole["decisions"])
    back = _two(_many(skip=("Нива", 60)), responses=["масса"])
    assert back["decisions"][0]["code"] == "two_missing" and back["limitations"][0]["code"] == "two_unadjusted"
    assert "factor_b" not in back["steps"][0]["columns"] and back["steps"][0]["method"] == "batch_group_comparison"


@pytest.mark.parametrize("main", [Y, "редкий"])
def test_a_response_measured_in_one_group_does_not_break_the_table(main: str) -> None:
    lines = _text().split("\n")
    rows = [lines[0] + ";редкий"] + [f"{x};{'5,1' if i == 0 else 'н/д'}" for i, x in enumerate(lines[1:])]
    r = run(parse_file("\n".join(rows).encode()), "compare", ROLES | {"value": main}, {"factor_b": B, "responses": [Y, "редкий"]})
    assert "batch_response_failed" in _codes(r["steps"][0]["result"]["warnings"]) and r["conclusions"]
    assert next(c["params"]["variances"] for c in r["checks"] if c["params"]["response"] == "редкий") is None


def test_every_code_has_text_in_every_language() -> None:
    i18n = (ROOT / "web/src/i18n.tsx").read_text(encoding="utf-8")
    panel = "".join((ROOT / "web/src" / f).read_text(encoding="utf-8") for f in ("AutopilotPanel.tsx", "TwoWayTables.tsx"))
    keys = set(re.findall(r'"((?:ap\.two|two)\.\w+)"', panel)) | {"ap.plan.two"}
    for fn in re.split(r"\n(?=def )", (ROOT / "core/autopilot_two.py").read_text(encoding="utf-8")):
        head = fn[:fn.find("(")]
        codes = re.findall(r'"((?:two|control_two)_?[a-z_]*[a-z])"', fn)
        prefix = "ap.l." if "_limitations" in head else "ap.r." if any(w in head for w in ("_conclusions", "_by_level", "_main_effect")) else "ap.d."
        with_f = ("two_depends", "two_parallel", "two_main", "two_main_none")
        keys |= {f"{prefix}{c}{'_F' if c in with_f else ''}" for c in codes if c != "two_way"}
    batch = (ROOT / "core/autopilot_batch_two.py").read_text(encoding="utf-8")
    for fn in re.split(r"\n(?=def )", batch):
        prefix = {"_decisions": "ap.d.", "_conclusions": "ap.r."}.get(fn[4:fn.find("(")])
        keys |= {f"{prefix}{c}" for c in re.findall(r'"(tb_\w+)"', fn) if prefix}
    assert len(keys) > 30 and set(re.findall(r'"(tb_\w+)"', batch)) == {k[5:] for k in keys if ".tb_" in k}
    keys.add("ap.plan.twoBatch")
    for key in sorted(keys):
        assert i18n.count(f'"{key}":') == 3, key
