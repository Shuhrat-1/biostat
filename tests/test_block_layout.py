"""Блоки с неровной раскладкой: погибшая делянка, несколько строк в ячейке, другие факторы в файле.

До 25.12.2026 автопилот и сводная таблица откликов в этих случаях ничего не считали: ANOVA с блоками
требует ровно одного наблюдения каждого варианта в каждом блоке.
"""

import json
import random

import numpy as np
import pytest

from core.autopilot import run
from core.export_r import r_script
from core.runner import run_method
from core.stats.block_layout import block_layout, mixed_columns
from core.stats.reml import contrast_dfs, kenward_roger_df, reml_fit
from core.validation.parser import parse_file

Y, G, B = "урожай, т/га", "сорт", "блок"
ROLES = {"value": Y, "group": G}


def _trial(doses: tuple[int, ...] = (0,), plants: int = 1, lost: tuple[int, ...] = ()) -> object:
    rng, rows = random.Random(5), [f"{B};{G};доза N;{Y};белок"]
    for b in range(1, 5):
        for i, sort in enumerate(("Заря", "Нива", "Рассвет")):
            for dose in doses:
                for _ in range(plants):
                    y = 3.5 + 0.4 * i + 0.015 * dose + 0.2 * b + rng.gauss(0, 0.25)
                    rows.append(f"Б{b};{sort};{dose};" + ("н/д" if len(rows) in lost else f"{y:.2f}") + f";{rng.gauss(11, 0.3):.1f}")
    return parse_file("\n".join(rows).replace(".", ",").encode())


def _codes(items: list[dict]) -> list[str]:
    return [x["code"] for x in items]


def _mixed(table: object, **extra: str) -> dict:
    cols = mixed_columns(block_layout(table, Y, G, B), Y, G, B) | extra
    return run_method(table, "mixed_model", cols, {}, module="core.stats.mixed", kind="structured").to_dict()["parameters"]


def test_layout_counts_only_rows_with_a_response() -> None:
    whole, holed, plants = (block_layout(t, Y, G, B) for t in (_trial(), _trial(lost=(5,)), _trial(plants=3)))
    assert whole.complete and (holed.empty, holed.most, holed.complete) == (1, 1, False)
    assert (plants.empty, plants.most) == (0, 3)
    assert "stratum_2" not in mixed_columns(holed, Y, G, B) and mixed_columns(plants, Y, G, B)["stratum_2"] == G


def test_on_a_complete_layout_pairs_and_letters_equal_tukey_after_block_anova() -> None:
    """Та же модель двумя путями: REML с Кенвардом–Роджером и ANOVA с блоками с Тьюки."""
    table = _trial()
    mine = _mixed(table)
    tukey = run_method(table, "mean_comparisons", {"value": Y, "group": G, "block": B}, {"procedure": "tukey"},
                       module="core.stats.multcomp", kind="structured").to_dict()["parameters"]
    for a, b in zip(mine["comparisons"], tukey["comparisons"]):
        assert (a["group1"], a["group2"]) == (b["group1"], b["group2"])
        for key in ("mean_diff", "sed", "p_adjusted", "ci_lower", "ci_upper"):
            assert a[key] == pytest.approx(b[key], rel=1e-7, abs=1e-9), key
    assert mine["letters"] == tukey["letters"]


@pytest.mark.parametrize("options", [{"plants": 3}, {"doses": (0, 60, 120)}])
def test_several_rows_in_a_cell_equal_block_anova_on_cell_means(options: dict) -> None:
    """Строки одной делянки — не повторности: F и df как у ANOVA с блоками по средним ячеек (Welham, стр. 145)."""
    table = _trial(**options)
    cells: dict[tuple[str, str], list[float]] = {}
    for b, g, y in zip(table.column_values(B), table.column_values(G), table.numeric_column(Y)):
        cells.setdefault((b, g), []).append(y)
    m = np.array([[np.mean(cells[b, g]) for g in ("Заря", "Нива", "Рассвет")] for b in ("Б1", "Б2", "Б3", "Б4")])
    rest = m - m.mean(0) - m.mean(1, keepdims=True) + m.mean()
    f = (4 * np.sum((m.mean(0) - m.mean()) ** 2) / 2) / (np.sum(rest ** 2) / 6)
    row = _mixed(table)["marginal"][0]
    assert row["F"] == pytest.approx(f, rel=1e-6) and row["ddf"] == pytest.approx(6, rel=1e-6)


def test_many_contrast_dfs_equal_the_general_formula() -> None:
    rng = np.random.default_rng(3)
    block, treat = np.repeat(np.arange(6), 5)[:-3], np.tile(np.arange(5), 6)[:-3]
    x = np.column_stack([np.ones(27), *(treat == k for k in range(1, 5))]).astype(float)
    fit = reml_fit(rng.normal(size=27) + block, x, [np.eye(6)[block]])
    rows = rng.normal(size=(7, 5))
    assert contrast_dfs(fit, rows) == pytest.approx([kenward_roger_df(fit, r[:, None]) for r in rows], rel=1e-9)


@pytest.mark.parametrize(("options", "notes"), [
    ({"lost": (5,)}, ["cells_empty"]), ({"plants": 3}, ["cells_many"]),
    ({"doses": (0, 60, 120), "lost": (7,)}, ["cells_many"]),
])
def test_autopilot_answers_when_the_block_layout_is_uneven(options: dict, notes: list[str]) -> None:
    r = run(_trial(**options), "compare", ROLES)
    assert [s["method"] for s in r["steps"]] == ["mixed_model"] and r["steps"][0]["leaf"] == "B1.mixed"
    assert _codes(r["decisions"]) == ["block_used", "levels", *notes, "mixed", "pairs_mixed"]
    assert _codes(r["conclusions"]) == ["differ", "pairs"] and r["conclusions"][1]["params"]["total"] == 3
    assert all(m["letter"] and m["se_basis"] == "model" for m in r["means"])
    assert _codes(r["checks"]) == ["normality", "std_residuals"]
    assert ("other_factors" in _codes(r["limitations"])) == ("doses" in options)
    json.dumps(r)


def test_a_block_column_with_one_row_per_level_is_only_a_number() -> None:
    table = parse_file(("блок;сорт;y\n" + "\n".join(f"{i};{'АБВ'[i % 3]};{i % 5 + i % 3}" for i in range(12))).encode())
    r = run(table, "compare", {"value": "y", "group": "сорт", "block": "блок"})
    assert r["steps"][0]["method"] == "welch_anova" and r["decisions"][0]["code"] == "block_none"


def test_dose_column_can_be_the_group() -> None:
    r = run(_trial(doses=(0, 60, 120)), "compare", {"value": Y, "group": "доза N"})
    assert [m["level"] for m in r["means"]] == ["0", "60", "120"] and r["conclusions"][0]["code"] == "differ"


def test_batch_table_takes_the_mixed_model_only_for_uneven_responses() -> None:
    table = _trial(lost=(5,))
    r = run(table, "compare", ROLES, {"responses": ["белок"]})
    rows = {x["response"]: x for x in r["steps"][0]["result"]["parameters"]["rows"]}
    assert (rows[Y]["test"], rows["белок"]["test"]) == ("mixed", "rcbd")
    assert rows[Y]["p"] == pytest.approx(_mixed(table)["marginal"][0]["p"]) and rows[Y]["letters"]
    assert [s["method"] for s in r["steps"]] == ["batch_group_comparison", "mixed_model", "rcbd_anova"]
    assert not any(c["params"]["failed"] for c in r["checks"])
    assert "batch_mixed" in _codes(r["decisions"])


def test_r_script_checks_the_mixed_rows_and_pairs() -> None:
    table = _trial(plants=2, lost=(5,))
    for cols, method, params in (
            ({"group": G, "block": B}, "batch_group_comparison", {"responses": Y}),
            (mixed_columns(block_layout(table, Y, G, B), Y, G, B), "mixed_model", {})):
        module, kind = {"mixed_model": ("core.stats.mixed", "structured"),
                        "batch_group_comparison": ("core.stats.batch", "batch")}[method]
        res = run_method(table, method, cols, params, module=module, kind=kind).to_dict()
        text = r_script(table, None, [{"method": method, "columns": cols, "params": params, "result": res}], {}, "ru")
        assert "tukey_pair <- function" in text and "reml <- function" in text and "нет шаблона" not in text
