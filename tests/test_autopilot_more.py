"""Автопилот: цели «время до события» и «проверить измерения» — выбор метода, числа из методов, ограничения, тексты."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from core.autopilot import prepare, run
from core.runner import run_method
from tests.bland_example import moisture_columns
from tests.icc_example import firmness_columns
from tests.kappa_example import rater_columns
from tests.test_cox import beetle_columns
from tests.test_tobit import _table

ROOT = Path(__file__).resolve().parents[1]
BEETLES = {"value": "дни", "event": "погиб", "group": "обработка"}


def _methods(report: dict) -> list[tuple[str, str]]:
    return [(s["method"], s["role"]) for s in report["steps"]]


def _notes(report: dict, part: str) -> dict[str, dict]:
    return {n["code"]: n["params"] for n in report[part]}


# --- Время до события ------------------------------------------------------------------------------


def test_dishes_are_found_and_the_conclusion_moves_to_cox() -> None:
    table = _table(beetle_columns())
    found = prepare(table, "survival", BEETLES)
    assert (found["unit"], found["event_value"], found["event_levels"], found["levels"]) == ("чашка", "1", ["0", "1"], 3)
    report = run(table, "survival", BEETLES)
    assert _methods(report) == [("cox_regression", "main"), ("kaplan_meier", "companion")]
    cox = run_method(table, "cox_regression", BEETLES | {"unit": "чашка"}, {}, module="core.stats.cox", kind="by_table")
    group = cox.parameters["term_tests"][0]
    said = _notes(report, "conclusions")
    assert said["sv_differ_cox"] == {"chi2": group["chi2"], "df": group["df"], "p": group["p"]}
    assert said["sv_pairs"] == {"total": 3, "significant": sum(r["p_adjusted"] < 0.05 for r in cox.parameters["pairwise"])}
    assert "block_none" not in _notes(report, "decisions")  # «независимые единицы» противоречило бы чашкам


def test_without_dishes_the_log_rank_test_decides() -> None:
    table = _table(beetle_columns())
    report = run(table, "survival", BEETLES, {"use_unit": False})
    assert _methods(report) == [("kaplan_meier", "main"), ("cox_regression", "companion")]
    km = run_method(table, "kaplan_meier", BEETLES, {}, module="core.stats.survival", kind="categorical")
    assert _notes(report, "conclusions")["sv_differ_logrank"]["p"] == km.p_value
    assert "контроль — 12.5" in _notes(report, "conclusions")["sv_medians"]["items"]


def test_covariates_and_a_single_curve() -> None:
    table = _table(beetle_columns())
    report = run(table, "survival", BEETLES, {"use_unit": False, "responses": ["масса"]})
    assert _methods(report)[0] == ("cox_regression", "main")
    hr = _notes(report, "conclusions")["sv_hr_covariate"]
    assert hr["term"] == "масса" and hr["hr"] < 1
    one = run(table, "survival", {k: BEETLES[k] for k in ("value", "event")})
    assert _methods(one) == [("kaplan_meier", "main")] and set(_notes(one, "conclusions")) == {"sv_median"}


def test_only_a_covariate_without_groups() -> None:
    report = run(_table(beetle_columns()), "survival", {k: BEETLES[k] for k in ("value", "event")}, {"responses": ["масса"]})
    assert _methods(report)[0] == ("cox_regression", "main") and "sv_hr_covariate" in _notes(report, "conclusions")


def test_two_groups_give_a_hazard_ratio_and_limitations() -> None:
    rng = np.random.default_rng(3)
    n = 24
    time = np.concatenate([rng.exponential(8, n // 2), rng.exponential(4, n // 2)]).round(2)
    dead = np.where(np.arange(n) % 4 == 0, "нет", "да")
    table = _table({"дни": time, "погиб": dead, "г": ["а"] * (n // 2) + ["б"] * (n // 2)})
    report = run(table, "survival", {"value": "дни", "event": "погиб", "group": "г"}, {"context": "observation"})
    assert _notes(report, "conclusions")["sv_hr"]["term"] == "б / а"
    limits = _notes(report, "limitations")
    lost = np.sum((dead == "нет") & (time < time.max()))
    assert limits["sv_early_censoring"] == {"n": lost} and "causality" in limits


def test_unknown_event_value_is_left_to_the_user() -> None:
    d = beetle_columns()
    table = _table(d | {"погиб": ["x" if v else "z" for v in d["погиб"]]})
    assert prepare(table, "survival", BEETLES)["event_value"] is None
    assert _notes(run(table, "survival", BEETLES), "conclusions") == {"refused": {}}
    report = run(table, "survival", BEETLES, {"event_value": "x"})
    assert report["conclusions"] == run(_table(d), "survival", BEETLES)["conclusions"]


def test_a_column_repeated_in_every_group_is_not_a_dish() -> None:
    d = beetle_columns()
    d["чашка"] = [f"n{i % 4}" for i in range(len(d["дни"]))]
    assert prepare(_table(d), "survival", BEETLES)["unit"] is None


# --- Проверить измерения ----------------------------------------------------------------------------


def test_two_instruments_get_bland_altman_and_icc() -> None:
    table = _table(moisture_columns())
    cols = prepare(table, "agreement", {})["columns"]
    assert cols == ["прибор", "лаборатория"]
    report = run(table, "agreement", {}, {"responses": cols})
    assert _methods(report) == [("bland_altman", "main"), ("icc", "companion")]
    assert "ag_no_limit" in _notes(report, "limitations") and _notes(report, "conclusions")["ag_bias"]["bias"] == pytest.approx(0.6)
    for limit, answer in (("2,5", "yes"), ("2", "unclear"), ("1", "no")):
        said = _notes(run(table, "agreement", {}, {"responses": cols, "limit": limit}), "conclusions")
        assert f"ag_replace_{answer}" in said


def test_three_instruments_get_icc_with_the_shift() -> None:
    table = _table(firmness_columns())
    report = run(table, "agreement", {}, {"responses": prepare(table, "agreement", {})["columns"]})
    assert _methods(report) == [("icc", "main")]
    assert _notes(report, "conclusions")["ag_icc"]["level"] == "icc.level.moderate"
    assert {"ag_shift", "ag_few_raters"} <= set(_notes(report, "limitations"))


def test_ratings_get_kappa_and_scores_get_weights() -> None:
    table = _table(rater_columns())
    report = run(table, "agreement", {}, {"responses": prepare(table, "agreement", {})["columns"]})
    assert _methods(report) == [("cohen_kappa", "main")] and report["steps"][0]["params"]["weights"] == "none"
    rng = np.random.default_rng(1)
    a = rng.integers(1, 6, 60)
    scores = _table({"эксперт А": a, "эксперт Б": np.clip(a + rng.integers(-1, 2, 60), 1, 5)})
    step = run(scores, "agreement", {}, {"responses": ["эксперт А", "эксперт Б"]})["steps"][0]
    assert step["method"] == "cohen_kappa" and step["params"]["weights"] == "quadratic"


@pytest.mark.parametrize("cols", [["прибор"], ["прибор", "сорт"], ["сорт", "сорт2", "сорт3"]])
def test_wrong_choice_of_columns_is_refused(cols) -> None:
    table = _table(moisture_columns() | {c: ["а", "б"] * 20 for c in ("сорт", "сорт2", "сорт3")})
    with pytest.raises(ValueError):
        run(table, "agreement", {}, {"responses": cols})


def test_words_of_the_scales_match_the_site() -> None:
    from core.autopilot_agreement import _icc_level, _kappa_level

    icc = (ROOT / "web/src/IccTables.tsx").read_text(encoding="utf-8")
    assert 'v < 0.5 ? "poor" : v < 0.75 ? "moderate" : v < 0.9 ? "good" : "excellent"' in icc
    assert [_icc_level(v) for v in (0.49, 0.5, 0.75, 0.9)] == ["poor", "moderate", "good", "excellent"]
    assert [_kappa_level(v) for v in (-0.1, 0, 0.2, 0.21, 0.6, 0.8, 0.81)] == \
        ["less", "slight", "slight", "fair", "moderate", "substantial", "perfect"]


# --- Общее ----------------------------------------------------------------------------------------


def test_reports_are_json() -> None:
    for report in (run(_table(beetle_columns()), "survival", BEETLES),
                   run(_table(moisture_columns()), "agreement", {}, {"responses": ["прибор", "лаборатория"]})):
        json.dumps(report, allow_nan=False)


def test_every_code_has_text_in_every_language() -> None:
    i18n = (ROOT / "web/src/i18n.tsx").read_text(encoding="utf-8")
    keys = set(re.findall(r'"((?:ap\.(?:sv|ag)|goal\.role\.survival)\.\w+)"',
                          (ROOT / "web/src/AutopilotExtras.tsx").read_text(encoding="utf-8")
                          + (ROOT / "web/src/AutopilotPanel.tsx").read_text(encoding="utf-8")))
    keys |= {"ap.plan.survival", "ap.plan.survivalOne", "ap.plan.agreement"} | {f"ap.r.ag_replace_{a}" for a in ("yes", "no", "unclear")}
    codes = r'"((?:sv|ag)_[a-z_]*[a-z])"'
    where = {"plan": "ap.d.", "checks": "ap.c.", "limitations": "ap.l."}
    for name in ("survival", "agreement"):
        for fn in re.split(r"\n(?=def )", (ROOT / f"core/autopilot_{name}.py").read_text(encoding="utf-8")):
            head = fn[:fn.find("(")]
            prefix = next((p for word, p in where.items() if word in head), "ap.r.")
            keys |= {prefix + code for code in re.findall(codes, fn)}
    assert len(keys) > 60
    for key in sorted(keys):
        assert i18n.count(f'"{key}":') == 3, key
