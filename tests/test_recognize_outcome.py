"""Правила итога (этап «Что дальше»): итог метода → следующий шаг на карте.

Путь — как в браузере: файл → метод через шаблон моста → recognize(cls="outcome")
с результатом. Эталоны поведения: значимый и незначимый ANOVA (с блоками и без,
с контролем и без) и milho (полная модель → отбор → сравнение с полной).
"""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_methods  # noqa: E402

from core.validation import recognizers  # noqa: E402, F401
from core.validation.parser import parse_file  # noqa: E402
from core.validation.recognize import OUTCOME, REGISTRY, recognize  # noqa: E402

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
    assert recognize(table, ANOVA_ROLES, cls=OUTCOME, method="kruskal_wallis", result=result)["fired"] == []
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


@pytest.mark.parametrize("rid", ["O.1", "O.2", "O.3", "O.4"])
def test_outcome_rules_are_registered_as_their_own_class(rid: str) -> None:
    rec = next(r for r in REGISTRY if r.id == rid)
    assert rec.cls == OUTCOME and rec.fn is not None
