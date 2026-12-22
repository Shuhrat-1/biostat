"""Карточка «Что вы хотите узнать?» (этап 0 плана автопилота).

Цель открывает узел карты; после главных ролей форма открывается на методе цели.
До цели (или листа карты, ссылки, плана) форма не открывается сама на первом
методе каталога — раньше это всегда была «Сводная статистика».
"""

import json
import re
from pathlib import Path

from core.validation.catalog import CATALOG

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "web" / "src"
GOAL = (SRC / "GoalCard.tsx").read_text(encoding="utf-8")
APP = (SRC / "App.tsx").read_text(encoding="utf-8")
I18N = (SRC / "i18n.tsx").read_text(encoding="utf-8")
TREE = json.loads((SRC / "decisionTree.json").read_text(encoding="utf-8"))


def test_goal_nodes_exist_in_the_tree() -> None:
    block = re.search(r"GOAL_NODE[^{]*\{([^}]*)\}", GOAL).group(1)
    nodes = re.findall(r'\w+: "([\w.]+)"', block)
    ids = {n["id"] for n in TREE["nodes"]}
    assert len(nodes) == 9 and set(nodes) <= ids


def test_goal_methods_are_in_the_catalog() -> None:
    body = GOAL[GOAL.index("export function goalMethod"):GOAL.index("function levels")]
    methods = set(re.findall(r'"([a-z_]+)"', body)) - {"describe", "plan", "relate", "compare", "mcompare", "structure", "survival"}
    known = {spec.method for spec in CATALOG}
    assert methods == {"describe_all", "replication_power", "simple_linear_regression",
                       "two_sample_t", "one_way_anova", "manova", "principal_components", "kaplan_meier"}
    assert methods <= known


def test_goal_texts_in_every_language() -> None:
    plain = re.findall(r't\("((?:goal|method\.waiting|quality\.makeCategory)[\w.]*)"\)',
                       GOAL + APP + (SRC / "components.tsx").read_text(encoding="utf-8"))
    keys = set(plain) | {f"goal.{g}{sub}" for g in ("describe", "compare", "relate", "response", "plan", "survival", "agreement")
                         for sub in ("", ".sub")}
    keys |= {f"goal.role.{r}" for r in ("value", "group", "y", "x", "response")}
    keys |= {f"goal.role.survival.{r}" for r in ("value", "event", "group")}
    assert "method.waiting.all" in keys and "quality.makeCategory" in keys
    for key in keys:
        assert I18N.count(f'"{key}":') == 3, key


def test_form_waits_for_a_goal_or_a_map_request() -> None:
    assert "{!formShown && !result ? (" in APP
    assert re.search(r"if \(map\.request\) setFormShown\(true\)", APP)
    assert "map.requestMethod(method, undefined, goalRoles)" in APP
