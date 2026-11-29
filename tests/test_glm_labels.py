"""Отклик из двух меток («да/нет») в GLM и GLMM: те же оценки, что у 0/1 с m = 1.

Правило карты R2.1 (variant labels) ведёт такой отклик в ветку «Доля»; до правки
glm_analysis и glmm_analysis принимали только числа, и главный лист ветки был недоступен.
"""

from __future__ import annotations

import pytest

from core.stats.glm import glm_analysis
from core.stats.glmm import glmm_analysis

ALIVE = ["alive", "dead", "alive", "alive", "dead", "dead", "alive", "dead", "alive", "alive",
         "dead", "alive"] * 2
GROUP = ["a"] * 8 + ["b"] * 8 + ["c"] * 8
BLOCK = [str(i % 4) for i in range(24)]
CODED = [1.0 if v == "alive" else 0.0 for v in ALIVE]


def _codes(res) -> list[str]:
    return [w.code for w in res.warnings]


def test_glm_labels_equal_zero_one_with_m1():
    labels = glm_analysis(ALIVE, factor_a=GROUP, success="alive")
    coded = glm_analysis(CODED, factor_a=GROUP, n_trials=1)
    assert labels.p_value == pytest.approx(coded.p_value, rel=1e-12)
    assert labels.statistics == pytest.approx(coded.statistics, rel=1e-12)
    assert labels.parameters["success"] == "alive"


def test_glmm_labels_equal_zero_one_with_m1():
    labels = glmm_analysis(ALIVE, stratum_1=BLOCK, factor_a=GROUP, success="alive")
    coded = glmm_analysis(CODED, stratum_1=BLOCK, factor_a=GROUP, n_trials=1)
    assert labels.statistics == pytest.approx(coded.statistics, rel=1e-9)


def test_success_chosen_automatically_is_reported():
    """Без параметра — 1 / yes / да, иначе первая метка по алфавиту, с пометкой (как у долей)."""
    res = glm_analysis(ALIVE, factor_a=GROUP)
    assert "prop_success_chosen" in _codes(res)
    assert res.parameters["success"] == "alive"
    yes = glm_analysis(["нет" if v == "alive" else "да" for v in ALIVE], factor_a=GROUP)
    assert yes.parameters["success"] == "да"


def test_more_than_two_labels_is_an_error():
    res = glm_analysis(["a", "b", "c"] * 8, factor_a=GROUP)
    assert _codes(res) == ["glm_label_levels"]
    assert res.warnings[0].params == {"k": 3, "levels": "a, b, c"}


@pytest.mark.parametrize("kwargs", [{"distribution": "poisson"}, {"trials": [3] * 24}, {"n_trials": 5}])
def test_labels_only_for_binomial_with_m1(kwargs):
    res = glm_analysis(ALIVE, factor_a=GROUP, **kwargs)
    assert _codes(res) == ["glm_label_binary_only"]


def test_numeric_response_unchanged():
    """Числа, в том числе строки-числа из моста, читаются как раньше."""
    res = glm_analysis([str(v) for v in CODED], factor_a=GROUP, n_trials=1)
    assert res.p_value == pytest.approx(glm_analysis(CODED, factor_a=GROUP, n_trials=1).p_value)
    assert "success" not in res.parameters


def test_bridge_passes_labels_to_glm():
    """Мост: колонка меток в слоте «Отклик» доходит до метода как метки, а не как NaN."""
    from tests.bridge_runner import run

    cols = {"status": ALIVE, "group": GROUP}
    res = run("glm_analysis", cols, {"value": "status", "factor_a": "group"}, {"success": "alive"})
    coded = glm_analysis(CODED, factor_a=GROUP, n_trials=1)
    assert res["p_value"] == pytest.approx(coded.p_value, rel=1e-12)
    assert res["parameters"]["success"] == "alive"
