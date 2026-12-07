"""План анализа (этап 1): web/src/plan.ts настоящим Node 22.6+.

Подсказки в формы, отклонения от плана и практическая значимость против
наименьшей важной разности d (Welham, стр. 84, 201, 253).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PLAN = Path(__file__).resolve().parents[1] / "web" / "src" / "plan.ts"


def _js(body: str):
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("нужен Node 22.6+ для запуска web/src/plan.ts")
    script = (f"import({json.dumps(PLAN.as_uri())}).then(async (p) => {{ "
              f"const plan = {{...p.EMPTY_PLAN, alpha: 0.05, comparisons: 'control', control: 'N0', d: 0.5}};"
              f" {body} }}).then((v) => process.stdout.write(JSON.stringify(v)))")
    out = subprocess.run([exe, "--experimental-strip-types", "--no-warnings", "-e", script],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


def test_plan_fills_the_form_of_the_open_method() -> None:
    out = _js("""return [
      p.planValues(plan, "mean_comparisons", ["procedure", "control", "alternative", "alpha"]),
      p.planValues({...plan, direction: "greater"}, "two_sample_t", ["alternative", "variant"]),
      p.planValues(plan, "equivalence_test", ["control", "margin", "alpha"]),
      p.planValues(plan, "replication_power", ["delta", "alpha", "alternative"])];""")
    assert out[0] == {"alpha": "0.05", "alternative": "two-sided", "procedure": "dunnett", "control": "N0"}
    assert out[1] == {}  # сторона t-теста зависит от порядка групп — не угадываем
    assert out[2] == {"alpha": "0.05", "control": "N0", "margin": "0.5"}
    assert out[3] == {"alpha": "0.05", "alternative": "two-sided", "delta": "0.5"}


def test_runs_that_leave_the_plan_are_marked() -> None:
    out = _js("""return [
      p.deviations(plan, "mean_comparisons", {procedure: "dunnett", alternative: "two-sided", alpha: 0.05}),
      p.deviations(plan, "tukey_hsd", {alpha: 0.05}),
      p.deviations(plan, "two_sample_t", {alternative: "greater"}),
      p.deviations(plan, "one_way_anova", {alpha: 0.01}),
      p.deviations({...plan, direction: "greater"}, "mean_comparisons",
                   {procedure: "dunnett", alternative: "less", alpha: 0.05})];""")
    assert out == [[], ["comparisons"], ["alternative"], ["alpha"], ["alternative"]]


def test_differences_are_judged_against_the_smallest_important_one() -> None:
    """Welham, стр. 84: значимо ≠ важно; стр. 253: незначимо ≠ равны."""
    out = _js("""return [p.practical(0.5, 0.08, 0.31), p.practical(0.5, 0.6, 1.2),
      p.practical(0.5, 0.2, 0.9), p.practical(0.5, -0.05, 0.41 + 0.2), p.practical(0.5, -0.2, 0.3)];""")
    assert out == ["small", "important", "unclear", "not_excluded", "within"]


def test_differences_come_from_comparisons_and_t_tests() -> None:
    out = _js("""return [
      p.differences({method: "mean_comparisons", statistics: {}, parameters: {comparisons: [
        {group1: "N0", group2: "N2", mean_diff: 0.31, ci_lower: 0.08, ci_upper: 0.54},
        {group1: "N0", group2: "N1", mean_diff: 0.2, ci_lower: null, ci_upper: 0.4}]}}),
      p.differences({method: "two_sample_t", statistics: {mean_diff: -1, ci_lower: -2, ci_upper: 0},
        parameters: {}}),
      p.differences({method: "simple_linear_regression", statistics: {}, parameters: {}})];""")
    assert out[0] == [{"label": "N2 − N0", "diff": 0.31, "lower": 0.08, "upper": 0.54}]
    assert out[1] == [{"label": "", "diff": -1, "lower": -2, "upper": 0}]
    assert out[2] == []
