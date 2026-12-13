"""Подсказка о колонках-кодах, проверка модели симуляцией."""

from __future__ import annotations

import numpy as np

from core.stats.plotdata import predictive_check
from core.validation.parser import parse_file
from tests import bridge_runner as br


def test_code_column_hint_lists_levels() -> None:
    rng = np.random.default_rng(1)
    rows = ["Casta,Area"] + [f"{rng.integers(1, 4)},{rng.uniform(50, 300):.1f}" for _ in range(120)]
    t = parse_file("\n".join(rows).encode())
    casta, area = t.profiles
    issue = next(i for i in casta.issues if i["code"] == "likely_categorical")
    assert casta.likely_categorical and issue["params"]["levels"] == "1, 2, 3"
    assert not area.likely_categorical


def test_predictive_check_flags_skew() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 10, 200)
    normal = 5 + 2 * x + rng.normal(0, 2, 200)
    skewed = np.exp(0.15 * x + rng.normal(0, 0.6, 200)) * 5
    def gap(y: np.ndarray) -> float:
        fit = np.polyval(np.polyfit(x, y, 1), x)
        pc = predictive_check(list(y), list(fit))
        sims = np.array(pc["simulated"])
        obs = np.array(pc["observed"])
        return float(np.mean((obs > sims.max(0)) | (obs < sims.min(0))))
    assert gap(normal) < 0.25 < gap(skewed)


def test_predictive_in_bundle_only_for_normal_models() -> None:
    br.run("simple_linear_regression", br.table("simple_linear_regression", 60))
    assert "predictive" in br.plots("simple_linear_regression")
    br.run("glm_analysis", br.table("glm_analysis", 60))
    assert "predictive" not in br.plots("glm_analysis")
