"""Графики, партия 2: строки Excel у остатков, графики по порядку строк, НСР.

Порядок остатков проверяется подменой: строки перемешаны, есть пропуски,
одно значение отклика сильно сдвинуто — самый большой |остаток| должен
указывать ровно на его строку файла.
"""

from __future__ import annotations

import math
import numbers
import random

import pytest

from core.stats.plotdata import ROWS_UNVERIFIED
from tests import bridge_runner as br
from bench_data import CASES

ROWS_METHODS = [
    "ancova", "anova_residuals", "blocked_regression", "equivalence_test", "mixed_model",
    "multiple_regression", "nonlinear_regression", "polynomial_contrasts",
    "polynomial_regression", "regression_details", "regression_diagnostics",
    "regression_with_groups", "simple_linear_regression", "smooth_curve",
    "trigonometric_regression", "unbalanced_anova", "x_transform_regression",
]
# Полные планы: пропуск ломает план, проверяем без пропусков.
COMPLETE_DESIGNS = ["bibd_anova", "factorial_anova", "latin_square_anova", "mean_comparisons",
                    "nested_anova", "replication_power", "split_plot_anova", "treatment_contrasts"]


def _shuffled(method: str, missing: bool, seed: int = 1) -> tuple[dict, str, int]:
    cols = br.table(method, 60)
    roles = CASES[method][1]
    resp = roles.get("value") or roles.get("y")
    size = len(cols[resp])
    order = list(range(size))
    random.Random(seed).shuffle(order)
    cols = {k: [v[i] for i in order] for k, v in cols.items()}
    if missing:
        for i in (1, 4):
            cols[resp][i] = None
    k = size // 2 + 3
    vals = [v for v in cols[resp] if isinstance(v, numbers.Number)]
    cols[resp][k] += 8 * ((max(vals) - min(vals)) or 1)
    return cols, resp, k + 2  # заголовок — строка 1


def _row_of_largest(method: str, cols: dict) -> int:
    br.run(method, cols)
    rv = br.plots(method)["residual_vs_fitted"]
    res = rv["residuals"]
    i = max(range(len(res)), key=lambda j: abs(res[j]) if math.isfinite(res[j]) else -1)
    return rv["rows"][i]


@pytest.mark.parametrize("method", ROWS_METHODS)
def test_residual_rows_point_to_the_shifted_value(method: str) -> None:
    cols, _, want = _shuffled(method, missing=True)
    assert _row_of_largest(method, cols) == want


@pytest.mark.parametrize("method", COMPLETE_DESIGNS)
def test_residual_rows_in_complete_designs(method: str) -> None:
    cols, _, want = _shuffled(method, missing=False)
    assert _row_of_largest(method, cols) == want


@pytest.mark.parametrize("method", ["glm_analysis", "glmm_analysis"])
def test_glm_rows(method: str) -> None:
    cols = br.table(method, 60)
    order = list(range(len(cols["k"])))
    random.Random(2).shuffle(order)
    cols = {k: [v[i] for i in order] for k, v in cols.items()}
    cols["k"][1] = None
    j = len(order) // 2 + 3
    cols["k"][j] = 0 if cols["k"][j] > cols["m"][j] / 2 else cols["m"][j]
    assert _row_of_largest(method, cols) == j + 2


def test_rcbd_rows_come_from_plot_keys() -> None:
    """RCBD считает остатки по делянкам в порядке группировки: общий путь им
    номеров не даёт, строки находятся по ключу «блок + вариант»."""
    assert {"rcbd_anova", "rcbd_subsampling_anova"} <= ROWS_UNVERIFIED
    cols, _, want = _shuffled("rcbd_anova", missing=False)
    assert _row_of_largest("rcbd_anova", cols) == want


def test_cook_and_leverage_points_carry_rows() -> None:
    cols, _, want = _shuffled("regression_diagnostics", missing=True)
    br.run("regression_diagnostics", cols)
    extra = {e["kind"]: e["points"] for e in br.plots("regression_diagnostics")["extra_scatter"]}
    cook = extra["cook_vs_fitted"]
    assert max(cook, key=lambda p: p[1])[2] == want
    assert all(len(p) == 3 for p in extra["leverage_vs_x"])


def test_lsd_bar_on_means() -> None:
    for method in ("rcbd_anova", "bibd_anova", "factorial_anova"):
        res = br.run(method, br.table(method, 60))
        lsd = br.plots(method)["means_ci"]["lsd"]
        assert lsd["alpha"] == 0.05 and lsd["value"] > 0, method
        if method != "factorial_anova":
            assert lsd["value"] == pytest.approx(res["statistics"]["lsd"])
    br.run("treatment_means", br.table("treatment_means", 60))
    assert br.plots("treatment_means")["bar_means"]["lsd"]["value"] > 0


def test_no_lsd_on_transformed_scale() -> None:
    br.run("rcbd_anova", br.table("rcbd_anova", 60), kwargs={"transform_kind": "log10"})
    assert "lsd" not in (br.plots("rcbd_anova").get("means_ci") or {})
