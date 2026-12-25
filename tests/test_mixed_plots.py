"""Смешанные модели и подвыборки: SuperPlot, caterpillar, Q-Q BLUP, ДИ разностей."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from tests import bridge_runner as br

ROLES = {"value": "y", "factor_a": "trt", "stratum_1": "farm"}


def _farms(seed: int = 1, n_farm: int = 8) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    fe = rng.normal(0, 2, n_farm)
    cols: dict[str, list] = {"y": [], "trt": [], "farm": []}
    for i in range(n_farm):
        for t in range(4):
            for _ in range(3):
                cols["y"].append(50 + 1.5 * t + fe[i] + rng.normal(0, 1))
                cols["trt"].append(f"T{t}")
                cols["farm"].append(f"F{i}")
    return cols, fe


def test_blup_prediction_se_matches_henderson_for_balanced_data() -> None:
    """Сбалансированный случай: PEV = σ²u σ²e/(σ²e + nσ²u) + (nσ²u/(σ²e + nσ²u))² Var(μ̂)."""
    cols, _ = _farms()
    res = br.run("mixed_model", cols, roles=ROLES)
    vc = res["parameters"]["variance_components"]
    su, se, n, k = vc[0]["estimate"], vc[1]["estimate"], 12, 8
    shrink = n * su / (se + n * su)
    # Средние вариантов фиксированы: Var(μ̂ фермы) = (σ²e + nσ²u)/(k n) на шкале одной фермы.
    pev = su * se / (se + n * su) + shrink ** 2 * (se + n * su) / (k * n)
    for row in res["parameters"]["blup_table"]:
        assert abs(row["se"] - np.sqrt(pev)) < 1e-6


def test_caterpillar_sorted_and_recovers_farm_order() -> None:
    cols, fe = _farms()
    br.run("mixed_model", cols, roles=ROLES)
    plots = br.plots("mixed_model", roles=ROLES)
    items = plots["caterpillar"][0]["items"]
    est = [it[1] for it in items]
    assert est == sorted(est)
    assert stats.spearmanr([fe[int(it[0][1:])] for it in items], est)[0] > 0.9
    assert all(lo < e < hi for _, e, lo, hi in items)
    assert "band" in plots["blup_qq"]


def test_mixed_means_and_differences() -> None:
    cols, _ = _farms()
    res = br.run("mixed_model", cols, roles=ROLES)
    plots = br.plots("mixed_model", roles=ROLES)
    assert [it["label"] for it in plots["means_ci"]["items"]] == ["T0", "T1", "T2", "T3"]
    first, pair = plots["differences"]["items"][0], res["parameters"]["comparisons"][0]
    q = stats.studentized_range.ppf(0.95, 4, pair["df"]) / np.sqrt(2)  # Тьюки–Крамер: те же ДИ, что у букв
    assert pair["df"] == pytest.approx(res["parameters"]["marginal"][0]["ddf"]) and first["label"] == "T1 − T0"
    assert first["upper"] - first["diff"] == pytest.approx(q * pair["sed"], rel=1e-6)


def test_superplot_unit_means_and_se_over_units() -> None:
    cols, _ = _farms()
    br.run("mixed_model", cols, roles=ROLES)
    sp = br.plots("mixed_model", roles=ROLES)["superplot"]
    assert len(sp["points"]) == 96 and len(sp["units"]) == 32
    y, trt = np.array(cols["y"]), np.array(cols["trt"])
    farm = np.array(cols["farm"])
    unit_means = [y[(trt == "T0") & (farm == f)].mean() for f in sorted(set(farm))]
    gi, mean, se, k = sp["means"][0]
    assert k == 8 and abs(mean - np.mean(unit_means)) < 1e-9
    assert abs(se - np.std(unit_means, ddof=1) / np.sqrt(8)) < 1e-9
    rows = {p[3] for p in sp["points"]}
    assert rows == set(range(2, 98))


def test_superplot_for_subsampling_and_nested() -> None:
    for method in ("rcbd_subsampling_anova", "nested_anova"):
        br.run(method, br.table(method, 120))
        assert br.plots(method)["superplot"]["units"], method


def test_no_superplot_without_repeated_measurements() -> None:
    cols, _ = _farms()
    one = {k: v[::3] for k, v in cols.items()}  # одно измерение на ферму × вариант
    br.run("mixed_model", one, roles=ROLES)
    assert "superplot" not in br.plots("mixed_model", roles=ROLES)


def test_glmm_caterpillar_from_conditional_modes() -> None:
    res = br.run("glmm_analysis", br.table("glmm_analysis", 120))
    cat = br.plots("glmm_analysis")["caterpillar"][0]
    modes = res["parameters"]["conditional_modes"]
    assert len(cat["items"]) == len(modes)
