"""Полосы, strip-plot (core/stats/strip_plot.py): три страты, SED пяти видов сравнения.

SS проверяются по факторной модели statsmodels (план сбалансирован, порядок членов не важен);
SED — по смешанной модели с дисперсиями блок × A и блок × B, найденными из ожидаемых MS.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from core.runner import run_method
from core.stats.strip_plot import combined, strip_plot_anova, variances
from core.validation.parser import parse_file

NAMES = {"value": "урожай", "factor_a": "азот", "factor_b": "сорт", "block": "блок"}


def strip_columns() -> dict[str, list]:
    """Учебный набор BioStat «Полосы»: 3 дозы азота полосами × 4 сорта полосами поперёк ×
    4 блока; отклик имитирован (seed 5): 50 + 3·доза + 2·сорт + взаимодействие + полосы + шум."""
    rng = np.random.default_rng(5)
    out: dict[str, list] = {"блок": [], "азот": [], "сорт": [], "урожай": []}
    for k in range(4):
        ra, rb = rng.normal(0, 1.0, 3), rng.normal(0, 0.8, 4)
        for i in range(3):
            for j in range(4):
                y = 50 + 3 * i + 2 * j + (i * j == 4) * 2 + ra[i] + rb[j] + rng.normal(0, 0.7)
                out["блок"].append(f"B{k + 1}")
                out["азот"].append(f"N{60 * i}")
                out["сорт"].append(f"V{j + 1}")
                out["урожай"].append(round(float(y), 2))
    return out


@pytest.fixture(scope="module")
def data() -> dict[str, list]:
    return strip_columns()


@pytest.fixture(scope="module")
def result(data) -> dict:
    return strip_plot_anova(data["урожай"], data["азот"], data["сорт"], data["блок"], column_names=NAMES).to_dict()


def _rows(res: dict) -> dict[str, dict]:
    return {r["term"]: r for r in res["parameters"]["anova_table"]}


def test_three_strata_match_the_factorial_decomposition(data, result) -> None:
    df = pd.DataFrame({"y": data["урожай"], "A": data["азот"], "B": data["сорт"], "K": data["блок"]})
    ref = anova_lm(smf.ols("y ~ C(K) + C(A) + C(K):C(A) + C(B) + C(K):C(B) + C(A):C(B)", data=df).fit())
    terms = {"Block": "C(K)", "азот": "C(A)", "StripA residual": "C(K):C(A)", "сорт": "C(B)",
             "StripB residual": "C(K):C(B)", "азот.сорт": "C(A):C(B)", "Residual": "Residual"}
    ss = {t: ref.loc[k, "sum_sq"] for t, k in terms.items()}
    rows = _rows(result)
    for term, value in ss.items():
        assert rows[term]["ss"] == pytest.approx(value)
    assert [rows[t]["df"] for t in ss] == [3, 2, 6, 3, 9, 6, 18]
    ea, eb, ec = (rows[t]["ms"] for t in ("StripA residual", "StripB residual", "Residual"))
    assert rows["азот"]["F"] == pytest.approx(rows["азот"]["ms"] / ea)
    assert rows["сорт"]["F"] == pytest.approx(rows["сорт"]["ms"] / eb)
    assert rows["азот.сорт"]["F"] == pytest.approx(rows["азот.сорт"]["ms"] / ec)
    assert "F" not in rows["Block"] and [rows[t]["stratum"] for t in ss] == [
        "block", "strip_a", "strip_a", "strip_b", "strip_b", "intersection", "intersection"]


def test_sed_follow_the_variance_components(result) -> None:
    """SED² разности = 2·(сумма дисперсий, которые не сокращаются)/r; σ²a = (Ea − Ec)/b, σ²b = (Eb − Ec)/a."""
    rows = _rows(result)
    ea, eb, ec = (rows[t]["ms"] for t in ("StripA residual", "StripB residual", "Residual"))
    r, a, b = 4, 3, 4
    sa, sb = (ea - ec) / b, (eb - ec) / a
    sed = {s["comparison"]: s["sed"] for s in result["parameters"]["strip_sed"]}
    assert sed["a"] == pytest.approx(np.sqrt(2 * (sa + ec / b) / r))
    assert sed["b"] == pytest.approx(np.sqrt(2 * (sb + ec / a) / r))
    assert sed["a_same_b"] == pytest.approx(np.sqrt(2 * (sa + ec) / r))
    assert sed["b_same_a"] == pytest.approx(np.sqrt(2 * (sb + ec) / r))
    assert sed["both"] == pytest.approx(np.sqrt(2 * (sa + sb + ec) / r))


def test_satterthwaite_df() -> None:
    total, df = combined([(1, (3.5, 6)), (3, (0.25, 18))])
    assert total == pytest.approx(4.25) and df == pytest.approx(4.25 ** 2 / (3.5 ** 2 / 6 + 0.75 ** 2 / 18))
    var = variances({"Ea": (3.5, 6), "Eb": (1.7, 9), "Ec": (0.25, 18)}, 2, 2, 4)
    assert var["AB"]["diff"][0] == pytest.approx(2 * (2 * 3.5 + 2 * 1.7) / 16)  # ab − a − b = 0


def test_combination_table_uses_the_right_sed_per_pair(result) -> None:
    sed = {s["comparison"]: (s["sed"], s["df"]) for s in result["parameters"]["strip_sed"]}
    table = next(t for t in result["parameters"]["tables"] if t["term"] == "азот.сорт")
    by_pair = {(c["group1"], c["group2"]): c for c in table["comparisons"]}
    assert by_pair[("азот=N0 × сорт=V1", "азот=N0 × сорт=V2")]["sed"] == pytest.approx(sed["b_same_a"][0])
    assert by_pair[("азот=N0 × сорт=V1", "азот=N60 × сорт=V1")]["sed"] == pytest.approx(sed["a_same_b"][0])
    pair = by_pair[("азот=N0 × сорт=V1", "азот=N60 × сорт=V2")]
    assert (pair["sed"], pair["df"]) == pytest.approx(sed["both"])
    assert len(table["rows"]) == 12 and result["parameters"]["prediction_terms"] == ["азот.сорт"]


def test_runner_passes_the_block_slot(data) -> None:
    text = "\t".join(NAMES.values()) + "\n" + "\n".join(
        "\t".join(str(data[c][i]) for c in NAMES.values()) for i in range(len(data["урожай"]))) + "\n"
    res = run_method(parse_file(text.encode()), "strip_plot_anova", NAMES, {}, module="core.stats.strip_plot",
                     kind="structured").to_dict()
    assert _rows(res)["азот"]["df"] == 2 and res["parameters"]["plots"]["qq"]


@pytest.mark.parametrize(("drop", "code"), [(1, "strip_plot_invalid"), (0, "strip_plot_blocks")])
def test_refusals(data, drop: int, code: str) -> None:
    if drop:
        cols = {k: v[1:] for k, v in data.items()}
    else:
        keep = [i for i, b in enumerate(data["блок"]) if b == "B1"]
        cols = {k: [v[i] for i in keep] for k, v in data.items()}
    res = strip_plot_anova(cols["урожай"], cols["азот"], cols["сорт"], cols["блок"]).to_dict()
    assert code in [w["code"] for w in res["warnings"]] and not res["parameters"].get("anova_table")
