"""Тест Данна после Краскела–Уоллиса (core.stats.dunn): формула, поправки, буквы, график."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from core.runner import run_method
from core.stats.anova import kruskal_wallis
from core.stats.dunn import dunn_pairs
from core.stats.plotsummary import rank_differences
from core.validation.parser import parse_file

RNG = np.random.default_rng(3)
GROUPS = [np.round(RNG.normal(m, 1.0, 9), 1) for m in (10, 10.4, 11.5, 12.2)]  # с совпадениями
LABELS = ["A", "B", "C", "D"]


def _table() -> object:
    text = "g;y\n" + "".join(f"{lab};{v}\n" for lab, g in zip(LABELS, GROUPS) for v in g)
    return parse_file(text.encode())


def test_two_groups_z_squared_equals_tie_corrected_h() -> None:
    """При k = 2 z² = H: та же дисперсия рангов N(N + 1)/12·C с поправкой на совпадения."""
    row = dunn_pairs(GROUPS[:2], LABELS[:2])[0]
    assert row["z"] ** 2 == pytest.approx(stats.kruskal(*GROUPS[:2]).statistic, rel=1e-10)


def test_formula_sign_and_corrections() -> None:
    rows = dunn_pairs(GROUPS, LABELS, procedure="bonferroni")
    holm = dunn_pairs(GROUPS, LABELS, procedure="holm")
    ranks = stats.rankdata(np.concatenate(GROUPS))
    assert rows[0]["rank_diff"] == pytest.approx(ranks[9:18].mean() - ranks[:9].mean())  # B − A
    assert [r["p_adj"] for r in rows] == pytest.approx([min(1, 6 * r["p"]) for r in rows])
    assert all(h["p_adj"] <= b["p_adj"] + 1e-15 for h, b in zip(holm, rows))
    crit = stats.norm.isf(0.05 / 12)
    assert rows[0]["rank_ci_upper"] - rows[0]["rank_diff"] == pytest.approx(crit * rows[0]["se"])


def test_kruskal_result_has_pairs_letters_and_rank_plot() -> None:
    res = run_method(_table(), "kruskal_wallis", {"value": "y", "group": "g"}, {},
                     module="core.stats.anova", kind="many_groups").to_dict()
    comps, letters = res["parameters"]["comparisons"], res["parameters"]["letters"]
    assert len(comps) == 6 and set(letters) == set(LABELS) and res["parameters"]["procedure"] == "holm"
    shared = 0
    for c in comps:
        share = bool(set(letters[c["group1"]]) & set(letters[c["group2"]]))
        shared += share
        assert share == (not c["reject"]) and c["reject"] == (c["p_adj"] < 0.05)
    assert shared and 0 < res["statistics"]["n_significant"] < 6
    assert "dunn_pairs" in [w["code"] for w in res["warnings"]]
    plot = rank_differences(comps)
    assert plot and plot["axis"] == "axis.rankDiff" and len(plot["items"]) == 6


def test_two_groups_keep_kruskal_without_pairs_and_bad_procedure_is_refused() -> None:
    table = parse_file(b"g;y\nA;1\nA;2\nA;3\nB;4\nB;5\nB;7\n")
    res = run_method(table, "kruskal_wallis", {"value": "y", "group": "g"}, {},
                     module="core.stats.anova", kind="many_groups").to_dict()
    assert "comparisons" not in res["parameters"]
    with pytest.raises(ValueError):
        kruskal_wallis(*GROUPS, labels=LABELS, procedure="fdr")
