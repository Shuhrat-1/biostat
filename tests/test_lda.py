"""Канонический дискриминантный анализ (core/stats/lda.py): связь с MANOVA, нормировка, ЛОО."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.runner import run_method
from core.stats.lda import discriminant_analysis
from core.stats.manova import manova
from core.stats.plotsummary import summary_plots
from core.validation.parser import parse_file

RNG = np.random.default_rng(5)


def _table(n: int = 10, shift: float = 1.2):
    rows = []
    for gi, g in enumerate(["A", "B", "C"]):
        for _ in range(n):
            e = RNG.normal(size=3)
            rows.append([g, round(gi * shift + e[0], 3), round(e[0] * 0.6 + e[1] + (gi == 1) * shift, 3),
                         round(e[2], 3)])
    df = pd.DataFrame(rows, columns=["g", "y1", "y2", "y3"])
    text = "g;y1;y2;y3\n" + "\n".join(";".join(str(v) for v in r) for r in rows) + "\n"
    return parse_file(text.encode()), df


def test_eigenvalues_match_manova_and_wilks_of_first_function() -> None:
    table, _ = _table()
    lda = discriminant_analysis(table, "g").to_dict()
    mv = manova(table, "g").to_dict()
    fns = lda["parameters"]["functions"]
    assert len(fns) == 2 and sum(f["percent"] for f in fns) == pytest.approx(100)
    assert fns[0]["wilks"] == pytest.approx(mv["parameters"]["tests"][1]["value"])
    assert fns[0]["cancor"] == pytest.approx(np.sqrt(fns[0]["eigenvalue"] / (1 + fns[0]["eigenvalue"])))
    assert mv["parameters"]["tests"][3]["value"] == pytest.approx(fns[0]["eigenvalue"])  # Рой = ℓ₁


def test_scores_have_unit_within_group_variance_and_sign_rule() -> None:
    table, df = _table()
    par = discriminant_analysis(table, "g").to_dict()["parameters"]
    z = np.array([[s["LD1"], s["LD2"]] for s in par["scores"]])
    g = np.array([s["group"] for s in par["scores"]])
    resid = np.concatenate([z[g == lv] - z[g == lv].mean(axis=0) for lv in "ABC"])
    assert resid.T @ resid / (len(z) - 3) == pytest.approx(np.eye(2), abs=1e-9)
    for k in ("LD1", "LD2"):
        col = [r[k] for r in par["standardized"]]
        assert col[int(np.argmax(np.abs(col)))] > 0
    y = df[["y1", "y2", "y3"]].to_numpy()
    assert par["structure"][0]["LD1"] == pytest.approx(np.corrcoef(y[:, 0], z[:, 0])[0, 1])


def test_loo_classification_counts_and_plot_bundle() -> None:
    table, _ = _table(shift=3.0)
    res = run_method(table, "discriminant_analysis", {"group": "g"}, {}, module="core.stats.lda",
                     kind="batch").to_dict()
    counts = np.array(res["parameters"]["confusion"]["counts"])
    assert counts.sum() == 30 and np.trace(counts) == res["parameters"]["loo_correct"] >= 27
    bundle = summary_plots("discriminant_analysis", res)["lda"]
    assert bundle["dims"] == 2 and len(bundle["centroids"]) == 3 and len(bundle["structure"]) == 3


def test_two_groups_give_one_function_and_refusals() -> None:
    table, _ = _table()
    two = parse_file(("g;y1;y2\n" + "".join(f"{g};{i % 5 + (g == 'B') * 2};{(i * 3) % 7}\n"
                                              for i, g in enumerate("AB" * 8))).encode())
    one = discriminant_analysis(two, "g").to_dict()
    assert len(one["parameters"]["functions"]) == 1
    few = discriminant_analysis(table, "g", responses="y1").to_dict()
    assert few["warnings"][0]["code"] == "lda_few_responses"
