"""Наследуемость H² (core/stats/heritability.py).

В сбалансированном плане REML совпадает с оценками по ожидаемым средним квадратам ANOVA
(если они положительны): это и есть независимая сверка компонент, H² и BLUP.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

from core.runner import run_method
from core.stats.heritability import heritability
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(41)


def _plrv() -> pd.DataFrame:
    d = json.loads((ROOT / "content" / "examples" / "agricolae_plrv.json").read_text(encoding="utf-8"))
    return pd.DataFrame(d["rows"], columns=d["columns"]).astype({"Yield": float})


def _single(g: int = 8, r: int = 4, sg: float = 2.0) -> pd.DataFrame:
    eff = RNG.normal(0, sg, g)
    rows = [(f"G{i + 1}", f"B{k + 1}", 20 + eff[i] + 0.5 * k + RNG.normal(0, 1.5)) for i in range(g) for k in range(r)]
    return pd.DataFrame(rows, columns=["g", "b", "y"])


def test_single_trial_matches_anova_expected_mean_squares() -> None:
    df = _single()
    res = heritability(df["y"].tolist(), df["g"].tolist(), block=df["b"].tolist()).to_dict()
    a = anova_lm(smf.ols("y ~ C(b) + C(g)", data=df).fit())
    ms_g, ms_e, r = a.loc["C(g)", "mean_sq"], a.loc["Residual", "mean_sq"], 4
    st = res["statistics"]
    assert st["sigma2_e"] == pytest.approx(ms_e, rel=1e-6)
    assert st["sigma2_g"] == pytest.approx((ms_g - ms_e) / r, rel=1e-6)
    assert st["h2_standard"] == pytest.approx(1 - ms_e / ms_g, rel=1e-6)
    assert st["h2_cullis"] == pytest.approx(st["h2_standard"], rel=1e-6)  # сбалансированный план
    means = df.groupby("g")["y"].mean()
    for row in res["parameters"]["blups"]:  # BLUP = H² · (ȳᵢ − ȳ)
        assert row["blup"] == pytest.approx(st["h2_standard"] * (means[row["genotype"]] - df["y"].mean()), abs=1e-8)
    assert [r["rank"] for r in res["parameters"]["blups"]] == list(range(1, 9))


def test_met_components_match_anova_of_plrv() -> None:
    df = _plrv()
    res = run_method(parse_file(("\t".join(df.columns) + "\n" + "\n".join(
        "\t".join(str(v) for v in row) for row in df.itertuples(index=False)) + "\n").encode()),
        "heritability", {"value": "Yield", "factor_a": "Genotype", "factor_b": "Locality", "block": "Rep"}, {},
        module="core.stats.heritability", kind="structured").to_dict()
    a = anova_lm(smf.ols("Yield ~ C(Locality) + C(Locality):C(Rep) + C(Genotype) + C(Genotype):C(Locality)",
                         data=df).fit())
    ms_g, ms_ge, ms_e = (a.loc[k, "mean_sq"] for k in ("C(Genotype)", "C(Genotype):C(Locality)", "Residual"))
    r, e = 3, 6
    st = res["statistics"]
    assert st["sigma2_e"] == pytest.approx(ms_e, rel=1e-6)
    assert st["sigma2_ge"] == pytest.approx((ms_ge - ms_e) / r, rel=1e-6)
    assert st["sigma2_g"] == pytest.approx((ms_g - ms_ge) / (r * e), rel=1e-6)
    assert st["h2_standard"] == pytest.approx(1 - ms_ge / ms_g, rel=1e-6)
    assert st["h2_cullis"] == pytest.approx(st["h2_standard"], rel=1e-6)
    assert res["parameters"]["h2_standard"] == {"h2": st["h2_standard"], "e": pytest.approx(6), "r": pytest.approx(3),
                                                "balanced": True}


def test_lrt_uses_the_half_chi2_mixture() -> None:
    df = _single(sg=2.5)
    res = heritability(df["y"].tolist(), df["g"].tolist(), block=df["b"].tolist()).to_dict()
    lrt = res["parameters"]["lrt"]
    assert lrt["statistic"] == pytest.approx(2 * (lrt["loglik_full"] - lrt["loglik_reduced"]))
    assert lrt["p"] == pytest.approx(0.5 * stats.chi2.sf(lrt["statistic"], 1))
    assert res["statistics"]["p_value"] == lrt["p"] < 0.05


def test_unbalanced_design_flags_the_standard_h2() -> None:
    df = _single().drop(index=[0, 1, 9]).reset_index(drop=True)
    res = heritability(df["y"].tolist(), df["g"].tolist(), block=df["b"].tolist()).to_dict()
    warn = next(w for w in res["warnings"] if w["code"] == "h2_unbalanced")
    counts = df.groupby("g").size()
    assert warn["params"]["r"] == pytest.approx(len(counts) / np.sum(1 / counts), abs=1e-3)
    assert res["statistics"]["h2_cullis"] != pytest.approx(res["statistics"]["h2_standard"], rel=1e-6)


def test_no_genetic_variance_leaves_h2_undefined() -> None:
    """Средние сортов равны (MS сортов = 0 < MS остатка): σ²g ≤ 0, H² не определена, LRT = 0."""
    df = _single(sg=0.0)
    noise = pd.Series(RNG.normal(0, 1, len(df)))
    df["y"] = 20 + noise - noise.groupby(df["g"]).transform("mean")
    res = heritability(df["y"].tolist(), df["g"].tolist()).to_dict()
    assert res["statistics"]["sigma2_g"] <= 0 and "h2_no_genetic_variance" in [w["code"] for w in res["warnings"]]
    assert res["statistics"]["h2_cullis"] is None and res["parameters"]["lrt"]["statistic"] == 0


@pytest.mark.parametrize(("rows", "code"), [
    ([("A", 1.0), ("B", 2.0), ("A", 1.5), ("B", 2.5)], "h2_few_genotypes"),
    ([("A", 1.0), ("B", 2.0), ("C", 1.5)], "h2_no_reps"),
])
def test_refusals(rows: list, code: str) -> None:
    res = heritability([y for _, y in rows], [g for g, _ in rows]).to_dict()
    assert code in [w["code"] for w in res["warnings"]]
