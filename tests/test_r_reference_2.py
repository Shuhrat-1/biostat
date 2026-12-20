"""Сверка с R, часть 2: методы без иной независимой сверки (biofolder/r-check2/biostat-refs-2.R).

Эталоны — tests/data/r_refs2/refs2.json (R 4.4.1: coin 1.4.3, emmeans 2.0.5, investr 1.4.2,
boot 1.3.30, PropCIs 0.3.0, metan 1.19.0); данные — CSV в той же папке, те же наборы, что в
тестах методов (Calcium, Beetles, семена Triticum, Olsen P — Welham; Agresti 2002, Table 10.1;
Yan & Tinker 2006). Кросс-валидация сверяется в схеме «без одного»: случайное разбиение
Python в R не повторить.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.stats.anova_checks import anova_permutation_test, anova_residuals
from core.stats.curve_designs import nonlinear_in_blocks
from core.stats.gge import gge_biplot
from core.stats.linear_regression import inverse_prediction
from core.stats.multiple_regression import model_cross_validation
from core.stats.proportions import mcnemar_test
from core.stats.regression_checks import regression_cross_validation
from core.stats.smoothing import smooth_curve
from core.stats.transforms import transformed_means

DATA = Path(__file__).parent / "data" / "r_refs2"
REF = json.loads((DATA / "refs2.json").read_text(encoding="utf-8"))


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, dtype={"group": str, "block": str})


def _groups(df: pd.DataFrame) -> tuple[list[list[float]], list[str]]:
    labels = list(dict.fromkeys(df["group"]))
    return [df.loc[df["group"] == g, "y"].tolist() for g in labels], labels


def _paired(a: int, b: int, c: int, d: int) -> tuple[list[str], list[str]]:
    first = ["y"] * (a + b) + ["n"] * (c + d)
    second = ["y"] * a + ["n"] * b + ["y"] * c + ["n"] * d
    return first, second


@pytest.mark.parametrize("i", [0, 1])
def test_mcnemar_matches_r(i: int) -> None:
    """stats::mcnemar.test (с поправкой и без), stats::binom.test по несогласным парам, ДИ Вальда для пар
    PropCIs::diffpropci.Wald.mp(b, c, n) — оценка (c − b)/n = p₂ − p₁, как в BioStat."""
    ref = REF["mcnemar"][i]
    st = mcnemar_test(*_paired(*ref["counts"]), success="y").statistics
    for key in ("chi2", "p_chi2", "chi2_corrected", "p_chi2_corrected", "p_exact"):
        assert st[key] == pytest.approx(ref[key], rel=1e-9), key
    wald = ref["wald_b_minus_c"]
    assert st["diff"] == pytest.approx(wald["estimate"], abs=1e-12)
    assert [st["ci_lower"], st["ci_upper"]] == pytest.approx(wald["ci"], abs=1e-12)


@pytest.mark.parametrize("name", ["perm_small.csv", "perm_moderate.csv", "calcium.csv"])
def test_permutation_p_matches_coin(name: str) -> None:
    """coin::oneway_test, 10⁶ перестановок: P BioStat (полный перебор или 9999 перестановок)
    в пределах 4 SE Монте-Карло обеих оценок; F — как aov."""
    ref = REF["permutation"][name]
    groups, labels = _groups(_csv(name))
    res = anova_permutation_test(*groups, labels=labels, n_permutations=9999, seed=20261220)
    assert res.statistics["F"] == pytest.approx(ref["F"], rel=1e-9)
    p_r, p_b = ref["p_perm"], res.p_value
    n_b = 1e12 if res.parameters["exact"] else 9999
    se = np.sqrt(p_r * (1 - p_r) * (1 / ref["nresample"] + 1 / n_b))
    assert abs(p_b - p_r) <= 4 * se + 1e-4


def test_anova_residuals_match_rstandard() -> None:
    """Стандартизованные остатки однофакторной модели = stats::rstandard(lm(y ~ group))
    (Calcium)."""
    ref = REF["anova_residuals"]
    groups, labels = _groups(_csv("calcium.csv"))
    rows = anova_residuals(*groups, labels=labels).parameters["residuals"]
    assert [r["fitted"] for r in rows] == pytest.approx(ref["fitted"], abs=1e-9)
    assert [r["std_residual"] for r in rows] == pytest.approx(ref["standardized"], abs=1e-9)


@pytest.mark.parametrize("key, kind, offset, data", [
    ("beetles_log10", "log10", 0.0, "beetles.csv"), ("beetles_ln", "ln", 0.0, "beetles.csv"),
    ("beetles_sqrt", "sqrt", 0.0, "beetles.csv"),
    ("zeros_log10_offset1", "log10", 1.0, "zeros_offset.csv"),
])
def test_transformed_means_match_emmeans(key: str, kind: str, offset: float, data: str) -> None:
    """lm на шкале f(y + c): F и P anova; средние, SE и 95 % ДИ — emmeans; для log — отношения
    10^Δ (e^Δ) с ДИ = pairs(adjust = "none") на шкале трансформации."""
    ref = REF["transformed_means"][key]
    groups, labels = _groups(_csv(data))
    res = transformed_means(*groups, labels=labels, transform_kind=kind, offset=offset)
    table = res.parameters["anova_table"]
    assert table[0]["F"] == pytest.approx(ref["F"], rel=1e-9)
    assert table[0]["p"] == pytest.approx(ref["p"], rel=1e-7)
    tr = res.parameters["transformed"]
    assert list(tr["means"].values()) == pytest.approx(ref["means"]["emmean"], rel=1e-12)
    assert list(tr["sem"].values()) == pytest.approx(ref["means"]["se"], rel=1e-9)
    if kind in ("log10", "ln"):
        base = 10.0 if kind == "log10" else np.e
        ratios = {(r["group1"], r["group2"]): r for r in res.parameters["ratios"]}
        # toJSON(auto_unbox = TRUE) превращает массив из одного элемента в скаляр
        pairs = {k: v if isinstance(v, list) else [v] for k, v in ref["pairs"].items()}
        for i, contrast in enumerate(pairs["contrast"]):  # «groupJ - groupI» → (I, J)
            second, first = (c.strip().removeprefix("group") for c in contrast.split(" - "))
            got = ratios[(first, second)]
            want = base ** np.array([pairs[k][i] for k in ("estimate", "lower", "upper")])
            assert [got["ratio"], got["ci_lower"], got["ci_upper"]] == pytest.approx(want, rel=1e-9)


def test_inverse_prediction_matches_investr() -> None:
    """investr::calibrate(interval = "inversion"): x̂ и границы Филлера для одного нового
    измерения (семена Triticum, Welham Table 12.x)."""
    s = _csv("seeds.csv")
    ref = REF["inverse_prediction"]["single"]
    res = inverse_prediction(s["x"].tolist(), s["y"].tolist(),
                             y_new="; ".join(str(r["y0"]) for r in ref))
    for got, want in zip(res.parameters["calibration"], ref):
        assert got["x_hat"] == pytest.approx(want["estimate"], rel=1e-12)
        assert [got["lower"], got["upper"]] == pytest.approx([want["lower"], want["upper"]],
                                                             rel=1e-9)


@pytest.mark.parametrize("name", ["olsen", "seeds"])
def test_loo_cross_validation_matches_boot(name: str) -> None:
    """boot::cv.glm (K = n): средний квадрат ошибки прогноза «без одного» и PRESS."""
    ref = REF["regression_cross_validation"][name]
    d = _csv(f"{name}.csv")
    st = regression_cross_validation(d["x"].tolist(), d["y"].tolist(), scheme="loo").statistics
    assert st["msep"] == pytest.approx(ref["msep"], rel=1e-10)
    assert st["press"] == pytest.approx(ref["press"], rel=1e-10)


def test_model_cross_validation_matches_boot() -> None:
    """Три модели веса зерна (Welham стр. 377): MSEP «без одного» = boot::cv.glm."""
    w = _csv("wheat.csv")
    cols = {k: w[k].tolist() for k in w}
    res = model_cross_validation(cols["Weight"], cols, "Weight",
                                 models="Length + Hardness | Length | Hardness", scheme="loo")
    got = [m["msep"] for m in res.parameters["models"]]
    assert got == pytest.approx([m["msep"] for m in REF["model_cross_validation"]], rel=1e-10)


@pytest.mark.parametrize("k", [0, 2, 3])
def test_bspline_matches_splines_bs(k: int) -> None:
    """lm(y ~ splines::bs(x, knots = квартили различных x, degree = 3)) — те же μ̂ и RSS."""
    ref = REF["smooth_curve"][f"bspline_k{k}"]
    d = _csv("olsen.csv")
    res = smooth_curve(d["x"].tolist(), d["y"].tolist(), "bspline", n_knots=k, degree=3)
    fitted = res.parameters["plots"]["residual_vs_fitted"]["fitted"]
    assert fitted == pytest.approx(ref["fitted"], abs=1e-9)
    assert res.statistics["df_resid"] == ref["df_resid"]


def test_loess_matches_r_lowess() -> None:
    """stats::lowess Кливленда (f = 0.667, iter = 3, delta = 0) — те же сглаженные значения."""
    ref = REF["smooth_curve"]["lowess"]
    d = _csv("olsen.csv")
    res = smooth_curve(d["x"].tolist(), d["y"].tolist(), "loess", frac=0.667, iterations=3)
    fitted = np.array(res.parameters["plots"]["residual_vs_fitted"]["fitted"])
    order = np.argsort(d["x"].to_numpy(), kind="stable")
    assert fitted[order] == pytest.approx(ref["y"], abs=1e-9)


def test_nonlinear_in_blocks_matches_nls() -> None:
    """stats::nls(y ~ A[block] + β·exp(−γN)): α, разности блоков, β, γ, их SE и RSS."""
    ref = REF["nonlinear_in_blocks"]["blocks"]
    d = _csv("rcbd_exp.csv")
    res = nonlinear_in_blocks(d["y"].tolist(), d["N"].tolist(), block=d["block"].tolist())
    rows = res.parameters["parameter_tests"]
    est = [r["estimate"] for r in rows]
    want = [ref["A_block1"], *ref["block_diffs"], ref["beta"], ref["gamma"]]
    assert est == pytest.approx(want, rel=1e-5)
    assert [rows[-2]["se"], rows[-1]["se"]] == pytest.approx([ref["se_beta"], ref["se_gamma"]],
                                                             rel=1e-4)
    assert res.statistics["rss"] == pytest.approx(ref["rss"], rel=1e-8)


def test_nonlinear_group_models_match_nls() -> None:
    """RSS четырёх моделей групп (общая; α; α и β; все параметры) — stats::nls с теми же
    членами."""
    ref = REF["nonlinear_in_blocks"]["groups_rss"]
    d = _csv("rcbd_exp_groups.csv")
    res = nonlinear_in_blocks(d["y"].tolist(), d["N"].tolist(), block=d["block"].tolist(),
                              group=d["group"].tolist())
    rss = [r["rss"] for r in res.parameters["group_models"]]
    assert rss == pytest.approx([ref[k] for k in ("common", "alpha", "alpha_beta", "all")],
                                rel=1e-6)


@pytest.mark.parametrize("scaling", ["none", "sd"])
def test_gge_matches_metan(scaling: str) -> None:
    """metan::gge (центрирование по средам): доли компонент и координаты сортов и сред при
    трёх SVP. Знак компоненты свободен — сравнение до знака столбца; metan ещё умножает одну
    из сторон биплота на общую константу для рисунка — она подбирается одна на сторону."""
    w = pd.read_csv(Path(__file__).parent / "data" / "yan_winterwheat.csv")
    res = gge_biplot(w["yield"].tolist(), w["gen"].tolist(), w["env"].tolist(), scaling=scaling)
    ref = REF["gge"][f"{scaling}_genotype"]
    assert res.parameters["pct"] == pytest.approx(ref["varexpl"], abs=0.006)  # metan: 2 знака
    svp = {"genotype": "genotype", "environment": "environment", "symmetric": "symmetrical"}
    for ours, theirs in svp.items():
        r = REF["gge"][f"{scaling}_{theirs}"]
        sc = res.parameters["scores"][ours]
        for side, coord in (("genotypes", "coordgen"), ("environments", "coordenv")):
            got = np.array(sc[side])
            want = np.array(r[coord]["values"])[:, :2]
            got = got * np.sign(np.sum(got * want, axis=0))
            scale = float(np.sum(got * want) / np.sum(got * got))
            assert scale > 0 and got * scale == pytest.approx(want, abs=1e-9), (ours, side)
