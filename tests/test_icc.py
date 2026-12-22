"""ICC: таблица Shrout & Fleiss (1979), компоненты REML, длинная и широкая таблица, покрытие ДИ, отказы, карта."""

import numpy as np
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from core.runner import run_method
from core.stats.icc import estimate, icc, mean_squares, needed
from core.stats.plotsummary import summary_plots
from core.validation.recognize import recognize
from tests.icc_example import firmness_columns
from tests.test_tobit import _codes, _table

# [предл.: Shrout & Fleiss 1979, Table 2] шесть объектов, четыре судьи.
JUDGES = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)


def _wide(y: np.ndarray, names: list[str] | None = None) -> dict[str, list[str]]:
    names = names or [f"m{j + 1}" for j in range(y.shape[1])]
    return {n: [("" if np.isnan(v) else f"{v:g}") for v in y[:, j]] for j, n in enumerate(names)}


def _run(columns: dict[str, list], **kw) -> dict:
    if "value" not in kw:
        kw.setdefault("measures", "\n".join(columns))
    return icc(_table({k: [str(v) for v in c] for k, c in columns.items()}), **kw).to_dict()


def test_shrout_and_fleiss_table() -> None:
    """Опубликованные ICC: (1,1) 0.17, (2,1) 0.29, (3,1) 0.71; средние (1,4) 0.44, (2,4) 0.62, (3,4) 0.91."""
    two, one = _run(_wide(JUDGES)), _run(_wide(JUDGES), kind="oneway")
    rows = {r["type"]: r for r in two["parameters"]["types"] + one["parameters"]["types"]}
    assert [round(rows[t]["icc"], 2) for t in ("oneway", "agreement", "consistency")] == [0.17, 0.29, 0.71]
    assert [round(rows[t]["icc_mean"], 2) for t in ("oneway", "agreement", "consistency")] == [0.44, 0.62, 0.91]
    assert (round(rows["agreement"]["ci_lower"], 2), round(rows["agreement"]["ci_upper"], 2)) == (0.02, 0.76)
    assert set(_codes(two)) == {"icc_shift", "icc_few_raters"}


def test_mean_squares_and_rater_test_match_anova() -> None:
    import pandas as pd

    n, k = JUDGES.shape
    long = pd.DataFrame({"y": JUDGES.ravel(), "s": np.repeat(range(n), k), "r": np.tile(range(k), n)})
    ref = anova_lm(smf.ols("y ~ C(s) + C(r)", long).fit())
    res = _run(_wide(JUDGES))
    test = res["parameters"]["rater_test"]
    assert (test["f"], test["p"]) == pytest.approx((ref["F"]["C(r)"], ref["PR(>F)"]["C(r)"]))
    assert (res["statistics"]["F"], res["p_value"]) == pytest.approx((ref["F"]["C(s)"], ref["PR(>F)"]["C(s)"]))
    parts = {c["source"]: c["variance"] for c in res["parameters"]["components"]}
    mse = ref["mean_sq"]["Residual"]
    assert parts["object"] == pytest.approx((ref["mean_sq"]["C(s)"] - mse) / k)
    assert res["statistics"]["measurement_error"] == pytest.approx(np.sqrt(mse + (ref["mean_sq"]["C(r)"] - mse) / n))
    assert res["statistics"]["smallest_change"] == pytest.approx(1.959964 * np.sqrt(2) * res["statistics"]["measurement_error"], rel=1e-6)


def test_icc_is_the_ratio_of_components() -> None:
    for kind, noise in (("agreement", ("rater", "error")), ("consistency", ("error",)), ("oneway", ("error",))):
        res = _run(_wide(JUDGES), kind=kind)
        parts = {c["source"]: c["variance"] for c in res["parameters"]["components"]}
        assert res["statistics"]["icc"] == pytest.approx(parts["object"] / (parts["object"] + sum(parts[s] for s in noise)))


def test_consistency_ignores_a_shift_and_agreement_does_not() -> None:
    a, b = _run(_wide(JUDGES)), _run(_wide(JUDGES + np.array([0, 0, 0, 10.0])))
    rows = [{r["type"]: r["icc"] for r in x["parameters"]["types"]} for x in (a, b)]
    assert rows[0]["consistency"] == pytest.approx(rows[1]["consistency"]) and rows[1]["agreement"] < rows[0]["agreement"] / 2


def test_long_table_gives_the_same_numbers() -> None:
    n, k = JUDGES.shape
    order = np.random.default_rng(1).permutation(n * k)
    long = {"y": JUDGES.ravel()[order], "растение": [f"p{i // k}" for i in order], "судья": [f"j{i % k}" for i in order]}
    got = _run(long, value="y", subject="растение", rater="судья")
    want = _run(_wide(JUDGES))
    assert got["statistics"] == pytest.approx(want["statistics"]) and got["parameters"]["raters"] == ["j0", "j1", "j2", "j3"]
    one = _run({k_: long[k_] for k_ in ("y", "растение")}, value="y", subject="растение", kind="oneway")
    assert one["statistics"] == pytest.approx(_run(_wide(JUDGES), kind="oneway")["statistics"])


def test_needed_measurements_reach_the_target() -> None:
    for value in (0.3, 0.72, 0.95):
        k = needed(value, 0.9)
        assert k * value / (1 + (k - 1) * value) >= 0.9 - 1e-9
        assert k == 1 or (k - 1) * value / (1 + (k - 2) * value) < 0.9
    assert needed(-0.1, 0.9) is None


def _coverage(k: int, rater: float, kind: str, runs: int = 800) -> float:
    """Доля ДИ, накрывших истинный ICC при n = 20; rater — дисперсия сдвига наблюдателей."""
    rng, error, hits = np.random.default_rng(3), 0.2 - rater, 0
    true = 0.8 if kind == "agreement" else 0.8 / (0.8 + error)
    for _ in range(runs):
        y = rng.normal(0, np.sqrt(0.8), (20, 1)) + rng.normal(0, np.sqrt(rater), (1, k)) + rng.normal(0, np.sqrt(error), (20, k))
        q = estimate(mean_squares(y), kind, 0.05)
        hits += q["ci_lower"] <= true <= q["ci_upper"]
    return hits / runs


def test_interval_of_agreement_is_too_narrow_with_few_shifted_raters() -> None:
    assert 0.93 < _coverage(2, 0.15, "consistency") < 0.97
    assert 0.92 < _coverage(3, 0.05, "agreement") < 0.97
    assert _coverage(2, 0.15, "agreement") < 0.88  # поэтому icc_few_raters


def test_missing_measurement_excludes_the_object_and_says_so() -> None:
    y = np.vstack([JUDGES, [5, np.nan, 4, 6]])
    res = _run(_wide(y))
    assert res["n"] == 6 and "icc_incomplete" in _codes(res)
    assert res["statistics"] == pytest.approx(_run(_wide(JUDGES))["statistics"])


@pytest.mark.parametrize(("columns", "kw", "code"), [
    ({"m1": [1, 2, 3, 4]}, {}, "icc_choose"),
    ({"a": [1, 2, 3, 4], "b": [1, 2, 4, 3]}, {"measures": ""}, "icc_choose"),
    ({"y": [1, 2, 3, 4]}, {"value": "y"}, "icc_need_subject"),
    ({"y": [1, 2, 3, 4], "s": list("aabb")}, {"value": "y", "subject": "s"}, "icc_need_rater"),
    ({"y": [1, 2, 3, 4], "s": list("aabb"), "r": list("xxxy")}, {"value": "y", "subject": "s", "rater": "r"}, "icc_replicates"),
    ({"y": [1, 2, 3, 4], "s": list("abcd"), "r": list("xxxx")}, {"value": "y", "subject": "s", "rater": "r"}, "icc_one_rater"),
    ({"a": [1, 2], "b": [2, 4]}, {}, "icc_few_objects"),
    ({"a": [1, 2, 3, 4], "b": [2, 3, 4, 5]}, {}, "icc_no_error"),
    ({"a": [1, 2, 1, 2], "b": [2, 1, 2, 1]}, {}, "icc_no_spread"),
])
def test_refusals(columns: dict, kw: dict, code: str) -> None:
    res = _run(columns, **kw)
    assert _codes(res) == [code] and res["p_value"] is None


def test_negative_icc_is_reported_not_hidden() -> None:
    y = np.random.default_rng(6).normal(size=(8, 2))
    y[:, 1] = -y[:, 0] + 0.1 * y[:, 1]
    res = _run(_wide(y))
    assert res["statistics"]["icc"] < 0 and "icc_negative" in _codes(res)
    assert all(r["measurements"] is None for r in res["parameters"]["needed"])


def test_example_needs_calibration() -> None:
    res = _run(firmness_columns(), measures="")  # колонки «прибор 1…3» найдены по именам
    rows = {r["type"]: r["icc"] for r in res["parameters"]["types"]}
    assert rows["agreement"] < 0.75 < 0.85 < rows["consistency"] and "icc_shift" in _codes(res)


def test_map_recognizes_instruments() -> None:
    fired = {f["id"]: f for f in recognize(_table(firmness_columns()), {})["fired"]}
    assert set(fired) == {"M.1"} and fired["M.1"]["message"]["params"]["variant"] == "numbers"
    other = {f["id"] for f in recognize(_table({"длина": firmness_columns()["прибор 1"], "ширина": firmness_columns()["прибор 2"]}), {})["fired"]}
    assert "M.1" not in other


def test_plots_and_runner() -> None:
    res = run_method(_table(firmness_columns()), "icc", {}, {}, module="core.stats.icc", kind="by_table").to_dict()
    plot = summary_plots("icc", res)["icc"]
    assert plot["raters"] == ["прибор 1", "прибор 2", "прибор 3"] and np.shape(plot["values"]) == (20, 3)
