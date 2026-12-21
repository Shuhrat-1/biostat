"""MANOVA (core/stats/manova.py): статистики против statsmodels, формулы F как в R, Бокс, блоки."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.multivariate.manova import MANOVA

from core.runner import run_method
from core.stats.manova import manova
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(11)


def _table(df: pd.DataFrame):
    text = ";".join(df.columns) + "\n" + "\n".join(";".join(str(v) for v in r) for r in df.itertuples(index=False))
    return parse_file((text + "\n").encode())


def _data(n: int = 8, shift: float = 0.6) -> pd.DataFrame:
    rows = []
    for gi, g in enumerate(["A", "B", "C"]):
        for _ in range(n):
            base = RNG.normal(size=3)
            rows.append([g, round(10 + gi * shift + base[0], 3), round(5 + base[0] * 0.5 + base[1], 3),
                         round(2 + gi * shift * 0.3 + base[2], 3)])
    return pd.DataFrame(rows, columns=["g", "y1", "y2", "y3"])


def test_statistics_match_statsmodels_and_hotelling_uses_the_r_formula() -> None:
    df = _data()
    res = manova(_table(df), "g").to_dict()
    sm = MANOVA.from_formula("y1 + y2 + y3 ~ g", data=df).mv_test().results["g"]["stat"]
    rows = {r["test"]: r for r in res["parameters"]["tests"]}
    for name, key in (("Pillai's trace", "pillai"), ("Wilks' lambda", "wilks"), ("Roy's greatest root", "roy")):
        assert rows[key]["value"] == pytest.approx(sm.loc[name, "Value"])
        assert rows[key]["F"] == pytest.approx(sm.loc[name, "F Value"])
        assert rows[key]["df2"] == pytest.approx(float(sm.loc[name, "Den DF"]))
    hl = rows["hotelling_lawley"]  # R: df2 = 2(sn + 1), n = (df_res − p − 1)/2
    p, s, df_res = 3, 2, len(df) - 3
    assert hl["df2"] == pytest.approx(2 * (s * (df_res - p - 1) / 2 + 1))
    assert res["p_value"] == rows["pillai"]["p"] and res["statistics"]["eta2_mult"] == pytest.approx(rows["pillai"]["value"] / 2)


def test_blocks_test_groups_after_blocks() -> None:
    df = _data(n=6)
    df["b"] = [f"b{i % 6}" for i in range(len(df))]
    res = run_method(_table(df), "manova", {"group": "g", "block": "b"}, {}, module="core.stats.manova",
                     kind="batch").to_dict()
    sm = MANOVA.from_formula("y1 + y2 + y3 ~ C(b) + g", data=df).mv_test().results["g"]["stat"]
    assert res["parameters"]["tests"][0]["value"] == pytest.approx(sm.loc["Pillai's trace", "Value"])
    assert res["statistics"]["df_error"] == len(df) - 6 - 2


def test_box_m_equal_and_skipped_cases() -> None:
    res = manova(_table(_data(n=30)), "g").to_dict()
    box = res["parameters"]["box"]
    assert box["df"] == 3 * 4 * 2 / 2 and box["p"] > 0.001
    assert "manova_box_unequal" not in [w["code"] for w in res["warnings"]]
    small = manova(_table(_data(n=3)), "g").to_dict()
    assert small["parameters"]["box"] is None and "manova_box_skipped" in [w["code"] for w in small["warnings"]]


def test_refusals() -> None:
    one = manova(_table(_data()), "g", responses="y1").to_dict()
    assert one["warnings"][0]["code"] == "manova_few_responses"
    df = _data(n=2).iloc[:5]  # 5 строк, 3 группы: остаточных df 2 < 3 откликов
    tight = manova(_table(df), "g").to_dict()
    assert tight["warnings"][0]["code"] == "manova_few_df"
