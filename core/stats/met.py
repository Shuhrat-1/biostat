"""Многосредовые испытания (сорт × среда): общая часть GGE-биплота и AMMI.

Средние ячеек в естественном порядке уровней, проверка полноты таблицы и
двухфакторный ANOVA при равных повторностях (среды — по повторностям внутри
сред, если они заданы; сорт и сорт × среда — по остатку).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from core.stats.levels import natural_key

MIN_LEVELS = 3     # сортов и сред: меньше — двух компонент нет


def met_frame(values: list[float], factor_a: list[str], factor_b: list[str],
           block: list[str] | None) -> pd.DataFrame:
    frame = pd.DataFrame({"y": values, "g": factor_a, "e": factor_b,
                          "r": block if block else [""] * len(values)})
    frame = frame[np.isfinite(frame["y"].astype(float)) & (frame["g"] != "") & (frame["e"] != "")]
    if block:
        frame = frame[frame["r"] != ""]
    return frame.astype({"y": float})


def cell_means(frame: pd.DataFrame) -> pd.DataFrame:
    table = frame.pivot_table(index="g", columns="e", values="y", aggfunc="mean")
    table = table.loc[sorted(table.index, key=natural_key), sorted(table.columns, key=natural_key)]
    return table


def met_anova(frame: pd.DataFrame, has_block: bool) -> list[dict] | None:
    """Двухфакторный ANOVA при равных повторностях: E, R(E), G, G×E, остаток.
    E проверяется по R(E) (если блоки заданы), G и G×E — по остатку."""
    counts = frame.groupby(["g", "e"]).size()
    if counts.min() < 2 or counts.nunique() != 1:
        return None
    n = int(counts.iloc[0])
    y = frame["y"].to_numpy()
    grand = y.mean()
    n_g, n_e = frame["g"].nunique(), frame["e"].nunique()
    env_m = frame.groupby("e")["y"].mean()
    gen_m = frame.groupby("g")["y"].mean()
    cell = frame.groupby(["g", "e"])["y"].mean()
    ss_e = n * n_g * float(((env_m - grand) ** 2).sum())
    ss_g = n * n_e * float(((gen_m - grand) ** 2).sum())
    inter = cell - gen_m.reindex(cell.index.get_level_values(0)).to_numpy() \
        - env_m.reindex(cell.index.get_level_values(1)).to_numpy() + grand
    ss_ge = n * float((inter ** 2).sum())
    ss_t = float(((y - grand) ** 2).sum())
    rows = [("Environment", ss_e, n_e - 1)]
    if has_block:
        rep_m = frame.groupby(["e", "r"])["y"].mean()
        ss_r = n_g * float(((rep_m - env_m.reindex(rep_m.index.get_level_values(0)).to_numpy()) ** 2).sum())
        rows.append(("Replicate(Environment)", ss_r, n_e * (n - 1)))
    rows += [("Genotype", ss_g, n_g - 1), ("Genotype × Environment", ss_ge, (n_g - 1) * (n_e - 1))]
    df_res = len(y) - 1 - sum(r[2] for r in rows)
    ss_res = ss_t - sum(r[1] for r in rows)
    if df_res <= 0:
        return None
    ms_res = ss_res / df_res
    ms = {name: ss / df for name, ss, df in rows}
    out = []
    for name, ss, df in rows:
        rep = "Replicate(Environment)"
        denom, ddf = (ms[rep], n_e * (n - 1)) if (name == "Environment" and has_block) else (ms_res, df_res)
        f = ms[name] / denom if denom > 0 else math.nan
        out.append({"term": name, "df": df, "ss": ss, "ms": ms[name], "F": f,
                    "p": float(stats.f.sf(f, df, ddf)) if math.isfinite(f) else math.nan})
    out.append({"term": "Residual", "df": df_res, "ss": ss_res, "ms": ms_res, "F": None, "p": None})
    out.append({"term": "Total", "df": len(y) - 1, "ss": ss_t, "ms": None, "F": None, "p": None})
    return out


def check_table(table: pd.DataFrame, method: str) -> None:
    """Полная таблица сорт × среда не меньше MIN_LEVELS × MIN_LEVELS."""
    if table.shape[0] < MIN_LEVELS or table.shape[1] < MIN_LEVELS:
        raise ValueError(f"Нужно не меньше {MIN_LEVELS} сортов и {MIN_LEVELS} сред: "
                         f"найдено {table.shape[0]} × {table.shape[1]}")
    missing = [f"{g} × {e}" for g in table.index for e in table.columns if not np.isfinite(table.loc[g, e])]
    if missing:
        shown = ", ".join(missing[:5]) + (" …" if len(missing) > 5 else "")
        raise ValueError(f"{method} нужна полная таблица сорт × среда; нет данных: {shown}")
