"""GGE-биплот многосредовых испытаний сортов (сорт × среда).

Yan et al. (2000), Yan & Kang (2003), Yan & Tinker (2006): таблица средних
сорт × среда центрируется по средам — остаются G + GE (эффект сорта и
взаимодействие), которые раскладываются SVD; первые две компоненты дают
биплот. Шкалирование сингулярных чисел (SVP) выбирается по вопросу:
симметричное (0.5) — «кто где выиграл», на сорта (1) — среднее и
стабильность, ранжирование относительно идеального сорта; на среды (0) —
векторы сред. При повторностях — двухфакторный ANOVA с проверкой G×E.

Эталон: озимая пшеница, Онтарио 1993 (Yan & Tinker 2006, табл. 1):
PC1 58.9 %, PC2 19.1 % — как gge::gge в R (59 % и 19 % TSS).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import ConvexHull, QhullError

from core.report.schema import Estimate, Severity, StatResult
from core.stats.levels import natural_key

MIN_LEVELS = 3     # сортов и сред: меньше — двух компонент нет
SVP = {"symmetric": 0.5, "genotype": 1.0, "environment": 0.0}


def _frame(values: list[float], factor_a: list[str], factor_b: list[str],
           block: list[str] | None) -> pd.DataFrame:
    frame = pd.DataFrame({"y": values, "g": factor_a, "e": factor_b,
                          "r": block if block else [""] * len(values)})
    frame = frame[np.isfinite(frame["y"].astype(float)) & (frame["g"] != "") & (frame["e"] != "")]
    if block:
        frame = frame[frame["r"] != ""]
    return frame.astype({"y": float})


def _cell_means(frame: pd.DataFrame) -> pd.DataFrame:
    table = frame.pivot_table(index="g", columns="e", values="y", aggfunc="mean")
    table = table.loc[sorted(table.index, key=natural_key), sorted(table.columns, key=natural_key)]
    return table


def _anova(frame: pd.DataFrame, has_block: bool) -> list[dict] | None:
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


def _svd(table: pd.DataFrame, scaling: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = table.to_numpy(float) - table.to_numpy(float).mean(axis=0)
    if scaling == "sd":
        sd = x.std(axis=0, ddof=1)
        x = x / np.where(sd > 0, sd, 1.0)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    # Знак: PC1 растёт вместе со средним сорта — «вправо» значит «урожайнее».
    if np.corrcoef(u[:, 0], table.mean(axis=1))[0, 1] < 0:
        u[:, 0] *= -1
        vt[0] *= -1
    return u, s, vt


def _scores(u: np.ndarray, s: np.ndarray, vt: np.ndarray, f: float) -> tuple[np.ndarray, np.ndarray]:
    return u[:, :2] * s[:2] ** f, vt[:2].T * s[:2] ** (1 - f)


def _which_won_where(g: np.ndarray, e: np.ndarray, gens: list[str], envs: list[str]) -> dict[str, Any]:
    """Многоугольник по крайним сортам; лучи из начала координат перпендикулярно
    сторонам делят плоскость на секторы; победитель среды — сорт с наибольшей
    проекцией на её вектор (он всегда в вершине многоугольника)."""
    try:
        hull = [int(i) for i in ConvexHull(g).vertices]
    except QhullError:
        hull = []
    rays = []
    for a, b in zip(hull, hull[1:] + hull[:1]):
        p, d = g[a], g[b] - g[a]
        t = -float(np.dot(p, d)) / float(np.dot(d, d)) if np.dot(d, d) > 0 else 0.0
        rays.append((p + t * d).tolist())
    winners = {env: gens[int(np.argmax(g @ e[j]))] for j, env in enumerate(envs)}
    return {"hull": hull, "rays": rays, "winners": winners}


def _mean_stability(g: np.ndarray, e: np.ndarray, gens: list[str]) -> dict[str, Any]:
    """Ось средней среды (AEC) через начало и среднюю среду: проекция сорта —
    его среднее, расстояние до оси — нестабильность (SVP на сорта). Идеальный
    сорт — на AEC на расстоянии наибольшей положительной проекции."""
    aec = e.mean(axis=0)
    aec = aec / np.linalg.norm(aec)
    mean_axis = g @ aec
    instability = np.abs(g @ np.array([-aec[1], aec[0]]))
    ideal = float(max(mean_axis.max(), 0.0)) * aec
    distance = np.linalg.norm(g - ideal, axis=1)
    rows = [{"genotype": gens[i], "mean_axis": float(mean_axis[i]), "instability": float(instability[i]),
             "distance_to_ideal": float(distance[i])} for i in range(len(gens))]
    return {"aec": aec.tolist(), "ideal": ideal.tolist(),
            "table": sorted(rows, key=lambda r: r["distance_to_ideal"])}


def _environments(e: np.ndarray, envs: list[str]) -> list[dict]:
    """Длина вектора среды — различающая способность; угол с AEC —
    представительность (SVP на среды)."""
    aec = e.mean(axis=0)
    aec = aec / np.linalg.norm(aec)
    out = []
    for j, env in enumerate(envs):
        length = float(np.linalg.norm(e[j]))
        cos = float(e[j] @ aec / length) if length > 0 else math.nan
        out.append({"environment": env, "length": length,
                    "angle_to_aec": float(math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
                    if math.isfinite(cos) else math.nan})
    return out


def _check(table: pd.DataFrame) -> None:
    if table.shape[0] < MIN_LEVELS or table.shape[1] < MIN_LEVELS:
        raise ValueError(f"Нужно не меньше {MIN_LEVELS} сортов и {MIN_LEVELS} сред: "
                         f"найдено {table.shape[0]} × {table.shape[1]}")
    missing = [f"{g} × {e}" for g in table.index for e in table.columns if not np.isfinite(table.loc[g, e])]
    if missing:
        shown = ", ".join(missing[:5]) + (" …" if len(missing) > 5 else "")
        raise ValueError(f"GGE-биплоту нужна полная таблица сорт × среда; нет данных: {shown}")


def gge_biplot(values: list[float], factor_a: list[str], factor_b: list[str],
               block: list[str] | None = None, column_names: dict[str, str] | None = None,
               scaling: str = "none", alpha: float = 0.05) -> StatResult:
    """GGE-биплот: factor_a — сорт (генотип), factor_b — среда (место × год)."""
    frame = _frame(values, factor_a, factor_b, block)
    table = _cell_means(frame)
    _check(table)
    gens, envs = [str(x) for x in table.index], [str(x) for x in table.columns]
    u, s, vt = _svd(table, scaling)
    pct = (100 * s ** 2 / float(np.sum(s ** 2))).tolist()
    g_sym, e_sym = _scores(u, s, vt, SVP["symmetric"])
    g_gen, e_gen = _scores(u, s, vt, SVP["genotype"])
    g_env, e_env = _scores(u, s, vt, SVP["environment"])
    www = _which_won_where(g_sym, e_sym, gens, envs)
    data_winners = {env: str(table[env].idxmax()) for env in envs}
    result = StatResult(method="gge_biplot", statistics={
        "pct_pc1": pct[0], "pct_pc2": pct[1] if len(pct) > 1 else 0.0,
        "pct_pc12": pct[0] + (pct[1] if len(pct) > 1 else 0.0),
        "n_genotypes": len(gens), "n_environments": len(envs),
        "n_winners_agree": sum(www["winners"][e] == data_winners[e] for e in envs)})
    names = column_names or {}
    result.parameters.update({
        "alpha": alpha, "scaling": scaling, "genotypes": gens, "environments": envs,
        "genotype_name": names.get("factor_a", "сорт"), "environment_name": names.get("factor_b", "среда"),
        "pct": pct, "cell_means": [{"genotype": g, **{e: float(table.loc[g, e]) for e in envs}} for g in gens],
        "genotype_means": [{"genotype": g, "mean": float(table.loc[g].mean())} for g in gens],
        "scores": {"symmetric": {"genotypes": g_sym.tolist(), "environments": e_sym.tolist()},
                   "genotype": {"genotypes": g_gen.tolist(), "environments": e_gen.tolist()},
                   "environment": {"genotypes": g_env.tolist(), "environments": e_env.tolist()}},
        "which_won_where": {**www, "data_winners": data_winners},
        "mean_stability": _mean_stability(g_gen, e_gen, gens),
        "environment_vectors": _environments(e_env, envs),
        "n_reps": int(frame.groupby(["g", "e"]).size().min()),
    })
    for row in result.parameters["genotype_means"]:
        result.estimates.append(Estimate(name=row["genotype"], value=row["mean"]))
    _notes(result, frame, block is not None, envs, www["winners"], data_winners)
    return result


def _notes(result: StatResult, frame: pd.DataFrame, has_block: bool, envs: list[str],
           biplot: dict[str, str], data: dict[str, str]) -> None:
    if (anova := _anova(frame, has_block)) is not None:
        result.parameters["anova_table"] = anova
        ge = next(r for r in anova if r["term"] == "Genotype × Environment")
        result.statistics.update({"F_ge": ge["F"], "p_ge": ge["p"]})
    elif frame.groupby(["g", "e"]).size().max() > 1:
        result.add_warning("gge_unequal_reps", "Число повторностей в ячейках разное — ANOVA не строится, "
                           "биплот — по средним ячеек", Severity.INFO)
    if result.statistics["pct_pc12"] < 60:
        result.add_warning("gge_low_fit", f"PC1 + PC2 объясняют {result.statistics['pct_pc12']:.0f}% G + GE — "
                           "биплот передаёт таблицу приблизительно, сверяйте с таблицей средних",
                           Severity.WARNING, params={"pct": round(result.statistics["pct_pc12"])})
    differ = [e for e in envs if biplot[e] != data[e]]
    if differ:
        result.add_warning("gge_winners_differ", "Победитель по биплоту и по данным различается в средах: "
                           + ", ".join(differ), Severity.INFO, params={"environments": ", ".join(differ)})
