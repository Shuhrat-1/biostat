"""AMMI: аддитивные главные эффекты и мультипликативное взаимодействие (сорт × среда).

Gauch (1992), Zobel et al. (1988): G и E — аддитивно, как в двухфакторном
ANOVA; остаток взаимодействия GE раскладывается SVD на компоненты IPCA.
С повторностями — F для каждой IPCA: Gollob (1968), df = g + e − 1 − 2k,
и F_R Корнелиуса (Cornelius et al. 1992) для остатка после k компонент;
число компонент модели — первое k, при котором остаток F_R незначим.
Стабильность — ASV (Purchase et al. 2000) и YSI = ранг ASV + ранг среднего
(Farshadfar 2008). Без повторностей — SS, df и доли без F.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import Estimate, Severity, StatResult
from core.stats.guards import refuse_constant
from core.stats.met import cell_means, check_table, met_anova, met_frame


def _interaction(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Остатки взаимодействия: y_ij − ȳ_i· − ȳ_·j + ȳ_··; средние сортов и сред."""
    y = table.to_numpy(float)
    grand = float(y.mean())
    gen_m, env_m = y.mean(axis=1), y.mean(axis=0)
    return y - gen_m[:, None] - env_m[None, :] + grand, gen_m, env_m, grand


def _svd(ge: np.ndarray, gen_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SVD остатков ранга min(g, e) − 1. Знак компоненты произволен: IPCA1 ориентирована
    по корреляции со средними сортов, остальные — наибольшей по модулю координатой сорта вверх."""
    u, s, vt = np.linalg.svd(ge, full_matrices=False)
    rank = min(ge.shape) - 1
    u, s, vt = u[:, :rank].copy(), s[:rank], vt[:rank].copy()
    for k in range(rank):
        flip = (np.corrcoef(u[:, 0], gen_m)[0, 1] < 0) if k == 0 else (u[np.argmax(np.abs(u[:, k])), k] < 0)
        if flip:
            u[:, k], vt[k] = -u[:, k], -vt[k]
    return u, s, vt


def _ipca_rows(s: np.ndarray, n_g: int, n_e: int, n_rep: int,
               ms_err: float | None, df_err: int | None) -> list[dict]:
    """Строки IPCA: SS = n·λ², df Голлоба, F и P; F_R для остатка после k компонент."""
    ss = n_rep * s ** 2
    ss_ge, df_ge = float(ss.sum()), (n_g - 1) * (n_e - 1)
    rows = []
    for k in range(len(s)):
        df = n_g + n_e - 1 - 2 * (k + 1)
        row: dict[str, Any] = {"term": f"IPCA{k + 1}", "df": df, "ss": float(ss[k]),
                               "ms": float(ss[k]) / df if df > 0 else None, "pct": 100 * float(ss[k]) / ss_ge}
        # F_R: остаток GE после k + 1 компонент (Cornelius et al. 1992)
        rest_ss, rest_df = ss_ge - float(ss[:k + 1].sum()), (n_g - 2 - k) * (n_e - 2 - k)
        if ms_err and df > 0:
            row["F"] = row["ms"] / ms_err
            row["p"] = float(stats.f.sf(row["F"], df, df_err))
        if ms_err and rest_df > 0:
            row["F_R"] = rest_ss / rest_df / ms_err
            row["p_R"] = float(stats.f.sf(row["F_R"], rest_df, df_err))
            row["df_R"] = rest_df
        rows.append(row)
    return rows


def _n_components(rows: list[dict], alpha: float, p_ge: float | None) -> dict[str, int | None]:
    """Gollob — число значимых IPCA подряд; F_R — наименьшее k, после которого остаток
    GE незначим (0 — если незначимо само взаимодействие)."""
    if "p" not in rows[0] or p_ge is None:
        return {"gollob": None, "cornelius": None}
    gollob = next((k for k, r in enumerate(rows) if r["p"] >= alpha), len(rows))
    if p_ge >= alpha:
        return {"gollob": gollob, "cornelius": 0}
    cornelius = next((k + 1 for k, r in enumerate(rows) if r.get("p_R", 0.0) >= alpha), len(rows))
    return {"gollob": gollob, "cornelius": cornelius}


def _stability(g: np.ndarray, s: np.ndarray, gens: list[str], gen_m: np.ndarray) -> list[dict]:
    """ASV = √((SS₁/SS₂ · IPCA1)² + IPCA2²); YSI = ранг ASV (меньше — лучше) + ранг среднего."""
    weight = s[0] ** 2 / s[1] ** 2 if s[1] > 0 else 1.0
    asv = np.sqrt((weight * g[:, 0]) ** 2 + g[:, 1] ** 2)
    r_asv = stats.rankdata(asv, method="min")
    r_mean = stats.rankdata(-gen_m, method="min")
    rows = [{"genotype": gens[i], "mean": float(gen_m[i]), "ipca1": float(g[i, 0]), "ipca2": float(g[i, 1]),
             "asv": float(asv[i]), "rank_asv": int(r_asv[i]), "rank_mean": int(r_mean[i]),
             "ysi": int(r_asv[i] + r_mean[i])} for i in range(len(gens))]
    return sorted(rows, key=lambda r: (r["ysi"], r["rank_asv"]))


def _winners(gen_m: np.ndarray, env_m: np.ndarray, grand: float, u: np.ndarray, s: np.ndarray,
             vt: np.ndarray, k: int, gens: list[str], envs: list[str]) -> dict[str, str]:
    """Победитель среды по модели AMMI-k: ȳ_i· + ȳ_·j − ȳ_·· + Σ λ ξ η."""
    fit = gen_m[:, None] + env_m[None, :] - grand + (u[:, :k] * s[:k]) @ vt[:k]
    return {env: gens[int(np.argmax(fit[:, j]))] for j, env in enumerate(envs)}


def _anova_table(frame: pd.DataFrame, has_block: bool, s: np.ndarray, n_g: int, n_e: int,
                 table: pd.DataFrame, alpha: float) -> tuple[list[dict], list[dict], dict]:
    """ANOVA с повторностями (met_anova) или SS по средним ячеек; строки IPCA."""
    anova = met_anova(frame, has_block)
    if anova is None:
        y = table.to_numpy(float)
        grand = y.mean()
        anova = [{"term": "Genotype", "df": n_g - 1, "ss": n_e * float(((y.mean(1) - grand) ** 2).sum())},
                 {"term": "Environment", "df": n_e - 1, "ss": n_g * float(((y.mean(0) - grand) ** 2).sum())},
                 {"term": "Genotype × Environment", "df": (n_g - 1) * (n_e - 1),
                  "ss": float((s ** 2).sum())}]
        anova = [{**r, "ms": r["ss"] / r["df"], "F": None, "p": None} for r in anova]
        rows, p_ge = _ipca_rows(s, n_g, n_e, 1, None, None), None
    else:
        res = next(r for r in anova if r["term"] == "Residual")
        n_rep = int(frame.groupby(["g", "e"]).size().iloc[0])
        rows = _ipca_rows(s, n_g, n_e, n_rep, res["ms"], res["df"])
        p_ge = next(r["p"] for r in anova if r["term"] == "Genotype × Environment")
    return _with_ipca(anova, rows), rows, _n_components(rows, alpha, p_ge)


def _with_ipca(anova: list[dict], rows: list[dict]) -> list[dict]:
    """IPCA — подстроки G × E в таблице ANOVA (F и P по Голлобу, если есть)."""
    at = next(i for i, r in enumerate(anova) if r["term"] == "Genotype × Environment") + 1
    sub = [{"term": r["term"], "stratum": "within_term", "df": r["df"], "ss": r["ss"], "ms": r["ms"],
            "F": r.get("F"), "p": r.get("p")} for r in rows if r["df"] > 0]
    return anova[:at] + sub + anova[at:]


def _statistics(ipca: list[dict], n_comp: dict, shape: tuple[int, int], k_model: int,
                winners: dict[str, str], data_winners: dict[str, str]) -> dict[str, float]:
    out = {"pct_ipca1": ipca[0]["pct"], "pct_ipca2": ipca[1]["pct"], "pct_ipca12": ipca[0]["pct"] + ipca[1]["pct"],
           "n_genotypes": shape[0], "n_environments": shape[1], "k_model": k_model,
           "n_winners_agree": sum(winners[e] == data_winners[e] for e in winners)}
    if n_comp["gollob"] is not None:
        out |= {"n_ipca_gollob": n_comp["gollob"], "n_ipca_cornelius": n_comp["cornelius"]}
    return out


def ammi_analysis(values: list[float], factor_a: list[str], factor_b: list[str],
                  block: list[str] | None = None, column_names: dict[str, str] | None = None,
                  alpha: float = 0.05) -> StatResult:
    """AMMI: factor_a — сорт (генотип), factor_b — среда (место × год)."""
    frame = met_frame(values, factor_a, factor_b, block)
    table = cell_means(frame)
    check_table(table, "AMMI")
    gens, envs = [str(x) for x in table.index], [str(x) for x in table.columns]
    ge, gen_m, env_m, grand = _interaction(table)
    refused = StatResult(method="ammi_analysis")
    if refuse_constant(refused, frame["y"]):
        return refused
    if not np.any(np.abs(ge) > 1e-12 * float(np.abs(table.to_numpy()).max())):
        refused.add_warning("ammi_no_interaction", "Взаимодействия сорт × среда нет (все остатки равны нулю) — "
                            "раскладывать нечего; достаточно двухфакторного анализа", Severity.ERROR)
        return refused
    u, s, vt = _svd(ge, gen_m)
    n_g, n_e = table.shape
    anova, ipca, n_comp = _anova_table(frame, block is not None, s, n_g, n_e, table, alpha)
    g_sc, e_sc = u[:, :2] * np.sqrt(s[:2]), vt[:2].T * np.sqrt(s[:2])
    k_model = min(2 if n_comp["cornelius"] is None else n_comp["cornelius"], len(s))
    winners = _winners(gen_m, env_m, grand, u, s, vt, k_model, gens, envs)
    data_winners = {env: str(table[env].idxmax()) for env in envs}
    result = StatResult(method="ammi_analysis", statistics=_statistics(ipca, n_comp, (n_g, n_e), k_model,
                                                                       winners, data_winners))
    names = column_names or {}
    result.parameters.update({
        "alpha": alpha, "genotypes": gens, "environments": envs, "grand_mean": grand,
        "genotype_name": names.get("factor_a", "сорт"), "environment_name": names.get("factor_b", "среда"),
        "anova_table": anova, "ipca": ipca, "stability": _stability(g_sc, s, gens, gen_m),
        "winners": winners, "data_winners": data_winners,
        "scores": {"genotypes": g_sc.tolist(), "environments": e_sc.tolist()},
        "genotype_means": gen_m.tolist(), "environment_means": env_m.tolist()})
    for g, m in zip(gens, gen_m):
        result.estimates.append(Estimate(name=g, value=float(m)))
    _notes(result, frame, n_comp, envs, winners, data_winners)
    return result


def _notes(result: StatResult, frame: pd.DataFrame, n_comp: dict, envs: list[str],
           model: dict[str, str], data: dict[str, str]) -> None:
    counts = frame.groupby(["g", "e"]).size()
    if counts.max() == 1:
        result.add_warning("ammi_no_reps", "Повторностей нет — F для компонент IPCA не строится; "
                           "SS и доли — по средним ячеек", Severity.INFO)
    elif counts.nunique() > 1:
        result.add_warning("ammi_unequal_reps", "Число повторностей в ячейках разное — F для IPCA не строится, "
                           "разложение — по средним ячеек", Severity.INFO)
    gollob, cornelius = n_comp["gollob"], n_comp["cornelius"]
    if gollob is not None and gollob != cornelius:
        result.add_warning("ammi_tests_differ", f"Значимых компонент по Голлобу {gollob}, по F_R Корнелиуса "
                           f"{cornelius} — модель берёт {result.statistics['k_model']} (F_R консервативнее)",
                           Severity.INFO, params={"gollob": gollob, "cornelius": cornelius,
                                                  "k": result.statistics["k_model"]})
    differ = [e for e in envs if model[e] != data[e]]
    if differ:
        result.add_warning("ammi_winners_differ", "Победитель по модели AMMI и по данным различается в средах: "
                           + ", ".join(differ), Severity.INFO, params={"environments": ", ".join(differ),
                                                                         "k": result.statistics["k_model"]})
