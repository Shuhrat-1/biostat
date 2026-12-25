"""Решётки и альфа-планы: разрешимые неполные блоки (решение 21.12.2026).

Повторность — полный набор вариантов, разбитый на неполные блоки размера k < t. Два анализа
[предл.: Patterson & Williams 1976; John & Williams 1995]:

- внутриблочный (блоки фиксированные): повторность, блоки внутри повторности, варианты с
  поправкой на блоки, остаток — F вариантов против остатка;
- REML (блоки случайные, повторность фиксированная): межблочная информация восстанавливается,
  скорректированные средние — BLUE; F, df и ковариация средних — по Кенварду–Роджеру (как pbkrtest); средний SED, LSD и буквы
  (Тьюки или Скотт–Нотт) — по этому анализу.

Эффективность против RCBD: средний SED² полных блоков (2·MS(блоки внутри повт. + остаток)/r)
к среднему SED² REML. Без колонки повторностей блоки считаются случайными без повторности,
эффективность не считается.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.designs import _line, _sequential, _total_ss
from core.stats.guards import refuse_constant, refuse_large, refuse_no_residual
from core.stats.levels import natural_key
from core.stats.qrange import q_critical, range_sf
from core.stats.reml import kenward_roger, reml_fit


def alpha_lattice_anova(values: list[float], group: list[str], block: list[str],
                        stratum_1: list[str] | None = None, column_names: dict[str, str] | None = None,
                        alpha: float = 0.05, letters: str = "tukey") -> StatResult:
    """group — вариант, block — неполный блок, stratum_1 — повторность (необязательно)."""
    if letters not in ("tukey", "scott_knott"):
        raise ValueError("letters ∈ tukey, scott_knott")
    frame = _frame(values, group, block, stratum_1)
    result = StatResult(method="alpha_lattice_anova")
    has_rep = stratum_1 is not None
    if refuse_constant(result, frame["y"]) or refuse_large(result, len(frame)) or not _guard(frame, has_rep, result):
        return result
    result.n = len(frame)
    _intra_block(frame, has_rep, result)
    if refuse_no_residual(result, result.statistics["ms_resid"] * result.statistics["df_resid"], result.statistics["ss_total"]):
        result.statistics, result.parameters = {}, {}
        return result
    fit, x, levels = _reml(frame, has_rep, result)
    _means(fit, x, frame, levels, has_rep, alpha, letters, result)
    _efficiency(frame, has_rep, result)
    names = column_names or {}
    result.parameters.update({"alpha": alpha, "letters_procedure": letters,
                              "treatment_name": names.get("group", "вариант")})
    return result


def _frame(values, group, block, rep) -> pd.DataFrame:
    n = len(values)
    frame = pd.DataFrame({"y": values, "t": group, "r": rep or [""] * n, "b": block})
    frame = frame[np.isfinite(frame["y"].astype(float)) & (frame["t"] != "") & (frame["b"] != "")]
    if rep is not None:
        frame = frame[frame["r"] != ""]
    frame = frame.astype({"y": float}).reset_index(drop=True)
    frame["B"] = frame["r"] + "|" + frame["b"]  # блоки внутри повторностей: метки могут повторяться
    return frame


def _guard(frame: pd.DataFrame, has_rep: bool, result: StatResult) -> bool:
    t, sizes = frame["t"].nunique(), frame.groupby("B").size()
    if t < 3 or frame["B"].nunique() < 2:
        result.add_warning("alpha_too_small", "Нужно не меньше трёх вариантов и двух блоков", Severity.ERROR)
        return False
    if frame.groupby(["B", "t"]).size().max() > 1:
        result.add_warning("alpha_repeat_in_block", "Вариант повторяется внутри блока: это не неполные блоки "
                           "(или метки блоков повторяются в разных повторностях — укажите колонку повторностей)",
                           Severity.ERROR)
        return False
    if sizes.max() >= t:
        result.add_warning("alpha_complete_blocks", "Блоки полные (в блоке все варианты) — это RCBD",
                           Severity.ERROR)
        return False
    if has_rep and not (frame.groupby(["r", "t"]).size() == 1).all() \
            or has_rep and frame.groupby("r")["t"].nunique().min() < t:
        result.add_warning("alpha_not_resolvable", "В повторности не все варианты по одному разу: план не "
                           "разрешимый — анализ верен, эффективность против RCBD не считается", Severity.INFO)
    if sizes.nunique() > 1:
        result.add_warning("alpha_unequal_blocks", "Блоки разного размера — анализ верен, средние скорректированы",
                           Severity.INFO)
    return True


def _resolvable(frame: pd.DataFrame) -> bool:
    return bool((frame.groupby(["r", "t"]).size() == 1).all()
                and frame.groupby("r")["t"].nunique().min() == frame["t"].nunique())


def _intra_block(frame: pd.DataFrame, has_rep: bool, result: StatResult) -> None:
    """Внутриблочный ANOVA: (повторность), блоки (внутри повторности), варианты с поправкой на блоки."""
    steps = ([("Replicate", [("r",)])] if has_rep else []) + [("Blocks", [("B",)]), ("Treatment", [("t",)])]
    seq = _sequential(frame, steps)
    res_ss, res_df = seq["Residual"]
    if res_df < 1:
        raise ValueError("Нет остаточных степеней свободы")
    s2 = res_ss / res_df
    rows = ([_line("Replicate", "block", *seq["Replicate"], None)] if has_rep else [])
    rows += [_line("Blocks within replicates" if has_rep else "Blocks", "block", *seq["Blocks"], None),
             _line("Treatment (adjusted for blocks)", "intra", *seq["Treatment"], (s2, res_df)),
             _line("Residual", "intra", res_ss, res_df, None)]
    result.parameters["anova_table"] = rows
    result.statistics.update({"F_intra": rows[-2].get("F"), "p_intra": rows[-2].get("p"),
                              "ms_resid": s2, "df_resid": res_df, "ss_total": _total_ss(frame)})


def _indicators(codes: pd.Series, levels: list[str]) -> np.ndarray:
    return np.column_stack([(codes == lev).to_numpy(float) for lev in levels])


def _reml(frame: pd.DataFrame, has_rep: bool, result: StatResult):
    """y = μ + повторность + вариант (фиксированные) + блок (случайный) + e."""
    levels = sorted(frame["t"].unique(), key=natural_key)
    reps = sorted(frame["r"].unique(), key=natural_key)
    cols = [np.ones((len(frame), 1))]
    if has_rep:
        cols.append(_indicators(frame["r"], reps)[:, 1:])
    cols.append(_indicators(frame["t"], levels)[:, 1:])
    x = np.column_stack(cols)
    zb = _indicators(frame["B"], sorted(frame["B"].unique(), key=natural_key))
    y = frame["y"].to_numpy(float)
    fit = reml_fit(y, x, [zb])
    if not fit["converged"]:
        result.add_warning("reml_not_converged", "REML не сошёлся: оценки ненадёжны", Severity.WARNING)
    sb2, s2 = (float(v) for v in fit["theta"])
    if sb2 <= 0:  # граница: модель без блоков, как у lme4; с σ² блока < 0 SED выходил больше, чем без блоков
        fit = reml_fit(y, x, [])
        sb2, s2 = 0.0, float(fit["theta"][0])
        result.add_warning("alpha_no_block_variance", "Дисперсия блоков не больше нуля: неполные блоки не "
                           "уменьшили ошибку, REML совпадает с анализом без блоков", Severity.INFO)
    q = len(levels) - 1
    contrast = np.zeros((x.shape[1], q))
    contrast[x.shape[1] - q:, :] = np.eye(q)
    kr = kenward_roger(fit, contrast)
    f, ddf = kr["F"], kr["df"]
    fit["phi_kr"] = kr["phi"]
    result.parameters["reml"] = {"sigma2_block": sb2, "sigma2": s2, "F": f, "df1": q, "df2": ddf,
                                 "p": float(stats.f.sf(f, q, ddf))}
    result.statistics.update({"sigma2_block": sb2, "sigma2": s2, "F_reml": f, "df_reml": ddf,
                              "p_value": result.parameters["reml"]["p"]})
    return fit, x, levels


def _means(fit: dict, x: np.ndarray, frame: pd.DataFrame, levels: list[str], has_rep: bool, alpha: float,
           letters: str, result: StatResult) -> None:
    """BLUE средних вариантов (усреднены по повторностям), SED пар, средний SED, LSD, буквы."""
    n_rep = frame["r"].nunique() if has_rep else 1
    t = len(levels)
    rows_l = np.zeros((t, x.shape[1]))
    rows_l[:, 0] = 1.0
    if has_rep:
        rows_l[:, 1:n_rep] = 1.0 / n_rep
    for i in range(1, t):
        rows_l[i, x.shape[1] - (t - 1) + i - 1] = 1.0
    means = rows_l @ fit["beta"]
    cov = rows_l @ fit["phi_kr"] @ rows_l.T
    df = result.parameters["reml"]["df2"]
    t_crit = float(stats.t.ppf(1 - alpha / 2, df))
    raw = frame.groupby("t")["y"].mean()
    out = []
    for i, lev in enumerate(levels):
        se = float(np.sqrt(cov[i, i]))
        out.append({"level": lev, "mean": float(means[i]), "se": se, "raw_mean": float(raw[lev]),
                    "n": int((frame["t"] == lev).sum()),
                    "ci_lower": float(means[i] - t_crit * se), "ci_upper": float(means[i] + t_crit * se)})
    comps = _pairs(levels, means, cov, df, alpha, letters)
    sed = np.array([c["sed"] for c in comps])
    avg = float(np.sqrt(np.mean(sed ** 2)))
    result.parameters.update({"means": out, "comparisons": comps, "sed_mean": avg, "sed_min": float(sed.min()),
                              "sed_max": float(sed.max()), "lsd": t_crit * avg})
    result.statistics.update({"sed_mean": avg, "lsd": t_crit * avg})
    _letters(levels, means, comps, avg, df, alpha, letters, result)
    order = sorted(range(t), key=lambda i: -means[i])  # таблица букв — по убыванию среднего
    result.parameters["letters"] = {levels[i]: result.parameters["letters"][levels[i]] for i in order}
    for row in out:
        row["letters"] = (result.parameters.get("letters") or {}).get(row["level"], "")


def _pairs(levels, means, cov, df, alpha, letters) -> list[dict]:
    t = len(levels)
    q_crit = q_critical(alpha, t, df) if letters == "tukey" else None
    out = []
    for i, j in combinations(range(t), 2):
        diff = float(means[j] - means[i])  # group2 − group1, как подписывают таблица и график
        sed = float(np.sqrt(cov[i, i] + cov[j, j] - 2 * cov[i, j]))
        row = {"group1": levels[i], "group2": levels[j], "mean_diff": diff, "sed": sed, "t": diff / sed,
               "p_unadjusted": float(2 * stats.t.sf(abs(diff / sed), df))}
        if q_crit is not None:  # Тьюки–Крамер с SED своей пары
            half = q_crit / np.sqrt(2) * sed
            row.update({"ci_lower": diff - half, "ci_upper": diff + half,
                        "q": abs(diff) / sed * np.sqrt(2)})
        out.append(row)
    if q_crit is not None:
        for row, p in zip(out, range_sf(np.array([row.pop("q") for row in out]), t, df)):
            row["p_adjusted"] = float(p)
    return out


def _letters(levels, means, comps, avg_sed, df, alpha, letters, result) -> None:
    if letters == "scott_knott":
        from core.stats.scott_knott import scott_knott

        # s²ȳ = средний SED²/2 при r = 1: формула Скотта–Нотта берёт s²/r целиком
        sk = scott_knott(levels, np.asarray(means), np.ones(len(levels)), avg_sed ** 2 / 2, df, alpha)
        result.parameters.update({"letters": sk["letters"], "letters_kind": "scott_knott", "sk_steps": sk["steps"],
                                  "sk_groups": sk["groups"], "sk_r": 1.0})
    else:
        from core.stats.cld import compact_letters

        result.parameters["letters"] = compact_letters(levels, list(means), comps)
    result.parameters["letters_adjusted"] = True


def _efficiency(frame: pd.DataFrame, has_rep: bool, result: StatResult) -> None:
    """Средний SED² RCBD (блоки внутри повторности слиты с остатком) к среднему SED² REML."""
    if not has_rep or not _resolvable(frame):
        return
    rows = {r["term"]: r for r in result.parameters["anova_table"]}
    blk, res = rows["Blocks within replicates"], rows["Residual"]
    t = frame["t"].nunique()
    ms_rcbd = (blk["ss"] + res["ss"] + rows["Treatment (adjusted for blocks)"]["ss"]
               - _treatment_ss_unadjusted(frame)) / (blk["df"] + res["df"])
    sed2_rcbd = 2 * ms_rcbd / frame["r"].nunique()
    eff = sed2_rcbd / result.parameters["sed_mean"] ** 2
    result.parameters["efficiency"] = {"vs_rcbd": eff, "sed_rcbd": float(np.sqrt(sed2_rcbd)), "t": t}
    result.statistics["efficiency_vs_rcbd"] = eff


def _treatment_ss_unadjusted(frame: pd.DataFrame) -> float:
    """SS вариантов без поправки на блоки (после повторностей): в RCBD варианты ортогональны повторностям."""
    seq = _sequential(frame, [("Replicate", [("r",)]), ("Treatment", [("t",)])])
    return seq["Treatment"][0]
