"""Наследуемость в широком смысле H² из компонент дисперсии REML (решение 21.12.2026).

Модель: сорт — случайный; один опыт — y = μ + блок + g + e; несколько сред —
y = μ + среда + блок(среда) + g + (g×e) + e; блоки и среды — фиксированные.
Показатели разделены по назначению:

- компоненты σ²g, σ²ge, σ²e с SE — описание дисперсий;
- H²станд = σ²g / (σ²g + σ²ge/e + σ²e/(r·e)) — наследуемость среднего сорта в
  сбалансированном плане; при неравных e или r берутся гармонические средние, и оценка
  помечается как приближённая;
- H²Каллис = 1 − PEV̄(ĝᵢ − ĝⱼ) / (2σ²g) — средняя дисперсия ошибки предсказания
  разности BLUP двух сортов [предл.: Cullis et al. 2006]; точность ранжирования сортов,
  верна и при пропусках;
- BLUP сортов, их ранги и SE предсказания (√PEV) — для отбора; BLUP сжаты к среднему,
  и это свойство, а не недостаток;
- LRT для H₀: σ²g = 0 — REML с теми же фиксированными членами без сорта; граница
  области параметров, поэтому P по смеси ½χ²₀ + ½χ²₁ [предл.: Self & Liang 1987].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.basis import least_squares
from core.stats.guards import no_residual, refuse_constant, refuse_large, refuse_no_residual, total_ss
from core.stats.levels import natural_key
from core.stats.reml import _projection, reml_fit


def heritability(values: list[float], factor_a: list[str], factor_b: list[str] | None = None,
                 block: list[str] | None = None, column_names: dict[str, str] | None = None,
                 alpha: float = 0.05) -> StatResult:
    """factor_a — сорт (случайный), factor_b — среда (фиксированная), block — блок (внутри среды)."""
    frame = _frame(values, factor_a, factor_b, block)
    result = StatResult(method="heritability")
    if refuse_constant(result, frame["y"]) or refuse_large(result, len(frame)) or not _guard(frame, result):
        return result
    met = frame["e"].nunique() > 1
    x = _fixed(frame, met, block is not None)
    zs = _random(frame, met)
    y = frame["y"].to_numpy(float)
    if _exact(y, np.column_stack([x, *zs])) and refuse_no_residual(result, 0.0, 1.0):
        return result
    fit = reml_fit(y, x, zs)
    if not fit["converged"]:
        result.add_warning("reml_not_converged", "REML не сошёлся: оценки компонент ненадёжны", Severity.WARNING)
    comps = _components(fit, met)
    sg2 = comps["genotype"]["variance"]
    names = column_names or {}
    result.n = len(frame)
    result.parameters.update({
        "alpha": alpha, "genotype_name": names.get("factor_a", "сорт"),
        "environment_name": names.get("factor_b") if met else None, "multi_environment": met,
        "components": list(comps.values())})
    if sg2 <= 0:
        result.add_warning("h2_no_genetic_variance", "Оценка σ²g не больше нуля: генотипической изменчивости "
                           "по этим данным не видно, H² не определена", Severity.WARNING)
    std = _standard(frame, comps, met, result)
    blup = _blups(frame, fit, zs[0], sg2)
    lrt = _lrt(y, x, zs, fit, met)
    cullis = 1 - blup["pev_diff"] / (2 * sg2) if sg2 > 0 else None
    if cullis is not None and not 0 <= cullis <= 1:  # V на границе: PEV потеряла смысл, REML об этом уже предупредил
        cullis = None
    result.parameters.update({"h2_standard": std, "blups": blup["rows"], "lrt": lrt})
    result.statistics.update({
        "sigma2_g": sg2, "sigma2_e": comps["residual"]["variance"], "h2_standard": std["h2"],
        "h2_cullis": cullis, "pev_diff": blup["pev_diff"],
        "lrt": lrt["statistic"], "p_value": lrt["p"], "n_genotypes": len(blup["rows"]),
        **({"sigma2_ge": comps["ge"]["variance"], "n_environments": frame["e"].nunique()} if met else {})})
    result.parameters["h2_cullis"] = result.statistics["h2_cullis"]
    return result


def _exact(y: np.ndarray, design: np.ndarray) -> bool:
    """Повторы одного сорта в среде совпадают до округления; без повторов «сорт × среда» и ошибка — одно и то же."""
    beta, rank = least_squares(design, y)
    return rank < len(y) and no_residual(float(((y - design @ beta) ** 2).sum()), total_ss(y))


def _frame(values, factor_a, factor_b, block) -> pd.DataFrame:
    n = len(values)
    frame = pd.DataFrame({"y": values, "g": factor_a, "e": factor_b or [""] * n, "b": block or [""] * n})
    frame = frame[np.isfinite(frame["y"].astype(float)) & (frame["g"] != "")]
    frame = frame[(frame["e"] != "") | (factor_b is None)]
    return frame[(frame["b"] != "") | (block is None)].astype({"y": float}).reset_index(drop=True)


def _guard(frame: pd.DataFrame, result: StatResult) -> bool:
    if frame["g"].nunique() < 3:
        result.add_warning("h2_few_genotypes", "Нужно не меньше трёх сортов", Severity.ERROR)
        return False
    if frame.groupby(["g", "e"]).size().max() < 2 and frame["e"].nunique() < 2:
        result.add_warning("h2_no_reps", "Нужны повторности: у каждого сорта одно наблюдение — σ²g и σ²e "
                           "не разделить", Severity.ERROR)
        return False
    return True


def _indicators(codes: pd.Series) -> np.ndarray:
    levels = sorted(codes.unique(), key=natural_key)
    return np.column_stack([(codes == lev).to_numpy(float) for lev in levels])


def _fixed(frame: pd.DataFrame, met: bool, has_block: bool) -> np.ndarray:
    """μ + среда + блок(среда): полный ранг — по одному столбцу на уровень минус опорный."""
    cols = [np.ones((len(frame), 1))]
    if met:
        cols.append(_indicators(frame["e"])[:, 1:])
    if has_block:
        key = frame["e"] + "|" + frame["b"]
        for env in sorted(frame["e"].unique(), key=natural_key):
            inside = key[frame["e"] == env].unique()
            for lev in sorted(inside, key=natural_key)[1:]:
                cols.append((key == lev).to_numpy(float)[:, None])
    return np.column_stack(cols)


def _random(frame: pd.DataFrame, met: bool) -> list[np.ndarray]:
    zs = [_indicators(frame["g"])]
    if met:
        zs.append(_indicators(frame["g"] + "|" + frame["e"]))
    return zs


def _components(fit: dict, met: bool) -> dict:
    """Компоненты и их SE по обратной ожидаемой информации."""
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(fit["info"])), 0, None))
    keys = ["genotype"] + (["ge"] if met else []) + ["residual"]
    return {k: {"component": k, "variance": float(v), "se": float(s)} for k, v, s in zip(keys, fit["theta"], se)}


def _standard(frame: pd.DataFrame, comps: dict, met: bool, result: StatResult) -> dict:
    """H² среднего сорта; e и r — гармонические средние, если план несбалансирован."""
    cells = frame.groupby(["g", "e"]).size()
    envs = frame.groupby("g")["e"].nunique()
    r = float(len(cells) / np.sum(1.0 / cells.to_numpy()))
    e = float(len(envs) / np.sum(1.0 / envs.to_numpy()))
    balanced = bool(cells.nunique() == 1 and envs.nunique() == 1)
    sg2, se2 = comps["genotype"]["variance"], comps["residual"]["variance"]
    sge2 = comps["ge"]["variance"] if met else 0.0
    denom = sg2 + sge2 / e + se2 / (r * e)
    if not balanced:
        result.add_warning("h2_unbalanced", f"План несбалансирован: в H²станд e = {e:.3g} и r = {r:.3g} — "
                           "гармонические средние, оценка приближённая; точнее H² по Каллису",
                           Severity.INFO, params={"e": round(e, 3), "r": round(r, 3)})
    return {"h2": sg2 / denom if sg2 > 0 and denom > 0 else None, "e": e, "r": r, "balanced": balanced}


def _blups(frame: pd.DataFrame, fit: dict, zg: np.ndarray, sg2: float, y: np.ndarray | None = None) -> dict:
    """BLUP сортов ĝ = σ²g Zᵀ P y, PEV = σ²g I − σ²g² Zᵀ P Z, средняя PEV разностей.

    y — отклик всей модели, если frame — только строки случайных сортов (augmented RCBD)."""
    _, p = _projection(fit["v_inv"], fit["x"])
    y = frame["y"].to_numpy(float) if y is None else y
    g_hat = sg2 * zg.T @ p @ y
    pev = sg2 * np.eye(zg.shape[1]) - sg2 ** 2 * zg.T @ p @ zg
    k = len(g_hat)
    d = np.diag(pev)
    pair = d[:, None] + d[None, :] - 2 * pev
    pev_diff = float(pair[np.triu_indices(k, 1)].mean())
    levels = sorted(frame["g"].unique(), key=natural_key)
    means = frame.groupby("g")["y"].mean()
    order = np.argsort(-g_hat, kind="stable")
    rank = np.empty(k, int)
    rank[order] = np.arange(1, k + 1)
    rows = [{"genotype": str(lev), "blup": float(g_hat[i]), "se_pred": float(np.sqrt(max(d[i], 0.0))),
             "rank": int(rank[i]), "mean": float(means[lev]), "n": int((frame["g"] == lev).sum())}
            for i, lev in enumerate(levels)]
    return {"rows": sorted(rows, key=lambda r: r["rank"]), "pev_diff": pev_diff}


def _lrt(y: np.ndarray, x: np.ndarray, zs: list[np.ndarray], fit: dict, met: bool) -> dict:
    """REML LRT без случайного сорта при тех же фиксированных членах; P — ½χ²₀ + ½χ²₁."""
    reduced = reml_fit(y, x, zs[1:])
    stat = max(0.0, 2 * (fit["loglik"] - reduced["loglik"])) if fit["theta"][0] > 0 else 0.0
    p = 0.5 * float(stats.chi2.sf(stat, 1)) if stat > 0 else 1.0
    return {"statistic": stat, "p": p, "loglik_full": fit["loglik"], "loglik_reduced": reduced["loglik"]}
