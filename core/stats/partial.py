"""Частная корреляция: связь x и y при учтённых переменных и группах (решение 22.12.2026, этап 5).

Из x и y вычитается всё, что предсказывают учитываемые переменные (линейная модель), и считается r остатков
[предл.: Fisher 1924]. df = n − 2 − q, q — ранг учитываемых переменных: каждая числовая — 1, группы — k − 1.
P тот же, что у коэффициента x в модели y ~ x + учитываемые.

- группы и блоки входят как фактор: r внутри групп, общий для всех;
- ранговый вариант (Спирмен) — то же по рангам x, y и числовых переменных;
- ДИ — Фишер с n − q вместо n; у рангов дисперсия 1.06/(n − q − 3) [предл.: Fieller, Hartley & Pearson 1957].
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from core.report.schema import Severity, StatResult
from core.stats.hypothesis import _check_normality

COEFFICIENTS = ("pearson", "spearman")
_NO_SPREAD = 1e-9  # доля разброса, оставшаяся после учёта: меньше — остаток от округления
_DROP = 0.5  # |частная r| меньше половины простой и уже не значима — связь держалась на учтённом [BioStat]


def partial_correlation(table: Any, x: str, y: str, group: str | None = None, covariates: str = "",
                        coefficient: str = "pearson", alpha: float = 0.05) -> StatResult:
    """x, y — числовые колонки; covariates — числовые переменные, group — группы или блоки, влияние которых убрать."""
    if coefficient not in COEFFICIENTS:
        raise ValueError(f"coefficient ∈ {COEFFICIENTS}")
    from core.stats.batch import _responses

    names = _responses(table, covariates, {x, y, group}) if covariates.strip() else []
    result = StatResult(method="partial_correlation", parameters={
        "alpha": alpha, "coefficient": coefficient, "x_name": x, "y_name": y, "group_name": group, "variables": names})
    if x == y:
        return _refuse(result, "partial_same", "x и y — одна и та же колонка")
    if not names and not group:
        return _refuse(result, "partial_no_controls", "Выберите, что учесть: числовые переменные или колонку групп")
    data = _complete(table, x, y, names, group, result)
    if not _usable(data, x, y, result):
        return result
    _fill(result, data, [*names, *([group] if group else [])], coefficient, alpha)
    return result


def _refuse(result: StatResult, code: str, text: str, **params) -> StatResult:
    result.add_warning(code, text, Severity.ERROR, params=params)
    return result


# --- Данные ---------------------------------------------------------------------------


def _complete(table: Any, x: str, y: str, names: list[str], group: str | None, result: StatResult) -> dict:
    """Строки без пропусков: v — матрица x, y и числовых переменных, g — метки групп."""
    from core.validation.types import is_missing

    v = np.array(table.aligned_numeric([x, y, *names]), dtype=float).T
    keep = np.isfinite(v).all(axis=1)
    g = np.array(["" if is_missing(s) else str(s).strip() for s in table.column_values(group)], dtype=object) if group else None
    if g is not None:
        keep &= g != ""
    result.n = int(keep.sum())
    return {"v": v[keep], "g": None if g is None else g[keep], "names": names}


def _usable(data: dict, x: str, y: str, result: StatResult) -> bool:
    """Хватает ли строк и варьируют ли x и y сами по себе."""
    if result.n < 4:
        _refuse(result, "partial_few", f"Полных строк {result.n}: нужно больше", n=result.n, q=1)
        return False
    for i, name in enumerate((x, y)):
        if np.ptp(data["v"][:, i]) == 0:
            _refuse(result, "partial_constant", f"Колонка «{name}» не варьирует", c=name)
            return False
    return True


def dummies(labels: np.ndarray) -> np.ndarray:
    """Индикаторы всех уровней, кроме первого."""
    levels = sorted(set(labels))
    return np.column_stack([labels == lv for lv in levels[1:]]).astype(float) if len(levels) > 1 else np.empty((len(labels), 0))


# --- Расчёт ---------------------------------------------------------------------------


def residuals(v: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, int]:
    """Остатки колонок v после регрессии на z со свободным членом и ранг z без него."""
    centered = v - v.mean(axis=0)
    if z.shape[1] == 0:
        return centered, 0
    zc = z - z.mean(axis=0)
    size = np.sqrt((zc**2).sum(axis=0))
    zc = zc[:, size > _NO_SPREAD * np.maximum(1, np.abs(z).max(axis=0))]
    if zc.shape[1] == 0:
        return centered, 0
    u, s, _ = np.linalg.svd(zc / np.sqrt((zc**2).sum(axis=0)), full_matrices=False)
    basis = u[:, s > 1e-8 * s[0]]
    return centered - basis @ (basis.T @ centered), basis.shape[1]


def adjusted_r(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, int] | None:
    """r остатков и q; None — учитываемые переменные предсказывают x или y полностью."""
    v = np.column_stack([x, y])
    e, q = residuals(v, z)
    left, total = (e**2).sum(axis=0), ((v - v.mean(axis=0)) ** 2).sum(axis=0)
    if (left <= _NO_SPREAD * total).any():
        return None
    return float(np.clip(e[:, 0] @ e[:, 1] / np.sqrt(left[0] * left[1]), -1, 1)), q


def r_test(r: float, n: int, q: int, coefficient: str, alpha: float) -> dict:
    """t, df, P и ДИ Фишера для r при q учтённых; None — не определены."""
    df = n - 2 - q
    out = {"r": r, "df": df, "t": None, "p": None, "ci_lower": None, "ci_upper": None}
    if df >= 1 and abs(r) < 1 - 1e-12:
        out["t"] = r * float(np.sqrt(df / (1 - r**2)))
        out["p"] = float(2 * stats.t.sf(abs(out["t"]), df))
        if df >= 2:
            half = stats.norm.ppf(1 - alpha / 2) * np.sqrt((1.06 if coefficient == "spearman" else 1.0) / (df - 1))
            out["ci_lower"], out["ci_upper"] = (float(np.tanh(np.arctanh(r) + s * half)) for s in (-1, 1))
    return out


def _fill(result: StatResult, data: dict, controls: list[str], coefficient: str, alpha: float) -> None:
    v = data["v"]
    if coefficient == "spearman":
        v = np.column_stack([stats.rankdata(c) for c in v.T])
    blocks = [v[:, [2 + i]] for i in range(len(data["names"]))]
    if data["g"] is not None:
        blocks.append(dummies(data["g"]))
    z, x, y = np.column_stack(blocks), v[:, 0], v[:, 1]
    e, q = residuals(v[:, :2], z)
    if q == 0:
        _refuse(result, "partial_flat_controls", "То, что нужно учесть, не варьирует: учитывать нечего")
        return
    if result.n - 2 - q < 1:
        _refuse(result, "partial_few", f"Полных строк {result.n}, учтено степеней свободы {q}", n=result.n, q=q)
        return
    if (found := adjusted_r(x, y, z)) is None:
        _refuse(result, "partial_determined", "Учитываемые переменные предсказывают x или y полностью")
        return
    simple = r_test(adjusted_r(x, y, z[:, :0])[0], result.n, 0, coefficient, alpha)
    part = r_test(found[0], result.n, q, coefficient, alpha)
    _write(result, simple, part, q)
    result.parameters["controls"] = [_control(name, b, name != result.parameters["group_name"], v, result.n, coefficient, alpha)
                                     for name, b in zip(controls, blocks)]
    result.parameters["explained"] = [1 - float((e[:, i] ** 2).sum() / ((c - c.mean()) ** 2).sum()) for i, c in enumerate((x, y))]
    result.parameters["points"] = {"x": v[:, 0].tolist(), "y": v[:, 1].tolist(), "ex": e[:, 0].tolist(), "ey": e[:, 1].tolist(),
                                   **({"groups": data["g"].tolist()} if data["g"] is not None else {"z": v[:, 2].tolist()})}
    _notes(result, simple, part, alpha)
    if coefficient == "pearson":
        for i, name in enumerate("xy"):
            _check_normality(e[:, i], result, name)


def _write(result: StatResult, simple: dict, part: dict, q: int) -> None:
    result.p_value = part["p"]
    result.parameters["comparison"] = [{"kind": "simple", **simple}, {"kind": "partial", **part}]
    st = {"r_partial": part["r"], "t": part["t"], "df": part["df"], "r_simple": simple["r"], "p_simple": simple["p"], "n_controlled": q}
    result.statistics = {k: v for k, v in st.items() if v is not None}


def _control(name: str, z: np.ndarray, numeric: bool, v: np.ndarray, n: int, coefficient: str, alpha: float) -> dict:
    """Связь одной учитываемой переменной с x и y (r, у групп — множественное R) и частная r, если учесть только её."""
    x, y = v[:, 0], v[:, 1]
    e, q = residuals(v[:, :2], z)
    links = [float(np.sqrt(max(0.0, 1 - (e[:, i] ** 2).sum() / ((c - c.mean()) ** 2).sum()))) for i, c in enumerate((x, y))]
    if numeric:  # со знаком
        links = [float(np.copysign(r, (z[:, 0] - z[:, 0].mean()) @ (c - c.mean()))) for r, c in zip(links, (x, y))]
    alone = adjusted_r(x, y, z)
    test = r_test(alone[0], n, q, coefficient, alpha) if alone else {"r": None, "p": None}
    return {"control": name, "df_used": q, "link_x": links[0], "link_y": links[1], "r_alone": test["r"], "p_alone": test["p"]}


# --- Сообщения ------------------------------------------------------------------------


def vanishes(simple: dict, part: dict, alpha: float) -> bool:
    """Простая связь значима, частная — нет и вдвое слабее."""
    return (simple["p"] or 0) < alpha <= (part["p"] or 0) and abs(part["r"]) < _DROP * abs(simple["r"])


def _notes(result: StatResult, simple: dict, part: dict, alpha: float) -> None:
    both = {"r": f"{simple['r']:.2f}", "p": f"{part['r']:.2f}"}
    seen, stays = (simple["p"] or 0) < alpha, (part["p"] or 0) < alpha
    if vanishes(simple, part, alpha):
        result.add_warning("partial_vanishes", f"Без учёта r = {both['r']}, с учётом {both['p']}: связь держалась на учтённом",
                           Severity.INFO, params=both)
    elif seen and stays and simple["r"] * part["r"] < 0:
        result.add_warning("partial_sign", f"Знак связи изменился: было {both['r']}, стало {both['p']}", Severity.WARNING, params=both)
    elif stays and not seen:
        result.add_warning("partial_revealed", f"Связь проявилась после учёта: было {both['r']}, стало {both['p']}", Severity.INFO, params=both)
    if part["p"] is None:
        result.add_warning("perfect_correlation", "Точки лежат на одной прямой (|r| = 1): t не определена", Severity.INFO)
    result.add_warning("partial_causes", "Учитывать нужно то, что влияет и на x, и на y, а не их следствия", Severity.INFO)
