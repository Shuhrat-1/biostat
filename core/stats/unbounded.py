"""Бесконечные оценки GLM: в группе доля 0 или 1 (счёт 0) во всех повторах.

Правдоподобие растёт до β → ±∞, итерации останавливаются на случайном шаге (β = −26…−31, SE = 10⁵), и тест
Вальда даёт P ≈ 1 при полном различии групп (эффект Хаука — Доннера, 1977). Такие строки остаются без SE, ДИ и P;
вместо Вальда пары и члены проверяет отношение правдоподобия: модель подгоняется ещё раз при контрасте,
равном нулю, — максимум при этом ограничении и без него конечен, бесконечность не мешает.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import stats

from core.report.schema import Severity, StatResult

LINKS = ("logit", "probit", "cloglog", "loglog", "log")
_LIMIT = 1e-6  # подогнанная доля ближе к 0 или 1 (счёт — доля от наибольшего среднего) — предел, а не оценка [BioStat]
_OUTSIDE = 1e-6  # часть контраста вне конечных строк: меньше — погрешность разложения

_MIN_EXPECTED = 5.0  # ожидаемых событий в нулевой группе меньше — χ² занижает P (правило Кокрена)
_EQUAL = 1e-6  # прирост −2 log L меньше — точность итераций: обе группы у одного предела

Hidden = Callable[[np.ndarray], bool]
Refit = Callable[[np.ndarray], tuple[float, np.ndarray]]  # план → прирост −2 log L и средние строк


@dataclass(frozen=True)
class Unbounded:
    """Подгонка с бесконечными оценками: какие контрасты бесконечны и чем их проверить."""

    touches: Hidden
    fit: dict
    y: np.ndarray
    limit: np.ndarray
    refit: Refit
    disp: dict
    few: list[str] = field(default_factory=list)

    def ratio(self, contrasts: np.ndarray) -> dict[str, Any]:
        """Отношение правдоподобия для «контрасты = 0»: χ² (F при оценённой φ), P и ожидаемое в нулевых строках."""
        rows = np.atleast_2d(contrasts)
        _, values, basis = np.linalg.svd(rows, full_matrices=True)
        df = int((values > 1e-10 * values[0]).sum())
        gain, mean = self.refit(self.fit["x"] @ basis[df:].T)
        if not np.isfinite(gain):
            return {"lr": None, "df": df, "p": None, "expected": np.inf}
        lr = gain / self.disp["phi"] if gain > _EQUAL else 0.0
        p = stats.f.sf(lr / df, df, self.fit["df"]) if self.disp["estimated"] else stats.chi2.sf(lr, df)
        expected = np.abs(self.y - mean)[self.limit].sum()  # у предела y = 0 или y = m
        return {"lr": float(lr), "df": df, "p": float(p), "expected": float(expected)}

    def pair(self, name: str, contrast: np.ndarray) -> dict[str, Any]:
        """Статистика пары — корень из LR со знаком разности: на той же шкале, что z или t."""
        test = self.ratio(contrast)
        if test["lr"] and test["expected"] < _MIN_EXPECTED:
            self.few.append(name)
        size = None if test["lr"] is None else test["lr"] ** 0.5
        return {"statistic": -size if size and contrast @ self.fit["beta"] < 0 else size, "p": test["p"], "lr_test": True}

    def note_few(self, result: StatResult) -> None:
        """Сказать, у каких пар событий мало и P занижен."""
        if self.few:
            listed = "; ".join(self.few)
            result.add_warning("pair_lr_few", f"Мало событий, P занижен: {listed}", Severity.WARNING,
                               params={"pairs": listed, "min": int(_MIN_EXPECTED)})


def rows_at_limit(y: np.ndarray, m: np.ndarray | None, mean: np.ndarray, link: str) -> np.ndarray:
    """Строки, где отклик — одни нули (или все m из m), и подгонка ушла туда же; mean — доля или счёт."""
    if link not in LINKS or (link != "log" and m is None):
        return np.zeros(len(y), bool)
    if link == "log":
        return (y == 0) & (mean < _LIMIT * mean.max())
    return ((y == 0) & (mean < _LIMIT)) | ((y == m) & (mean > 1 - _LIMIT))


def _at_limit(model: Any, eta: np.ndarray, link: str) -> np.ndarray:
    m = model.frame["m"].to_numpy(float) if "m" in model.frame else None
    return rows_at_limit(model.frame["y"].to_numpy(float), m, np.asarray(model.family.link.inverse(eta), dtype=float), link)


def _split(x: np.ndarray, limit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """R из QR плана и ортонормированные базисы θ = Rβ: конечные и бесконечные направления; None — вторых нет."""
    if not limit.any():
        return None
    scale = np.linalg.qr(x, mode="r")  # единицы ковариат и начало отсчёта не влияют
    _, values, basis = np.linalg.svd(x[~limit] @ np.linalg.inv(scale), full_matrices=True)
    rank = int((values > 1e-9 * max(values.max(initial=0.0), 1e-300)).sum())
    return None if rank == x.shape[1] else (scale, basis[:rank], basis[rank:])


def finite_plane(x: np.ndarray, limit: np.ndarray) -> np.ndarray | None:
    """Столбцы P: β = P·γ — направления с конечной оценкой; None — конечны все.

    Ковариация P(PᵀIP)⁻¹Pᵀ — предел обычной: информация I по остальным направлениям стремится к нулю, и обращение
    всей I портило SE обычных строк до 0.3 % — на каждом компьютере по-своему (сверка с R, 26.12.2026).
    """
    parts = _split(x, limit)
    return None if parts is None else np.linalg.solve(parts[0], parts[1].T)


def on_plane(information: np.ndarray, plane: np.ndarray) -> np.ndarray:
    """Ковариация оценок в направлениях plane; в остальных — ноль (там оценки бесконечны и не показываются)."""
    return plane @ np.linalg.inv(plane.T @ information @ plane) @ plane.T


def unbounded(model: Any, fit: dict, eta: np.ndarray, link: str) -> Hidden | None:
    """Проверка контраста (строки плана): бесконечен ли он; None — таких нет.

    Конечны только контрасты, которые выражаются через строки плана не у предела (Geyer 2009). SE для этого не
    годится: при нулевых весах ковариация бывает и 10⁵, и 0 — тогда χ² Вальда получался 156 313.
    """
    parts = _split(np.asarray(fit["x"], dtype=float), _at_limit(model, eta, link))
    if parts is None:
        return None
    scale, _, outside = parts

    def touches(contrast: np.ndarray) -> bool:
        a = np.linalg.solve(scale.T, np.asarray(contrast, dtype=float))
        return bool(((outside @ a) ** 2).sum() > _OUTSIDE * (a @ a))

    return touches


def comparable(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Есть ли что проверять у бесконечной разности средних a и b (после hide_unbounded).

    Если бесконечны оба средних, но не все их ячейки у предела (доза, усреднённая по вариантам, один из которых —
    одни нули), то ∞ − ∞ согласуется с любым числом: отношение правдоподобия дало бы P = 1 и при явном различии.
    """
    return a["eta"] is not None or b["eta"] is not None or all(p["mean_after"] in (0.0, 1.0) for p in (a, b))


def hide(row: dict[str, Any], keep: tuple[str, ...]) -> None:
    """Убрать числа, кроме keep: они зависят от шага, на котором остановились итерации."""
    row.update({k: None for k, v in row.items() if isinstance(v, float) and k not in keep})


def at_limit(mean: float, link: str) -> float:
    """Среднее у предела — сам предел: 0 (и 1 у долей), а не 2e-14."""
    if abs(mean) < 1e-6:
        return 0.0
    return 1.0 if link != "log" and abs(1 - mean) < 1e-6 else mean


def find_unbounded(model: Any, fit: dict, eta: np.ndarray, link: str, refit: Refit, disp: dict) -> Unbounded | None:
    """Бесконечные оценки подгонки вместе с проверкой по отношению правдоподобия; None — таких нет."""
    touches = unbounded(model, fit, eta, link)
    if touches is None:
        return None
    return Unbounded(touches, fit, model.frame["y"].to_numpy(float), _at_limit(model, eta, link), refit, disp)


def hide_unbounded(found: Unbounded | None, link: str, params: list[dict], preds: list[dict], result: StatResult) -> None:
    """Строки параметров и средние уровней без максимума.

    Средние 0 и 1 — предел, они остаются. Среднее η, где у предела лишь часть ячеек (доза, усреднённая по
    вариантам с нулевой группой), — тоже −∞: обратное преобразование давало 0.005 у нас и 0.0085 в R, то есть
    место остановки итераций, поэтому natural пуст, а среднее самих откликов (mean_after) остаётся.
    """
    if found is None:
        return
    touches = found.touches
    for row, unit in zip(params, np.eye(len(params))):
        if touches(unit):
            hide(row, ())
    named = [p for p in preds if touches(p["row"])]
    for p in named:
        hide(p, ("mean_after",))
        p["mean_after"] = at_limit(p["mean_after"], link)
        p["natural"] = p["mean_after"] if p["mean_after"] in (0.0, 1.0) else None
    listed = ", ".join(p["level"] for p in named if p["natural"] is not None) or ", ".join(r["term"] for r in params if r["estimate"] is None)
    result.add_warning("estimate_unbounded", f"Доля 0 или 100 % (счёт 0) во всех повторах: {listed}. Оценка уходит в "
                       "бесконечность, SE и ДИ не показаны, P пар — по отношению правдоподобия", Severity.WARNING,
                       params={"terms": listed})
