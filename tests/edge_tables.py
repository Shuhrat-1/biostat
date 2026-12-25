"""Таблицы на границе применимости для всех методов каталога (без pytest: тот же код прогоняется в браузере).

Каждый метод получает колонки по слотам каталога, поэтому новый метод проверяется без правок здесь.
"""

from __future__ import annotations

import importlib
import math
import pkgutil
import random
from typing import Any, Iterator

import core.stats
from core.validation.catalog import CATALOG, MethodSpec
from core.validation.parser import parse_file

# Слот → колонка таблицы; исключения по методам — в OVERRIDES.
SLOTS = {"value": "y", "group": "A", "block": "b", "factor_a": "A", "factor_b": "B", "factor_c": "g2", "condition": "A",
         "subject": "b", "response": "yn", "count": "cnt", "first": "yn", "second": "g2", "unit": "u", "row": "rr",
         "column": "cc", "covariate": "x", "x": "x", "y": "y", "time": "t", "trials": "tr", "event": "ev", "before": "bef",
         "after": "aft", "rater_a": "rA", "rater_b": "rB", "rater": "A", "member": "m", "label": "u", "stratum_1": "b",
         "stratum_2": "wp", "stratum_3": "B", "exposure": "x", "field_row": "rr", "field_col": "cc", "whole_plot": "A",
         "extraneous": "g2", "below": "bl"}
OVERRIDES = {"two_sample_t": {"group": "g2"}, "mann_whitney": {"group": "g2"}, "two_proportions": {"group": "g2"},
             "rcbd_subsampling_anova": {"unit": "m"}, "polynomial_contrasts": {"group": "B"},
             "bland_altman": {"rater_a": "bef", "rater_b": "aft"}, "heritability": {"block": "b"},
             "glm_analysis": {"value": "k", "trials": "tr", "factor_a": "A"},
             "glmm_analysis": {"value": "k", "trials": "tr", "factor_a": "A"},
             "count_regression": {"value": "cnt", "factor_a": "A"}, "beta_regression": {"value": "pr", "factor_a": "A"},
             "ordinal_regression": {"response": "ord", "factor_a": "A"}, "kaplan_meier": {"value": "tm", "group": "A"},
             "cox_regression": {"value": "tm", "group": "A"}, "censored_regression": {"value": "cen", "group": "A"},
             "censored_km": {"value": "cen", "group": "A"}}
TEXTS = {"variables": "x, x2, x3", "responses": "y, y2, x", "measures": "bef, aft", "covariates": "x2"}
PARAMS = {"treatment_contrasts": {"contrasts": "a0 vs a1, a2"}, "scheffe_test": {"contrasts": "a0 vs a1, a2"},
          "model_cross_validation": {"models": "x; x, x2; x, x2, x3"}, "equivalence_test": {"margin": 1.0},
          "replication_power": {"delta": 1.0}, "inverse_prediction": {"y_new": "5; 8"}, "augmented_rcbd": {"control": "a0"}}
LAYOUTS = {"factorial": [(b, a, d, 0) for b in range(4) for a in range(3) for d in range(3)],
           "rcbd": [(b, a, a, 0) for b in range(4) for a in range(5)],
           "latin": [(r, (r + c) % 4, c, 0) for r in range(4) for c in range(4)],
           "bibd": [(b, a, a, 0) for b in range(4) for a in range(4) if a != b],
           "augmented": [(b, a, a % 3, 0) for b in range(4) for a in [0, 1, 2, 3 + 3 * b, 4 + 3 * b, 5 + 3 * b]],
           "nested": [(b, a, 0, m) for b in range(4) for a in range(3) for m in range(2)]}


def table(layout: str, variant: str = "normal") -> Any:
    """Таблица (блок, вариант, доза, повтор); variant: normal, constant, exact (без ошибки), collinear, missing, no_events,
    separated (в первой группе одни нули)."""
    rng, rows = random.Random(11), []
    for i, (b, a, d, m) in enumerate(LAYOUTS[layout]):
        rows.append(_row(i, b, a, d, m, layout, variant, [rng.gauss(0, 1) for _ in range(4)], rng.random()))
    lines = [";".join(rows[0])] + [";".join(repr(round(v, 14)) if isinstance(v, float) else str(v) for v in r.values())
                                   for r in rows]
    return parse_file("\n".join(lines).encode(), delimiter=";", decimal=".", has_header=True)


def _row(i: int, b: int, a: int, d: int, m: int, layout: str, variant: str, e: list[float], u: float) -> dict[str, Any]:
    signal = 6 + 0.8 * a + 0.5 * d + 0.4 * b
    y = signal if variant == "exact" else signal + 0.3 * e[0] + 0.2 * e[1]
    x, share = 5 + 1.5 * e[1], 1 / (1 + math.exp(-(0.6 * a - 1 + 0.3 * e[0])))
    x2, x3 = (x, 2 * x) if variant == "collinear" else (2 + e[2], 0.5 * x + e[3])
    row = {"b": f"b{b}", "A": f"a{a}", "B": d * 40, "g2": "c" if (a + b + d + m) % 2 else "t", "m": f"m{m}", "u": f"u{i}",
           "wp": f"w{b}_{a}", "rr": b + 1, "cc": (d if layout == "latin" else a) + 1, "t": i + 1, "y": y, "y2": y / 2 + e[2],
           "x": x, "x2": x2, "x3": x3, "cnt": int(3 * math.exp(0.3 * a + 0.2 * e[0])) + int(3 * u), "tr": 20,
           "k": min(20, int(20 * share)), "pr": min(max(share, 0.02), 0.98),
           "ord": "1234"[min(3, int(4 * u * (0.6 + 0.2 * (a % 3))))], "ev": int(u < 0.7), "tm": round(3 + a + 4 * u, 1),
           "cen": "<0.5" if u < 0.3 else f"{0.5 + u + 0.1 * a:.3f}", "bl": int(u < 0.3), "bef": y, "aft": y + 0.4 + 0.3 * e[2],
           "rA": "nmh"[int(3 * u)], "rB": "nmh"[min(2, int(3 * u + (0.5 if e[0] > 0.7 else 0)))],
           "yn": "yes" if u < 0.3 + 0.15 * (a % 3) else "no"}
    if variant == "constant":
        row |= {"y": 5, "y2": 5, "k": 10, "pr": 0.5, "cnt": 3, "ord": "2", "tm": 4, "bef": 5, "aft": 5, "yn": "yes", "ev": 1}
    if variant == "no_events":  # в первой группе событий не было совсем
        row["ev"] = int(a > 0)
    if variant == "separated" and a == 0:  # в первой группе 0 из 20 и ни одного счёта
        row |= {"k": 0, "cnt": 0}
    if variant == "missing" and i % 5 == 2:
        row |= {"y": "", "k": "", "cnt": "", "pr": ""}
    return row


def modules() -> dict[str, str]:
    """Метод → модуль ядра, где он определён."""
    out, names = {}, [s.method for s in CATALOG]
    for info in pkgutil.iter_modules(core.stats.__path__):
        module = importlib.import_module(f"core.stats.{info.name}")
        out |= {n: module.__name__ for n in names if getattr(getattr(module, n, None), "__module__", "") == module.__name__}
    return out


def settings(spec: MethodSpec) -> tuple[dict[str, str], dict[str, Any]]:
    """Обязательные слоты и параметры метода."""
    columns = {s: SLOTS[s] for s in spec.slots if s not in spec.optional_slots} | OVERRIDES.get(spec.method, {})
    params = {p.name: TEXTS.get(p.name, p.default) for p in spec.params}
    return columns, params | PARAMS.get(spec.method, {})


def role_sets(spec: MethodSpec) -> Iterator[dict[str, str]]:
    """Без необязательных ролей, с каждой по одной и со всеми сразу."""
    base, _ = settings(spec)
    extra = [s for s in spec.optional_slots if s not in base and not s.startswith("field")]
    yield base
    yield from ({**base, s: SLOTS[s]} for s in extra)
    if len(extra) > 1:
        yield base | {s: SLOTS[s] for s in extra}
