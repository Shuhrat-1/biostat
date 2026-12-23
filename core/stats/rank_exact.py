"""Точное перестановочное P ранговых тестов — с рангами при совпадениях (аудит 02-02).

При совпадениях и нулевых разностях scipy переходит на нормальное приближение
при любом n, и на малых выборках P выходит ниже достижимого: 6 пар с одной
нулевой разностью дают 0.043 при точном 0.0625. Здесь P считается по
перестановочному распределению самих рангов (средние ранги при совпадениях):

* знаково-ранговый тест — все 2ⁿ расстановок знаков равновероятны;
* Манн–Уитни — все C(N, n₁) разбиений на группы равновероятны;
* Спирмен — все n! сопоставлений рангов y рангам x равновероятны (перебор,
  только при n ≤ MAX_SPEARMAN_N: ниже t-приближение грубое);
* τ Кендалла — число несогласованных пар; если совпадения есть только в одной переменной,
  это сумма независимых статистик Манна–Уитни (Джонкир), иначе — перебор n! сопоставлений.

Распределение суммы рангов строится свёрткой (динамическое программирование),
а не перебором: результат тот же, время — миллисекунды. Удвоенные средние
ранги — целые, поэтому суммы сравниваются точно.

[BioStat] Источник: перестановочное распределение при совпадениях (мнение
аудитора; Witte, гл. 20, решает малые выборки по таблицам, то есть точно).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

# [BioStat] Предел точного расчёта — по замеру в Pyodide 0.26.4 (≤ 0.5 с):
# знаково-ранговый тест — до 200 ненулевых разностей (0.02 с; при 400 — 0.15 с),
# Манн–Уитни — до 100 наблюдений в сумме (50 + 50: 0.06 с; 75 + 75: 0.29 с;
# 100 + 100: 0.91 с). Запас — на медленные машины. Перебор не годится:
# scipy.stats.permutation_test на C(20, 10) = 184 756 разбиениях — 19 с.
MAX_SIGNED_RANK_N = 200
MAX_RANK_SUM_N = 100
# [BioStat] Спирмен: перебор n! перестановок до n = 9 (362 880, ~0.1 с в CPython);
# с n = 10 метод берёт t-приближение — порог тот же, что у предупреждения о малом n.
MAX_SPEARMAN_N = 9

_TOLERANCE = 1e-9


def rounded(diff: np.ndarray) -> np.ndarray:
    """Разности до 10 значащих цифр: 20.3 − 19.1 и 5.7 − 4.5 — одно и то же 1.2, а в двоичных числах нет.

    Без этого совпадающие разности получали разные ранги, и R⁺ зависел от единиц измерения.
    """
    return np.array([float(f"{v:.10g}") for v in np.asarray(diff, dtype=float)])


def _doubled_ranks(values: np.ndarray) -> np.ndarray:
    """Удвоенные средние ранги — целые числа (ранг 2.5 → 5)."""
    return np.rint(2 * stats.rankdata(values)).astype(np.int64)


def _signed_rank_distribution(ranks2: np.ndarray) -> np.ndarray:
    """P(2R⁺ = s), s = 0…Σ: каждый ранг входит в R⁺ с вероятностью ½."""
    dist = np.zeros(int(ranks2.sum()) + 1)
    dist[0] = 1.0
    for r in ranks2:
        shifted = np.zeros_like(dist)
        shifted[r:] = dist[:-r]
        dist = 0.5 * (dist + shifted)
    return dist


def _rank_sum_distribution(ranks2: np.ndarray, size: int) -> np.ndarray:
    """P(2W = s) для суммы рангов группы из ``size`` наблюдений.

    table[j, s] — число способов выбрать j наблюдений с удвоенной суммой s.
    """
    table = np.zeros((size + 1, int(ranks2.sum()) + 1))
    table[0, 0] = 1.0
    for r in ranks2:
        table[1:, r:] += table[:-1, :-r].copy()
    return table[size] / table[size].sum()


def _tail(dist: np.ndarray, observed: int, mean: float, alternative: str) -> float:
    """Доля распределения не менее крайняя, чем наблюдённая сумма."""
    sums = np.arange(dist.size)
    if alternative == "greater":
        keep = sums >= observed
    elif alternative == "less":
        keep = sums <= observed
    else:
        keep = np.abs(sums - mean) >= abs(observed - mean) - _TOLERANCE
    return float(min(1.0, dist[keep].sum()))


def signed_rank_p(diff: np.ndarray, alternative: str = "two-sided") -> float | None:
    """Точное P знаково-рангового теста; нулевые разности отброшены.

    ``greater`` — разности смещены вверх (R⁺ велика). None — выборка больше
    предела, нужно нормальное приближение.
    """
    nonzero = np.asarray(diff, dtype=float)
    nonzero = nonzero[nonzero != 0]
    if not 0 < nonzero.size <= MAX_SIGNED_RANK_N:
        return None
    ranks2 = _doubled_ranks(np.abs(nonzero))
    observed = int(ranks2[nonzero > 0].sum())
    return _tail(_signed_rank_distribution(ranks2), observed, ranks2.sum() / 2, alternative)


def rank_sum_p(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided") -> float | None:
    """Точное P Манна–Уитни по сумме рангов группы a.

    ``greater`` — группа a стохастически больше. None — выборка больше предела.
    """
    n_a, n_b = len(a), len(b)
    if n_a < 1 or n_b < 1 or n_a + n_b > MAX_RANK_SUM_N:
        return None
    ranks2 = _doubled_ranks(np.concatenate([a, b]))
    if n_a > n_b:  # таблица по меньшей группе: W_b = Σ − W_a
        flipped = {"greater": "less", "less": "greater"}.get(alternative, alternative)
        return _rank_sum_tail(ranks2, ranks2[n_a:], flipped)
    return _rank_sum_tail(ranks2, ranks2[:n_a], alternative)


def _rank_sum_tail(ranks2: np.ndarray, group: np.ndarray, alternative: str) -> float:
    """Хвост распределения суммы рангов группы ``group`` среди всех ``ranks2``."""
    mean = group.size * ranks2.sum() / ranks2.size
    dist = _rank_sum_distribution(ranks2, group.size)
    return _tail(dist, int(group.sum()), mean, alternative)


def _permutations(n: int) -> np.ndarray:
    """Все n! перестановок 0…n−1 (строки), вставкой нового элемента на каждую позицию."""
    perms = np.zeros((1, 0), dtype=np.int8)
    for k in range(n):
        m = perms.shape[0]
        out = np.empty((m * (k + 1), k + 1), dtype=np.int8)
        for pos in range(k + 1):
            block = out[pos * m:(pos + 1) * m]
            block[:, :pos], block[:, pos], block[:, pos + 1:] = perms[:, :pos], k, perms[:, pos:]
        perms = out
    return perms


def spearman_p(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> float | None:
    """Точное перестановочное P ρ Спирмена; средние ранги при совпадениях.

    Статистика — Σ(2R(x) − (n+1))(2R(y) − (n+1)) по всем перестановкам рангов y:
    целые числа, сравнение точное; ρ ей пропорционален. ``greater`` — связь
    положительная. None — n больше предела, нужно t-приближение.
    """
    n = len(x)
    if not 3 <= n <= MAX_SPEARMAN_N:
        return None
    cx = (_doubled_ranks(np.asarray(x, float)) - (n + 1)).astype(np.int32)
    cy = (_doubled_ranks(np.asarray(y, float)) - (n + 1)).astype(np.int32)
    stat = cy[_permutations(n)] @ cx  # 9! × 9 int32 — 13 МБ, ~0.03 с
    observed = int(cx @ cy)
    if alternative == "greater":
        keep = stat >= observed
    elif alternative == "less":
        keep = stat <= observed
    else:
        keep = np.abs(stat) >= abs(observed)
    return float(keep.mean())


def discordant_distribution(sizes: list[int]) -> np.ndarray:
    """P(D = d) при H0: D — несогласованные пары, sizes — размеры групп совпадений одной переменной.

    У второй переменной совпадений нет. Группы добавляются по одной: каждая даёт независимую статистику
    Манна–Уитни против всех прежних. Складываются только положительные числа — малые хвосты точны.
    """
    dist, before = np.ones(1), 0
    for size in sizes:
        if before:
            small = min(before, size)
            u = np.full(before + 1, 1 / (before + 1)) if size == 1 else _rank_sum_distribution(
                np.arange(1, before + size + 1), small)[small * (small + 1) // 2:]
            dist = np.convolve(dist, u[:before * size + 1])
        before += size
    return dist


def _tie_sizes(values: np.ndarray) -> list[int]:
    return np.unique(values, return_counts=True)[1].tolist()


def kendall_p(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> float | None:
    """Точное P τ Кендалла. None — нужно нормальное приближение (n > 100 или совпадения в обеих и n > 9)."""
    x, y, n = np.asarray(x, float), np.asarray(y, float), len(x)
    if n > MAX_RANK_SUM_N:  # матрица всех пар на 20 000 точек заняла бы 3 ГБ
        return None
    tx, ty = _tie_sizes(x), _tie_sizes(y)
    s = int(np.sum(np.triu(np.sign(x[:, None] - x) * np.sign(y[:, None] - y), 1)))
    if n in (len(tx), len(ty)):  # хотя бы одна переменная без совпадений
        dist = discordant_distribution(tx if len(ty) == n else ty)
        return _tail(dist, (dist.size - 1 - s) // 2, (dist.size - 1) / 2, {"greater": "less", "less": "greater"}.get(alternative, alternative))
    if not 3 <= n <= MAX_SPEARMAN_N:
        return None
    order = np.rint(stats.rankdata(y, "dense")).astype(np.int8)[_permutations(n)]
    stat = np.zeros(len(order), dtype=np.int32)
    for i in range(n):
        for j in range(i):
            if x[i] != x[j]:
                stat += np.sign(x[i] - x[j]).astype(np.int8) * np.sign(order[:, i] - order[:, j])
    keep = stat >= s if alternative == "greater" else stat <= s if alternative == "less" else np.abs(stat) >= abs(s)
    return float(keep.mean())
