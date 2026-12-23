"""Оценки сдвига Ходжеса–Лемана с ДИ [предл.: Hodges & Lehmann 1963].

В scipy/statsmodels нет (инструкция W2) — реализовано вручную:
- две независимые выборки: медиана всех n₁·n₂ разностей aᵢ − bⱼ; ДИ — порядковые
  статистики разностей, номер берётся из распределения U Манна–Уитни;
- одна выборка разностей (парный случай): медиана средних Уолша (dᵢ + dⱼ)/2, i ≤ j;
  ДИ — из распределения T⁺ знаково-рангового критерия.

Точное нулевое распределение (динамика по числу способов) — если нет совпадений
и выборка невелика; иначе нормальное приближение без поправки на совпадения
[предл.: Hollander & Wolfe 1999, гл. 3–4]. Уровень покрытия точного ДИ ≥ 1 − α
(дискретность) — его фактическое значение возвращается. Если выборка так мала, что
даже крайняя конфигурация не значима на уровне α, границы ДИ — None.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats

_EXACT_MAX_PAIRS = 2500  # n₁·n₂ для точного распределения U
_MAX_LISTED = 1_000_000  # пар не больше — все значения разом
_EXACT_MAX_N = 50  # n для точного распределения T⁺


def mw_null_counts(m: int, n: int) -> np.ndarray:
    """Число способов получить U = 0…mn (U — число пар aᵢ > bⱼ), без совпадений."""
    # f[i][j] — распределение для (i, j); f(i, j, u) = f(i − 1, j, u − j) + f(i, j − 1, u).
    prev = [np.ones(1, dtype=float) for _ in range(n + 1)]  # i = 0: U = 0 единственно
    for i in range(1, m + 1):
        cur = [np.ones(1, dtype=float)]  # j = 0
        for j in range(1, n + 1):
            out = np.zeros(i * j + 1)
            a = prev[j]
            out[j:j + a.size] += a
            b = cur[j - 1]
            out[:b.size] += b
            cur.append(out)
        prev = cur
    return prev[n]


def signrank_null_counts(n: int) -> np.ndarray:
    """Число подмножеств {1…n} с суммой T⁺ = 0…n(n+1)/2."""
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    for k in range(1, n + 1):
        shifted = np.zeros_like(counts)
        shifted[k:] = counts[:-k]
        counts = counts + shifted
    return counts


def _exact_rank(counts: np.ndarray, alpha: float) -> tuple[int, float]:
    """Наибольшее k ≥ 1 с P(S ≤ k − 1) ≤ α/2 и фактическое покрытие 1 − 2·P(S ≤ k − 1)."""
    cdf = np.cumsum(counts) / counts.sum()
    k = int(np.searchsorted(cdf, alpha / 2, side="right"))  # число значений с cdf ≤ α/2
    if k == 0:  # даже P(S = 0) > α/2: выборка слишком мала, ДИ не ограничен
        return 0, 1.0
    return k, 1 - 2 * float(cdf[k - 1])


def _normal_rank(mean: float, sd: float, alpha: float) -> int:
    """k ≈ среднее − z·SD (округление вниз); 0 — ДИ не ограничен."""
    return max(int(np.floor(mean - stats.norm.ppf(1 - alpha / 2) * sd)), 0)


def _summary(values: _Values, k: int) -> tuple[float, float | None, float | None]:
    """Медиана, k-я снизу и k-я сверху порядковые статистики (нумерация с 1); k = 0 — без границ."""
    size = values.size
    median = (values.kth((size - 1) // 2) + values.kth(size // 2)) / 2
    if k < 1:
        return median, None, None
    k = min(k, (size + 1) // 2)
    return median, values.kth(k - 1), values.kth(size - k)


class _Values:
    """Все разности (или средние Уолша) как строки, где каждая не убывает: rows(i, j), start[i] ≤ j < stop[i].

    Пар мало — массив целиком. Много (20 000 значений — 200 млн пар, полтора гигабайта) — порядковая
    статистика ищется делением: строки сравниваются с медианой своих середин, на каждом шаге отпадает
    не меньше четверти пар, память — по числу строк [предл.: Johnson & Mizoguchi 1978].
    """

    def __init__(self, rows: Callable[[np.ndarray, np.ndarray], np.ndarray], start: np.ndarray, stop: np.ndarray) -> None:
        self.rows, self.start, self.stop = rows, start, stop
        self.size = int((stop - start).sum())
        self.all = np.sort(self._list(start, stop)) if self.size <= _MAX_LISTED else None

    def _list(self, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
        """Значения из оставшихся отрезков строк."""
        sizes = stop - start
        i = np.repeat(np.arange(sizes.size), sizes)
        j = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes) + start[i]
        return self.rows(i, j)

    def _count(self, value: float, start: np.ndarray, stop: np.ndarray, side: str) -> np.ndarray:
        """Первое j каждой строки, где значение ≥ value (left) или > value (right)."""
        low, high, i = start.copy(), stop.copy(), np.arange(start.size)
        while np.any(active := low < high):
            middle = (low + high) // 2
            seen = self.rows(i[active], middle[active])
            before = seen < value if side == "left" else seen <= value
            low[active] = np.where(before, middle[active] + 1, low[active])
            high[active] = np.where(before, high[active], middle[active])
        return low

    def kth(self, k: int) -> float:
        """k-е по возрастанию значение, счёт с нуля."""
        if self.all is not None:
            return float(self.all[k])
        start, stop = self.start.copy(), self.stop.copy()
        while (left := int((stop - start).sum())) > _MAX_LISTED:
            live = np.flatnonzero(stop > start)
            pivot = _weighted_median(self.rows(live, (start[live] + stop[live]) // 2), (stop - start)[live])
            less, upto = (self._count(pivot, start, stop, side) for side in ("left", "right"))
            below, through = int((less - start).sum()), int((upto - start).sum())
            if below <= k < through:
                return float(pivot)
            if k < below:
                stop = less
            else:
                start, k = upto, k - through
            assert int((stop - start).sum()) < left  # опорное значение всегда отпадает
        return float(np.partition(self._list(start, stop), k)[k])


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(total, total[-1] / 2)])


def hl_two_sample(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict[str, float | str]:
    """Сдвиг a − b: оценка, ДИ, метод ДИ и (для точного) фактическое покрытие."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m, n = a.size, b.size
    high = np.sort(b)[::-1]  # разности a − b в строке не убывают
    diffs = _Values(lambda i, j: a[i] - high[j], np.zeros(m, dtype=int), np.full(m, n))
    out: dict[str, float | str] = {}
    pooled = np.concatenate([a, b])
    if np.unique(pooled).size == pooled.size and m * n <= _EXACT_MAX_PAIRS:
        k, cover = _exact_rank(mw_null_counts(m, n), alpha)
        out.update({"hl_ci_method": "exact", "hl_ci_coverage": cover})
    else:
        k = _normal_rank(m * n / 2, np.sqrt(m * n * (m + n + 1) / 12), alpha)
        out.update({"hl_ci_method": "normal", "hl_ci_coverage": 1 - alpha})
    shift, lower, upper = _summary(diffs, k)
    return {"hl_shift": shift, **out, "hl_ci_lower": lower, "hl_ci_upper": upper}


def hl_one_sample(d: np.ndarray, alpha: float = 0.05) -> dict[str, float | str]:
    """Центр симметрии разностей: медиана средних Уолша, ДИ по T⁺.

    Используются все разности (и нулевые) — так определена оценка; тест Уилкоксона
    нули отбрасывает.
    """
    d = np.asarray(d, float)
    n = d.size
    up = np.sort(d)
    walsh = _Values(lambda i, j: (up[i] + up[j]) / 2, np.arange(n), np.full(n, n))  # средние Уолша, i ≤ j
    out: dict[str, float | str] = {}
    absd = np.abs(d)
    if np.unique(absd).size == n and np.all(absd > 0) and n <= _EXACT_MAX_N:
        k, cover = _exact_rank(signrank_null_counts(n), alpha)
        out.update({"hl_ci_method": "exact", "hl_ci_coverage": cover})
    else:
        mean = n * (n + 1) / 4
        k = _normal_rank(mean, np.sqrt(n * (n + 1) * (2 * n + 1) / 24), alpha)
        out.update({"hl_ci_method": "normal", "hl_ci_coverage": 1 - alpha})
    shift, lower, upper = _summary(walsh, k)
    return {"hl_shift": shift, **out, "hl_ci_lower": lower, "hl_ci_upper": upper}
