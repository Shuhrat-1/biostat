"""Правила-распознаватели карты (decision-tree-spec v2, раздел 5).

Каждая функция — одна строка реестра: смотрит на данные и роли колонок,
возвращает :class:`Signal` (сработало) или None. Структурные правила
реализованы здесь; расчётные (нормальность, Бартлетт, неадекватность,
сверхдисперсия) — в ``recognizers_computed``.

Пороги с пометкой [BioStat] — эвристики, в книге их нет.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import stats

from core.numtext import plain_number
from core.validation import column_names as names
from core.validation.recognize import (
    HINT, STRONG, STRUCTURAL, Context, Signal, declare, rule,
)

# --- Помощники ----------------------------------------------------------------


def _valid(arr: np.ndarray) -> np.ndarray:
    return arr[~np.isnan(arr)]


def _is_int(arr: np.ndarray) -> bool:
    v = _valid(arr)
    return v.size > 0 and bool(np.all(v == np.round(v)))


def _count_like(v: np.ndarray) -> bool:
    """Похоже на счёты: целые ≥ 0, не только 0/1, есть малые значения.

    Условие «минимум ≤ 10» [BioStat] отсекает целочисленные измерения
    вроде урожая в граммах (333–708): у счётов почти всегда есть малые.
    """
    return (_is_int(v) and v.min() >= 0 and v.min() <= 10
            and not set(np.unique(v)) <= {0.0, 1.0})


def _score_like(v: np.ndarray) -> bool:
    """Немного целых значений в узком диапазоне — похоже на баллы [BioStat]."""
    return _is_int(v) and 2 < np.unique(v).size <= 10 and np.ptp(v) <= 10


def _pairs(xs: list[str], ys: list[str]) -> Counter:
    """Число строк в каждой паре меток (x, y); пустые метки пропускаются."""
    return Counter((x, y) for x, y in zip(xs, ys) if x and y)


def _cells(ctx: Context, a: str, b: str) -> Counter:
    """Число строк в каждой паре уровней колонок (a, b)."""
    return _pairs(ctx.labels(a), ctx.labels(b))


def _treatment_columns(ctx: Context) -> list[str]:
    """Колонки факторов вариантов: основной, второй, третий, член группы (без повторов).

    Во вложенной структуре вариант — пара группа/член [кн. стр. 173]: без колонки
    члена разное число членов у групп выглядело неравной повторностью (B1.7).
    """
    names = [ctx.factor, ctx.role("factor_b"), ctx.role("factor_c"), ctx.role("member")]
    return [n for i, n in enumerate(names) if n and n not in names[:i]]


def _treatment_labels(ctx: Context) -> list[str]:
    """Метка варианта по строкам: комбинация уровней всех факторов («a1|b2»).

    Вариант в факторном опыте — комбинация уровней, а не уровень одного
    фактора [кн. гл. 8]; пустая метка любого фактора — пропуск ("").
    """
    def build() -> list[str]:
        cols = [ctx.labels(c) for c in _treatment_columns(ctx)]
        return ["|".join(row) if all(row) else "" for row in zip(*cols)]

    return ctx.memo("treatment_labels", build)


def _levels(ctx: Context, column: str) -> list[str]:
    return sorted({v for v in ctx.labels(column) if v})


def _response_values(ctx: Context) -> np.ndarray | None:
    col = ctx.response
    if col is None or col not in ctx.columns_of("numeric"):
        return None
    v = _valid(ctx.numbers(col))
    return v if v.size >= 2 else None


# --- R2. Тип отклика ----------------------------------------------------------

def _label_set(ctx: Context, col: str) -> set[str]:
    """Разные непустые метки колонки."""
    return {x for x in ctx.labels(col) if x}


def _binary_labels(ctx: Context) -> list[str] | None:
    """Две метки отклика по алфавиту («да», «нет»), если отклик — колонка меток ровно с двумя."""
    resp = ctx.response
    if resp is None or resp not in ctx.columns_of("categorical"):
        return None
    labels = sorted(_label_set(ctx, resp))
    return labels if len(labels) == 2 else None


def _same_two_labels(ctx: Context, a: str, b: str) -> bool:
    """В двух колонках один и тот же набор ровно из двух меток."""
    first = _label_set(ctx, a)
    return len(first) == 2 and first == _label_set(ctx, b)


def _pair_is_known(ctx: Context) -> bool:
    """Пара до/после назначена в форме или видна по именам колонок меток."""
    return _assigned_pair(ctx) is not None or _named_label_pair(ctx) is not None


def _rater_columns(ctx: Context) -> list[str]:
    """Колонки двух наблюдателей с общей шкалой: назначенные в форме или видные по именам."""
    assigned = [c for c in (ctx.role("rater_a"), ctx.role("rater_b")) if c]
    found = assigned if len(assigned) == 2 else [c for c in ctx.table.header if names.is_rater(c)]
    if len(found) != 2 or not _same_scale(ctx, *found):
        return []
    return found


def _same_scale(ctx: Context, a: str, b: str) -> bool:
    """Одни и те же 2–10 категорий: различается не больше трети — редкую мог не встретить один из двоих [BioStat]."""
    first, second = _label_set(ctx, a), _label_set(ctx, b)
    common, both = first & second, first | second
    return len(common) >= 2 and len(both) <= 10 and len(both - common) <= len(both) / 3


def _measure_columns(ctx: Context) -> list[str]:
    """Числовые колонки с именами наблюдателей или приборов («прибор 1», «lab A») либо две назначенные в форме."""
    numeric = set(ctx.columns_of("numeric"))
    assigned = [c for c in (ctx.role("rater_a"), ctx.role("rater_b")) if c in numeric]
    if len(assigned) == 2:
        return assigned
    found = [c for c in ctx.table.header if c in numeric and names.is_rater(c)]
    return found if len(found) >= 2 else []


@rule("M.1", "M", "agreement", STRONG, "предл.: Cohen 1960; Shrout & Fleiss 1979; Bland & Altman 1986; порог BioStat")
def raters(ctx: Context) -> Signal | None:
    """Наблюдатели или приборы оценили одни объекты: категории по одной шкале или числа."""
    found = _rater_columns(ctx)
    if not found:
        measures = _measure_columns(ctx)
        if not measures:
            return None
        if len(measures) == 2:
            return Signal("«{a}» и «{b}» — два способа измерить одно и то же: пределы согласия"
                          " Бланда–Альтмана; долю разброса от самих объектов даёт ICC.",
                          {"a": measures[0], "b": measures[1], "variant": "pair"})
        return Signal("Колонок с измерениями разных наблюдателей или приборов: {n} («{a}», «{b}»…):"
                      " согласие чисел измеряет ICC.",
                      {"n": len(measures), "a": measures[0], "b": measures[1], "variant": "numbers"})
    return Signal("Колонки «{a}» и «{b}» — два наблюдателя с одной шкалой: согласие измеряет каппа"
                  " Коэна.", {"a": found[0], "b": found[1], "variant": "categories"})


@rule("R2.1", "R2", "G1", STRONG, "кн. стр. 501")
def binary_response(ctx: Context) -> Signal | None:
    v = _response_values(ctx)
    if v is not None and set(np.unique(v)) <= {0.0, 1.0}:
        return Signal("Отклик принимает только 0 и 1: бинарные данные (доля из m = 1).")
    labels = _binary_labels(ctx)
    if labels:
        return Signal("Отклик — две метки («{a}», «{b}»): бинарные данные (доля из m = 1).",
                      {"a": labels[0], "b": labels[1], "variant": "labels"})
    return None


@rule("R2.2", "R2", "G2", HINT, "кн. стр. 102, 502; порог BioStat")
def count_response(ctx: Context) -> Signal | None:
    v = _response_values(ctx)
    if v is None or not _count_like(v):
        return None
    return Signal("Отклик — неотрицательные целые: похоже на счёты (GLM, Пуассон).")


def _successes_and_trials(ctx: Context, col: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Пары (успехи, m) по полным строкам, если колонка годится как число испытаний.

    Отклик и m — целые, отклик ≥ 0, m ≥ 1 и m ≥ отклика в каждой строке.
    """
    resp = ctx.response
    if resp is None or col == resp:
        return None
    v, m = ctx.numbers(resp), ctx.numbers(col)
    ok = ~np.isnan(v) & ~np.isnan(m)
    v, m = v[ok], m[ok]
    if v.size < 2 or not (_is_int(v) and _is_int(m)) or v.min() < 0:
        return None
    return (v, m) if np.all(m >= v) and np.all(m >= 1) else None


def _trials_column(ctx: Context) -> str | None:
    """Колонка числа испытаний m — только та, что назначена в слот ``trials``.

    Перебора колонок здесь нет: посторонняя целая колонка (год, номер делянки)
    тоже ≥ отклика в каждой строке. Догадка без слота — :func:`_trials_guess`.
    """
    col = ctx.role("trials")
    return col if col and _successes_and_trials(ctx, col) is not None else None


def _variable_columns(ctx: Context, keep_response: bool = False,
                      skip_index: bool = True) -> list[str]:
    """Числовые колонки, годные как переменные: не константа (год сбора, один на весь файл).

    ``skip_index`` — ещё и не номера подряд: для догадок о колонке без роли
    (ковариата B2.5), где номер делянки дал бы ложную подсказку. Подсчёт переменных
    (A1.1, A1.5) доверяет типу колонки: год или день по одному на строку — тоже
    номера подряд, но это переменная (тренд). Номер строки пользователь помечает
    типом «идентификатор»; заметка A1.6 напоминает об этом.
    """
    out = []
    for col in ctx.columns_of("numeric"):
        v = _valid(ctx.numbers(col))
        if col == ctx.response and not keep_response:
            continue
        if v.size >= 2 and np.ptp(v) > 0 and not (skip_index and _index_like(v)):
            out.append(col)
    return out


# Методы ветки G: только в их форме считаются сверхдисперсия и модель счётов.
_GLM_METHODS = frozenset({"glm_analysis", "glmm_analysis", "count_regression"})


def in_glm_branch(ctx: Context) -> bool:
    """Пользователь анализирует долю или счёт: форма метода GLM или его слоты.

    Целые измерения (время, баллы) похожи на счёты; пока человек сравнивает
    средние, сверхдисперсия пуассоновской модели ему ни о чём не говорит.
    """
    return ctx.method in _GLM_METHODS or ctx.role("count", "trials") is not None


def _index_like(m: np.ndarray) -> bool:
    """Все значения разные и идут подряд: номера делянок или строк, а не m."""
    return m.size > 2 and np.unique(m).size == m.size and np.ptp(m) == m.size - 1


def _trials_guess(ctx: Context) -> str | None:
    """Колонка, похожая на число испытаний, когда слот ``trials`` не задан [предл.].

    Кандидат — числовая колонка без роли, где m ≥ отклика везде и m > отклика
    хотя бы в одной строке; не год (все значения в 1900–2100), не номера
    подряд и не единицы (бинарные данные). Постоянное m допустимо: одинаковое
    число семян или особей на единицу — обычный случай.
    """
    if ctx.role("trials"):
        return None
    taken = set(ctx.roles.values())
    for col in ctx.columns_of("numeric"):
        pair = None if col in taken else _successes_and_trials(ctx, col)
        if pair is None:
            continue
        v, m = pair
        year = m.min() >= 1900 and m.max() <= 2100
        if np.any(m > v) and not year and not _index_like(m) and not np.all(m == 1):
            return col
    return None


@rule("R2.3", "R2", "G1", STRONG, "предл.")
def proportion_with_trials(ctx: Context) -> Signal | None:
    col = _trials_column(ctx)
    if col and not np.all(_valid(ctx.numbers(col)) == 1):
        return Signal("Колонка «{m}» ≥ отклика в каждой строке: отклик — число успехов из m.",
                      {"m": col})
    return None


@rule("R2.12", "R2", "G1", HINT, "предл.")
def possible_trials(ctx: Context) -> Signal | None:
    col = _trials_guess(ctx)
    if col is None:
        return None
    return Signal("Колонка «{m}» может быть числом испытаний m: укажите её в слоте"
                  " «Число испытаний m», если отклик — успехи из m.", {"m": col})


def _proportion_like(ctx: Context, v: np.ndarray) -> bool:
    """Доли 0–1 или проценты 0–100 по имени колонки."""
    in_unit = v.min() >= 0 and v.max() <= 1
    return in_unit or (names.is_percent(ctx.response or "") and v.min() >= 0 and v.max() <= 100)


@rule("R2.4", "R2", "proportion", HINT, "кн. стр. 120; предл.: Ferrari & Cribari-Neto 2004")
def proportion_scale(ctx: Context) -> Signal | None:
    v = _response_values(ctx)
    if v is None or _is_int(v) or not _proportion_like(ctx, v):
        return None
    if ctx.role("trials") or _trials_guess(ctx):
        return Signal("Значения похожи на доли из m испытаний: биномиальная GLM по числу "
                      "успехов k и m.", {"variant": "trials"})
    # Доля поражения, покрытия по глазомеру — нет m: бета-регрессия [предл.: Ferrari &
    # Cribari-Neto 2004; Smithson & Verkuilen 2006].
    return Signal("Значения похожи на доли или проценты без числа испытаний: бета-регрессия.",
                  {"variant": "beta"})


@rule("R2.5", "R2", "ordinal_or_contingency", STRONG, "кн. стр. 513")
def label_response(ctx: Context) -> Signal | None:
    """Метки вместо чисел. Две метки отклика — бинарный отклик (R2.1), не порядковая шкала.

    Две колонки меток с одним набором из двух значений — либо два признака одних
    объектов (таблица сопряжённости), либо одна метка дважды — до и после (тест
    Мак-Немара [предл.: McNemar 1947]); по данным их не отличить — только подсказка.
    """
    resp = ctx.response
    if resp and resp in ctx.columns_of("categorical"):
        if _binary_labels(ctx):
            return None
        if not [c for c in ctx.table.header if c not in (resp, ctx.role("count"))]:
            # Объяснять отклик нечем: порядковой регрессии нужны факторы или ковариаты.
            return Signal("Одна колонка меток: распределение по классам — χ² согласия с заданными"
                          " долями или таблица частот.", {"variant": "single"}, strength=HINT)
        return Signal("Отклик — метки, а не числа: порядковая регрессия или таблица частот.",
                      {"variant": "response"})
    labels = [c for c in ctx.columns_of("categorical") if not ctx.limit_cells(c)]  # «<0.05» — числа, а не метки
    if resp is None and _rater_columns(ctx):
        return None  # два наблюдателя: решает M.1
    if resp is None and not ctx.columns_of("numeric") and len(labels) >= 2:
        if len(labels) == 2 and _same_two_labels(ctx, *labels):
            if _pair_is_known(ctx):  # до/после назначены или видны по именам: решает B0.1
                return None
            return Signal("Две колонки с одними и теми же двумя метками: связь двух признаков —"
                          " таблица сопряжённости; одна метка дважды у тех же объектов (до и после) —"
                          " тест Мак-Немара; оценки двух наблюдателей — каппа Коэна.",
                          {"variant": "same_labels"}, strength=HINT)
        if len(labels) == 2 and _same_scale(ctx, *labels):
            return Signal("Две колонки с одними и теми же категориями: оценки двух наблюдателей — каппа"
                          " Коэна; два разных признака — таблица сопряжённости.",
                          {"variant": "same_scale"}, strength=HINT)
        return Signal("В файле только колонки меток: таблица сопряжённости или порядковые баллы.",
                      {"variant": "file"})
    return None


@rule("R2.6", "R2", "count_regression", HINT, "кн. стр. 126, 512; порог BioStat")
def many_zeros(ctx: Context) -> Signal | None:
    v = _response_values(ctx)
    if v is None or not _count_like(v):
        return None
    share = float(np.mean(v == 0))
    if share < _ZERO_SHARE or len(np.unique(v)) <= 2:
        return None
    if share >= _ZERO_SHARE_STRONG:
        return Signal("Нулей {share}%: счёты с избытком нулей — модель для избыточных"
                      " нулей, а не ANOVA и не трансформация.",
                      {"share": round(100 * share), "variant": "half"}, strength=STRONG)
    return Signal("Нулей {share}%: возможно избыточное число нулей.",
                  {"share": round(100 * share)})


_ZERO_SHARE = 0.3  # доля нулей, с которой R2.6 подсказывает [BioStat]
_ZERO_SHARE_STRONG = 0.5  # с которой указывает уверенно [BioStat; кн. стр. 126, 512]


@rule("R2.7", "R2", "pre_log", HINT, "кн. стр. 115; порог BioStat")
def right_skew(ctx: Context) -> Signal | None:
    v = _response_values(ctx)
    if v is None or v.size < 8 or v.min() <= 0:
        return None
    skew = float(stats.skew(v))
    if skew <= 1:
        return None
    if _count_like(v):
        return Signal("Все значения > 0, асимметрия {skew}: кандидат на log-преобразование.",
                      {"skew": round(skew, 2), "branch": transform_branch(ctx)})
    # Непрерывная положительная величина: вместо преобразования — гамма-GLM на исходной
    # шкале (средние без обратного преобразования) [предл.: McCullagh & Nelder 1989, гл. 8].
    return Signal("Все значения > 0, асимметрия {skew}: log-преобразование или гамма-GLM "
                  "(log-связь, средние на исходной шкале).",
                  {"skew": round(skew, 2), "branch": transform_branch(ctx),
                   "also": "G3.gamma", "variant": "gamma"})


def transform_branch(ctx: Context) -> str:
    """Узел «преобразовать отклик»: свой в ветке двух групп и трёх и более."""
    return "B4a.transform" if len(_group_sizes(ctx)) == 2 else "B4b.transform"


@rule("R2.8", "R2", "below_limit", HINT, "кн. стр. 274; предл.")
def detection_limit(ctx: Context) -> Signal | None:
    v = _response_values(ctx)
    if v is None or v.size < 10:
        return None
    low = v.min()
    if low == 0:  # нули — настоящие нули (Твиди) или предел обнаружения: правило R2.14
        return None
    share = float(np.mean(v == low))
    # Целые измерения совпадают и без предела обнаружения; два совпадения — случайность.
    if share >= 0.1 and np.sum(v == low) >= 3 and not _is_int(v):
        return Signal("{share}% значений равны минимуму {low}: возможен предел обнаружения.",
                      {"share": round(100 * share), "low": float(low)})
    return None


@rule("R2.17", "R2", "below_limit", STRONG, "предл.: Helsel 2012")
def cells_below_limit(ctx: Context) -> Signal | None:
    """Ячейки «<0.05» в отклике (отклик не назначен — в любой колонке) или назначенная колонка «ниже предела»."""
    if ctx.role("below"):
        return Signal("Колонка «{c}» отмечает значения ниже предела обнаружения: подстановка 0 или половины предела "
                      "смещает средние, нужен метод для цензурированных данных.", {"c": ctx.role("below"), "variant": "flag"})
    for col in [ctx.response] if ctx.response else ctx.table.header:
        if cells := ctx.limit_cells(col):
            return Signal("В колонке «{c}» есть значения ниже предела обнаружения ({x}, всего {n}): подстановка 0 или "
                          "половины предела смещает средние, нужен метод для цензурированных данных.",
                          {"c": col, "x": cells[0], "n": len(cells)})
    return None


def _event_guess(ctx: Context) -> str | None:
    """Колонка без роли, похожая на признак события: имя из словаря и не больше двух значений [предл.]."""
    taken = set(ctx.roles.values())
    return next((c for c in ctx.table.header if c not in taken and names.is_event(c)
                 and 1 <= len(_label_set(ctx, c)) <= 2), None)


@rule("R2.15", "R2", "kaplan_meier", STRONG, "предл.: Kaplan & Meier 1958")
def time_to_event(ctx: Context) -> Signal | None:
    """Время до события с цензурой: колонка события назначена (сильный) или видна по имени (подсказка)."""
    v = _response_values(ctx)
    if v is None or v.min() < 0:
        return None
    assigned = ctx.role("event")
    col = assigned or _event_guess(ctx)
    if col is None or len(_label_set(ctx, col)) > 2:
        return None
    return Signal("Отклик — время, «{e}» отмечает, случилось ли событие: методы для времени до события учитывают "
                  "наблюдения без события (цензуру), а средние и ANOVA — нет.", {"e": col},
                  strength=STRONG if assigned else HINT)


_COVARIATE_VALUES = 5  # разных чисел в колонке не меньше — переменная для регрессии Кокса, а не код [BioStat]


@rule("R2.16", "R2", "cox_regression", HINT, "предл.: Cox 1972")
def time_with_covariates(ctx: Context) -> Signal | None:
    """Время до события и свободные числовые колонки: их влияние оценивает регрессия Кокса."""
    if not ctx.role("event") or ctx.response is None:
        return None
    taken = set(ctx.roles.values())
    free = [c for c in ctx.columns_of("numeric") if c not in taken and not names.is_index(c) and not names.is_block(c)
            and len(np.unique(_valid(ctx.numbers(c)))) >= _COVARIATE_VALUES]
    if not free:
        return None
    listed = ", ".join(free[:3]) + (", …" if len(free) > 3 else "")
    return Signal("Есть числовые колонки без роли ({c}): вместе с группой их влияние на время до события оценит регрессия "
                  "Кокса.", {"c": listed})


_TWEEDIE_ZEROS = 0.1  # доля точных нулей у непрерывного отклика для R2.14 [BioStat]


@rule("R2.14", "R2", "tweedie", HINT, "предл.: Dunn & Smyth 2005; Jørgensen 1997")
def continuous_with_zeros(ctx: Context) -> Signal | None:
    """Непрерывная величина ≥ 0 с долей точных нулей: Твиди (сложное пуассоново-гамма);
    если нули — значения ниже предела обнаружения, это цензурирование."""
    v = _response_values(ctx)
    if v is None or v.size < 10 or v.min() < 0:
        return None
    pos = v[v > 0]
    zeros = int(v.size - pos.size)
    if zeros < 3 or zeros / v.size < _TWEEDIE_ZEROS or pos.size < 5 or _is_int(pos):
        return None
    return Signal("Нулей {share}% при непрерывных положительных значениях: GLM Твиди (нули — "
                  "настоящие, например нет урожая или особей). Если нули — значения ниже "
                  "предела обнаружения, это цензурирование, а не Твиди.",
                  {"share": round(100 * zeros / v.size)})


_TAYLOR_RANGE = np.log10(1.5)  # средние ячеек различаются хотя бы в 1.5 раза [BioStat]


@rule("R2.13", "R2", "taylor", HINT, "Taylor 1961; кн. стр. 115; порог BioStat")
def taylor_power_law(ctx: Context) -> Signal | None:
    """Наклон lg s² по lg ȳ ячеек ≥ 1.5 (значим): дисперсия растёт как μ^b — гамма-GLM
    (b ≈ 2) или обратное гауссовское (b ≈ 3) вместо ANOVA на исходной шкале."""
    v = _response_values(ctx)
    if v is None or v.min() <= 0 or _count_like(v) or not ctx.factor or _proportion_like(ctx, v):
        return None  # у долей дисперсия μ(1 − μ) — не степенной закон
    cells: dict[str, list[float]] = {}
    for lab, x in zip(_treatment_labels(ctx), ctx.numbers(ctx.response)):
        if lab and not np.isnan(x):
            cells.setdefault(lab, []).append(float(x))
    stats_ = [(np.mean(c), np.var(c, ddof=1)) for c in cells.values() if len(c) >= 3]
    stats_ = [(m, s2) for m, s2 in stats_ if s2 > 0]
    if len(stats_) < 4:
        return None
    lx, ly = np.log10([m for m, _ in stats_]), np.log10([s2 for _, s2 in stats_])
    if np.ptp(lx) < _TAYLOR_RANGE:
        return None
    fit = stats.linregress(lx, ly)
    if fit.slope < 1.5 or fit.pvalue / 2 >= 0.05:
        return None
    b = round(float(fit.slope), 2)
    if b < 2.5:
        return Signal("Закон Тейлора: дисперсия ячеек растёт как среднее в степени {b} — "
                      "гамма-GLM (b ≈ 2: постоянный CV).", {"b": b, "variant": "gamma"})
    return Signal("Закон Тейлора: дисперсия ячеек растёт как среднее в степени {b} — обратное "
                  "гауссовское (b ≈ 3).", {"b": b, "variant": "invgauss"})


@rule("R2.9", "R2", "G1", STRONG, "кн. стр. 126")
def small_trials(ctx: Context) -> Signal | None:
    col = _trials_column(ctx)
    if col is None:
        return None
    m = _valid(ctx.numbers(col))
    if 1 < np.median(m) < 10:
        return Signal("Доли из малых выборок (медиана m = {m}): GLM, а не logit.",
                      {"m": float(np.median(m))})
    return None


@rule("R2.10", "R2", "pre_logit", HINT, "кн. стр. 502")
def large_trials(ctx: Context) -> Signal | None:
    col = _trials_column(ctx)
    if col is None:
        return None
    v, m = _successes_and_trials(ctx, col)
    p = v / m
    if m.min() > 20 and np.mean((p > 0.1) & (p < 0.9)) >= 0.9:
        return Signal("m > 20, доли не у краёв: допустим и logit с линейной моделью.",
                      {"branch": transform_branch(ctx)})
    return None


@rule("R2.11", "R2", "numeric_codes", HINT, "Witte стр. 406; порог BioStat")
def numeric_codes(ctx: Context) -> Signal | None:
    """Отклик — подряд идущие целые 0/1…k: возможно, коды классов (Witte, 21.4).

    Witte: смотреть на одно наблюдение — количество это или класс. Порог BioStat:
    3–10 кодов без пропусков в ряду и в среднем ≥ 5 строк на код (f_e ≥ 5, стр. 380).
    """
    v = _response_values(ctx)
    if v is None or not _is_int(v):
        return None
    codes = np.unique(v)
    lo, k = int(codes[0]), codes.size
    if not (3 <= k <= 10 and lo in (0, 1) and np.array_equal(codes, np.arange(lo, lo + k))):
        return None
    if v.size < 5 * k:
        return None
    return Signal("«{c}» — целые {lo}…{hi}: если это коды классов, а не количества или баллы,"
                  " — частоты и χ².", {"c": ctx.response, "lo": lo, "hi": lo + k - 1})


# --- B0. Связанность измерений -------------------------------------------------

@rule("B0.1", "B0", "paired", HINT, "предл.")
def before_after_names(ctx: Context) -> Signal | None:
    pair = _assigned_pair(ctx)
    if pair:  # пара назначена в форме: связанность известна
        first, second = pair
        return Signal("«{a}» и «{b}» назначены как два измерения одних объектов: парный"
                      " анализ.", {"a": first, "b": second, "variant": "assigned"},
                      strength=STRONG)
    nums = ctx.columns_of("numeric")
    before = [c for c in nums if names.is_before(c)]
    after = [c for c in nums if names.is_after(c) and c not in before]
    if before and after:
        return Signal("Колонки «{a}» и «{b}» похожи на измерения до/после.",
                      {"a": before[0], "b": after[0]})
    labels = _named_label_pair(ctx)
    if labels:
        return Signal("Колонки меток «{a}» и «{b}» похожи на исход до/после у одних объектов:"
                      " тест Мак-Немара.", {"a": labels[0], "b": labels[1], "variant": "labels"})
    return None


def _assigned_pair(ctx: Context) -> tuple[str, str] | None:
    """Пара, назначенная в форме: «до / после» (парные тесты) или два измерения Мак-Немара."""
    for a, b in (("before", "after"), ("first", "second")):
        if ctx.role(a) and ctx.role(b):
            return ctx.role(a), ctx.role(b)
    return None


def _named_label_pair(ctx: Context) -> tuple[str, str] | None:
    """Колонки меток с именами до/после и одним набором из двух меток (исход Мак-Немара)."""
    cats = ctx.columns_of("categorical")
    before = next((c for c in cats if names.is_before(c)), None)
    after = next((c for c in cats if names.is_after(c) and c != before), None)
    if before and after and _same_two_labels(ctx, before, after):
        return before, after
    return None


@rule("B0.2", "B0", "paired", HINT, "предл.; порог BioStat")
def correlated_twins(ctx: Context) -> Signal | None:
    nums = ctx.columns_of("numeric")
    if len(nums) < 2 or len(nums) > 12 or _measure_columns(ctx):  # приборы и наблюдатели: решает M.1
        return None
    for a, b in combinations(nums, 2):
        x, y = ctx.numbers(a), ctx.numbers(b)
        ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() < 5 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
            continue
        ratio = np.mean(y[ok]) / np.mean(x[ok]) if np.mean(x[ok]) else 0
        if 0.5 < ratio < 2 and np.corrcoef(x[ok], y[ok])[0, 1] > 0.7:
            return Signal("«{a}» и «{b}» в одной шкале и сильно связаны: возможно, это"
                          " повторные измерения одних объектов.", {"a": a, "b": b})
    return None


@rule("B0.3", "B0", "mixed_model", HINT, "кн. стр. 100")
def repeated_over_time(ctx: Context) -> Signal | None:
    time_cols = [c for c in ctx.table.header if names.is_time(c)]
    ids = [p.name for p in ctx.table.profiles
           if p.detected_type.value in ("categorical", "id") and p.n_unique < p.n_total
           and p.name not in time_cols]
    for t in time_cols:
        hit = next((o for o in ids if _measured_repeatedly(ctx, o, t)), None)
        if hit and _binary_repeats(ctx, hit, t) >= 3:
            return Signal("Ответ «да/нет» у одних и тех же объектов «{o}» в разное время («{t}»): Q Кокрена,"
                          " а с другими факторами — GLMM.", {"t": t, "o": hit, "branch": "B0.cochran", "also": "G1.glmm", "variant": "binary"})
        if hit:
            return Signal("Колонка времени «{t}» и повторяющиеся объекты «{o}»: повторные"
                          " измерения, наблюдения коррелированы.", {"t": t, "o": hit})
    return None


def _measured_repeatedly(ctx: Context, obj: str, time: str) -> bool:
    """Объект измерен в несколько моментов, в каждый — не более раза [BioStat].

    Фактор вариантов с повторностями встречается в один момент много раз, а
    при одном значении времени (год сбора) повторных измерений нет вовсе.
    """
    cells = _cells(ctx, obj, time)
    if not cells or set(cells.values()) != {1}:
        return False
    times = Counter(o for o, _ in cells)
    return min(times.values()) >= 2


def _binary_repeats(ctx: Context, subject: str, condition: str) -> int:
    """Число условий, если отклик — два уровня («да/нет», 0/1) и строк на объект в условии не больше одной; иначе 0."""
    v = _response_values(ctx)
    if not _binary_labels(ctx) and (v is None or not set(np.unique(v)) <= {0.0, 1.0}):
        return 0
    cells = Counter((s, c) for s, c in zip(ctx.labels(subject), ctx.labels(condition)) if s and c)
    return len({c for _, c in cells}) if cells and max(cells.values()) == 1 else 0


@rule("B0.5", "B0", "rm_anova", STRONG, "Witte гл. 17, стр. 405; кн. стр. 100")
def repeated_conditions(ctx: Context) -> Signal | None:
    """Субъекты, измеренные в нескольких условиях (роли формы повторных измерений).

    Каждый субъект ровно раз в каждом условии — ANOVA повторных измерений
    (Witte, гл. 17); баллы — ранговый аналог, тест Фридмана (Witte, Fig. 21.1);
    при пропусках и повторах полной таблицы нет — смешанная модель [кн. стр. 100].
    """
    subject, condition = ctx.role("subject"), ctx.role("condition")
    if not (subject and condition):
        return None
    if (k := _binary_repeats(ctx, subject, condition)) >= 3:
        return Signal("Ответ «да/нет» у одних и тех же объектов «{s}» в {k} {k|условии|условиях|условиях}"
                      " «{c}»: Q Кокрена.", {"s": subject, "c": condition, "k": k, "method": "cochran_q", "variant": "binary"})
    v = _response_values(ctx)
    if v is None:
        return None
    cells = Counter((s, c) for s, c, x in zip(ctx.labels(subject), ctx.labels(condition), v)
                    if s and c and not np.isnan(x))
    n, k = len({s for s, _ in cells}), len({c for _, c in cells})
    if n < 2 or k < 2:
        return None
    params = {"s": subject, "c": condition, "n": n, "k": k}
    if len(cells) < n * k or set(cells.values()) != {1}:
        return Signal("Не каждый объект «{s}» измерен ровно раз в каждом условии «{c}»:"
                      " ANOVA повторных измерений неприменим — смешанная модель.",
                      {**params, "method": "mixed_model", "variant": "incomplete"},
                      strength=HINT)
    if _score_like(_valid(v)):
        return Signal("Каждый объект «{s}» измерен в каждом из {k}"
                      " {k|условия|условий|условий} «{c}», отклик — немного целых значений"
                      " (баллы?): тест Фридмана.",
                      {**params, "method": "friedman", "variant": "scores"}, strength=HINT)
    return Signal("Каждый из {n} {n|объекта|объектов|объектов} «{s}» измерен ровно раз в"
                  " каждом из {k} {k|условия|условий|условий} «{c}»: ANOVA повторных"
                  " измерений.", params)


# --- B1. Структура единиц ------------------------------------------------------

@rule("B0.4", "B0", "wilcoxon", HINT, "Witte стр. 405; порог BioStat")
def paired_scores(ctx: Context) -> Signal | None:
    """Пары «до/после» в баллах → T Уилкоксона (Witte, Fig. 21.1)."""
    a, b = ctx.role("before"), ctx.role("after")
    if not (a and b):
        return None
    x, y = _valid(ctx.numbers(a)), _valid(ctx.numbers(b))
    if x.size < 2 or y.size < 2 or not (_score_like(x) and _score_like(y)):
        return None
    return Signal("«{a}» и «{b}» — немного целых значений (баллы?): для пар — знаково-"
                  "ранговый тест Уилкоксона.", {"a": a, "b": b})


@rule("B1.1", "B1", "blocks", HINT, "предл.")
def block_name(ctx: Context) -> Signal | None:
    if ctx.role("block"):
        return None
    found = unassigned_units(ctx)  # раскладка говорит больше, чем имя
    seen = set(found.params.values()) if found else set()
    named = [c for c in ctx.table.header if names.is_block(c) and c not in seen]
    if named:
        # n — сколько колонок похожи на блоки: форма подставляет блок, только если одна (05-10).
        return Signal("Колонка «{c}» похожа на блоки / повторности.", {"c": named[0], "n": len(named)})
    return None


@dataclass(frozen=True)
class Layout:
    """Раскладка вариантов по блокам: строки в ячейках, списки уровней."""

    cells: Counter  # (вариант, блок) -> число строк
    treatments: list[str]
    blocks: list[str]
    n_factors: int

    @property
    def complete(self) -> bool:
        return len(self.cells) == len(self.treatments) * len(self.blocks)


def _layout(ctx: Context) -> Layout | None:
    """Ячейки «вариант × блок», где вариант — комбинация всех факторов."""
    blk = ctx.role("block")
    if not (ctx.factor and blk):
        return None
    cells = _pairs(_treatment_labels(ctx), ctx.labels(blk))
    return Layout(cells, sorted({t for t, _ in cells}), sorted({b for _, b in cells}),
                  len(_treatment_columns(ctx)))


@rule("B1.2", "B1", "rcbd_anova", STRONG, "кн. стр. 58")
def rcbd_layout(ctx: Context) -> Signal | None:
    lay = _layout(ctx)
    if lay is None or not lay.complete or set(lay.cells.values()) != {1}:
        return None
    t, b = len(lay.treatments), len(lay.blocks)
    if lay.n_factors == 1:
        return Signal("Каждый вариант ровно раз в каждом блоке ({t} × {b}): RCBD.",
                      {"t": t, "b": b})
    if split_plot_layout(ctx) is not None:  # блоки те же, но рандомизация в два этапа
        return None
    if ctx.role("member"):  # вложенные варианты в полных блоках ведёт B2.3, не факторный анализ
        return None
    return Signal("Каждая комбинация факторов ровно раз в каждом блоке ({t} × {b}):"
                  " факторный опыт в полных блоках.",
                  {"t": t, "b": b, "method": "factorial_anova", "variant": "factorial"})


def block_design(ctx: Context) -> str | None:
    """Блоки и проверки допущений (B4): куда вести, если колонке дана роль «блок».

    "rcbd" — один фактор, каждый вариант ровно раз в каждом блоке: советы B4
    ведут к rcbd_anova (трансформация — её параметр) или к Фридману; "other" —
    блоки иной структуры: однофакторные советы B4 неприменимы, ведут сигналы B1;
    None — блоков нет [кн. стр. 58, 102, 129].
    """
    if not ctx.role("block"):
        return None
    sig = rcbd_layout(ctx)
    return "rcbd" if sig is not None and "method" not in sig.params else "other"


@rule("B1.3", "B1", "rcbd_subsampling_anova", STRONG, "кн. стр. 46, 145")
def subsamples(ctx: Context) -> Signal | None:
    lay = _layout(ctx)
    if lay is None:
        return None
    counts = set(lay.cells.values())
    if len(counts) == 1 and (k := counts.pop()) > 1:
        return Signal("В каждой ячейке блок × вариант {k} {k|строка|строки|строк}: субвыборки"
                      " (анализ на уровне делянок, не строк).", {"k": k})
    return None


@rule("B1.4", "B1", "bibd_anova", STRONG, "кн. стр. 232–234")
def bibd_layout(ctx: Context) -> Signal | None:
    lay = _layout(ctx)
    if lay is None:
        return None
    cells, trts = lay.cells, lay.treatments
    by_block: dict[str, set] = {}
    for (t, b) in cells:
        by_block.setdefault(b, set()).add(t)
    sizes = {len(s) for s in by_block.values()}
    if set(cells.values()) != {1} or len(sizes) != 1 or sizes.pop() >= len(trts):
        return None
    lam = {sum(1 for s in by_block.values() if {a, c} <= s) for a, c in combinations(trts, 2)}
    if len(lam) == 1 and (lam_val := lam.pop()) > 0:
        return Signal("Блок меньше числа вариантов, каждая пара вместе {lam} {lam|раз|раза|раз}:"
                      " BIBD.",
                      {"lam": lam_val})
    return None


@rule("B1.10", "B1", "alpha_lattice_anova", STRONG, "предл.: Patterson & Williams 1976")
def alpha_layout(ctx: Context) -> Signal | None:
    """Неполные блоки без баланса BIBD: каждый вариант не больше раза в блоке, блоки меньше числа
    вариантов, у каждого варианта ≥ 2 повторностей — решётка или альфа-план."""
    lay = _layout(ctx)
    if lay is None or lay.n_factors > 1 or set(lay.cells.values()) != {1} or bibd_layout(ctx):
        return None
    by_block: dict[str, set] = {}
    reps: Counter = Counter()
    for (t, b) in lay.cells:
        by_block.setdefault(b, set()).add(t)
        reps[t] += 1
    if max(len(s) for s in by_block.values()) >= len(lay.treatments) or min(reps.values()) < 2:
        return None
    return Signal("Блоки меньше числа вариантов, пары вариантов встречаются в блоках неодинаково:"
                  " решётка или альфа-план.")


@rule("B1.11", "B1", "augmented_rcbd", STRONG, "предл.: Federer 1956")
def augmented_layout(ctx: Context) -> Signal | None:
    """Стандарты во всех блоках, остальные варианты — на одной делянке: augmented RCBD.

    При двух блоках так же выглядит RCBD с пропавшими делянками: тогда новых должно быть больше,
    чем стандартов."""
    lay = _layout(ctx)
    if lay is None or lay.n_factors > 1 or len(lay.blocks) < 2:
        return None
    plots, seen = Counter(), Counter()
    for (t, _), n in lay.cells.items():
        plots[t] += n
        seen[t] += 1
    checks = {t for t in seen if seen[t] == len(lay.blocks)}
    new = {t for t in plots if plots[t] == 1}
    if len(checks) < 2 or len(new) < 2 or len(checks) + len(new) < len(seen):
        return None
    if len({n for (t, _), n in lay.cells.items() if t in checks}) > 1:
        return None
    if len(lay.blocks) < 3 and len(new) <= len(checks):
        return None
    return Signal("{c} {c|вариант|варианта|вариантов} в каждом блоке, ещё {n} — по одной делянке: стандарты и новые"
                  " сорта без повторностей (augmented RCBD).", {"c": len(checks), "n": len(new)})


@rule("B1.5", "B1", "latin_square_anova", STRONG, "кн. стр. 209")
def latin_layout(ctx: Context) -> Signal | None:
    trt, row, col = ctx.factor, ctx.role("row"), ctx.role("column")
    if not (trt and row and col):
        return None
    t = len(_levels(ctx, trt))
    ok = all(len(c) == t * t and set(c.values()) == {1}
             for c in (_cells(ctx, trt, row), _cells(ctx, trt, col)))
    if ok and len(_levels(ctx, row)) == len(_levels(ctx, col)) == t:
        return Signal("Каждый вариант ровно раз в каждом ряду и колонке: латинский квадрат.")
    return None


@rule("B1.6", "B1", "split_plot_anova", STRONG, "кн. стр. 220")
def split_plot_layout(ctx: Context) -> Signal | None:
    a, b = ctx.role("factor_a"), ctx.role("factor_b")
    unit = ctx.role("whole_plot", "unit")
    if not (a and b and unit):
        return None
    a_in_unit = {u: set() for u in _levels(ctx, unit)}
    b_in_unit = {u: set() for u in _levels(ctx, unit)}
    for u, x, y in zip(ctx.labels(unit), ctx.labels(a), ctx.labels(b)):
        if u:
            a_in_unit[u].add(x)
            b_in_unit[u].add(y)
    if all(len(s) == 1 for s in a_in_unit.values()) and all(
            len(s) > 1 for s in b_in_unit.values()):
        return Signal("«{a}» постоянен внутри «{u}», «{b}» меняется: split-plot.",
                      {"a": a, "b": b, "u": unit})
    return None


@rule("B1.7", "B1", "unbalanced", STRONG, "кн. стр. 258, 427")
def unequal_replication(ctx: Context) -> Signal | None:
    lay = _layout(ctx)
    if lay is None or augmented_layout(ctx):
        return None
    if len(set(lay.cells.values())) > 1 or (not lay.complete and not bibd_layout(ctx)
                                           and not alpha_layout(ctx)):
        return Signal("Повторность в ячейках блок × вариант неравная или есть пустые"
                      " ячейки: несбалансированный анализ или смешанная модель.")
    return None


# Роли, которыми пользователь уже описал единицы опыта: правила «без ролей» молчат.
_UNIT_SLOTS = ("block", "subject", "row", "column", "whole_plot", "unit", "stratum_1")


@dataclass(frozen=True)
class FreeColumn:
    """Колонка без роли и её раскладка относительно вариантов."""

    name: str
    cells: Counter  # (вариант, уровень колонки) -> число строк
    treatments: int
    levels: int

    @property
    def crossed(self) -> bool:
        return len(self.cells) == self.treatments * self.levels

    @property
    def once(self) -> bool:
        return set(self.cells.values()) == {1}

    def spread(self, axis: int) -> int:
        """Наименьшее число партнёров: axis 0 — колонок у варианта, 1 — вариантов у уровня."""
        partners: dict[str, set] = {}
        for cell in self.cells:
            partners.setdefault(cell[axis], set()).add(cell[1 - axis])
        return min(len(p) for p in partners.values())


def _free_columns(ctx: Context) -> list[FreeColumn]:
    """Колонки-метки без роли при заданных отклике и факторе [предл., аудит 01-05].

    Кандидат — категориальная колонка с повторами или числовая с немногими
    повторяющимися целыми (блоки часто записаны номерами 1, 2, 3).
    """
    def build() -> list[FreeColumn]:
        if _response_values(ctx) is None or not ctx.factor:
            return []
        taken = set(ctx.roles.values())
        labelled = [p.name for p in ctx.table.profiles
                    if p.detected_type.value in ("categorical", "id")
                    and 2 <= p.n_unique < p.n_total]
        coded = [c for c in ctx.columns_of("numeric") if _code_levels(ctx, c)]
        trts = _treatment_labels(ctx)
        out = []
        for col in (c for c in ctx.table.header if c in labelled or c in coded):
            cells = _pairs(trts, ctx.labels(col))
            if col not in taken and cells:
                out.append(FreeColumn(col, cells, len({t for t, _ in cells}),
                                      len({u for _, u in cells})))
        return out

    return ctx.memo("free_columns", build)


def _latin_pair(ctx: Context, units: list[FreeColumn]) -> tuple[str, str] | None:
    """Две колонки, каждая t × t с вариантами и друг с другом: ряды и колонки квадрата."""
    square = [u for u in units if u.crossed and u.levels == u.treatments]
    for a, b in combinations(square, 2):
        grid = _cells(ctx, a.name, b.name)
        if len(grid) == a.levels * b.levels and set(grid.values()) == {1}:
            return a.name, b.name
    return None


@rule("B1.8", "B1", "rcbd_anova", HINT, "кн. стр. 41, 69; предл.")
def unassigned_units(ctx: Context) -> Signal | None:
    """Колонка без роли, в каждом уровне которой вариант встречается не более раза.

    Так выглядят блоки и объекты с повторными измерениями; однофакторный
    анализ таких данных неверен при любых допущениях [кн. стр. 69].
    """
    if ctx.role(*_UNIT_SLOTS):
        return None
    units = [f for f in _free_columns(ctx)
             if f.once and f.spread(0) >= 2 and f.spread(1) >= 2]
    if not units:
        return None
    latin = _latin_pair(ctx, units)
    if latin:
        return Signal("Каждый вариант ровно раз в каждом уровне «{a}» и «{b}»: похоже на"
                      " латинский квадрат — укажите ряды и колонки.",
                      {"a": latin[0], "b": latin[1], "method": "latin_square_anova",
                       "variant": "latin"})
    unit = units[0]
    if unit.crossed:
        return Signal("Каждый вариант ровно раз в каждом уровне «{c}» ({t} × {b}): похоже на"
                      " блоки или повторные измерения одних объектов — анализ без этой"
                      " колонки тогда неверен.",
                      {"c": unit.name, "t": unit.treatments, "b": unit.levels})
    return Signal("В каждом уровне «{c}» — часть вариантов, каждый не более раза: похоже на"
                  " неполные блоки — анализ без этой колонки тогда неверен.",
                  {"c": unit.name, "branch": "B1", "variant": "incomplete"})


def _discrete_response(ctx: Context) -> bool:
    """Отклик — доля или счёт: форма ветки GLM, 0/1 или неотрицательные целые."""
    return (in_glm_branch(ctx) or binary_response(ctx) is not None
            or count_response(ctx) is not None)


_MIN_RANDOM_LEVELS = 5  # меньше — компонента дисперсии оценивается плохо [BioStat]


@rule("B1.9", "B1", "mixed_model", STRONG, "кн. стр. 427–428; порог BioStat")
def random_grouping_continuous(ctx: Context) -> Signal | None:
    """Случайная группировка при непрерывном отклике — смешанная модель.

    GLMM — для долей и счётов (правило G.4); для измерений книга ведёт к
    линейной смешанной модели [кн. стр. 427–428].
    """
    stratum = ctx.role("stratum_1")
    if stratum is None or _response_values(ctx) is None or _discrete_response(ctx):
        return None
    if alpha_layout(ctx):  # повторность решётки: блоки и так случайные в REML метода (B1.10)
        return None
    k = len(_levels(ctx, stratum))
    if k >= _MIN_RANDOM_LEVELS:
        return Signal("«{c}» — случайная группировка ({k} {k|уровень|уровня|уровней}),"
                      " отклик непрерывный: смешанная модель.", {"c": stratum, "k": k})
    return Signal("«{c}» — случайная группировка, но {k|уровень|уровня|уровней} всего {k}:"
                  " смешанная модель оценит разброс между ними ненадёжно — возможно,"
                  " лучше фиксированный блок.",
                  {"c": stratum, "k": k, "variant": "few"}, strength=HINT)


# --- B2. Структура вариантов ---------------------------------------------------

def _crossed(ctx: Context) -> tuple[Counter, int] | None:
    a, b = ctx.role("factor_a"), ctx.role("factor_b")
    if not (a and b):
        return None
    full = len(_levels(ctx, a)) * len(_levels(ctx, b))
    return _cells(ctx, a, b), full


@rule("B2.1", "B2", "factorial_anova", STRONG, "кн. стр. 172")
def full_factorial(ctx: Context) -> Signal | None:
    crossed = _crossed(ctx) if _response_values(ctx) is not None else None
    if not (crossed and len(crossed[0]) == crossed[1] and len(set(crossed[0].values())) == 1):
        return None
    if set(crossed[0].values()) == {1}:  # нет повторностей — у факторного ANOVA нет остатка
        return Signal("Все комбинации факторов, но по одному значению: у факторного анализа"
                      " нет остатка. Второй фактор — блоки: ANOVA с блоками; сорта в"
                      " нескольких средах: GGE-биплот или AMMI.",
                      {"branch": "B1", "variant": "single"}, strength=HINT)
    return Signal("Все комбинации факторов с равной повторностью: факторный анализ.")


@rule("B2.2", "B2", "unbalanced_anova", STRONG, "кн. стр. 258")
def unbalanced_factorial(ctx: Context) -> Signal | None:
    # Без числового отклика это таблица частот: неравные ячейки — сами данные.
    crossed = _crossed(ctx) if _response_values(ctx) is not None else None
    if crossed and (len(crossed[0]) < crossed[1] or len(set(crossed[0].values())) > 1):
        missing = crossed[1] - len(crossed[0])
        return Signal("Комбинации факторов неполные (пустых: {missing}) или повторность"
                      " неравная: несбалансированный факторный анализ.", {"missing": missing})
    return None


@rule("B2.3", "B2", "nested_anova", STRONG, "кн. стр. 173")
def nested_members(ctx: Context) -> Signal | None:
    group = ctx.role("group", "factor_a")
    member = ctx.role("member", "factor_b")
    if not (group and member) or group == member:
        return None
    parents: dict[str, set] = {}
    for g, m in _cells(ctx, group, member):
        parents.setdefault(m, set()).add(g)
    if len(parents) > 1 and all(len(p) == 1 for p in parents.values()):
        return Signal("Каждый уровень «{m}» встречается только в одной группе «{g}»:"
                      " вложенная структура.", {"m": member, "g": group})
    return None


@rule("B2.4", "B2", "control_present", HINT, "кн. стр. 179; предл.")
def control_level(ctx: Context) -> Signal | None:
    for col in filter(None, (ctx.role(s) for s in ("group", "factor_a", "factor_b"))):
        hit = next((lv for lv in _levels(ctx, col) if names.is_control(lv)), None)
        if hit:
            return Signal("В «{c}» есть уровень «{lv}»: контроль.", {"c": col, "lv": hit})
    return None


@rule("B2.5", "B2", "ancova", HINT, "кн. стр. 409")
def covariate_candidate(ctx: Context) -> Signal | None:
    resp, trt = ctx.response, ctx.factor
    if not (resp and trt):
        return None
    if ctx.role("covariate"):  # назначена в форме: это уже не догадка
        return Signal("Сопутствующая переменная «{c}» назначена: ковариационный анализ.",
                      {"c": ctx.role("covariate"), "variant": "assigned"}, strength=STRONG)
    others = [c for c in _variable_columns(ctx)
              if c not in ctx.roles.values() and not names.is_block(c)]
    if others:
        return Signal("Есть ещё числовая колонка «{c}»: если это сопутствующая"
                      " переменная — ковариационный анализ.", {"c": others[0]})
    return None


@rule("B2.6", "B2", "factor_codes", HINT, "предл.: Witte стр. 406")
def numeric_factor_codes(ctx: Context) -> Signal | None:
    """Числовая колонка с немногими повторяющимися целыми — возможно, номера вариантов.

    Пока тип колонки «числовая», методы для групп файлу не предлагаются.
    Срабатывает, только если фактор ещё не назначен.
    """
    if ctx.factor:
        return None
    for col in ctx.columns_of("numeric"):
        k = None if col in ctx.roles.values() else _code_levels(ctx, col)
        if k:
            return Signal("В числовой колонке «{c}» всего {k}"
                          " {k|разное значение|разных значения|разных значений}, каждое"
                          " повторяется: если это номера вариантов, смените её тип на"
                          " «категория» — станут доступны методы сравнения групп.",
                          {"c": col, "k": k})
    return None


def _code_levels(ctx: Context, col: str) -> int | None:
    """Число уровней числовой колонки, похожей на коды: немного целых, каждое с повтором."""
    v = _valid(ctx.numbers(col))
    if v.size < 6 or not _is_int(v):
        return None
    levels, counts = np.unique(v, return_counts=True)
    ok = 2 <= levels.size <= _MAX_CODE_LEVELS and counts.min() >= 2
    return int(levels.size) if ok else None


@rule("B2.7", "B2", "factorial_anova", HINT, "кн. стр. 151; предл.")
def unassigned_factor(ctx: Context) -> Signal | None:
    """Колонка без роли, полностью скрещённая с вариантами при равных повторностях."""
    if ctx.role("factor_b", "member"):
        return None
    for f in _free_columns(ctx):
        k = next(iter(f.cells.values()))
        if f.crossed and k >= 2 and set(f.cells.values()) == {k} and not names.is_block(f.name):
            return Signal("«{c}» полностью скрещена с «{f}» (в каждой комбинации {k}"
                          " {k|строка|строки|строк}): если это второй фактор — факторный"
                          " анализ.", {"c": f.name, "f": ctx.factor, "k": k})
    return None


def free_factors(table: Any, roles: dict[str, str]) -> list[str]:
    """Колонки без роли, скрещённые с вариантами хотя бы по две строки в ячейке, кроме блоков (как B2.7)."""
    ctx = Context(table, {k: v for k, v in roles.items() if v})
    return [f.name for f in _free_columns(ctx)
            if f.crossed and min(f.cells.values()) >= 2 and not names.is_block(f.name)]


@rule("B2.8", "B2", "nested_anova", HINT, "кн. стр. 46, 173; предл.")
def unassigned_nesting(ctx: Context) -> Signal | None:
    """Колонка без роли вложена в фактор или фактор вложен в неё.

    Строки внутри вложенной единицы (листья растения, растения делянки) —
    не независимые повторности варианта [кн. стр. 46]: единица выборки —
    случайный фактор смешанной модели, а при заданном блоке с несколькими
    строками в ячейке — анализ с субвыборками [кн. стр. 145]. `nested_anova`
    здесь неверен: он считает строки независимыми (аудит 02-03). Фактор,
    вложенный в колонку (изоляты внутри видов), — вложенные варианты.
    """
    if ctx.role("member", "factor_b") or ctx.role(*(s for s in _UNIT_SLOTS if s != "block")):
        return None
    for f in _free_columns(ctx):
        rows: Counter = Counter()
        for (_, unit), n in f.cells.items():
            rows[unit] += n
        if f.levels > f.treatments and len(f.cells) == f.levels and min(rows.values()) >= 2:
            return Signal("Каждый уровень «{c}» относится только к одному варианту «{f}», и в"
                          " нём несколько строк: строки внутри «{c}» — не независимые"
                          " повторности (вложенная структура).",
                          {"c": f.name, "f": ctx.factor, "method": _subsample_method(ctx)})
        if 2 <= f.levels < f.treatments and len(f.cells) == f.treatments:
            return Signal("Каждый уровень «{f}» относится только к одному уровню «{c}»:"
                          " «{f}» вложен в «{c}» — вложенный анализ.",
                          {"c": f.name, "f": ctx.factor, "variant": "outer"})
    return None


def _subsample_method(ctx: Context) -> str:
    """Метод для строк внутри единицы выборки: с блоками — субвыборки, иначе смешанная модель."""
    block = ctx.role("block")
    if block and max(_pairs(ctx.labels(block), _treatment_labels(ctx)).values()) > 1:
        return "rcbd_subsampling_anova"
    return "mixed_model"


_MAX_CODE_LEVELS = 10  # больше — скорее измерение, чем номера вариантов [BioStat]


# --- B3–B5. Уровни, допущения (структурная часть), сравнения ---------------------

@rule("B3.1", "B3", "levels", STRONG, "—")
def level_count(ctx: Context) -> Signal | None:
    if ctx.factor is None:
        return None
    t = len(_levels(ctx, ctx.factor))
    if t >= 2:
        return Signal("Уровней фактора: {t}.", {"t": t, "branch": "B4a" if t == 2 else "B4b"})
    if t == 1:  # сравнение невозможно: ведём в ветку «описать» [аудит 01-16]
        return Signal("У фактора «{c}» один уровень: сравнивать группы не с чем — опишите"
                      " выборку или сравните её среднее с известным значением.",
                      {"c": ctx.factor, "branch": "D", "variant": "single"}, strength=HINT)
    return None


def _group_sizes(ctx: Context) -> list[int]:
    resp, trt = ctx.response, ctx.factor
    if not (resp and trt):
        return []
    v = ctx.numbers(resp)
    labels = ctx.labels(trt)
    counts = Counter(lab for lab, x in zip(labels, v) if lab and not np.isnan(x))
    return list(counts.values())


def _treatment_sizes(ctx: Context) -> list[int]:
    """Число наблюдений отклика в каждой комбинации факторов."""
    resp = ctx.response
    if not (resp and ctx.factor):
        return []
    v = ctx.numbers(resp)
    counts = Counter(t for t, x in zip(_treatment_labels(ctx), v) if t and not np.isnan(x))
    return list(counts.values())


@rule("B4.7", "B4", "clt_note", HINT, "BioStat")
def large_groups(ctx: Context) -> Signal | None:
    sizes = _group_sizes(ctx)
    if sizes and min(sizes) > 30:
        return Signal("Во всех группах n > 30: при отклонении от нормальности параметрика"
                      " всё ещё вероятно допустима (эвристика ЦПТ, не правило книги).")
    return None


@rule("B4.8", "B4", "kruskal_wallis", HINT, "кн. стр. 127; Witte стр. 405; порог BioStat")
def score_response(ctx: Context) -> Signal | None:
    """Баллы → ранговый тест по числу групп (Witte, Fig. 21.1): 2 — U, 3+ — H."""
    v = _response_values(ctx)
    groups = len(_group_sizes(ctx))
    if v is None or groups < 2:  # U или H выбираются по числу групп; без групп выбирать не из чего
        return None
    if _score_like(v):
        blocks = block_design(ctx)
        if blocks == "other":
            return None
        if blocks == "rcbd":
            return Signal("Отклик — немного целых значений (баллы?), каждый вариант по разу в"
                          " каждом блоке: тест Фридмана (блок — «объект»).",
                          {"method": "friedman", "variant": "blocks"})
        method = "mann_whitney" if groups == 2 else "kruskal_wallis"
        return Signal("Отклик — немного целых значений (баллы?): ранговые методы или"
                      " порядковая регрессия.", {"method": method})
    return None


@rule("B5.1", "B5", "polynomial_contrasts", HINT, "кн. стр. 87, 190")
def numeric_levels(ctx: Context) -> Signal | None:
    trt = ctx.factor
    if trt is None:
        return None
    levels = _levels(ctx, trt)
    numeric = [x for x in map(plain_number, levels) if x is not None]
    if len(levels) >= 3 and len(numeric) == len(levels) and not _code_like(numeric):
        return Signal("Уровни «{c}» — числа (дозы?): тренд по дозе вместо попарных"
                      " сравнений.", {"c": trt})
    return None


def _code_like(values: list[float]) -> bool:
    """Номера 1 … k или 0 … k − 1 подряд: коды вариантов, а не дозы."""
    ordered = sorted(values)
    return ordered[0] in (0.0, 1.0) and all(b - a == 1 for a, b in zip(ordered, ordered[1:]))


@rule("B5.2", "B5", "dunnett", HINT, "кн. стр. 201")
def control_for_dunnett(ctx: Context) -> Signal | None:
    hit = control_level(ctx)
    if hit and len(_levels(ctx, hit.params["c"])) >= 3:  # при двух уровнях сравнение одно
        return Signal("Есть контроль «{lv}»: сравнения каждого варианта с контролем"
                      " (Даннет).", {"lv": hit.params["lv"]})
    return None


@rule("B5.3", "B5", "model_tables", HINT, "кн. стр. 205")
def structured_treatments(ctx: Context) -> Signal | None:
    if ctx.role("factor_b", "member"):
        return Signal("Варианты структурированы: сравнивать по таблицам средних модели,"
                      " а не все пары подряд.")
    return None


@rule("B5.4", "B5", "mean_comparisons", HINT, "кн. стр. 140–141, 195–205")
def comparisons_with_blocks(ctx: Context) -> Signal | None:
    """Шаг «После ANOVA» в опыте с блоками: сравнения — по модели «вариант + блок».

    Средние с LSD, Тьюки и Шеффе блоков не принимают (нет слота блока); средние, SED и
    LSD модели с блоками уже даёт rcbd_anova (кн. стр. 140–141), сравнения с
    поправкой — mean_comparisons с колонкой блока (гл. 8.8).
    """
    if not (ctx.role("block") and ctx.factor):
        return None
    return Signal("Опыт с блоками: сравнения — по модели с блоками: все пары (Тьюки),"
                  " против контроля (Даннет), запланированные пары, тренд или контрасты."
                  " Средние, SED и LSD уже есть в результате ANOVA с блоками; средние"
                  " с LSD, Тьюки и Шеффе блоков не учитывают.",
                  {"branch": "B5.mc_tukey"})


# --- A0. Корреляция ---------------------------------------------------------------

@rule("A0.1", "A0", "partial_correlation", HINT, "предл.: Fisher 1924; порог BioStat")
def common_cause(ctx: Context) -> Signal | None:
    """Связь x и y держится на третьей колонке: P простой r < 0.01, а частная вдвое слабее и P ≥ 0.05 [BioStat].

    Уровни x, заданные опытом (дозы с повторами), пропускаются: там третья колонка — следствие x.
    """
    from core.stats.partial import adjusted_r, dummies, r_test

    x, y = ctx.role("x"), ctx.role("y")
    numeric = ctx.columns_of("numeric")
    if x == y or x not in numeric or y not in numeric:
        return None
    xy = np.column_stack([ctx.numbers(x), ctx.numbers(y)])
    full = np.isfinite(xy).all(axis=1)
    if full.sum() < 10 or len(np.unique(xy[full, 0])) <= full.sum() / 2 or np.ptp(xy[full, 1]) == 0:
        return None
    found = []
    for name in _controls_guess(ctx, int(full.sum())):
        z = np.array(ctx.labels(name), dtype=object) if name not in numeric else np.asarray(ctx.numbers(name), dtype=float)
        ok = full & (z != "" if name not in numeric else np.isfinite(z))
        m, block = int(ok.sum()), (z[ok].astype(float)[:, None] if name in numeric else dummies(z[ok]))
        if m < 10 or not (simple := adjusted_r(*xy[ok].T, block[:, :0])) or not (part := adjusted_r(*xy[ok].T, block)):
            continue
        before, after = r_test(simple[0], m, 0, "pearson", 0.05), r_test(part[0], m, part[1], "pearson", 0.05)
        if (before["p"] or 0) < 0.01 and (after["p"] or 0) >= 0.05 and abs(after["r"]) < 0.5 * abs(before["r"]):
            found.append((abs(after["r"]), name, before["r"], after["r"]))
    if not found:
        return None
    _, name, r, p = min(found)
    return Signal("«{x}» и «{y}» связаны (r = {r}), но если учесть «{z}», связи почти нет (r = {p}): частная корреляция.",
                  {"x": x, "y": y, "z": name, "r": f"{r:.2f}", "p": f"{p:.2f}"})


@rule("A0.2", "A0", "kendall_correlation", HINT, "предл.: Mann 1945; Sen 1968; порог BioStat")
def trend_in_time(ctx: Context) -> Signal | None:
    """x — время, по одному значению y на срок, не меньше 8 сроков [BioStat]: Манн–Кендалл и Тейл–Сен.

    Похожие соседние ошибки (Дарбин–Уотсон < 1) — не сюда: P был бы занижен, это правило DIAG.2.
    """
    x, y = ctx.role("x"), ctx.role("y")
    numeric = ctx.columns_of("numeric")
    if x == y or x not in numeric or y not in numeric or not names.is_time(x):
        return None
    xy = np.column_stack([ctx.numbers(x), ctx.numbers(y)])
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 8 or len(np.unique(xy[:, 0])) < len(xy) or np.ptp(xy[:, 1]) == 0:
        return None
    t, v = xy[np.argsort(xy[:, 0])].T
    e = v - np.polyval(np.polyfit(t - t.mean(), v, 1), t - t.mean())
    if np.sum(np.diff(e) ** 2) < e @ e:
        return None
    return Signal("«{x}» — время, на каждый срок одно значение «{y}»: есть ли тренд, проверяет тест Манна–Кендалла (τ), а его скорость даёт наклон Тейла–Сена.",
                  {"x": x, "y": y})


def _controls_guess(ctx: Context, n: int) -> list[str]:
    """Колонки, которые могли бы создать связь x и y: числовые и группы, в среднем не меньше трёх строк на уровень."""
    taken = {ctx.role("x"), ctx.role("y")}
    groups = [c for c in ctx.columns_of("categorical") if c not in taken and 2 <= len(_label_set(ctx, c)) <= n / 3]
    return [c for c in _variable_columns(ctx, keep_response=True) if c not in taken] + groups


# --- A1–A2. Регрессия -----------------------------------------------------------

def _regression_asked(ctx: Context) -> bool:
    """Отклик регрессии (y) назначен: только тогда число x о чём-то говорит.

    Без y любой файл с тремя числовыми колонками «звал» к множественной регрессии
    и отбору, в том числе при сравнении групп (V8 по V1 на данных о вине).
    """
    return ctx.role("y") is not None


@rule("A1.1", "A1", "multiple_regression", HINT, "кн. гл. 14")
def several_numeric(ctx: Context) -> Signal | None:
    if not _regression_asked(ctx):
        return None
    n = len(_variable_columns(ctx, keep_response=True, skip_index=False))
    if n >= 3:
        return Signal("Числовых колонок {n}: возможна множественная регрессия.", {"n": n})
    return None


@rule("A1.2", "A1", "regression_with_groups", HINT, "кн. стр. 382")
def x_with_groups(ctx: Context) -> Signal | None:
    """Группа, назначенная в форме, — уверенно; найденная в файле — подсказка."""
    if not ctx.role("x"):
        return None
    if ctx.factor:
        return Signal("Есть колонка групп «{g}»: линии по группам.", {"g": ctx.factor},
                      strength=STRONG)
    free = [c for c in ctx.columns_of("categorical") if c not in ctx.roles.values()]
    if free:
        return Signal("Есть колонка групп «{g}»: линии по группам.", {"g": free[0]})
    return None


@rule("A1.3", "A1", "blocked_regression", HINT, "кн. стр. 406")
def x_with_blocks(ctx: Context) -> Signal | None:
    if not ctx.role("x"):
        return None
    target = {"branch": "A1.blocks"}  # прямая или кривая в блоках — решает форма связи
    if ctx.role("block"):  # блок назначен в форме: структура опыта известна
        return Signal("Есть блоки: регрессия внутри блоков.", target, strength=STRONG)
    if any(names.is_block(c) for c in ctx.table.header):
        return Signal("Есть блоки: регрессия внутри блоков.", target)
    return None


@rule("A1.5", "A1", "selection", STRONG, "кн. стр. 366")
def selection_size(ctx: Context) -> Signal | None:
    if not _regression_asked(ctx):
        return None
    k = len(_variable_columns(ctx, keep_response=True, skip_index=False)) - 1
    if k < 3:
        return None
    if k <= 12:
        return Signal("Кандидатов x: {k} — можно перебрать все подмножества.",
                      {"k": k, "method": "regression_subsets", "variant": "subsets"})
    return Signal("Кандидатов x: {k} — пошаговый отбор.",
                  {"k": k, "method": "stepwise_selection", "variant": "stepwise"})


@rule("A1.6", "A1", "index_column", HINT, "предл.")
def index_column(ctx: Context) -> Signal | None:
    """Числовая колонка — номера подряд и названа как номер: напомнить про тип.

    Колонку из подсчёта не убираем (тип задаёт пользователь), только подсказываем.
    """
    for col in ctx.columns_of("numeric"):
        v = _valid(ctx.numbers(col))
        if col not in ctx.roles.values() and names.is_index(col) and _index_like(v):
            return Signal("Колонка «{c}» — номера {lo}…{hi} подряд и названа как номер: если это"
                          " номер строки или делянки, смените её тип на «идентификатор».",
                          {"c": col, "lo": f"{v.min():g}", "hi": f"{v.max():g}"})
    return None


@rule("A2.1", "A2", "lack_of_fit", STRONG, "кн. стр. 308")
def repeated_x(ctx: Context) -> Signal | None:
    x = ctx.role("x")
    if x is None:
        return None
    v = _valid(ctx.numbers(x))
    levels, counts = np.unique(v, return_counts=True)
    if levels.size >= 3 and counts.max() > 1:
        return Signal("Значения x повторяются ({k} {k|уровень|уровня|уровней}): можно проверить"
                      " неадекватность прямой.", {"k": int(levels.size)})
    return None


# --- G. GLM ---------------------------------------------------------------------

@rule("G.2", "G", "count_regression", HINT, "кн. стр. 512; порог BioStat")
def overdispersed_counts(ctx: Context) -> Signal | None:
    v = _response_values(ctx)
    if not in_glm_branch(ctx) or v is None or v.size < 10 or not _count_like(v) or v.mean() == 0:
        return None
    ratio = float(v.var(ddof=1) / v.mean())
    if ratio > 2:
        return Signal("Дисперсия счётов в {r} {r|раз|раза|раз} больше среднего: возможна"
                      " отрицательная биномиальная модель.", {"r": round(ratio, 1)})
    return None


@rule("G.3", "G", "binary_note", STRONG, "кн. стр. 501")
def binary_trials(ctx: Context) -> Signal | None:
    if binary_response(ctx) is not None:
        return Signal("Бинарные данные: φ не оценивается; по возможности суммируйте по"
                      " единицам опыта.")
    return None


@rule("G.4", "G", "glmm_or_block", HINT, "предл.")
def random_grouping(ctx: Context) -> Signal | None:
    stratum = ctx.role("stratum_1")
    if stratum is None or not _discrete_response(ctx):  # измерения — правило B1.9
        return None
    k = len(_levels(ctx, stratum))
    if k >= _MIN_RANDOM_LEVELS:
        return Signal("У «{c}» {k} {k|уровень|уровня|уровней}: подходит как случайный фактор"
                      " (GLMM).",
                      {"c": stratum, "k": k, "variant": "glmm"})
    return Signal("У «{c}» всего {k} {k|уровень|уровня|уровней}: лучше как фиксированный блок"
                  " в GLM.",
                  {"c": stratum, "k": k, "variant": "block"})


# --- DIAG -----------------------------------------------------------------------

@rule("DIAG.3", "DIAG", "power_note", STRONG, "кн. стр. 521")
def residual_df(ctx: Context) -> Signal | None:
    sizes = _treatment_sizes(ctx)
    if not sizes:
        return None
    n, t = sum(sizes), len(sizes)
    df = n - t
    if (lay := _layout(ctx)) and rcbd_layout(ctx):
        df = (len(lay.treatments) - 1) * (len(lay.blocks) - 1)
    if 0 < df < 10:
        return Signal("Остаточных df {df} < 10: мощность сравнений мала.", {"df": df})
    return None


# --- Проверяемые самим методом ----------------------------------------------------

declare("A2.6", "A2", "extrapolation_note", STRONG, "кн. стр. 304, 459", cls=STRUCTURAL)

# Расчётные правила (этап 2 карты) — отдельным модулем; импорт в конце, потому
# что они пользуются помощниками этого модуля.
from core.validation import recognizers_computed  # noqa: E402, F401
from core.validation import recognizers_outcome  # noqa: E402, F401
