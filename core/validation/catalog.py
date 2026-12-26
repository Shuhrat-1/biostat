"""Каталог статистических методов — источник правды для витрины.

Описывает все методы ядра декларативно: к какой группе относятся, какие
колонки требуют, какие параметры принимают, при каком составе данных
применимы. Из этого фронтенд собирает форму выбора метода.

Разделение: сами вычисления живут в core/stats, а здесь — метаданные о
том, как метод показать и что ему нужно на вход.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from core.validation.types import ColumnProfile, ColumnType


@dataclass(frozen=True)
class Param:
    """Параметр метода, задаваемый пользователем в форме.

    ``from_summary`` — имя метрики сводки (mean, std, median...), которую
    можно подставить как значение параметра из любой числовой колонки.
    Пустая строка — только ручной ввод.
    """

    name: str
    label: str
    kind: str  # "number" | "select" | "float" | "text"
    default: Any
    options: list[str] = field(default_factory=list)
    min: float | None = None
    max: float | None = None
    from_summary: str = ""
    # Пример значения для текстового поля: подсказка в поле и кнопка «Подставить пример».
    example: str = ""

    def to_dict(self, lang: str = "ru") -> dict[str, Any]:
        from core.validation.catalog_i18n import LABELS_MISC, tr

        return {
            "name": self.name,
            "label": tr(LABELS_MISC, self.label, lang),
            "kind": self.kind,
            "default": self.default,
            "options": self.options,
            "min": self.min,
            "max": self.max,
            "from_summary": self.from_summary,
            "example": self.example,
        }


@dataclass(frozen=True)
class MethodSpec:
    """Полное описание метода для витрины."""

    method: str
    label: str
    group: str
    # Слоты колонок: имя слота -> тип колонки или кортеж допустимых типов
    # (блоки и делянки часто закодированы числами 1, 2, 3…).
    slots: dict[str, ColumnType | tuple[ColumnType, ...]]
    slot_labels: dict[str, str]
    params: list[Param] = field(default_factory=list)
    # Сколько групп нужно категориальной колонке: None — любое ≥2.
    n_groups: int | None = None
    description: str = ""
    # Необязательные слоты (третий фактор, блок): форма не требует их заполнения.
    optional_slots: tuple[str, ...] = ()

    def to_dict(
        self, profiles: list[ColumnProfile], lang: str = "ru"
    ) -> dict[str, Any]:
        """Сериализовать с подстановкой колонок и переводом строк."""
        from core.validation.catalog_i18n import (
            DESCRIPTIONS,
            GROUPS as GROUPS_TR,
            LABELS,
            LABELS_MISC,
            tr,
        )

        by_type = _columns_by_type(profiles)
        needs = {
            slot: _eligible(by_type, col_type) for slot, col_type in self.slots.items()
        }
        slot_labels = {
            slot: tr(LABELS_MISC, label, lang)
            for slot, label in self.slot_labels.items()
        }
        return {
            "method": self.method,
            "label": tr(LABELS, self.label, lang),
            "group": tr(GROUPS_TR, self.group, lang),
            "needs": needs,
            "slot_labels": slot_labels,
            "params": [p.to_dict(lang) for p in self.params],
            "n_groups": self.n_groups,
            "description": tr(DESCRIPTIONS, self.description, lang),
            "optional_slots": list(self.optional_slots),
        }


# Необязательные колонки расположения делянок: только для карты остатков на поле.
FIELD_SLOTS = ("field_row", "field_col")
_FIELD_LABELS = {"field_row": "Ряд поля", "field_col": "Колонка поля"}


FIELD_METHODS = ("rcbd_anova", "rcbd_subsampling_anova", "factorial_anova", "split_plot_anova",
                 "strip_plot_anova", "bibd_anova")


def _with_field(spec: "MethodSpec") -> "MethodSpec":
    """Тот же метод со слотами «Ряд поля / Колонка поля» (в расчёт не идут)."""
    if spec.method not in FIELD_METHODS:
        return spec
    return replace(spec, slots={**spec.slots, **{k: _FACTOR for k in FIELD_SLOTS}},
                   slot_labels={**spec.slot_labels, **_FIELD_LABELS},
                   optional_slots=(*spec.optional_slots, *FIELD_SLOTS))


# Трансформация отклика для факторных структур: по умолчанию без неё.
_TRANSFORM_NONE = Param(
    "transform_kind",
    "Трансформация",
    "select",
    "none",
    options=["none", "log10", "ln", "sqrt", "logit", "logit_pct"],
)

# Контрасты: «A + C vs B; A vs C» или «F1=0.5, F2=-0.5, …», через «;».
_CONTRASTS = Param("contrasts", "Контрасты (A + C vs B; A vs C)", "text", "")

# Группы витрины в порядке показа.
GROUPS = [
    "Описательная статистика",
    "Сравнение с эталоном",
    "Сравнение двух групп",
    "Сравнение нескольких групп",
    "Парные измерения",
    "Связь переменных",
    "Время до события",
    "Предел обнаружения",
    "Согласие измерений",
    "Проверка допущений",
    "Планирование опыта",
]

_NUM = ColumnType.NUMERIC
_CAT = ColumnType.CATEGORICAL
_TIME = (ColumnType.NUMERIC, ColumnType.DATE)  # порядок во времени: число или дата
# Структурный фактор (блок, делянка): категориальный или числовой код.
_FACTOR = (ColumnType.CATEGORICAL, ColumnType.NUMERIC)

_ALTERNATIVE = Param(
    name="alternative",
    label="Гипотеза",
    kind="select",
    default="two-sided",
    options=["two-sided", "less", "greater"],
)
_CI_LEVEL = Param(
    name="level",
    label="Уровень доверия",
    kind="float",
    default=0.95,
    min=0.5,
    max=0.999,
)
# Регрессия принимает параметр под именем ci_level, а не level.
_REG_CI_LEVEL = Param(
    name="ci_level",
    label="Уровень доверия",
    kind="float",
    default=0.95,
    min=0.5,
    max=0.999,
)

# Полный каталог методов.
CATALOG: list[MethodSpec] = [
    MethodSpec(
        method="describe_all",
        label="Сводная описательная статистика",
        group="Описательная статистика",
        slots={},
        slot_labels={},
        description="Все метрики по всем числовым колонкам в одной таблице.",
    ),
    MethodSpec(
        method="describe_by_group",
        label="Описательная статистика по группам",
        group="Описательная статистика",
        slots={"value": _NUM, "group": _FACTOR},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        description="n, среднее и медиана, SD, SE, квартили, IQR, размах, CV по каждой группе и в целом.",
    ),
    MethodSpec(
        method="chi2_goodness_of_fit",
        label="χ² согласия одной классификации",
        group="Описательная статистика",
        slots={"response": _FACTOR, "count": _NUM},
        slot_labels={
            "response": "Колонка категорий",
            "count": "Частота строки (если строки — уже сведённые классы; необязательно)",
        },
        params=[
            Param("proportions", "Доли H0: уровень=доля; … (пусто — все равны)", "text", ""),
            Param("alpha", "Уровень значимости α (ДИ долей)", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Согласуются ли частоты категорий с заданными долями (или равными): χ², G², φ²c, остатки.",
        optional_slots=("count",),
    ),
    MethodSpec(
        method="frequency_table",
        label="Таблица частот одной колонки",
        group="Описательная статистика",
        slots={"response": _FACTOR, "count": _NUM},
        slot_labels={
            "response": "Колонка (категории или числа)",
            "count": "Частота строки (если строки — уже сведённые классы; необязательно)",
        },
        params=[
            Param("kind", "Тип колонки", "select", "auto",
                  options=["auto", "categorical", "numeric"]),
            Param("level_order", "Порядок уровней от меньшего к большему (через ;)", "text", ""),
            Param("n_classes", "Желаемое число классов", "number", 10, min=2, max=50),
            Param("class_width", "Ширина класса (0 — по правилу размах/10)", "float", 0.0,
                  min=0.0, max=1e9),
            Param("unit", "Единица измерения (0 — по записи чисел)", "float", 0.0, min=0.0,
                  max=1e6),
            Param("alpha", "Уровень значимости α (ДИ долей)", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Частоты, доли с ДИ, накопленные проценты, мода и медианный класс; классы по правилам Witte.",
        optional_slots=("count",),
    ),
    MethodSpec(
        method="mean_ci",
        label="Доверительный интервал среднего",
        group="Описательная статистика",
        slots={"value": _NUM},
        slot_labels={"value": "Числовая колонка"},
        params=[_CI_LEVEL],
        description="Интервальная оценка среднего по t-распределению.",
    ),
    MethodSpec(
        method="normality_test",
        label="Проверка нормальности (Шапиро-Уилк)",
        group="Проверка допущений",
        slots={"value": _NUM},
        slot_labels={"value": "Числовая колонка"},
        description="Проверяет, согласуются ли данные с нормальным распределением.",
    ),
    # «Сравнение с эталоном»: первым — самый общий метод, t-тест (аудит 05-04).
    MethodSpec(
        method="one_sample_t",
        label="Одновыборочный t-тест",
        group="Сравнение с эталоном",
        slots={"value": _NUM},
        slot_labels={"value": "Числовая колонка"},
        params=[
            Param(
                "popmean",
                "Эталонное среднее μ",
                "number",
                0.0,
                from_summary="mean",
            ),
            _ALTERNATIVE,
        ],
        description="Сравнивает среднее выборки с заданным значением.",
    ),
    MethodSpec(
        method="one_proportion",
        label="Одна доля: ДИ и тест H0: p = p₀",
        group="Сравнение с эталоном",
        slots={"response": _FACTOR, "count": _NUM},
        slot_labels={
            "response": "Колонка категорий",
            "count": "Частота строки (если строки — уже сведённые классы; необязательно)",
        },
        params=[
            Param("success", "Уровень «успех» (пусто — 1 / yes / да или первый)", "text", ""),
            Param("p0", "Доля по H0, p₀", "float", 0.5, min=0.0001, max=0.9999),
            _ALTERNATIVE,
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Доля «успехов»: оценка, ДИ Уилсона и точный, биномиальный и score-тест против p₀.",
        optional_slots=("count",),
    ),
    MethodSpec(
        method="two_sample_t",
        label="Двухвыборочный t-тест",
        group="Сравнение двух групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        params=[
            Param("variant", "Вариант", "select", "student", options=["student", "welch"]),
            _ALTERNATIVE,
        ],
        n_groups=2,
        description="Сравнивает средние двух групп: Стьюдент (объединённая дисперсия) или Уэлч.",
    ),
    MethodSpec(
        method="mann_whitney",
        label="Тест Манна-Уитни (непараметрический)",
        group="Сравнение двух групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        params=[_ALTERNATIVE],
        n_groups=2,
        description="Сравнение двух групп без предположения о нормальности.",
    ),
    MethodSpec(
        method="two_proportions",
        label="Две доли: разность с ДИ",
        group="Сравнение двух групп",
        slots={"response": _FACTOR, "group": _FACTOR, "count": _NUM},
        slot_labels={
            "response": "Колонка категорий",
            "group": "Колонка групп",
            "count": "Частота строки (если строки — уже сведённые классы; необязательно)",
        },
        params=[
            Param("success", "Уровень «успех» (пусто — 1 / yes / да или первый)", "text", ""),
            _ALTERNATIVE,
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Разность долей «успехов» двух независимых групп: ДИ Ньюкомба и z-тест (= χ² 2 × 2 без Йейтса).",
        optional_slots=("count",),
    ),
    MethodSpec(
        method="mcnemar_test",
        label="Мак-Немар: парные бинарные исходы",
        group="Сравнение двух групп",
        slots={"first": _FACTOR, "second": _FACTOR},
        slot_labels={"first": "Первое измерение (категории)", "second": "Второе измерение (категории)"},
        params=[
            Param("success", "Уровень «успех» (пусто — 1 / yes / да или первый)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="До/после у одних объектов (да/нет): точный P по несогласным парам, χ² Мак-Немара, разность долей с ДИ.",
    ),
    MethodSpec(
        method="one_sample_wilcoxon",
        label="Тест Уилкоксона одной выборки (непараметрический)",
        group="Сравнение с эталоном",
        slots={"value": _NUM},
        slot_labels={"value": "Числовая колонка"},
        params=[
            Param("popmean", "Эталонное значение μ₀ (центр)", "number", 0.0, from_summary="median"),
            _ALTERNATIVE,
        ],
        description="Сравнивает центр выборки с эталоном μ₀ без допущения нормальности: R⁺, R⁻, псевдомедиана Ходжеса–Лемана с ДИ.",
    ),
    MethodSpec(
        method="one_way_anova",
        label="Однофакторный ANOVA",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        description="Сравнивает средние нескольких групп.",
    ),
    MethodSpec(
        method="rm_anova",
        label="ANOVA повторных измерений",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "condition": _FACTOR, "subject": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "condition": "Колонка условий",
            "subject": "Колонка субъектов",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Одни и те же субъекты во всех условиях: F, η²p, поправки ГГ/ХФ, сравнения пар.",
    ),
    MethodSpec(
        method="cochran_q",
        label="Q Кокрена (да/нет, повторные измерения)",
        group="Сравнение нескольких групп",
        slots={"response": _FACTOR, "condition": _FACTOR, "subject": _FACTOR},
        slot_labels={
            "response": "Колонка исхода (два уровня)",
            "condition": "Колонка условий",
            "subject": "Колонка субъектов",
        },
        params=[
            Param("success", "Уровень «успех» (пусто — 1 / yes / да или первый)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Одни и те же объекты, ответ «да/нет» в трёх и более условиях: точный P, пары Мак-Немара.",
    ),
    MethodSpec(
        method="friedman",
        label="Критерий Фридмана (ранги, повторные измерения)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "condition": _FACTOR, "subject": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "condition": "Колонка условий",
            "subject": "Колонка субъектов",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Одни и те же субъекты во всех условиях, ранги внутри субъекта: χ², W Кендалла, F Имана–Давенпорта, пары Уилкоксона.",
    ),
    MethodSpec(
        method="welch_anova",
        label="ANOVA Уэлча (неравные дисперсии)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        description="Сравнивает средние нескольких групп без предположения о равных дисперсиях; попарные сравнения — по Геймсу–Хауэллу.",
    ),
    MethodSpec(
        method="tukey_hsd",
        label="Пост-хок Tukey HSD",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Все попарные сравнения групп после значимого ANOVA.",
    ),
    MethodSpec(
        method="scheffe_test",
        label="Метод Шеффе (пары и сложные контрасты)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _CONTRASTS,
        ],
        description="Все пары и любые контрасты (A vs B + C) с контролем ошибки на всём семействе.",
    ),
    MethodSpec(
        method="kruskal_wallis",
        label="Тест Краскела-Уоллиса (непараметрический)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            Param("procedure", "Поправка для пар (тест Данна)", "select", "holm",
                  options=["holm", "bonferroni"]),
        ],
        description="Сравнение нескольких групп без предположения о нормальности; пары — тест Данна.",
    ),
    MethodSpec(
        method="treatment_means",
        label="Средние групп с SED и LSD",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Средние с ДИ по общей дисперсии ANOVA, SED, LSD и ДИ разностей.",
    ),
    MethodSpec(
        method="anova_permutation_test",
        label="Перестановочный F-тест (ANOVA)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        params=[
            Param("n_permutations", "Число перестановок", "number", 999, min=99, max=9999),
        ],
        description="F-тест без предположения о нормальности: p по случайным перестановкам.",
    ),
    MethodSpec(
        method="bartlett_test",
        label="Тест Бартлетта (равенство дисперсий)",
        group="Проверка допущений",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        description="Проверяет, равны ли дисперсии групп перед ANOVA.",
    ),
    MethodSpec(
        method="anova_residuals",
        label="Остатки ANOVA и выбросы",
        group="Проверка допущений",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        description="Стандартизованные остатки, графики допущений и кандидаты в выбросы.",
    ),
    MethodSpec(
        method="transformed_means",
        label="ANOVA с трансформацией отклика",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT},
        slot_labels={"value": "Числовая колонка", "group": "Колонка групп"},
        params=[
            Param(
                "transform_kind",
                "Трансформация",
                "select",
                "log10",
                options=["log10", "ln", "sqrt", "logit", "logit_pct"],
            ),
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="ANOVA на шкале log, √ или logit; средние и ДИ переведены обратно.",
    ),
    MethodSpec(
        method="rcbd_anova",
        label="Блочный ANOVA (RCBD)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов",
            "block": "Колонка блоков",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Каждый вариант по одному разу в каждом блоке; блоки отделяются от фона.",
    ),
    MethodSpec(
        method="rcbd_subsampling_anova",
        label="Блочный ANOVA с повторными измерениями делянки",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _CAT, "block": _FACTOR, "unit": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов",
            "block": "Колонка блоков",
            "unit": "Колонка делянок",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Несколько измерений на делянку (ряды, растения): варианты против разброса делянок.",
    ),
    MethodSpec(
        method="factorial_anova",
        label="Факторный ANOVA (A×B, A×B×C)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR,
               "factor_c": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "factor_a": "Фактор A",
            "factor_b": "Фактор B",
            "factor_c": "Фактор C (необязательно)",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
            _CONTRASTS,
        ],
        description="Главные эффекты и взаимодействия; средние по членам, отобранным по маргинальности.",
        optional_slots=("factor_c", "block"),
    ),
    MethodSpec(
        method="simple_effects",
        label="Простые эффекты (A при каждом B и B при каждом A)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "block": _FACTOR, "whole_plot": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "factor_a": "Фактор A",
            "factor_b": "Фактор B",
            "block": "Колонка блоков (необязательно)",
            "whole_plot": "Фактор или номер крупных делянок (split-plot, необязательно)",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Разбор взаимодействия: F и пары Тьюки одного фактора при каждом уровне другого, главные эффекты.",
        optional_slots=("block", "whole_plot"),
    ),
    MethodSpec(
        method="nested_anova",
        label="Вложенные варианты: группа / член (оба фактора фиксированы)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "member": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка групп",
            "member": "Колонка членов группы",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description=(
            "Различия между группами и между членами внутри групп (контроль против остальных), "
            "когда члены — варианты опыта, а строки — независимые делянки (Welham, гл. 8.4). "
            "Оба фактора фиксированы; если члены — единицы выборки (растения, листья), "
            "используйте смешанную модель."
        ),
        optional_slots=("block",),
    ),
    MethodSpec(
        method="treatment_contrasts",
        label="Контрасты вариантов",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            _CONTRASTS,
            Param("adjustment", "Поправка на множественность", "select", "none",
                  options=["none", "bonferroni", "fdr"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Заранее заданные сравнения групп вариантов (A + C vs B) с разбиением SS вариантов.",
        optional_slots=("block",),
    ),
    MethodSpec(
        method="polynomial_contrasts",
        label="Полиномиальный тренд по уровням",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка уровней (дозы, числа)",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("degree", "Степень полинома", "number", 2, min=1, max=4),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Линейный и квадратичный тренд по количественным уровням и проверка остатка.",
        optional_slots=("block",),
    ),
    MethodSpec(
        method="batch_group_comparison",
        label="Сравнение групп по многим откликам (сводная таблица)",
        group="Сравнение нескольких групп",
        slots={"group": _FACTOR, "factor_b": _FACTOR, "block": _FACTOR, "whole_plot": _FACTOR},
        slot_labels={
            "group": "Колонка групп",
            "factor_b": "Второй фактор (необязательно)",
            "block": "Колонка блоков (необязательно)",
            "whole_plot": "Фактор или номер крупных делянок (split-plot, необязательно)",
        },
        optional_slots=("factor_b", "block", "whole_plot"),
        params=[
            Param("responses", "Отклики через запятую (пусто — все числовые)", "text", ""),
            Param("test", "Тест", "select", "welch", options=["welch", "f", "kw"]),
            Param("correction", "Поправка на число откликов", "select", "holm",
                  options=["holm", "bonferroni", "fdr"]),
            Param("grouping", "Буквы внутри отклика", "select", "pairs", options=["pairs", "scott_knott"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Каждый отклик — своим тестом; P с поправкой на число откликов, η², буквы.",
    ),
    MethodSpec(
        method="manova",
        label="MANOVA: группы по набору откликов совместно",
        group="Сравнение нескольких групп",
        slots={"group": _FACTOR, "block": _FACTOR},
        slot_labels={"group": "Колонка групп", "block": "Колонка блоков (необязательно)"},
        optional_slots=("block",),
        params=[
            Param("responses", "Отклики через запятую (пусто — все числовые)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Один тест на все отклики сразу: след Пиллаи, Уилкс, Хотеллинг–Лоули, Рой; тест Бокса.",
    ),
    MethodSpec(
        method="discriminant_analysis",
        label="Дискриминантный анализ (канонический, LDA)",
        group="Сравнение нескольких групп",
        slots={"group": _FACTOR},
        slot_labels={"group": "Колонка групп"},
        params=[
            Param("responses", "Отклики через запятую (пусто — все числовые)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Комбинации откликов, лучше всего разделяющие группы; классификация со скользящим исключением.",
    ),
    MethodSpec(
        method="mean_comparisons",
        label="Сравнения средних с поправкой (Тьюки, Даннет, Холм, FDR)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("procedure", "Процедура", "select", "tukey",
                  options=["tukey", "dunnett", "holm", "bonferroni", "fdr", "lsd", "alsd", "scott_knott"]),
            Param("control", "Контрольный уровень (для сравнений с контролем)", "text", ""),
            Param("alternative", "Гипотеза", "select", "two-sided",
                  options=["two-sided", "greater", "less"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Все пары или каждый вариант против контроля с контролем ошибки I рода.",
        optional_slots=("block",),
    ),
    MethodSpec(
        method="latin_square_anova",
        label="Латинский квадрат",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "row": _FACTOR, "column": _FACTOR,
               "factor_b": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "factor_a": "Колонка вариантов (фактор A)",
            "row": "Колонка рядов",
            "column": "Колонка колонок (столбцов)",
            "factor_b": "Фактор B (необязательно)",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Каждый вариант раз в каждом ряду и колонке: два перекрёстных блока.",
        optional_slots=("factor_b",),
    ),
    MethodSpec(
        method="split_plot_anova",
        label="Расщеплённые делянки (split-plot)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "block": _FACTOR,
               "whole_plot": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "factor_a": "Фактор целых делянок (A)",
            "factor_b": "Фактор субделянок (B)",
            "block": "Колонка блоков (необязательно)",
            "whole_plot": "Колонка целых делянок (необязательно)",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="A на крупных делянках, B на их частях: у A и B разные ошибки.",
        optional_slots=("block", "whole_plot"),
    ),
    MethodSpec(
        method="strip_plot_anova",
        label="Полосы (strip-plot)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "factor_a": "Фактор горизонтальных полос (A)",
            "factor_b": "Фактор вертикальных полос (B)",
            "block": "Колонка блоков",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="A и B — полосами поперёк друг друга: три ошибки, у A, B и A × B свои.",
    ),
    MethodSpec(
        method="bibd_anova",
        label="Неполные блоки (BIBD)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов",
            "block": "Колонка блоков",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Блок меньше числа вариантов: внутриблочные средние, эффективность EF.",
    ),
    MethodSpec(
        method="alpha_lattice_anova",
        label="Решётки и альфа-планы (неполные блоки)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "block": _FACTOR, "stratum_1": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов",
            "block": "Неполный блок",
            "stratum_1": "Повторность (полный набор вариантов; необязательно)",
        },
        params=[
            Param("letters", "Буквы", "select", "tukey", options=["tukey", "scott_knott"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Разрешимые неполные блоки: внутриблочный ANOVA и REML, скорректированные средние, эффективность против RCBD.",
        optional_slots=("stratum_1",),
    ),
    MethodSpec(
        method="augmented_rcbd",
        label="Новые сорта без повторностей (augmented RCBD)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка сортов (стандарты и новые вместе)",
            "block": "Колонка блоков",
        },
        params=[
            Param("control", "Стандарт для сравнений (пусто — с наибольшим средним)", "text", ""),
            Param("alternative", "Гипотеза", "select", "two-sided", options=["two-sided", "greater", "less"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Стандарты в каждом блоке, новые сорта по одному разу: средние с поправкой на блок, Даннетт, BLUP.",
    ),
    MethodSpec(
        method="replication_power",
        label="Повторность и мощность (по пилоту)",
        group="Планирование опыта",
        slots={"value": _NUM, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("delta", "Разность, которую нужно обнаружить (δ)", "float", 0.0,
                  min=0.0, max=1e9),
            Param("target_power", "Целевая мощность", "float", 0.8, min=0.5, max=0.99),
            Param("n_max", "Максимум повторностей", "number", 30, min=3, max=200),
            Param("s2_override", "Фоновая дисперсия s² (0 — из данных)", "float", 0.0,
                  min=0.0, max=1e12),
            Param("alternative", "Гипотеза", "select", "two-sided",
                  options=["two-sided", "greater", "less"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Сколько повторностей нужно, чтобы обнаружить разность δ с нужной мощностью.",
        optional_slots=("block",),
    ),
    MethodSpec(
        method="replication_plan",
        label="Повторность и мощность без пилотных данных",
        group="Планирование опыта",
        slots={},
        slot_labels={},
        params=[
            # Примеры — Example 10.1C книги (t = 4, s² = 75, δ = 10; Table 10.3, стр. 249).
            Param("n_treatments", "Число вариантов t", "number", 4, min=2, max=200),
            Param("design", "План опыта", "select", "crd", options=["crd", "rcbd", "latin_square"]),
            Param("variation_kind", "Как задана фоновая вариация", "select", "s2",
                  options=["s2", "sd", "cv", "range"]),
            Param("variation", "Фоновая вариация (s², SD, %CV или размах max − min)", "float", 0.0,
                  min=0.0, max=1e12),
            Param("mean", "Ожидаемое среднее (для %CV)", "float", 0.0, min=0.0, max=1e12),
            Param("variation_worst", "Вариация при неблагоприятном сценарии (необязательно)", "float", 0.0,
                  min=0.0, max=1e12),
            Param("delta", "Разность, которую нужно обнаружить (δ)", "float", 0.0, min=0.0, max=1e9),
            Param("target_power", "Целевая мощность", "float", 0.8, min=0.5, max=0.99),
            Param("n_max", "Максимум повторностей", "number", 30, min=3, max=200),
            Param("alternative", "Гипотеза", "select", "two-sided", options=["two-sided", "greater", "less"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Сколько повторностей нужно, если пилотных данных нет: вариация задаётся числом.",
    ),
    MethodSpec(
        method="split_plot_plan",
        label="Мощность split-plot: повторность для главного фактора и подфактора",
        group="Планирование опыта",
        slots={},
        slot_labels={},
        params=[
            # Пример — Example 10.2 книги (t_A = 3, s² = 0.25, σ²_W = 0.1·s², δ = 0.8; Table 10.4).
            Param("n_a", "Уровней главного фактора A (на делянках)", "number", 3, min=2, max=100),
            Param("n_b", "Уровней фактора B (на поделянках)", "number", 4, min=2, max=100),
            Param("variation_kind", "Как задана вариация поделянок", "select", "s2",
                  options=["s2", "sd", "cv", "range"]),
            Param("variation", "Вариация поделянок (s², SD, %CV или размах max − min)", "float", 0.0,
                  min=0.0, max=1e12),
            Param("mean", "Ожидаемое среднее (для %CV)", "float", 0.0, min=0.0, max=1e12),
            Param("sigma2_w", "Вариация между делянками σ²_W (компонент; часто 0.1–1 × s²)", "float",
                  0.0, min=0.0, max=1e12),
            Param("delta", "Разность, которую нужно обнаружить (δ)", "float", 0.0, min=0.0, max=1e9),
            Param("target_power", "Целевая мощность", "float", 0.8, min=0.5, max=0.99),
            Param("n_max", "Максимум повторностей m", "number", 20, min=3, max=200),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Сколько блоков нужно в split-plot: мощность сравнений A и B на делянках и поделянках.",
    ),
    MethodSpec(
        method="equivalence_test",
        label="Тест эквивалентности (TOST)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "factor_b": _FACTOR, "factor_c": _FACTOR,
               "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов",
            "factor_b": "Фактор B (необязательно)",
            "factor_c": "Фактор C (необязательно)",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("control", "Стандарт (уровень или комбинация)", "text", ""),
            Param("margin", "Граница эквивалентности c", "float", 0.0, min=0.0, max=1e9),
            Param("margin_kind", "Граница в единицах", "select", "absolute",
                  options=["absolute", "percent"]),
            Param("adjustment", "Поправка на множественность", "select", "none",
                  options=["none", "bonferroni"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Доказать, что варианты не отличаются от стандарта больше чем на c.",
        optional_slots=("factor_b", "factor_c", "block"),
    ),
    MethodSpec(
        method="unbalanced_anova",
        label="Неортогональный ANOVA (неравная повторность)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "factor_c": _FACTOR,
               "block": _FACTOR, "extraneous": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "factor_a": "Фактор A",
            "factor_b": "Фактор B (необязательно)",
            "factor_c": "Фактор C (необязательно)",
            "block": "Колонка блоков (необязательно)",
            "extraneous": "Посторонний фактор (необязательно)",
        },
        params=[
            Param("model", "Модель", "select", "full", options=["full", "additive"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
            Param("compare_healy_westmacott", "Сравнить с Хили–Уэстмакоттом", "select", "no",
                  options=["no", "yes"]),
        ],
        description="Факторы с неравной повторностью или пустыми ячейками: порядок подгонки, отбор модели.",
        optional_slots=("factor_b", "factor_c", "block", "extraneous"),
    ),
    MethodSpec(
        method="paired_t",
        label="Парный t-тест",
        group="Парные измерения",
        slots={"before": _NUM, "after": _NUM},
        slot_labels={"before": "Колонка «до»", "after": "Колонка «после»"},
        params=[_ALTERNATIVE],
        description="Сравнивает связанные измерения (до/после) на одних объектах.",
    ),
    MethodSpec(
        method="wilcoxon",
        label="Тест Уилкоксона (непараметрический)",
        group="Парные измерения",
        slots={"before": _NUM, "after": _NUM},
        slot_labels={"before": "Колонка «до»", "after": "Колонка «после»"},
        params=[_ALTERNATIVE],
        description="Парное сравнение без предположения о нормальности разностей.",
    ),
    MethodSpec(
        method="simple_linear_regression",
        label="Простая линейная регрессия",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (независимая)", "y": "Y (зависимая)"},
        params=[_REG_CI_LEVEL],
        description="Модель y = b0 + b1·x с оценками и доверительными интервалами.",
    ),
    MethodSpec(
        method="regression_details",
        label="Регрессия: ANOVA, тесты, предсказания",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (объясняющая)", "y": "Y (отклик)"},
        params=[
            Param("through_origin", "Через начало координат (α = 0)", "select", "no",
                  options=["no", "yes"]),
            Param("slope_null", "Проверяемое значение наклона", "float", 0.0,
                  min=-1e9, max=1e9),
            Param("intercept_null", "Проверяемое значение α", "float", 0.0, min=-1e9, max=1e9),
            Param("x_predict", "Точки предсказания x (через ;)", "text", ""),
            Param("scaling", "Параметризация", "select", "none",
                  options=["none", "centred", "standardized"]),
            Param("lack_of_fit", "Проверить неадекватность (повторы x)", "select", "no",
                  options=["no", "yes"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Таблица ANOVA, t-тесты параметров, ДИ предсказаний, R², неадекватность.",
    ),
    MethodSpec(
        method="inverse_prediction",
        label="Калибровка (обратное предсказание)",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (целевая величина)", "y": "Y (замена, измерение)"},
        params=[
            Param("y_new", "Новые значения y (через ;)", "text", ""),
            Param("replicates", "Повторов на новый образец r", "number", 1, min=1, max=100),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Оценить x по новому измерению y с пределами Филлера.",
    ),
    MethodSpec(
        method="regression_diagnostics",
        label="Регрессия: выбросы, рычаги, влияние",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (объясняющая)", "y": "Y (отклик)"},
        params=[
            Param("through_origin", "Через начало координат (α = 0)", "select", "no",
                  options=["no", "yes"]),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
            Param("x_transform", "Трансформация x", "select", "none",
                  options=["none", "log10", "ln", "sqrt", "logit", "logit_pct"]),
            Param("x_offset", "Сдвиг c для x", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Удалённые остатки, рычаги и статистика Кука по наблюдениям с порогами.",
    ),
    MethodSpec(
        method="regression_cross_validation",
        label="Регрессия: кросс-валидация",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (объясняющая)", "y": "Y (отклик)"},
        params=[
            Param("scheme", "Схема", "select", "split", options=["split", "loo", "kfold"]),
            Param("train_fraction", "Доля обучающей выборки", "float", 0.5, min=0.1, max=0.9),
            Param("k_folds", "Число блоков k", "number", 5, min=2, max=100),
            Param("seed", "Зерно случайного разбиения", "number", 1, min=0, max=999999),
            Param("through_origin", "Через начало координат (α = 0)", "select", "no",
                  options=["no", "yes"]),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
            Param("x_transform", "Трансформация x", "select", "none",
                  options=["none", "log10", "ln", "sqrt", "logit", "logit_pct"]),
            Param("x_offset", "Сдвиг c для x", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Предсказательная способность: смещение PB, MAD, RMSE на проверочных данных.",
    ),
    MethodSpec(
        method="x_transform_regression",
        label="Кривая: регрессия по преобразованному x",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (объясняющая)", "y": "Y (отклик)"},
        params=[
            Param("x_transform_kind", "Преобразование x", "select", "log10",
                  options=["log10", "ln", "sqrt", "square", "exp", "reciprocal"]),
            Param("x_offset", "Сдвиг c для x", "float", 0.0, min=0.0, max=1000.0),
            Param("x_predict", "Точки предсказания x (через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Прямая по log x, √x, x², exp x или 1/x: кривая на исходной шкале и сравнение преобразований.",
    ),
    MethodSpec(
        method="polynomial_regression",
        label="Кривая: полиномиальная регрессия",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (объясняющая)", "y": "Y (отклик)"},
        params=[
            Param("degree", "Порядок полинома q", "number", 2, min=1, max=10),
            Param("basis", "Базис степеней", "select", "raw",
                  options=["raw", "centred", "orthogonal"]),
            Param("x_predict", "Точки предсказания x (через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Последовательная ANOVA по степеням x, тест старшего члена, VIF, неадекватность.",
    ),
    MethodSpec(
        method="trigonometric_regression",
        label="Кривая: периодическая (тригонометрическая) регрессия",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (время измерения)", "y": "Y (отклик)"},
        params=[
            Param("period", "Период цикла ω", "float", 12.0, min=1e-6, max=1e9),
            Param("harmonics", "Число гармоник", "number", 1, min=1, max=5),
            Param("x_predict", "Точки предсказания x (через ;)", "text", ""),
            Param("estimate_period", "Оценивать период (ω — начальное значение)", "select", "no",
                  options=["no", "yes"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Синус и косинус с известным периодом: амплитуда, фаза, моменты максимума и минимума.",
    ),
    MethodSpec(
        method="nonlinear_regression",
        label="Кривая: нелинейная регрессия",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (объясняющая)", "y": "Y (отклик)"},
        params=[
            Param("model", "Кривая", "select", "exponential",
                  options=["exponential", "inverse_linear", "logistic", "gompertz", "power"]),
            Param("start", "Начальные значения (alpha=…; beta=…; пусто — авто)", "text", ""),
            Param("x_predict", "Точки предсказания x (через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Экспоненциальная, обратная линейная, логистическая, Гомперца: асимптоты, приближённые SE.",
    ),
    MethodSpec(
        method="smooth_curve",
        label="Кривая: сплайны и loess",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (объясняющая)", "y": "Y (отклик)"},
        params=[
            Param("method", "Сглаживатель", "select", "bspline",
                  options=["bspline", "smoothing_spline", "loess"]),
            Param("n_knots", "Внутренних узлов (B-сплайн)", "number", 3, min=0, max=20),
            Param("degree", "Степень B-сплайна", "number", 3, min=1, max=3),
            Param("lam", "Штраф λ сглаживающего сплайна (0 — по GCV)", "float", 0.0,
                  min=0.0, max=1e12),
            Param("frac", "Доля точек в окне loess", "float", 0.667, min=0.05, max=1.0),
            Param("iterations", "Робастных итераций loess", "number", 3, min=0, max=10),
            Param("x_predict", "Точки предсказания x (через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Гибкая кривая без переподгонки: B-сплайн с F против прямой, сглаживающий сплайн (GCV), loess.",
    ),
    MethodSpec(
        method="curve_comparison",
        label="Кривая: сравнение моделей",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "X (объясняющая)", "y": "Y (отклик)"},
        params=[
            Param("models", "Модели (через запятую: linear, log10, poly2, exponential…)", "text",
                  "linear, log10, poly2, poly3, exponential, inverse_linear"),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="ResMS, R²adj, AIC и SBC преобразований, полиномов и нелинейных кривых.",
    ),
    MethodSpec(
        method="multiple_regression",
        label="Множественная регрессия",
        group="Связь переменных",
        slots={"y": _NUM},
        slot_labels={"y": "Y (отклик)"},
        params=[
            Param("variables", "Объясняющие переменные (через запятую; пусто — все)", "text", ""),
            Param("submodel", "Сравнить с подмоделью: её переменные через запятую", "text", ""),
            Param("x_predict", "Точки предсказания (x1=…, x2=…; …)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Несколько x: ANOVA типов I и III, параметры, VIF, R², AIC, частные остатки.",
    ),
    MethodSpec(
        method="serial_regression",
        label="Регрессия с автокорреляцией AR(1)",
        group="Связь переменных",
        slots={"value": _NUM, "time": _TIME, "group": _FACTOR, "unit": _FACTOR},
        slot_labels={
            "value": "Y (отклик)",
            "time": "Время или порядок: год, дата, номер (пусто — порядок строк)",
            "group": "Колонка групп (необязательно)",
            "unit": "Ряд: станция, делянка, растение (если рядов несколько)",
        },
        optional_slots=("time", "group", "unit"),
        params=[
            Param("trend", "Тренд по времени", "select", "linear", options=["linear", "none"]),
            Param("covariates", "Числовые переменные (необязательно)", "text", ""),
            Param("reference", "Опорная группа (пусто — контроль или первая)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Годовые, дневные и пространственные ряды: тренд и связи, когда соседние наблюдения похожи; Дарбин–Уотсон.",
    ),
    MethodSpec(
        method="path_analysis",
        label="Путевой анализ (прямые и косвенные эффекты)",
        group="Связь переменных",
        slots={"y": _NUM, "group": _FACTOR},
        slot_labels={"y": "Y (отклик)", "group": "Сорт (необязательно; при повторах — по средним сортов)"},
        optional_slots=("group",),
        params=[
            Param("variables", "Признаки-причины (пусто — все числовые)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Из чего складывается корреляция признака с откликом: прямой вклад и вклад через другие признаки.",
    ),
    MethodSpec(
        method="regression_subsets",
        label="Регрессия: все подмножества переменных",
        group="Связь переменных",
        slots={"y": _NUM},
        slot_labels={"y": "Y (отклик)"},
        params=[
            Param("variables", "Объясняющие переменные (через запятую; пусто — все)", "text", ""),
            Param("always_include", "Обязательные переменные (через запятую)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Все подмодели: R²adj, AIC, SBC, Cp Мэллоуза и лучшая модель по каждому критерию.",
    ),
    MethodSpec(
        method="stepwise_selection",
        label="Регрессия: пошаговый отбор",
        group="Связь переменных",
        slots={"y": _NUM},
        slot_labels={"y": "Y (отклик)"},
        params=[
            Param("variables", "Объясняющие переменные (через запятую; пусто — все)", "text", ""),
            Param("strategy", "Стратегия", "select", "forward_stepwise",
                  options=["forward", "backward", "forward_stepwise", "backward_stepwise"]),
            Param("criterion", "Критерий", "select", "F", options=["F", "AIC"]),
            Param("f_in", "Порог Fin (добавление)", "float", 2.0, min=0.01, max=100.0),
            Param("f_out", "Порог Fout (исключение)", "float", 4.0, min=0.01, max=100.0),
            Param("always_include", "Обязательные переменные (через запятую)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Прямой отбор, обратное исключение и пошаговые варианты по F-тестам или по AIC.",
    ),
    MethodSpec(
        method="model_cross_validation",
        label="Регрессия: сравнение моделей кросс-валидацией",
        group="Связь переменных",
        slots={"y": _NUM},
        slot_labels={"y": "Y (отклик)"},
        params=[
            Param("models", "Модели (x1 + x2 | x1 | …)", "text", ""),
            Param("scheme", "Схема", "select", "kfold", options=["split", "loo", "kfold"]),
            Param("train_fraction", "Доля обучающей выборки", "float", 0.5, min=0.1, max=0.9),
            Param("k_folds", "Число блоков k", "number", 5, min=2, max=100),
            Param("seed", "Зерно случайного разбиения", "number", 1, min=0, max=999999),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Какая из моделей-кандидатов лучше предсказывает: MSEP, MAD, PB.",
    ),
    MethodSpec(
        method="response_surface",
        label="Поверхность отклика (2–4 переменные)",
        group="Связь переменных",
        slots={"y": _NUM},
        slot_labels={"y": "Y (отклик)"},
        params=[
            Param("variables", "Две–четыре объясняющие переменные (через запятую)", "text", ""),
            Param("order", "Порядок поверхности", "select", "quadratic",
                  options=["linear", "interaction", "quadratic", "cubic"]),
            Param("centre", "Центрировать переменные", "select", "mean", options=["mean", "none"]),
            Param("selection", "Отбор членов (с маргинальностью)", "select", "backward",
                  options=["backward", "none"]),
            Param("error_ms", "ResMS чистой ошибки (0 — по повторам в данных)", "float", 0.0,
                  min=0.0, max=1e12),
            Param("error_df", "df чистой ошибки", "number", 0, min=0, max=100000),
            Param("replicates", "Повторов на строку (если строки — средние)", "number", 1,
                  min=1, max=1000),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Полиномиальная поверхность по двум x: неадекватность против чистой ошибки, отбор членов.",
    ),
    MethodSpec(
        method="regression_with_groups",
        label="Регрессия с группами (параллельные линии)",
        group="Связь переменных",
        slots={"y": _NUM, "group": _FACTOR},
        slot_labels={"y": "Y (отклик)", "group": "Колонка групп"},
        params=[
            Param("variables", "Объясняющие переменные (через запятую; пусто — все)", "text", ""),
            Param("group_first", "Группы первыми в последовательной ANOVA", "select", "no",
                  options=["no", "yes"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Отдельные, параллельные или одна линия по группам: ANOVA и выбор модели.",
    ),
    MethodSpec(
        method="blocked_regression",
        label="Регрессия в блочном опыте (RCBD)",
        group="Связь переменных",
        slots={"value": _NUM, "x": _NUM, "block": _FACTOR},
        slot_labels={"value": "Числовая колонка", "x": "X (доза, количественная обработка)",
                     "block": "Колонка блоков"},
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Прямая по дозе внутри блоков: неадекватность и линия для средних условий.",
    ),
    MethodSpec(
        method="ancova",
        label="Ковариационный анализ (ANCOVA)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "group": _FACTOR, "covariate": _NUM, "factor_b": _FACTOR,
               "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "group": "Колонка вариантов (фактор A)",
            "covariate": "Ковариата",
            "factor_b": "Фактор B (необязательно)",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Сравнить варианты с поправкой на ковариату: проверка параллельности, средние.",
        optional_slots=("factor_b", "block"),
    ),
    MethodSpec(
        method="glm_analysis",
        label="GLM: доли, счёты и положительный отклик (гамма, Твиди)",
        group="Сравнение нескольких групп",
        slots={"value": _FACTOR, "trials": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR,
               "covariate": _NUM, "block": _FACTOR, "exposure": _NUM},
        slot_labels={
            "value": "Отклик: число успехов, счёт, метки «да/нет» или величина ≥ 0",
            "trials": "Число испытаний m (для долей; необязательно)",
            "factor_a": "Фактор A (необязательно)",
            "factor_b": "Фактор B (необязательно)",
            "covariate": "Ковариата (необязательно)",
            "block": "Колонка блоков (необязательно)",
            "exposure": "Экспозиция: время, площадь, усилие (связь log; необязательно)",
        },
        params=[
            Param("distribution", "Распределение", "select", "binomial",
                  options=["binomial", "poisson", "gamma", "inverse_gaussian", "tweedie"]),
            Param("link", "Функция связи", "select", "canonical",
                  options=["canonical", "logit", "probit", "cloglog", "log", "inverse",
                           "inverse_squared", "identity"]),
            Param("n_trials", "Постоянное число испытаний m (если нет колонки)", "number", 0,
                  min=0, max=100000),
            Param("covariate_transform", "Преобразование ковариаты", "select", "none",
                  options=["none", "ln", "log10", "sqrt"]),
            Param("covariate_offset", "Сдвиг c для ковариаты", "float", 0.0, min=0.0, max=1e6),
            Param("interactions", "Взаимодействия", "select", "yes", options=["yes", "no"]),
            Param("lack_of_fit", "Фактор неадекватности по ковариате", "select", "no",
                  options=["no", "yes"]),
            Param("selection", "Отбор членов (маргинальные тесты)", "select", "none",
                  options=["none", "backward"]),
            Param("dispersion_method", "Параметр дисперсии φ", "select", "auto",
                  options=["auto", "fixed", "deviance", "pearson"]),
            Param("x_predict", "Точки предсказания ковариаты (через ;)", "text", ""),
            Param("dose_for_p", "Доза для вероятностей p (LD50: 0.5; через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            Param("success", "Уровень «успех» (пусто — 1 / yes / да или первый)", "text", ""),
            Param("var_power", "Степень Твиди p (0 — оценить по профилю правдоподобия)", "float",
                  0.0, min=0.0, max=1.99),
        ],
        description="Логистическая, лог-линейная, гамма- и Твиди-регрессия: ANODEV, дисперсия, "
                    "отношения шансов и средних.",
        optional_slots=("trials", "factor_a", "factor_b", "covariate", "block", "exposure"),
    ),
    MethodSpec(
        method="beta_regression",
        label="Бета-регрессия: доли и проценты без числа испытаний",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "covariate": _NUM,
               "block": _FACTOR},
        slot_labels={
            "value": "Доля (0–1) или процент (0–100)",
            "factor_a": "Фактор A (необязательно)",
            "factor_b": "Фактор B (необязательно)",
            "covariate": "Ковариата (необязательно)",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("link", "Функция связи", "select", "logit",
                  options=["logit", "probit", "cloglog", "loglog"]),
            Param("response_scale", "Шкала отклика", "select", "auto",
                  options=["auto", "unit", "percent"]),
            Param("covariate_transform", "Преобразование ковариаты", "select", "none",
                  options=["none", "ln", "log10", "sqrt"]),
            Param("covariate_offset", "Сдвиг c для ковариаты", "float", 0.0, min=0.0, max=1e6),
            Param("interactions", "Взаимодействия", "select", "yes", options=["yes", "no"]),
            Param("x_predict", "Точки предсказания ковариаты (через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Доли поражения, покрытия, всхожести в % без m: LR-тесты, точность ν, "
                    "предсказанные доли и отношения шансов.",
        optional_slots=("factor_a", "factor_b", "covariate", "block"),
    ),
    MethodSpec(
        method="count_regression",
        label="Счёты: отрицательная биномиальная и с нулевым раздуванием",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "covariate": _NUM,
               "block": _FACTOR, "exposure": _NUM},
        slot_labels={
            "value": "Счёт",
            "factor_a": "Фактор A (необязательно)",
            "factor_b": "Фактор B (необязательно)",
            "covariate": "Ковариата (необязательно)",
            "block": "Колонка блоков (необязательно)",
            "exposure": "Экспозиция: время, площадь, объём (необязательно)",
        },
        params=[
            Param("model", "Модель счётов", "select", "negbin",
                  options=["negbin", "zip", "zinb", "poisson"]),
            Param("covariate_transform", "Преобразование ковариаты", "select", "none",
                  options=["none", "ln", "log10", "sqrt"]),
            Param("covariate_offset", "Сдвиг c для ковариаты", "float", 0.0, min=0.0, max=1e6),
            Param("interactions", "Взаимодействия", "select", "yes", options=["yes", "no"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Кластеризованные счёты и избыток нулей: α, доля нулей π, сравнение с Пуассоном.",
        optional_slots=("factor_a", "factor_b", "covariate", "block", "exposure"),
    ),
    MethodSpec(
        method="glmm_analysis",
        label="GLMM: доли и счёты со случайными эффектами (экспериментально)",
        group="Сравнение нескольких групп",
        slots={"value": _FACTOR, "trials": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR,
               "covariate": _NUM, "stratum_1": _FACTOR, "stratum_2": _FACTOR,
               "stratum_3": _FACTOR, "exposure": _NUM},
        slot_labels={
            "value": "Отклик: число успехов, счёт или две метки «да/нет»",
            "trials": "Число испытаний m (для долей; необязательно)",
            "factor_a": "Фактор A (необязательно)",
            "factor_b": "Фактор B (необязательно)",
            "covariate": "Ковариата (необязательно)",
            "stratum_1": "Случайный фактор 1 (ферма, блок, особь)",
            "stratum_2": "Случайный фактор 2 (необязательно)",
            "stratum_3": "Случайный фактор 3 (необязательно)",
            "exposure": "Экспозиция: время, площадь, объём (Пуассон; необязательно)",
        },
        params=[
            Param("distribution", "Распределение", "select", "binomial",
                  options=["binomial", "poisson"]),
            Param("link", "Функция связи", "select", "canonical",
                  options=["canonical", "logit", "probit", "cloglog", "log"]),
            Param("n_trials", "Постоянное число испытаний m (если нет колонки)", "number", 0,
                  min=0, max=100000),
            Param("covariate_transform", "Преобразование ковариаты", "select", "none",
                  options=["none", "ln", "log10", "sqrt"]),
            Param("covariate_offset", "Сдвиг c для ковариаты", "float", 0.0, min=0.0, max=1e6),
            Param("interactions", "Взаимодействия", "select", "yes", options=["yes", "no"]),
            Param("random_structure", "Случайные факторы", "select", "crossed",
                  options=["crossed", "nested"]),
            Param("method", "Аппроксимация правдоподобия", "select", "laplace",
                  options=["laplace", "agq"]),
            Param("n_agq", "Узлов квадратуры (один случайный фактор)", "number", 10, min=1,
                  max=50),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            Param("success", "Уровень «успех» (пусто — 1 / yes / да или первый)", "text", ""),
        ],
        description="Случайные интерсепты в биномиальной и пуассоновской GLM: Лаплас или квадратура, оценки приближённые.",
        optional_slots=("trials", "factor_a", "factor_b", "covariate", "stratum_2", "stratum_3",
                        "exposure"),
    ),
    MethodSpec(
        method="ordinal_regression",
        label="Порядковая регрессия (пропорциональные шансы)",
        group="Сравнение нескольких групп",
        slots={"response": _FACTOR, "factor_a": _FACTOR, "factor_b": _FACTOR,
               "covariate": _NUM, "block": _FACTOR},
        slot_labels={
            "response": "Упорядоченный отклик (категории)",
            "factor_a": "Фактор A (необязательно)",
            "factor_b": "Фактор B (необязательно)",
            "covariate": "Ковариата (необязательно)",
            "block": "Колонка блоков (необязательно)",
        },
        params=[
            Param("levels", "Порядок категорий (через запятую; пусто — естественный)", "text", ""),
            Param("link", "Функция связи", "select", "logit", options=["logit", "probit"]),
            Param("covariate_transform", "Преобразование ковариаты", "select", "none",
                  options=["none", "ln", "log10", "sqrt"]),
            Param("covariate_offset", "Сдвиг c для ковариаты", "float", 0.0, min=0.0, max=1e6),
            Param("interactions", "Взаимодействия", "select", "yes", options=["yes", "no"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Упорядоченные исходы (здоров < слабо < сильно): пороги, отношения шансов, LR-тесты.",
        optional_slots=("factor_a", "factor_b", "covariate", "block"),
    ),
    MethodSpec(
        method="curve_in_blocks",
        label="Кривая в блоках и группах: полином или преобразованный x",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "x": _NUM, "block": _FACTOR, "group": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "x": "X (доза, количественная обработка)",
            "block": "Колонка блоков (необязательно)",
            "group": "Колонка групп (необязательно)",
        },
        params=[
            Param("curve", "Вид кривой", "select", "polynomial",
                  options=["polynomial", "transform"]),
            Param("degree", "Порядок полинома q", "number", 2, min=1, max=6),
            Param("x_transform_kind", "Преобразование x", "select", "log10",
                  options=["log10", "ln", "sqrt", "square", "exp", "reciprocal"]),
            Param("x_offset", "Сдвиг c для x", "float", 0.0, min=0.0, max=1000.0),
            Param("x_predict", "Точки предсказания x (через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Кривая отклика на дозу в RCBD: неадекватность, кривые по группам, ДИ для среднего блока.",
        optional_slots=("block", "group"),
    ),
    MethodSpec(
        method="nonlinear_in_blocks",
        label="Нелинейная кривая в блоках и группах",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "x": _NUM, "block": _FACTOR, "group": _FACTOR},
        slot_labels={
            "value": "Числовая колонка",
            "x": "X (доза, количественная обработка)",
            "block": "Колонка блоков (необязательно)",
            "group": "Колонка групп (необязательно)",
        },
        params=[
            Param("model", "Кривая", "select", "exponential",
                  options=["exponential", "inverse_linear", "logistic", "gompertz", "power"]),
            Param("group_model", "Модель групп", "select", "auto",
                  options=["auto", "common", "alpha", "alpha_beta", "all"]),
            Param("x_predict", "Точки предсказания x (через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Экспонента, логистическая и др. в RCBD: общие или отдельные параметры групп, неадекватность.",
        optional_slots=("block", "group"),
    ),
    MethodSpec(
        method="mixed_model",
        label="Смешанная модель (REML)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "factor_c": _FACTOR,
               "stratum_1": _FACTOR, "stratum_2": _FACTOR, "stratum_3": _FACTOR,
               "covariate": _NUM},
        slot_labels={
            "value": "Числовая колонка",
            "factor_a": "Фактор A",
            "factor_b": "Фактор B (необязательно)",
            "factor_c": "Фактор C (необязательно)",
            "stratum_1": "Структура: верхний уровень (блок, ферма)",
            "stratum_2": "Структура: 2-й уровень внутри 1-го (необязательно)",
            "stratum_3": "Структура: 3-й уровень внутри 2-го (необязательно)",
            "covariate": "Ковариата (необязательно)",
        },
        params=[
            Param("covariate_transform", "Трансформация ковариаты", "select", "none",
                  options=["none", "log10", "ln", "sqrt", "logit", "logit_pct"]),
            Param("selection", "Отбор фиксированных членов", "select", "none",
                  options=["none", "backward"]),
            Param("cell_unit", "Строки одного сочетания в блоке — одна делянка", "select", "no", options=["no", "yes"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            _TRANSFORM_NONE,
            Param("offset", "Сдвиг c", "float", 0.0, min=0.0, max=1000.0),
        ],
        description="Несбалансированные и иерархические дизайны: компоненты дисперсии, F (Кенвард–Роджер).",
        optional_slots=("factor_b", "factor_c", "stratum_2", "stratum_3", "covariate"),
    ),
    MethodSpec(
        method="gge_biplot",
        label="GGE-биплот: сорта в разных средах",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка (урожай, признак)",
            "factor_a": "Сорт (генотип)",
            "factor_b": "Среда (место, год)",
            "block": "Повторность внутри среды (необязательно)",
        },
        params=[
            Param("scaling", "Шкалирование сред", "select", "none", options=["none", "sd"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Многосредовые испытания: кто где выиграл, среднее и стабильность, сравнение сред (GGE, SVD).",
        optional_slots=("block",),
    ),
    MethodSpec(
        method="ammi_analysis",
        label="AMMI: сорт × среда",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка (урожай, признак)",
            "factor_a": "Сорт (генотип)",
            "factor_b": "Среда (место, год)",
            "block": "Повторность внутри среды (необязательно)",
        },
        params=[Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2)],
        description="Многосредовые испытания: главные эффекты сорта и среды плюс компоненты взаимодействия (IPCA), стабильность ASV и YSI.",
        optional_slots=("block",),
    ),
    MethodSpec(
        method="stability_regression",
        label="Регрессия стабильности (Эберхарт–Расселл)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка (урожай, признак)",
            "factor_a": "Сорт (генотип)",
            "factor_b": "Среда (место, год)",
            "block": "Повторность внутри среды (необязательно)",
        },
        params=[Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2)],
        description="Отзывчивость сорта на среду (наклон bᵢ Финли–Уилкинсона) и отклонения от линии S²d.",
        optional_slots=("block",),
    ),
    MethodSpec(
        method="heritability",
        label="Наследуемость H² (REML)",
        group="Сравнение нескольких групп",
        slots={"value": _NUM, "factor_a": _FACTOR, "factor_b": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Числовая колонка (урожай, признак)",
            "factor_a": "Сорт (генотип)",
            "factor_b": "Среда (необязательно)",
            "block": "Блок, повторность (необязательно)",
        },
        params=[Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2)],
        description="Компоненты дисперсии, H² стандартная и по Каллису, BLUP сортов, тест σ²g = 0.",
        optional_slots=("factor_b", "block"),
    ),
    MethodSpec(
        method="cohen_kappa",
        label="Каппа Коэна: согласие двух наблюдателей",
        group="Согласие измерений",
        slots={"rater_a": _FACTOR, "rater_b": _FACTOR},
        slot_labels={
            "rater_a": "Оценки первого наблюдателя",
            "rater_b": "Оценки второго наблюдателя (те же объекты)",
        },
        params=[
            Param("weights", "Близкие оценки (для упорядоченных категорий)", "select", "none",
                  options=["none", "linear", "quadratic"]),
            Param("levels", "Порядок категорий (через запятую; пусто — естественный)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Два эксперта, прибора или метода раскладывают одни объекты по категориям: согласие сверх случайного.",
    ),
    MethodSpec(
        method="icc",
        label="ICC: согласие числовых измерений",
        group="Согласие измерений",
        slots={"value": _NUM, "subject": _FACTOR, "rater": _FACTOR},
        slot_labels={
            "value": "Длинная таблица: колонка измерений",
            "subject": "Длинная таблица: объект (растение, проба)",
            "rater": "Длинная таблица: кто или чем измерял",
        },
        optional_slots=("value", "subject", "rater"),
        params=[
            Param("measures", "Колонки измерений, по одной на прибор или наблюдателя", "text", ""),
            Param("kind", "Что считать согласием", "select", "agreement", options=["agreement", "consistency", "oneway"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Два и больше прибора, лаборатории или человека измерили одни объекты: доля разброса от самих объектов.",
    ),
    MethodSpec(
        method="bland_altman",
        label="Бланд–Альтман: можно ли заменить один прибор другим",
        group="Согласие измерений",
        slots={"rater_a": _NUM, "rater_b": _NUM, "unit": _FACTOR},
        slot_labels={
            "rater_a": "Первый прибор или способ измерения",
            "rater_b": "Второй прибор или способ (те же объекты)",
            "unit": "Объект, если его измеряли несколько раз (необязательно)",
        },
        optional_slots=("unit",),
        params=[
            Param("scale", "Что сравнивать", "select", "difference", options=["difference", "ratio"]),
            Param("limit", "Допустимая разница: в единицах измерения, для отношения в % (необязательно)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Два прибора на одних объектах: сдвиг, пределы согласия с ДИ, растёт ли ошибка с величиной.",
    ),
    MethodSpec(
        method="contingency_test",
        label="Таблица сопряжённости: χ² и точный тест Фишера",
        group="Связь переменных",
        slots={"factor_a": _FACTOR, "factor_b": _FACTOR, "count": _NUM},
        slot_labels={
            "factor_a": "Классификация строк",
            "factor_b": "Классификация столбцов",
            "count": "Частота (если строки — ячейки таблицы; необязательно)",
        },
        params=[
            Param("correction", "Поправка Йейтса (только 2 × 2)", "select", "no", options=["no", "yes"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Связь двух классификаций: χ² Пирсона, G², Фишер для 2 × 2, V Крамера, остатки.",
        optional_slots=("count",),
    ),
    MethodSpec(
        method="sampling_scheme_power",
        label="План вложенной выборки: SE и мощность по компонентам дисперсии",
        group="Планирование опыта",
        slots={},
        slot_labels={},
        params=[
            # Примеры — Case Study 19.3 книги (Table 19.4, стр. 534–535).
            Param("components", "Компоненты дисперсии сверху вниз (Блок=…; Единица=…; …)",
                  "text", "", example="Rep=0.0050; Unit=0.0046; Branch=0.0031; Pod=0.0017"),
            Param("schemes", "Схемы: n_T n_R n_1 … через пробел, схемы через ;", "text", "",
                  example="60 3 2 2; 110 3 2 1"),
            Param("delta", "Разность δ для мощности", "float", 0.0, min=0.0, max=1e9),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
            Param("position_terms", "Позиции подуровней — фиксированные члены", "select", "yes",
                  options=["yes", "no"]),
        ],
        description="Сколько единиц брать на каждом уровне: дисперсии страт, SED и мощность схем.",
    ),
    MethodSpec(
        method="spearman_correlation",
        label="Корреляция Спирмена (ранговая)",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "Переменная X", "y": "Переменная Y"},
        params=[_ALTERNATIVE, _REG_CI_LEVEL],
        description="Сила и направление монотонной связи двух переменных по рангам (ρ), ДИ и тест ρ = 0.",
    ),
    MethodSpec(
        method="kendall_correlation",
        label="Корреляция Кендалла и наклон Тейла–Сена",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "Переменная X", "y": "Переменная Y"},
        params=[_ALTERNATIVE, _REG_CI_LEVEL],
        description="Монотонная связь по парам точек (τ) с точным P; для времени — тренд Манна–Кендалла и его наклон.",
    ),
    MethodSpec(
        method="pearson_correlation",
        label="Корреляция Пирсона",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM},
        slot_labels={"x": "Переменная X", "y": "Переменная Y"},
        params=[_ALTERNATIVE, _REG_CI_LEVEL],
        description="Сила и направление линейной связи двух переменных (r) и тест ρ = 0.",
    ),
    MethodSpec(
        method="partial_correlation",
        label="Частная корреляция",
        group="Связь переменных",
        slots={"x": _NUM, "y": _NUM, "group": _FACTOR},
        slot_labels={"x": "Переменная X", "y": "Переменная Y", "group": "Группы, блоки или участки, которые нужно учесть (необязательно)"},
        optional_slots=("group",),
        params=[
            Param("covariates", "Числовые переменные (необязательно)", "text", ""),
            Param("coefficient", "Коэффициент", "select", "pearson", options=["pearson", "spearman"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Связь X и Y, из которой убрано влияние третьих переменных, групп или блоков.",
    ),
    MethodSpec(
        method="kaplan_meier",
        label="Каплан–Мейер и лог-ранговый тест",
        group="Время до события",
        slots={"value": _NUM, "event": _FACTOR, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Время до события или до конца наблюдения",
            "event": "Событие случилось (1/0, да/нет)",
            "group": "Колонка групп (необязательно)",
            "block": "Блоки или страты (необязательно)",
        },
        optional_slots=("group", "block"),
        params=[
            Param("event_value", "Какое значение — событие (пусто — определить)", "text", ""),
            Param("test", "Сравнение кривых", "select", "logrank", options=["logrank", "peto"]),
            Param("correction", "Поправка для пар групп", "select", "holm", options=["holm", "bonferroni", "fdr"]),
            Param("times", "Показать S(t) в моменты времени (через ;)", "text", ""),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Гибель, прорастание, зацветание: кривые S(t) с учётом цензуры, медианы, сравнение групп.",
    ),
    MethodSpec(
        method="cox_regression",
        label="Регрессия Кокса (отношение рисков)",
        group="Время до события",
        slots={"value": _NUM, "event": _FACTOR, "group": _FACTOR, "block": _FACTOR, "unit": _FACTOR},
        slot_labels={
            "value": "Время до события или до конца наблюдения",
            "event": "Событие случилось (1/0, да/нет)",
            "group": "Колонка групп (необязательно)",
            "block": "Блоки или страты (необязательно)",
            "unit": "Чашка, клетка или делянка с несколькими объектами (необязательно)",
        },
        optional_slots=("group", "block", "unit"),
        params=[
            Param("covariates", "Числовые переменные (необязательно)", "text", ""),
            Param("reference", "Опорная группа (пусто — контроль или первая)", "text", ""),
            Param("event_value", "Какое значение — событие (пусто — определить)", "text", ""),
            Param("correction", "Поправка для пар групп", "select", "holm", options=["holm", "bonferroni", "fdr"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Во сколько раз чаще наступает событие: группы вместе с дозой, массой, температурой.",
    ),
    MethodSpec(
        method="censored_regression",
        label="Группы и регрессия с пределом обнаружения (Тобит)",
        group="Предел обнаружения",
        slots={"value": _FACTOR, "below": _FACTOR, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Измерение («<0.05» — ниже предела)",
            "below": "Признак «ниже предела», если он в отдельной колонке (необязательно)",
            "group": "Колонка групп (необязательно)",
            "block": "Блоки (необязательно)",
        },
        optional_slots=("below", "group", "block"),
        params=[
            Param("lod", "Предел обнаружения: числа не больше него — «ниже предела» (пусто — из ячеек «<…»)", "text", ""),
            Param("distribution", "Распределение", "select", "lognormal", options=["lognormal", "normal"]),
            Param("covariates", "Числовые переменные (необязательно)", "text", ""),
            Param("control", "Контроль: сравнить группы только с ним (пусто — все пары)", "text", ""),
            Param("below_value", "Какое значение признака — «ниже предела» (пусто — определить)", "text", ""),
            Param("correction", "Поправка для пар групп", "select", "holm", options=["holm", "bonferroni", "fdr"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Остатки пестицидов, металлы, микотоксины: средние и сравнение групп, когда часть значений «<0.05».",
    ),
    MethodSpec(
        method="censored_km",
        label="Каплан–Мейер с пределом обнаружения",
        group="Предел обнаружения",
        slots={"value": _FACTOR, "below": _FACTOR, "group": _FACTOR, "block": _FACTOR},
        slot_labels={
            "value": "Измерение («<0.05» — ниже предела)",
            "below": "Признак «ниже предела», если он в отдельной колонке (необязательно)",
            "group": "Колонка групп (необязательно)",
            "block": "Блоки (необязательно)",
        },
        optional_slots=("below", "group", "block"),
        params=[
            Param("lod", "Предел обнаружения: числа не больше него — «ниже предела» (пусто — из ячеек «<…»)", "text", ""),
            Param("thresholds", "Доля проб выше порогов, например ПДК (через ;)", "text", ""),
            Param("rank_test", "Сравнение групп", "select", "peto", options=["peto", "logrank"]),
            Param("below_value", "Какое значение признака — «ниже предела» (пусто — определить)", "text", ""),
            Param("correction", "Поправка для пар групп", "select", "holm", options=["holm", "bonferroni", "fdr"]),
            Param("alpha", "Уровень значимости α", "float", 0.05, min=0.001, max=0.2),
        ],
        description="Медианы, доля проб выше ПДК и сравнение групп со значениями «<0.05» — без выбора распределения.",
    ),
    MethodSpec(
        method="cluster_analysis",
        label="Иерархический кластерный анализ (Уорд)",
        group="Связь переменных",
        slots={"label": _FACTOR, "group": _FACTOR},
        slot_labels={"label": "Метки объектов (необязательно; при повторах — средние по метке)",
                     "group": "Известные группы для сравнения (необязательно)"},
        optional_slots=("label", "group"),
        params=[
            Param("variables", "Колонки (пусто — все числовые)", "text", ""),
            Param("scale", "Шкала", "select", "correlation", options=["correlation", "covariance"]),
            Param("linkage", "Способ связи", "select", "ward", options=["ward", "average", "complete"]),
            Param("k", "Число кластеров", "select", "0", options=["0", *map(str, range(2, 11))]),
        ],
        description="Дендрограмма, число кластеров по силуэту, портреты кластеров, сравнение с группами.",
    ),
    MethodSpec(
        method="principal_components",
        label="Главные компоненты (PCA)",
        group="Связь переменных",
        slots={"group": _FACTOR},
        slot_labels={"group": "Колонка групп (необязательно, только цвет точек)"},
        optional_slots=("group",),
        params=[
            Param("variables", "Колонки (пусто — все числовые)", "text", ""),
            Param("scale", "Шкала", "select", "correlation", options=["correlation", "covariance"]),
        ],
        description="Структура многих числовых колонок: собственные значения, нагрузки, биплот.",
    ),
]
CATALOG = [_with_field(spec) for spec in CATALOG]


def _columns_by_type(profiles: list[ColumnProfile]) -> dict[ColumnType, list[str]]:
    """Сгруппировать имена колонок по определённому типу."""
    result: dict[ColumnType, list[str]] = {}
    for profile in profiles:
        result.setdefault(profile.detected_type, []).append(profile.name)
    return result


def _eligible(
    by_type: dict[ColumnType, list[str]], col_type: ColumnType | tuple[ColumnType, ...]
) -> list[str]:
    """Колонки, подходящие слоту с одним или несколькими допустимыми типами."""
    types = col_type if isinstance(col_type, tuple) else (col_type,)
    return [name for t in types for name in by_type.get(t, [])]


_MULTI_VARIATE = frozenset({"multiple_regression", "regression_subsets", "stepwise_selection",
                            "model_cross_validation", "response_surface", "path_analysis"})


# Методы, которые сами берут числовые колонки из таблицы: сколько их нужно, чтобы расчёт был возможен.
_MIN_NUMERIC = {"describe_all": 1, "cluster_analysis": 1, "batch_group_comparison": 1, "principal_components": 2, "icc": 2,
                "manova": 2, "discriminant_analysis": 2}


def _slot_satisfiable(
    spec: MethodSpec, by_type: dict[ColumnType, list[str]]
) -> bool:
    """Хватает ли колонок нужных типов для метода.

    Для регрессии нужны две числовые колонки (x и y — разные слоты, но
    один тип), поэтому одного столбца мало. Сводная статистика без слотов
    работает по всем числовым — требует хотя бы одну.
    """
    have_numeric = len(by_type.get(_NUM, []))
    if have_numeric < _MIN_NUMERIC.get(spec.method, 0):
        return False
    if spec.method in ("sampling_scheme_power", "replication_plan", "split_plot_plan"):  # без данных
        return True
    if spec.method in _MULTI_VARIATE:  # отклик и не меньше двух x (гл. 14)
        return have_numeric >= 3
    if spec.method == "regression_with_groups":  # отклик, x и группы (гл. 15)
        return have_numeric >= 2 and (bool(by_type.get(_CAT)) or have_numeric >= 3)
    required = {k: t for k, t in spec.slots.items() if k not in spec.optional_slots}
    needed_numeric = sum(1 for t in required.values() if t == _NUM)
    if have_numeric < needed_numeric:
        return False
    if _CAT in required.values() and not by_type.get(_CAT):
        return False
    # Каждому обязательному слоту нужна своя колонка: хватает ли подходящих в сумме.
    eligible = {name for t in required.values() for name in _eligible(by_type, t)}
    return len(eligible) >= len(required)


def available_methods(
    profiles: list[ColumnProfile], lang: str = "ru"
) -> list[dict[str, Any]]:
    """Каталог методов, применимых к данному составу колонок.

    Метод показывается, только если есть колонки нужных типов. Порядок —
    по группам из GROUPS. Строки переводятся на указанный язык.
    """
    by_type = _columns_by_type(profiles)
    applicable = [
        spec for spec in CATALOG if _slot_satisfiable(spec, by_type)
    ]
    group_order = {name: i for i, name in enumerate(GROUPS)}
    applicable.sort(key=lambda s: group_order.get(s.group, 999))
    return [spec.to_dict(profiles, lang) for spec in applicable]
