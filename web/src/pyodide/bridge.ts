/**
 * Мост между JS и расчётным ядром на Python.
 *
 * ЕДИНСТВЕННАЯ точка вызова Python из интерфейса. Python исполняется в
 * Web Worker'е (runtime.ts, worker.ts); при добавлении других бэкендов
 * меняется только мост и рантайм — компоненты UI вызывают те же функции.
 *
 * Обмен идёт через JSON: граница остаётся чистой, JS получает обычные
 * объекты, нет утечек памяти от Python-прокси. Разобранная таблица живёт
 * в Python-глобальных и не гоняется туда-обратно при каждом расчёте.
 */

import { CORE_COPY, PRIORITY, type Priority } from "./protocol";
import { runPython, setWarmModules } from "./runtime";

export type Severity = "info" | "warning" | "error";

export interface Warning {
  code: string;
  message: string;
  severity: Severity;
  params?: Record<string, unknown>;
}

export interface Estimate {
  name: string;
  value: number;
  ci_lower: number | null;
  ci_upper: number | null;
  ci_level: number | null;
  std_error: number | null;
}

/** Зеркало StatResult из core/report/schema.py */
export interface StatResult {
  method: string;
  estimates: Estimate[];
  statistics: Record<string, number>;
  p_value: number | null;
  warnings: Warning[];
  parameters: Record<string, unknown>;
  n: number | null;
  seed: number | null;
  data_quality: Record<string, unknown> | null;
}

export interface CoreMsg {
  code: string;
  message: string;
  params?: Record<string, unknown>;
}

export interface DialectInfo {
  encoding: string;
  encoding_confidence: number;
  delimiter: string;
  delimiter_confidence: number;
  decimal: string;
  has_header: boolean;
  n_columns: number;
  notes: CoreMsg[];
}

export type ColumnType = "numeric" | "date" | "categorical" | "id" | "empty";

export interface ColumnProfile {
  name: string;
  detected_type: ColumnType;
  confidence: number;
  n_total: number;
  n_missing: number;
  missing_ratio: number;
  n_type_mismatch: number;
  mismatch_examples: string[];
  mismatch_cells: Array<{ row: number; value: string }>;
  date_formats: Record<string, number>;
  n_unique: number;
  n_duplicates: number;
  likely_categorical: boolean;
  likely_id: boolean;
  issues: Array<{
    code: string;
    message: string;
    params?: Record<string, unknown>;
  }>;
}

export interface QualitySummary {
  verdict: "ok" | "warnings" | "problems";
  n_rows: number;
  n_columns: number;
  n_missing: number;
  n_type_mismatch: number;
  problem_ratio: number;
  problem_columns: string[];
  top_issues: Array<{
    column: string;
    code: string;
    message: string;
    params?: Record<string, unknown>;
  }>;
}

export interface MethodParam {
  name: string;
  label: string;
  kind: "number" | "select" | "float" | "text";
  default: string | number;
  options: string[];
  min: number | null;
  max: number | null;
  from_summary: string;
  /** Пример значения текстового поля (подсказка и кнопка «Подставить пример»). */
  example?: string;
}

export interface MethodSuggestion {
  method: string;
  label: string;
  group: string;
  needs: Record<string, string[]>;
  slot_labels: Record<string, string>;
  params: MethodParam[];
  n_groups: number | null;
  description: string;
  /** Слоты, которые можно оставить пустыми (третий фактор, блок). */
  optional_slots: string[];
}

export interface ParsedTable {
  dialect: DialectInfo;
  header: string[];
  preview_rows: string[][];
  profiles: ColumnProfile[];
  n_rows: number;
  warnings: CoreMsg[];
  quality: QualitySummary;
  summary_values: Record<string, Record<string, number>>;
  usability: { ok: boolean; reason: string | null };
  suggestions: MethodSuggestion[];
}

/** Какие колонки нужны методу. */
export interface ColumnSelection {
  value?: string;
  group?: string;
  x?: string;
  y?: string;
  before?: string;
  after?: string;
  block?: string;
  unit?: string;
  /** Повторные измерения: условие и объект. */
  condition?: string;
  subject?: string;
  factor_a?: string;
  factor_b?: string;
  factor_c?: string;
  member?: string;
  row?: string;
  column?: string;
  whole_plot?: string;
  extraneous?: string;
  covariate?: string;
  stratum_1?: string;
  stratum_2?: string;
  stratum_3?: string;
  trials?: string;
  exposure?: string;
  count?: string;
  response?: string;
  /** Время до события: колонка «событие случилось». */
  event?: string;
  /** Каппа Коэна: оценки двух наблюдателей. */
  rater_a?: string;
  /** ICC, длинная таблица: кто или чем измерял. */
  rater?: string;
  rater_b?: string;
  /** Регрессия с автокорреляцией: порядок во времени (число или дата). */
  time?: string;
  /** Предел обнаружения: колонка-признак «ниже предела». */
  below?: string;
  /** Метки объектов кластерного анализа (сорт, образец). */
  label?: string;
  /** Расположение делянки на поле — только для карты остатков. */
  field_row?: string;
  field_col?: string;
}

const METHOD_MODULES: Record<string, string> = {
  describe_all: "core.stats.descriptive",
  kaplan_meier: "core.stats.survival",
  cox_regression: "core.stats.cox",
  censored_regression: "core.stats.tobit",
  censored_km: "core.stats.censored_km",
  serial_regression: "core.stats.serial",
  cohen_kappa: "core.stats.kappa",
  icc: "core.stats.icc",
  bland_altman: "core.stats.bland_altman",
  cochran_q: "core.stats.cochran",
  partial_correlation: "core.stats.partial",
  kendall_correlation: "core.stats.kendall",
  mean_ci: "core.stats.descriptive",
  one_sample_t: "core.stats.hypothesis",
  two_sample_t: "core.stats.hypothesis",
  mann_whitney: "core.stats.hypothesis",
  paired_t: "core.stats.hypothesis",
  wilcoxon: "core.stats.hypothesis",
  one_way_anova: "core.stats.anova",
  tukey_hsd: "core.stats.anova",
  kruskal_wallis: "core.stats.anova",
  welch_anova: "core.stats.oneway",
  rm_anova: "core.stats.repeated",
  spearman_correlation: "core.stats.correlation",
  one_sample_wilcoxon: "core.stats.hypothesis",
  friedman: "core.stats.friedman",
  mcnemar_test: "core.stats.proportions",
  two_proportions: "core.stats.proportions",
  one_proportion: "core.stats.proportions",
  simple_effects: "core.stats.simple_effects",
  chi2_goodness_of_fit: "core.stats.goodness_of_fit",
  scheffe_test: "core.stats.oneway",
  treatment_means: "core.stats.anova",
  anova_permutation_test: "core.stats.anova_checks",
  bartlett_test: "core.stats.anova_checks",
  anova_residuals: "core.stats.anova_checks",
  transformed_means: "core.stats.transforms",
  rcbd_anova: "core.stats.blocking",
  rcbd_subsampling_anova: "core.stats.blocking",
  factorial_anova: "core.stats.factorial",
  nested_anova: "core.stats.factorial",
  treatment_contrasts: "core.stats.contrasts",
  polynomial_contrasts: "core.stats.contrasts",
  mean_comparisons: "core.stats.multcomp",
  batch_group_comparison: "core.stats.batch",
  manova: "core.stats.manova",
  discriminant_analysis: "core.stats.lda",
  cluster_analysis: "core.stats.cluster",
  principal_components: "core.stats.pca",
  latin_square_anova: "core.stats.designs",
  split_plot_anova: "core.stats.designs",
  strip_plot_anova: "core.stats.strip_plot",
  bibd_anova: "core.stats.designs",
  replication_power: "core.stats.power",
  equivalence_test: "core.stats.power",
  regression_details: "core.stats.linear_regression",
  inverse_prediction: "core.stats.linear_regression",
  regression_diagnostics: "core.stats.regression_checks",
  x_transform_regression: "core.stats.curves",
  polynomial_regression: "core.stats.curves",
  trigonometric_regression: "core.stats.curves",
  nonlinear_regression: "core.stats.nonlinear",
  curve_comparison: "core.stats.nonlinear",
  smooth_curve: "core.stats.smoothing",
  response_surface: "core.stats.response_surface",
  regression_cross_validation: "core.stats.regression_checks",
  multiple_regression: "core.stats.multiple_regression",
  path_analysis: "core.stats.path_analysis",
  regression_subsets: "core.stats.multiple_regression",
  stepwise_selection: "core.stats.multiple_regression",
  model_cross_validation: "core.stats.multiple_regression",
  regression_with_groups: "core.stats.regression_groups",
  blocked_regression: "core.stats.ancova",
  ancova: "core.stats.ancova",
  mixed_model: "core.stats.mixed",
  glm_analysis: "core.stats.glm",
  beta_regression: "core.stats.beta_regression",
  count_regression: "core.stats.counts",
  glmm_analysis: "core.stats.glmm",
  ordinal_regression: "core.stats.categorical",
  contingency_test: "core.stats.categorical",
  gge_biplot: "core.stats.gge",
  ammi_analysis: "core.stats.ammi",
  stability_regression: "core.stats.stability",
  heritability: "core.stats.heritability",
  alpha_lattice_anova: "core.stats.alpha_lattice",
  augmented_rcbd: "core.stats.augmented",
  frequency_table: "core.stats.frequency",
  describe_by_group: "core.stats.group_summary",
  sampling_scheme_power: "core.stats.sampling",
  replication_plan: "core.stats.power_plan",
  split_plot_plan: "core.stats.power_plan",
  curve_in_blocks: "core.stats.curve_designs",
  nonlinear_in_blocks: "core.stats.curve_designs",
  unbalanced_anova: "core.stats.unbalanced",
  simple_linear_regression: "core.stats.regression",
  pearson_correlation: "core.stats.correlation",
  diagnose: "core.stats.diagnostics",
  normality_test: "core.stats.diagnostics",
};

// Фоновый импорт модулей ядра после загрузки: первый расчёт не ждёт импортов
// (в браузере до 2 с). Распознаватели карты — тоже: их зовут при выборе колонок.
setWarmModules([
  "core.validation.parser",
  "core.runner",
  "core.validation.recognizers",
  "core.validation.recognizers_computed",
  "core.stats.plotsummary",
  ...Object.values(METHOD_MODULES),
]);

/** Методы, которым нужна числовая колонка + колонка групп. */
const GROUPED_METHODS = new Set([
  "one_way_anova",
  "welch_anova",
  "scheffe_test",
  "treatment_means",
  "anova_permutation_test",
  "bartlett_test",
  "anova_residuals",
  "transformed_means",
  "kruskal_wallis",
  "tukey_hsd",
  "two_sample_t",
  "mann_whitney",
]);

/** Методы, которым нужны две числовые колонки. */
const XY_METHODS = new Set([
  "simple_linear_regression",
  "pearson_correlation",
  "spearman_correlation",
  "kendall_correlation",
  "regression_details",
  "inverse_prediction",
  "regression_diagnostics",
  "regression_cross_validation",
  "x_transform_regression",
  "polynomial_regression",
  "trigonometric_regression",
  "nonlinear_regression",
  "curve_comparison",
  "smooth_curve",
]);

/** Блочные дизайны: отклик, варианты, блоки (и делянки) построчно. */
const BLOCKED_METHODS = new Set(["rcbd_anova", "rcbd_subsampling_anova"]);

/** Структуры вариантов (гл. 8): слоты передаются по имени, пустые — пропускаются. */
const STRUCTURED_METHODS = new Set([
  "factorial_anova",
  "rm_anova",
  "friedman",
  "simple_effects",
  "nested_anova",
  "treatment_contrasts",
  "polynomial_contrasts",
  "mean_comparisons",
  "latin_square_anova",
  "split_plot_anova",
  "strip_plot_anova",
  "bibd_anova",
  "replication_power",
  "equivalence_test",
  "unbalanced_anova",
  "blocked_regression",
  "ancova",
  "mixed_model",
  "glm_analysis",
  "beta_regression",
  "count_regression",
  "glmm_analysis",
  "describe_by_group",
  "curve_in_blocks",
  "nonlinear_in_blocks",
  "gge_biplot",
  "ammi_analysis",
  "stability_regression",
  "heritability",
  "alpha_lattice_anova",
  "augmented_rcbd",
]);

/** Методы, где все слоты — метки строк (категории, частоты как текст): гл. 18.4. */
const CATEGORICAL_METHODS = new Set([
  "contingency_test",
  "ordinal_regression",
  "frequency_table",
  "mcnemar_test",
  "two_proportions",
  "one_proportion",
  "chi2_goodness_of_fit",
  "kaplan_meier",
]);

/** Множественная регрессия (гл. 14): отклик y и все числовые колонки, выровненные по строкам. */
const MULTI_METHODS = new Set([
  "multiple_regression",
  "regression_subsets",
  "stepwise_selection",
  "model_cross_validation",
  "response_surface",
]);

/** Регрессия с группами (гл. 15): как multi, плюс колонка групп по строкам. */
const MULTI_GROUP_METHODS = new Set(["regression_with_groups"]);
/** Одна группировка × много откликов: метод берёт колонки откликов из таблицы сам. */
const BATCH_METHODS = new Set(["batch_group_comparison", "manova", "discriminant_analysis"]);
/** Много числовых колонок без отклика (PCA): метод берёт их из таблицы, группа — по желанию. */
const MULTIVARIATE_METHODS = new Set(["principal_components"]);
/** Кластеры: метки и группы — по желанию. */
const CLUSTER_METHODS = new Set(["cluster_analysis"]);
/** Отклик и признаки-причины; сорт — по желанию (расчёт по средним). */
const PATH_METHODS = new Set(["path_analysis"]);
/** Слоты уходят именами колонок вместе с таблицей. */
const TABLE_METHODS = new Set(["cox_regression", "censored_regression", "censored_km", "serial_regression", "cohen_kappa", "icc", "bland_altman", "cochran_q", "partial_correlation"]);

/** Парные методы: две числовые колонки как связанные измерения (до/после). */
const PAIRED_METHODS = new Set(["paired_t", "wilcoxon"]);

/** Выполнить Python-код с переменными, вернуть разобранный JSON. */
async function runJson<T>(
  code: string,
  variables: Record<string, string> = {},
  priority: Priority = PRIORITY.user,
): Promise<T> {
  try {
    return JSON.parse(await runPython<string>(code, variables, { priority })) as T;
  } catch (error) {
    throw pythonError(error);
  }
}

/** Ошибка Python → короткое сообщение; отмену (CancelledError) не трогаем. */
function pythonError(error: unknown): Error {
  if (error instanceof Error && error.name === "CancelledError") return error;
  return new Error(formatPythonError(error));
}

/**
 * Разобрать загруженный файл: детекция, парсинг, профили колонок.
 * Таблица сохраняется в Python и переиспользуется всеми расчётами.
 */
export async function parseFile(
  bytes: Uint8Array,
  overrides: Partial<{
    encoding: string;
    delimiter: string;
    decimal: string;
    has_header: boolean;
    type_overrides: Record<string, ColumnType>;
    lang: string;
  }> = {},
): Promise<ParsedTable> {
  const lang = overrides.lang ?? "ru";
  // lang не входит в аргументы parse_file — вынимаем его отдельно.
  const parseOverrides = { ...overrides };
  delete parseOverrides.lang;

  const code = `
import builtins, json
from core.validation.parser import parse_file, suggest_methods

_overrides = json.loads(__overrides_json)
_raw = __file_bytes
if hasattr(_raw, "to_py"):
    _raw = _raw.to_py()
_table = parse_file(bytes(_raw), **_overrides)
builtins.__biostat_table = _table
builtins.__biostat_raw = bytes(_raw)  # для выгрузки в скрипт: данные — текст этого файла

_payload = _table.to_dict()
_payload["suggestions"] = suggest_methods(_table.profiles, ${JSON.stringify(lang)})
# Каждый слот каждого метода несёт полный список подходящих колонок: на 50 000
# колонках это 79 МБ одних и тех же имён и 58 с json.dumps в Pyodide. Уникальный
# список отправляется один раз, слот хранит его номер (аудит 03-05).
_lists = {}
for _sug in _payload["suggestions"]:
    _sug["needs"] = {_slot: _lists.setdefault(tuple(_names), len(_lists))
                     for _slot, _names in _sug["needs"].items()}
_payload["column_lists"] = [list(_names) for _names in _lists]
json.dumps(_payload, ensure_ascii=False)
`;
  try {
    // restore: после отмены (перезапуска Worker'а) таблица разбирается заново.
    const raw = await runPython<string>(
      code,
      { __overrides_json: JSON.stringify(parseOverrides), __file_bytes: bytes },
      { restore: true },
    );
    return unpackColumnLists(JSON.parse(raw));
  } catch (error) {
    throw pythonError(error);
  }
}

/**
 * Подписи методов на другом языке для уже разобранной таблицы — без повторного
 * разбора файла (смена языка: выбор метода и результат остаются).
 */
export async function tableSuggestions(lang: string): Promise<MethodSuggestion[]> {
  const raw = await runPython<string>(`
import builtins, json
from core.validation.parser import suggest_methods
_payload = {"suggestions": suggest_methods(builtins.__biostat_table.profiles, ${JSON.stringify(lang)})}
_lists = {}
for _sug in _payload["suggestions"]:
    _sug["needs"] = {_slot: _lists.setdefault(tuple(_names), len(_lists))
                     for _slot, _names in _sug["needs"].items()}
_payload["column_lists"] = [list(_names) for _names in _lists]
json.dumps(_payload, ensure_ascii=False)
`, {}, { restore: true });
  return unpackColumnLists(JSON.parse(raw)).suggestions;
}

let runtimeCache: Promise<Record<string, string>> | null = null;

/** Версии Pyodide и пакетов расчёта — один раз за сессию (задание P4, provenance). */
export function runtimeVersions(): Promise<Record<string, string>> {
  runtimeCache ??= runJson<Record<string, string>>(`
import json, pyodide, numpy, scipy, pandas, statsmodels
json.dumps({"pyodide": pyodide.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "pandas": pandas.__version__, "statsmodels": statsmodels.__version__})
`).catch((e) => {
    runtimeCache = null;
    throw e;
  });
  return runtimeCache;
}

/** Номера списков колонок → сами списки (один массив на все слоты с тем же списком). */
export function unpackColumnLists(
  packed: Omit<ParsedTable, "suggestions"> & {
    suggestions: Array<Omit<MethodSuggestion, "needs"> & { needs: Record<string, number> }>;
    column_lists: string[][];
  },
): ParsedTable {
  const { column_lists: lists, ...rest } = packed;
  return {
    ...rest,
    suggestions: rest.suggestions.map((sug) => ({
      ...sug,
      needs: Object.fromEntries(Object.entries(sug.needs).map(([slot, i]) => [slot, lists[i]])),
    })),
  } as ParsedTable;
}

/** Методы планирования без файла: вызов без колонок. */
const NO_DATA_METHODS = new Set(["sampling_scheme_power", "replication_plan", "split_plot_plan"]);

/** Вид вызова метода в core/runner.py: как роли превращаются в аргументы функции. */
export function methodKind(method: string): string {
  return (
    method === "describe_all"
      ? "summary"
      : NO_DATA_METHODS.has(method)
        ? "planning"
      : BLOCKED_METHODS.has(method)
        ? "blocked"
      : STRUCTURED_METHODS.has(method)
        ? "structured"
      : CATEGORICAL_METHODS.has(method)
        ? "categorical"
      : MULTI_METHODS.has(method)
        ? "multi"
      : MULTI_GROUP_METHODS.has(method)
        ? "multi_group"
      : BATCH_METHODS.has(method)
        ? "batch"
      : MULTIVARIATE_METHODS.has(method)
        ? "multivariate"
      : CLUSTER_METHODS.has(method)
        ? "clusters"
      : PATH_METHODS.has(method)
        ? "path"
      : TABLE_METHODS.has(method)
        ? "by_table"
      : GROUPED_METHODS.has(method)
        ? method === "two_sample_t" || method === "mann_whitney"
          ? "two_groups"
          : "many_groups"
        : XY_METHODS.has(method)
          ? "xy"
          : PAIRED_METHODS.has(method)
            ? "paired"
            : "single"
  );
}

/** Последний успешный вызов метода — для выгрузки в скрипт. */
export interface MethodCall {
  method: string; module: string; kind: string;
  columns: ColumnSelection; kwargs: Record<string, unknown>;
}
let lastCall: MethodCall | null = null;

/** Снимок последнего вызова — для записи журнала (выгрузка журнала в ноутбук). */
export function currentCall(): MethodCall | null {
  return lastCall ? { ...lastCall, columns: { ...lastCall.columns }, kwargs: { ...lastCall.kwargs } } : null;
}

/** Запустить статистический метод на колонках разобранной таблицы. */
export async function runMethod(
  method: string,
  columns: ColumnSelection,
  kwargs: Record<string, unknown> = {},
): Promise<StatResult> {
  const modulePath = METHOD_MODULES[method];
  if (!modulePath) throw new Error(`Неизвестный метод: ${method}`);

  const kind = methodKind(method);

  const code = `
import builtins, json
from core.runner import rows_used, run_method

_table = getattr(builtins, "__biostat_table", None)  # None: планирование без файла
_cols = json.loads(__columns_json)
_kind = ${JSON.stringify(kind)}
_result = run_method(_table, "${method}", _cols, json.loads(__kwargs_json),
                     module="${modulePath}", kind=_kind)
builtins.__biostat_rows = rows_used(_table, _cols, _result, _kind)
builtins.__biostat_last = _result
json.dumps(_result.to_dict(), ensure_ascii=False)
`;
  lastCall = null;
  const result = await runJson<StatResult>(code, {
    __columns_json: JSON.stringify(columns),
    __kwargs_json: JSON.stringify(kwargs),
  });
  lastCall = { method, module: modulePath, kind, columns: { ...columns }, kwargs: { ...kwargs } };
  return result;
}

/** Прогон журнала для выгрузки: снимок вызова, результат сайта, подписи и заметки журнала. */
export interface JournalRun {
  method: string; label: string; module: string; kind: string;
  columns: ColumnSelection; params: Record<string, unknown>; overrides: Record<string, string>;
  result: StatResult; labels: Record<string, Record<string, string>>;
  stat: string | null; time: string; notes: string[];
}

/** Пункт отчёта автопилота: код и числа; текст собирает сайт на языке интерфейса. */
export interface ApNote { code: string; params: Record<string, any> }

/** Прогон автопилота: метод, вызов ядра, роль в отчёте и результат. */
export interface ApStep {
  method: string; module: string; kind: string; columns: ColumnSelection;
  params: Record<string, unknown>; role: "main" | "pairs" | "companion" | "diagnostics";
  leaf: string | null; result: StatResult;
}

/** Отчёт автопилота (core/autopilot.py, run). */
export interface AutopilotReport {
  goal: "compare" | "relate" | "mcompare" | "structure" | "survival" | "agreement";
  /** responses — отклики сводной таблицы (их больше одного) или колонки многомерной цели. */
  options: { use_block: boolean; comparisons: string; alpha: number; context: string; responses?: string[] };
  steps: ApStep[];
  decisions: ApNote[];
  data: { rows: number; missing: Record<string, number>; unused_numeric: string[] };
  means: { level: string; mean: number; se: number | null; n: number; letter: string | null; se_basis: "group" | "model" }[];
  checks: ApNote[];
  conclusions: ApNote[];
  limitations: ApNote[];
}

/** До запуска: блок, найденный картой, контроль, число уровней (core/autopilot.py, prepare). */
export interface AutopilotPrep {
  block: string | null; block_source: "role" | "B1.8" | "B1.1" | null; control: string | null;
  levels: number | null;
  /** Время до события: колонка чашек, клеток или делянок внутри групп, значения события и догадка, какое из них «случилось». */
  unit?: string | null; event_levels?: string[]; event_value?: string | null;
  /** Проверка измерений: колонки приборов или наблюдателей, видные по именам. */
  columns?: string[];
  /** Сравнение групп: колонки, скрещённые с группами, — кандидаты во второй фактор. */
  factors?: string[];
  /** Блок сравнения групп опознан по имени колонки, а не угадан по раскладке. */
  block_named?: boolean;
}

export async function prepareAutopilot(goal: string, roles: ColumnSelection): Promise<AutopilotPrep> {
  return runJson<AutopilotPrep>(`
import builtins, json
from core.autopilot import prepare
json.dumps(prepare(builtins.__biostat_table, __goal, json.loads(__roles_json)))
`, { __goal: goal, __roles_json: JSON.stringify(roles) });
}

export async function runAutopilot(
  goal: string, roles: ColumnSelection, options: Record<string, unknown>,
): Promise<AutopilotReport> {
  return runJson<AutopilotReport>(`
import builtins, json
from core.autopilot import run
_keep = []
_report = run(builtins.__biostat_table, __goal, json.loads(__roles_json), json.loads(__opts_json), keep=_keep)
builtins.__biostat_ap_results = _keep  # объекты шагов: графики отчёта (autopilotPlots)
json.dumps(_report, default=str, ensure_ascii=False)
`, { __goal: goal, __roles_json: JSON.stringify(roles), __opts_json: JSON.stringify(options) });
}

/**
 * Графики шага автопилота: тот же код, что у ручного результата (getPlotData), на объекте
 * шага; «последний результат» ручного режима сохраняется и возвращается.
 */
export function autopilotPlots(index: number, step: ApStep): Promise<PlotBundle> {
  // По одному: подмена «последнего результата» не должна перемешаться у двух вызовов.
  const next = apPlotQueue.then(() => plotsOfStep(index, step));
  apPlotQueue = next.catch(() => undefined);
  return next;
}

let apPlotQueue: Promise<unknown> = Promise.resolve();

async function plotsOfStep(index: number, step: ApStep): Promise<PlotBundle> {
  await runPython<string>(`
import builtins, json
from core.runner import rows_used
builtins.__biostat_saved = (getattr(builtins, "__biostat_last", None), getattr(builtins, "__biostat_rows", None))
_r = builtins.__biostat_ap_results[int(__i)]
builtins.__biostat_last = _r
builtins.__biostat_rows = rows_used(builtins.__biostat_table, json.loads(__cols), _r, __kind)
"ok"
`, { __i: String(index), __cols: JSON.stringify(step.columns), __kind: step.kind });
  try {
    return await getPlotData(step.method, step.columns);
  } finally {
    await runPython<string>(`
import builtins
builtins.__biostat_last, builtins.__biostat_rows = builtins.__biostat_saved
"ok"
`, {});
  }
}

/** Методы с R-шаблоном (core/export_r.py, TEMPLATES): у их результата активна кнопка «R-скрипт». */
export const R_METHODS = new Set([
  "one_way_anova", "welch_anova", "two_sample_t", "rcbd_anova", "factorial_anova",
  "simple_linear_regression", "tukey_hsd", "mean_comparisons", "batch_group_comparison",
  "kruskal_wallis", "principal_components", "manova", "discriminant_analysis",
  "cluster_analysis", "strip_plot_anova", "stability_regression",
  "heritability", "alpha_lattice_anova", "augmented_rcbd", "path_analysis", "kaplan_meier",
  "cox_regression", "censored_regression", "censored_km",
  "serial_regression", "cohen_kappa", "icc", "bland_altman", "cochran_q", "partial_correlation", "kendall_correlation",
  "describe_all", "describe_by_group", "mean_ci", "normality_test", "one_sample_t",
  "paired_t", "wilcoxon", "one_sample_wilcoxon", "mann_whitney", "one_proportion",
  "two_proportions", "mcnemar_test", "chi2_goodness_of_fit", "contingency_test", "frequency_table",
  "pearson_correlation", "spearman_correlation", "bartlett_test", "rm_anova", "friedman",
  "treatment_means", "scheffe_test", "anova_permutation_test", "anova_residuals",
  "transformed_means", "treatment_contrasts", "polynomial_contrasts", "equivalence_test",
  "rcbd_subsampling_anova", "simple_effects", "nested_anova", "latin_square_anova",
  "split_plot_anova", "bibd_anova", "unbalanced_anova", "replication_power",
  "replication_plan", "split_plot_plan", "sampling_scheme_power",
  "regression_details", "inverse_prediction", "regression_diagnostics", "regression_cross_validation",
  "x_transform_regression", "polynomial_regression", "trigonometric_regression", "nonlinear_regression",
  "smooth_curve", "curve_comparison", "multiple_regression", "regression_subsets",
  "stepwise_selection", "model_cross_validation", "response_surface", "regression_with_groups",
  "blocked_regression", "ancova",
  "glm_analysis", "count_regression", "beta_regression", "ordinal_regression", "glmm_analysis",
  "mixed_model", "curve_in_blocks", "nonlinear_in_blocks", "gge_biplot", "ammi_analysis",
]);

/** Текст .R: журнал прогонов средствами R со сверкой чисел BioStat (core/export_r.py). */
export async function exportR(
  runs: JournalRun[], meta: { file: string | null; rows: number | null; lang: string },
): Promise<string> {
  return runJson<string>(`
import builtins, json
from core.export_r import r_script
_runs = json.loads(__runs_json)
_meta = json.loads(__meta_json)
json.dumps(r_script(getattr(builtins, "__biostat_table", None), getattr(builtins, "__biostat_raw", None), _runs, _meta, _meta["lang"]))
`, { __runs_json: JSON.stringify(runs), __meta_json: JSON.stringify(meta) });
}

/** Архив «ноутбук журнала» (core/export_journal.py): прогоны повторяются, вывод — в ячейках. */
export async function exportJournal(
  runs: JournalRun[], meta: { file: string | null; rows: number | null; lang: string },
): Promise<Uint8Array<ArrayBuffer>> {
  const code = `
import base64, builtins, json
from core.export_journal import build_journal

_runs = json.loads(__runs_json)
_meta = json.loads(__meta_json)
_data = any(r["kind"] != "planning" for r in _runs)
_raw = getattr(builtins, "__biostat_raw", None) if _data else None
with open("${CORE_COPY}", "rb") as _f:
    _core = _f.read()
json.dumps(base64.b64encode(build_journal(_raw, _runs, _meta, _core, _meta["lang"])).decode("ascii"))
`;
  const b64 = await runJson<string>(code, {
    __runs_json: JSON.stringify(runs),
    __meta_json: JSON.stringify(meta),
  });
  return Uint8Array.from(atob(b64), (ch) => ch.charCodeAt(0));
}

/**
 * Архив «скрипт и ноутбук» последнего расчёта (core/export.py): analysis.py, analysis.ipynb,
 * ядро и requirements.txt. Данные — текст загруженного файла; эталон сверки — числа result.
 */
export async function exportScript(
  result: StatResult,
  meta: { label: string; file: string | null; computed_at: string; lang: string;
    labels: Record<string, Record<string, string>> },
): Promise<Uint8Array<ArrayBuffer>> {
  if (!lastCall || lastCall.method !== result.method) throw new Error("Нет расчёта для выгрузки");
  const code = `
import base64, builtins, json
from core.export import build

_call = json.loads(__call_json)
_meta = json.loads(__meta_json)
_planning = _call["kind"] == "planning"
_table = None if _planning else getattr(builtins, "__biostat_table", None)
_raw = None if _planning else getattr(builtins, "__biostat_raw", None)
with open("${CORE_COPY}", "rb") as _f:
    _core = _f.read()
_run = {**_meta, "method": _call["method"], "module": _call["module"], "kind": _call["kind"],
        "columns": _call["columns"], "params": _call["kwargs"], "file": _meta["file"]}
json.dumps(base64.b64encode(build(_table, _raw, json.loads(__result_json), _run, _core,
                                  _meta["lang"])).decode("ascii"))
`;
  const b64 = await runJson<string>(code, {
    __call_json: JSON.stringify(lastCall),
    __meta_json: JSON.stringify(meta),
    __result_json: JSON.stringify(result),
  });
  return Uint8Array.from(atob(b64), (ch) => ch.charCodeAt(0));
}

/**
 * Запросить срез строк таблицы для прогрессивного предпросмотра.
 * Данные живут в Python, в браузер приходит только нужная порция.
 */
export async function getRows(
  start: number,
  count: number,
): Promise<string[][]> {
  const code = `
import builtins, json
_t = builtins.__biostat_table
json.dumps(_t.rows_slice(${Math.max(0, start)}, ${Math.max(0, count)}))
`;
  return runJson<string[][]>(code);
}

/** Диагностика допущений по последнему посчитанному результату. */
export async function diagnoseLast(): Promise<StatResult> {
  const code = `
import builtins, json
from core.stats.diagnostics import diagnose
json.dumps(diagnose(builtins.__biostat_last).to_dict(), ensure_ascii=False)
`;
  return runJson<StatResult>(code);
}

/**
 * Методы, которым не нужны данные (планирование опыта, гл. 19).
 *
 * Тот же каталог, что после загрузки файла, но для пустого набора
 * колонок: в него попадают только методы без слотов.
 */
export async function planningSuggestions(lang: string = "ru"): Promise<MethodSuggestion[]> {
  return runJson<MethodSuggestion[]>(`
import json
from core.validation.parser import suggest_methods
json.dumps(suggest_methods([], ${JSON.stringify(lang)}), ensure_ascii=False)
`);
}

/** Строка реестра распознавателей карты (decision-tree-spec v2, раздел 5). */
export interface RecognizerMeta {
  id: string;
  node: string;
  suggests: string;
  strength: "strong" | "hint";
  cls: "structural" | "computed" | "outcome";
  source: string;
  since: string;
  /** Правило итога заменяет эти правила «до запуска» о том же (после расчёта — одно). */
  supersedes?: string[];
}

/** Сработавший распознаватель с сообщением для перевода. */
export interface FiredSignal extends RecognizerMeta {
  message: CoreMsg;
}

/** Правило, упавшее с исключением: в ``fired`` его нет, текст — для консоли. */
export interface RecognizerError {
  id: string;
  error: string;
}

export interface Recognition {
  registry: RecognizerMeta[];
  fired: FiredSignal[];
  errors: RecognizerError[];
}

/**
 * Распознаватели карты по текущему файлу и ролям колонок.
 *
 * Роли — слоты формы метода (value, group, block, x …). ``cls`` —
 * «structural» (дёшево, сразу) или «computed» (подгонка модели, вторым
 * запросом). Без файла возвращает реестр и пустой список сработавших.
 * ``method`` — метод, открытый в форме: правила ветки GLM (сверхдисперсия)
 * считаются, только когда пользователь в ней.
 */
export async function recognizeStructure(
  roles: ColumnSelection,
  cls: "structural" | "computed" | "outcome" = "structural",
  method: string | null = null,
  /** Итог метода — для правил «Что дальше» (cls = "outcome"). */
  result: StatResult | null = null,
): Promise<Recognition> {
  return runJson<Recognition>(
    `
import builtins, json
from core.validation.recognize import recognize, REGISTRY
from core.validation import recognizers  # noqa: F401

_t = getattr(builtins, "__biostat_table", None)
_roles = {k: v for k, v in json.loads(__roles_json).items() if v}
if _t is None:
    _out = {"registry": [r.meta() for r in REGISTRY], "fired": [], "errors": []}
else:
    _out = recognize(_t, _roles, cls=__rec_cls, method=__rec_method or None,
                     result=json.loads(__rec_result) if __rec_result else None)
json.dumps(_out, ensure_ascii=False)
`,
    {
      __roles_json: JSON.stringify(roles), __rec_cls: cls, __rec_method: method ?? "",
      __rec_result: result ? JSON.stringify(result) : "",
    },
    PRIORITY.hint,
  );
}

/** Какие колонки нужны данному методу — для построения формы выбора. */
export function requiredColumns(method: string): Array<keyof ColumnSelection> {
  if (GROUPED_METHODS.has(method)) return ["value", "group"];
  if (XY_METHODS.has(method)) return ["x", "y"];
  if (MULTI_METHODS.has(method) || PATH_METHODS.has(method)) return ["y"];
  if (MULTI_GROUP_METHODS.has(method)) return ["y", "group"];
  if (BATCH_METHODS.has(method)) return ["group"];
  if (MULTIVARIATE_METHODS.has(method) || CLUSTER_METHODS.has(method)) return [];
  if (method === "rcbd_subsampling_anova") return ["value", "group", "block", "unit"];
  if (method === "factorial_anova") return ["value", "factor_a", "factor_b"];
  if (method === "nested_anova") return ["value", "group", "member"];
  if (method === "latin_square_anova") return ["value", "factor_a", "row", "column"];
  if (method === "split_plot_anova") return ["value", "factor_a", "factor_b"];
  if (method === "strip_plot_anova") return ["value", "factor_a", "factor_b", "block"];
  if (["bibd_anova", "alpha_lattice_anova", "augmented_rcbd"].includes(method)) return ["value", "group", "block"];
  if (method === "unbalanced_anova") return ["value", "factor_a"];
  if (method === "blocked_regression") return ["value", "x", "block"];
  if (method === "ancova") return ["value", "group", "covariate"];
  if (method === "mixed_model") return ["value", "factor_a", "stratum_1"];
  if (method === "glm_analysis" || method === "count_regression" || method === "beta_regression") {
    return ["value"];
  }
  if (method === "glmm_analysis") return ["value", "stratum_1"];
  if (method === "kaplan_meier" || method === "cox_regression") return ["value", "event"];
  if (method === "cohen_kappa" || method === "bland_altman") return ["rater_a", "rater_b"];
  if (method === "cochran_q") return ["response", "condition", "subject"];
  if (method === "partial_correlation") return ["x", "y"];
  if (method === "icc") return []; // колонки измерений — параметр measures или слоты длинной таблицы
  if (method === "serial_regression") return ["value"];
  if (method === "censored_regression" || method === "censored_km") return ["value"];
  if (method === "contingency_test") return ["factor_a", "factor_b"];
  if (method === "heritability") return ["value", "factor_a"];
  if (method === "gge_biplot" || method === "ammi_analysis" || method === "stability_regression") {
    return ["value", "factor_a", "factor_b"];
  }
  if (NO_DATA_METHODS.has(method)) return [];
  if (method === "curve_in_blocks" || method === "nonlinear_in_blocks") return ["value", "x"];
  if (method === "ordinal_regression" || method === "frequency_table") return ["response"];
  if (STRUCTURED_METHODS.has(method)) return ["value", "group"];
  if (BLOCKED_METHODS.has(method)) return ["value", "group", "block"];
  return ["value"];
}

/** Данные графиков для последнего расчёта. Форма зависит от метода. */
/** Корреляция пары: [строка i, столбец j, r или null, n пар]. */
export type CorrCell = [number, number, number | null, number];

export interface Overview {
  histograms: { name: string; bin_centers: number[]; counts: number[]; mean: number; median: number }[];
  z_boxes: { labels: string[]; boxes: number[][]; outliers: number[][];
    scale: Record<string, [number, number]> } | null;
  correlations: { names: string[]; pearson: CorrCell[]; spearman: CorrCell[] } | null;
  /** line — [a, b] прямой МНК; smooth — loess по показанным точкам. */
  scatter_matrix: { names: string[]; panels: { i: number; j: number; points: number[][];
    line?: [number, number]; smooth?: number[][] }[] } | null;
  missing: { columns: string[]; rows: number[]; step: number; cells: number[][];
    totals: Record<string, number> } | null;
  categories: { name: string; items: { label: string; count: number; levels?: number }[] }[];
}

export interface PlotBundle {
  /** Колонки x и отклика, выбранные в форме, — подписи осей. */
  /** y_model, x_model — подписи на шкале анализа («ln(урожай)»), если данные преобразованы. */
  axis_names?: { x?: string | null; y?: string | null; x_model?: string | null; y_model?: string | null };
  histogram?: {
    bin_edges: number[];
    bin_centers: number[];
    counts: number[];
    normal_curve: { x: number[]; y: number[] } | null;
  };
  /** points: [x со сдвигом роя, значение, строка Excel] — если в группах ≤ 50 значений. */
  boxplot?: { labels: string[]; boxes: number[][]; outliers: number[][]; means?: number[];
    points?: number[][];
    /** Raincloud (Allen et al. 2019) при больших группах: [y, плотность 0…1] на группу. */
    density?: number[][][] };
  bar_means?: { labels: string[]; means: number[]; errors: number[]; pooled?: boolean;
    points?: number[][]; lsd?: { value: number; alpha: number };
    letters?: Record<string, string>; letters_adjusted?: boolean; letters_kind?: "scott_knott" };
  scatter?: {
    points: number[][];
    line: number[][];
    /** Границы ДИ кривой (пунктир); нет, если ядро их не дало. */
    band?: { lower: number[][]; upper: number[][] };
  };
  qq?: { theoretical_quantiles: number[]; sample_quantiles: number[];
    /** Опорная линия среднее + SD·z и 95 % одновременная полоса (Aldor-Noiman et al. 2013). */
    line?: { intercept: number; slope: number }; band?: { lower: number[]; upper: number[] } };
  /** outlier — позиция точки-кандидата в выбросы (тест с поправкой Бонферрони). */
  /** Проверка симуляцией: плотность отклика и плотности откликов из модели. */
  predictive?: { grid: number[]; observed: number[]; simulated: number[][] };
  /** Стандартизованные коэффициенты множественной регрессии с ДИ (forest). */
  coefficients?: { items: { label: string; diff: number; lower: number; upper: number }[];
    reference: number; kind: "diff" };
  /** Частные остатки ê + b·x против x: прямая b·x и loess. */
  partial_residuals?: { name: string; points: number[][]; slope: number; smooth: number[][] | null }[];
  vif?: { name: string; vif: number }[];
  /** GGE-биплот: координаты при трёх шкалированиях, многоугольник, ось средней среды. */
  /** PCA: λ и проценты, трость в единицах λ, линия Кайзера, счета и нагрузки PC1–PC2. */
  pca?: {
    pct: number[]; eigen: number[]; stick: number[]; kaiser: number; variables: string[];
    loadings: number[][]; scores: number[][]; groups: string[] | null;
  };
  /** Дискриминантный анализ: счета и центроиды LD1 (× LD2), структурные коэффициенты. */
  lda?: {
    pct: number[]; dims: number; scores: number[][]; groups: string[]; levels: string[];
    centroids: number[][]; structure: number[][]; variables: string[];
  };
  /** Каплан–Мейер: steps — [t, S, нижняя, верхняя] после каждого момента, censored — [t, S]; at_risk — по ticks. */
  survival?: { time_name: string; max: number; step: number; ticks: number[];
    groups: { name: string; steps: (number | null)[][]; censored: number[][]; median: number | null; at_risk: number[] }[] };
  /** Предел обнаружения: seen — обнаруженные значения, limits — пределы вместо ненайденных, mean — среднее с ДИ. */
  censored?: { value_name: string; log: boolean;
    groups: { name: string; seen: number[]; limits: number[]; mean: number | null; lower: number | null; upper: number | null }[] };
  /** τ Кендалла: точки и прямая Тейла–Сена (null — точек слишком много). */
  kendall?: { x: number[]; y: number[]; slope: number | null; intercept: number | null };
  /** Частная корреляция: точки как есть и остатки после учёта; группы или первая числовая переменная — для цвета. */
  partial?: { x: number[]; y: number[]; ex: number[]; ey: number[]; groups?: string[]; z?: number[]; x_name: string; y_name: string;
    ranks: boolean; controls: string[]; r: number[]; p: Array<number | null> };
  /** Q Кокрена: доля «да» по условиям [доля, границы ДИ] и ответы, строка — объект. */
  cochran?: { success: string; conditions: string[]; shares: number[][]; letters: string[]; objects: string[]; values: number[][] };
  /** Бланд–Альтман: точки и линии [значение, нижняя, верхняя граница ДИ]; ratio — разность есть отношение. */
  bland?: { ratio: boolean; first: string; second: string; mean: number[]; difference: number[]; a: number[]; b: number[]; units: string[];
    bias: number[]; lower: number[]; upper: number[]; allowed: number[] | null; trend: number[] | null };
  /** ICC: измерения, строка — объект, столбец — наблюдатель; known — известно, кто измерял. */
  icc?: { known: boolean; raters: string[]; objects: string[]; values: number[][] };
  /** Каппа Коэна: таблица оценок, строки — первый наблюдатель. */
  raters?: { first: string; second: string; levels: string[]; counts: number[][] };
  /** AR(1): ряды — [время, наблюдение, модель]; acf — автокорреляция остатков до и после учёта ρ, limit — ±граница. */
  serial?: { time_name: string; time_unit: "number" | "row" | "day" | "month" | "year"; value_name: string;
    series: { name: string; points: number[][] }[];
    acf: { lags: number[]; before: number[]; after: number[]; limit: number } };
  /** Доля проб не выше y: steps — [y, доля, нижняя, верхняя] по возрастанию, limits — [предел, доля]. */
  cdf?: { value_name: string; log: boolean; thresholds: number[];
    groups: { name: string; steps: (number | null)[][]; limits: number[][]; median: number | null; unresolved: number }[] };
  /** Кокс: остатки Шёнфельда + β против времени; level — β, smooth — loess. */
  schoenfeld?: { name: string; time_name: string; points: number[][]; level: number; smooth: number[][] | null }[];
  /** Путевой анализ: paths[i][j] — вклад признака i через j (диагональ — прямой эффект), r — с откликом. */
  path?: { response: string; variables: string[]; r: number[]; direct: number[]; paths: number[][];
    correlations: number[][]; residual: number };
  /** Кластеры: отрезки дендрограммы, листья, высота отсечения, силуэт по k. */
  cluster?: {
    icoord: number[][]; dcoord: number[][]; leaves: string[]; cut: number | null;
    silhouette: number[][]; k: number;
  };
  gge?: {
    genotypes: string[]; environments: string[]; pct: number[];
    scores: Record<"symmetric" | "genotype" | "environment", { genotypes: number[][]; environments: number[][] }>;
    which_won_where: { hull: number[]; rays: number[][]; winners: Record<string, string>;
      data_winners: Record<string, string> };
    mean_stability: { aec: number[]; ideal: number[];
      table: { genotype: string; mean_axis: number; instability: number; distance_to_ideal: number }[] };
    environment_vectors: { environment: string; length: number; angle_to_aec: number }[];
  };
  /** AMMI: средние сортов и сред, IPCA1–2 (симметрично, √λ). */
  ammi?: {
    genotypes: string[]; environments: string[]; genotype_means: number[]; environment_means: number[];
    grand_mean: number; pct: number[]; scores: { genotypes: number[][]; environments: number[][] };
  };
  /** Регрессия стабильности: индекс сред, средние ячеек (сорт × среда), наклоны b и средние сортов. */
  stability?: {
    genotypes: string[]; environments: string[]; index: number[]; cell_means: number[][];
    grand_mean: number; b: number[]; mean: number[];
  };
  /** SuperPlot: points [x, y, повторность, строка]; units [x, среднее, повторность, метка];
   *  means [индекс варианта, среднее по единицам, SE, число единиц]. */
  superplot?: { labels: string[]; reps: string[]; points: number[][];
    units: [number, number, number, string][]; means: [number, number, number, number][] };
  /** Случайные эффекты: [уровень, оценка, низ, верх] по возрастанию (± 1.96 SE). */
  caterpillar?: { term: string; items: [string, number, number, number][] }[];
  blup_qq?: { theoretical_quantiles: number[]; sample_quantiles: number[];
    line?: { intercept: number; slope: number }; band?: { lower: number[]; upper: number[] } };
  /** Висячая ротограмма: частоты значений 0…max (Kleiber & Zeileis 2016). */
  rootogram?: { k: number[]; observed: number[]; expected: number[] };
  /** Остатки по интервалам предсказанной доли: [доля, средний остаток, 2 SE, n]. */
  binned?: { bins: [number, number, number, number][] };
  /** Закон Тейлора: lg s² против lg ȳ по ячейкам и наклон b (Taylor 1961). */
  mean_variance?: { cells: { cell: string; n: number; mean: number; variance: number }[];
    slope: number; intercept: number; slope_lower: number; slope_upper: number };
  /** Профиль log L по степени p Твиди: p̂, ДИ по χ²₁, уровень отсечения. */
  tweedie_profile?: { points: { var_power: number; loglik: number }[]; p_hat: number;
    ci: (number | null)[]; cut: number };
  /** Доля нулей по ячейкам: наблюдаемая и ожидаемая по модели Твиди. */
  zero_share?: { cells: { cell: string; n: number; observed: number; expected: number }[] };
  /** Q-Q рандомизированных квантильных остатков (Dunn & Smyth 1996), с полосой. */
  quantile_qq?: { theoretical_quantiles: number[]; sample_quantiles: number[];
    line?: { intercept: number; slope: number }; band?: { lower: number[]; upper: number[] } };
  /** Карта остатков на поле: cells — [колонка, ряд, остаток, вариант, строка Excel]. */
  /** Почему карты поля нет: две делянки в клетке, нет координат, больше 60 рядов. */
  field_note?: { reason: "clash" | "missing" | "large"; cell?: [string, string]; lines: number[] };
  field_map?: { rows: string[]; cols: string[]; row_name: string; col_name: string;
    cells: [number, number, number, string, number][] };
  residual_vs_fitted?: { fitted: number[]; residuals: number[]; outlier?: number;
    /** Строки Excel остатков (порядок проверен tests/test_plots_batch2.py). */
    rows?: number[];
    /** Loess остатков (f = 2/3), отсортирован по x. */
    smooth?: number[][] };
  /** Средние с ДИ (или ± SE); numeric — уровни-дозы на числовой оси. */
  means_ci?: {
    items: { label: string; mean: number; lower: number; upper: number; x?: number }[];
    interval: "ci" | "se" | "none";
    numeric: boolean;
    term?: string;
    /** НСР (LSD) при одном SED на все пары (равная повторность, шкала анализа). */
    lsd?: { value: number; alpha: number };
    /** Буквы CLD по меткам (Piepho 2004); процедура — та же, что у сравнений. */
    letters?: Record<string, string>;
    /** Буквы по процедуре с поправкой на множественность (иначе — НСР без поправки). */
    letters_adjusted?: boolean;
    /** «scott_knott» — буквы — непересекающиеся группы Скотта–Нотта, а не CLD пар. */
    letters_kind?: "scott_knott";
    /** Шкала анализа, если средние на ней: «ln(урожай)». */
    scale?: string;
    /** «predictions» — предсказания GLM на натуральной шкале. */
    title?: "predictions";
  };
  /** Вероятности категорий порядкового отклика по уровням (доли, сумма 1). */
  stacked?: { categories: string[]; rows: { label: string; values: number[] }[] };
  /** Таблица сопряжённости: [колонка, строка, скорр. остаток, наблюд., ожид.]. */
  heatmap?: { rows: string[]; columns: string[]; cells: number[][] };
  /** Обзор файла для сводной описательной статистики (core/stats/overview.py). */
  overview?: Overview;
  /** Парные измерения: до/после по объектам (null — объектов > 60) и разности. */
  paired?: {
    labels: [string, string];
    pairs: number[][] | null;
    diff_hist: NonNullable<PlotBundle["histogram"]>;
  };
  /** Взаимодействие двух факторов: линия на каждый уровень factor_b. */
  interaction?: {
    factor_a: string;
    factor_b: string;
    levels_a: string[];
    series: {
      name: string;
      values: (number | null)[];
      lower: (number | null)[];
      upper: (number | null)[];
    }[];
  };
  /** Данные и кривые/линии по группам; точка: [x, y, группа | null]. */
  group_curves?: {
    /** «models» — кривые моделей-кандидатов (curve_comparison), а не групп. */
    title?: "models";
    points: [number, number, string | null][];
    curves: {
      name: string;
      line: number[][];
      band?: { lower: number[][]; upper: number[][] };
    }[];
  };
  /** Графики против x и индексные; ref — горизонтальные опорные линии. */
  extra_scatter?: {
    kind:
      | "residual_vs_x" | "discrepancy_vs_x" | "abs_residual_vs_fitted"
      | "leverage_vs_x" | "cook_vs_fitted" | "observed_vs_fitted"
      | "power_vs_n" | "cp_vs_p" | "adj_r2_vs_p";
    points: number[][];
    ref: number[];
    x_name: string;
    /** Соединить точки линией (кривая мощности). */
    line?: boolean;
    /** Опорная диагональ y = x (Cp = p). */
    diagonal?: boolean;
    /** Подписи точек для подсказки (состав подмножества). */
    labels?: string[];
    /** Несколько линий с легендой (мощность сравнений split-plot); имя — ключ сравнения. */
    series?: { name: string; points: number[][] }[];
  }[];
  /** Горизонтальные столбцы (MSEP моделей); best — подпись лучшей. */
  bars?: { kind: "msep" | "steps_aic" | "steps_f" | "power"; items: { label: string; value: number }[];
    best: string };
  /** Поверхность отклика: сетка x1 × x2, ячейки [i, j, подгонка]. */
  surface?: { x1: number[]; x2: number[]; cells: number[][]; names: string[] };
  /** Профили субъектов по условиям (rm_anova); lines пуст при > 60 субъектах. */
  profiles?: { conditions: string[]; lines: number[][]; means: number[] };
  /** Наблюдаемые и ожидаемые частоты (одномерный χ²). */
  observed_expected?: { labels: string[]; observed: number[]; expected: number[] };
  /** Таблица частот: adjacent — смежные столбцы (классы), иначе с зазорами. */
  frequency?: { labels: string[]; f: number[]; adjacent: boolean };
  /** ДИ разностей (group2 − group1) или отношений; margin — граница TOST. */
  differences?: {
    items: { label: string; diff: number; lower: number; upper: number }[];
    reference: number;
    kind: "diff" | "ratio";
    /** Заголовок не «разности пар»: одна разность двух групп или контрасты. */
    title?: "two" | "contrasts" | "hazard";
    margin?: number;
    /** Шкала анализа разностей: «ln(урожай)». */
    scale?: string;
    /** Подпись оси x (ключ i18n), если не «Разность»/«Отношение». */
    axis?: string;
    /** Две группы: от чего отсчитана разность — средних (t) или медиан (сдвиг Ходжеса–Лемана). */
    center?: "mean" | "median";
  };
}

/**
 * Построить данные графиков для последнего расчёта.
 *
 * Использует таблицу и результат из Python-глобальных. Набор графиков
 * подбирается под метод: гистограмма для describe, боксплот для ANOVA,
 * scatter+диагностика для регрессии.
 */
export async function getPlotData(
  method: string,
  columns: ColumnSelection,
): Promise<PlotBundle> {
  const code = `
import builtins, json
from core.stats import plotdata
from core.stats.diagnostics import diagnose

_t = getattr(builtins, "__biostat_table", None)
_res = builtins.__biostat_last
_cols = json.loads(__columns_json)
_method = ${JSON.stringify(method)}
_bundle = {}

import math as _math

def _band(_cv):
    """Границы ДИ кривой; None, если их нет или есть NaN/inf (json.dumps их не примет)."""
    _lo, _hi = _cv.get("lower"), _cv.get("upper")
    if not _lo or not _hi:
        return None
    if not all(v is not None and _math.isfinite(v) for v in list(_lo) + list(_hi)):
        return None
    return {"lower": [[a, b] for a, b in zip(_cv["x"], _lo)],
            "upper": [[a, b] for a, b in zip(_cv["x"], _hi)]}

if _method == "describe_all" and _t is not None:
    # Обзор файла графиками: распределения, корреляции, пропуски, категории.
    from core.stats.overview import overview as _overview
    _bundle["overview"] = _overview(_t)

if _method in ("normality_test", "mean_ci", "one_sample_t", "one_sample_wilcoxon"):
    _vals = _t.numeric_column(_cols["value"])
    _bundle["histogram"] = plotdata.histogram_data(_vals)
    # Q-Q — главная проверка нормальности (Welham гл. 5.2); Шапиро — дополнение.
    _qq = plotdata.qq_data(_vals)
    if _qq:
        _bundle["qq"] = _qq

elif _method in (
    "one_way_anova", "kruskal_wallis", "tukey_hsd", "treatment_means",
    "anova_permutation_test", "bartlett_test", "transformed_means",
    "welch_anova", "scheffe_test", "describe_by_group",
):
    _groups = _t.groups_by(_cols["value"], _cols["group"])
    _rows = _t.group_rows(_cols["value"], _cols["group"])
    _bundle["boxplot"] = plotdata.boxplot_data(_groups, _rows)
    # transformed_means: средние и ДИ — из таблицы результата (means_ci, обратно
    # преобразованные); арифметические средние ± SE с ней не совпадают.
    if _method != "transformed_means":
        # SE по остатку — там, где так считает таблица оценок (решение 20.11).
        _bundle["bar_means"] = plotdata.bar_means_data(
            _groups, pooled=_method in ("one_way_anova", "treatment_means"), rows=_rows)

elif _method in ("two_sample_t", "mann_whitney"):
    _groups = _t.groups_by(_cols["value"], _cols["group"])
    _bundle["boxplot"] = plotdata.boxplot_data(_groups, _t.group_rows(_cols["value"], _cols["group"]))
    # Разность групп с ДИ: t — средних, Манна–Уитни — сдвиг Ходжеса–Лемана.
    from core.stats.plotsummary import two_group_difference as _two_diff
    _bundle["differences"] = _two_diff(_res.to_dict(), list(_groups))

elif _method == "simple_linear_regression":
    _x, _y = _t.aligned_numeric([_cols["x"], _cols["y"]])
    _slope = next(e["value"] for e in _res.to_dict()["estimates"] if e["name"] == "slope")
    _icept = next(e["value"] for e in _res.to_dict()["estimates"] if e["name"] == "intercept")
    _bundle["scatter"] = plotdata.scatter_regression_data(_x, _y, _slope, _icept)
    # Диагностика остатков — из того же результата.
    _diag = diagnose(_res).parameters.get("plots", {})
    if "qq" in _diag:
        _bundle["qq"] = _diag["qq"]
    if "residual_vs_fitted" in _diag:
        _bundle["residual_vs_fitted"] = _diag["residual_vs_fitted"]

elif _method in ("rcbd_anova", "rcbd_subsampling_anova") and "plots" in _res.parameters:
    # Варианты по группам + графики остатков модели делянок (гл. 5, 7).
    _bundle["boxplot"] = plotdata.boxplot_data(_t.groups_by(_cols["value"], _cols["group"]),
                                               _t.group_rows(_cols["value"], _cols["group"]))
    _p = _res.parameters["plots"]
    _bundle["residual_vs_fitted"] = _p["residual_vs_fitted"]
    _bundle["qq"] = _p["qq"]

elif _method in (
    "factorial_anova", "nested_anova", "treatment_contrasts",
    "polynomial_contrasts", "mean_comparisons", "latin_square_anova",
    "split_plot_anova", "strip_plot_anova", "bibd_anova", "replication_power", "equivalence_test",
    "unbalanced_anova", "blocked_regression", "ancova", "mixed_model",
) and "plots" in _res.parameters:
    # Графики остатков модели со всеми членами (гл. 5, 8).
    _p = _res.parameters["plots"]
    _bundle["residual_vs_fitted"] = _p["residual_vs_fitted"]
    _bundle["qq"] = _p["qq"]
    if _method == "blocked_regression" and "points" in _res.parameters:
        # Точки и прямая, усреднённая по блокам (Table 15.14), в шкале анализа.
        _pts, _line = _res.parameters["points"], _res.parameters["line"]
        _bundle["scatter"] = plotdata.scatter_regression_data(
            _pts["x"], _pts["y"], _line["slope"], _line["intercept"])

elif _method in (
    "regression_details", "inverse_prediction", "regression_diagnostics",
    "regression_cross_validation",
) and "points" in _res.parameters:
    # Данные (в шкале анализа) с подогнанной прямой; остатки — гл. 12.
    _pts, _line = _res.parameters["points"], _res.parameters["line"]
    _bundle["scatter"] = plotdata.scatter_regression_data(
        _pts["x"], _pts["y"], _line["slope"], _line["intercept"]
    )
    if "plots" in _res.parameters:
        _p = _res.parameters["plots"]
        if "residual_vs_fitted" in _p:
            _bundle["residual_vs_fitted"] = _p["residual_vs_fitted"]
            _bundle["qq"] = _p["qq"]
        if "deletion_residuals" in _p:
            _bundle["histogram"] = plotdata.histogram_data(_p["deletion_residuals"])

elif _method in (
    "x_transform_regression", "polynomial_regression", "trigonometric_regression",
    "nonlinear_regression", "smooth_curve",
) and "curve" in _res.parameters:
    # Наблюдения с кривой на плотной сетке исходного x (гл. 17).
    _pts, _cv = _res.parameters["points"], _res.parameters["curve"]
    _bundle["scatter"] = {
        "points": [[a, b] for a, b in zip(_pts["x"], _pts["y"])],
        "line": [[a, b] for a, b in zip(_cv["x"], _cv["fitted"])],
    }
    if _band(_cv):
        _bundle["scatter"]["band"] = _band(_cv)
    _p = _res.parameters["plots"]
    _bundle["residual_vs_fitted"] = _p["residual_vs_fitted"]
    _bundle["qq"] = _p["qq"]
    _bundle["histogram"] = plotdata.histogram_data(_p["std_residuals"])

elif _method in (
    "multiple_regression", "regression_with_groups", "response_surface",
) and "plots" in _res.parameters:
    # Остатки МЛР по стандартизованным остаткам (гл. 14.6).
    _p = _res.parameters["plots"]
    _bundle["residual_vs_fitted"] = _p["residual_vs_fitted"]
    _bundle["qq"] = _p["qq"]
    _bundle["histogram"] = plotdata.histogram_data(_p["std_residuals"])

elif _method in ("glm_analysis", "glmm_analysis") and "plots" in _res.parameters:
    # Остатки отклонения (GLM) или условные Пирсона (GLMM); кривая по ковариате (гл. 18).
    _p = _res.parameters["plots"]
    _bundle["residual_vs_fitted"] = _p["residual_vs_fitted"]
    _bundle["qq"] = _p["qq"]
    _bundle["histogram"] = plotdata.histogram_data(_p["std_residuals"])
    if "curve" in _res.parameters:
        _pts, _cv = _res.parameters["points"], _res.parameters["curve"]
        _bundle["scatter"] = {
            "points": [[a, b] for a, b in zip(_pts["x"], _pts["y"])],
            "line": [[a, b] for a, b in zip(_cv["x"], _cv["fitted"])],
        }
        if _band(_cv):
            _bundle["scatter"]["band"] = _band(_cv)

elif _method == "beta_regression" and "plots" in _res.parameters:
    # Квантильные остатки против μ̂ (Dunn & Smyth 1996); кривая доли по ковариате.
    _bundle["residual_vs_fitted"] = _res.parameters["plots"]["residual_vs_fitted"]
    if "curve" in _res.parameters:
        _pts, _cv = _res.parameters["points"], _res.parameters["curve"]
        _bundle["scatter"] = {
            "points": [[a, b] for a, b in zip(_pts["x"], _pts["y"])],
            "line": [[a, b] for a, b in zip(_cv["x"], _cv["fitted"])],
        }
        if _band(_cv):
            _bundle["scatter"]["band"] = _band(_cv)

elif _method in ("curve_in_blocks", "nonlinear_in_blocks") and "curves" in _res.parameters:
    # Наблюдения и кривая для среднего блока (первая группа), гл. 17 + 15.3.
    _pts, _cv = _res.parameters["points"], _res.parameters["curves"][0]
    _bundle["scatter"] = {
        "points": [[a, b] for a, b in zip(_pts["x"], _pts["y"])],
        "line": [[a, b] for a, b in zip(_cv["x"], _cv["fitted"])],
    }
    if _band(_cv):
        _bundle["scatter"]["band"] = _band(_cv)

elif _method == "anova_residuals" and "plots" in _res.parameters:
    # Графики допущений по стандартизованным остаткам (гл. 5.2).
    _p = _res.parameters["plots"]
    _bundle["residual_vs_fitted"] = _p["residual_vs_fitted"]
    _bundle["qq"] = _p["qq"]
    _bundle["histogram"] = plotdata.histogram_data(_p["std_residuals"])

elif _method in ("paired_t", "wilcoxon"):
    # До/после по объектам и гистограмма разностей до − после (знак ядра).
    from core.stats.plotsummary import paired_plot as _paired_plot
    _b, _a = _t.paired_columns(_cols["before"], _cols["after"])
    _bundle["paired"] = _paired_plot(list(_b), list(_a), (_cols["before"], _cols["after"]))

elif _method in ("pearson_correlation", "spearman_correlation") and "x" in _res.parameters:
    # Пары уже очищены от NaN в ядре; линия МНК лишь показывает линейный тренд.
    from scipy import stats as _st
    _x, _y = _res.parameters["x"], _res.parameters["y"]
    _lr = _st.linregress(_x, _y)
    _bundle["scatter"] = plotdata.scatter_regression_data(
        _x, _y, float(_lr.slope), float(_lr.intercept)
    )

# Графики-итоги (средние с ДИ, взаимодействие, ДИ разностей) — из результата;
# сбой здесь не должен лишить пользователя графиков остатков выше.
try:
    from core.stats.plotsummary import summary_plots as _summary
    _bundle.update(_summary(_method, _res.to_dict()))
except Exception:
    pass
# Имена колонок для подписей осей: «X» и «Y» ничего не говорили (аудит 04-07).
_bundle["axis_names"] = {"x": _cols.get("x") or _cols.get("covariate"),
                         "y": _cols.get("y") or _cols.get("value")}
# Точки, линии, средние и разности на шкале анализа подписаны ею: «ln(урожай)», а не «урожай».
from core.stats.plotsummary import scale_name as _scale_name
_ym = _scale_name(_res.parameters, _bundle["axis_names"]["y"] or "y")
_xm = _scale_name(_res.parameters, _bundle["axis_names"]["x"] or "x", "x_transform", "x_offset")
_bundle["axis_names"].update({"y_model": _ym, "x_model": _xm if "line" in _res.parameters else None})
for _k in ("means_ci", "differences"):
    if _ym and (_bundle.get(_k) or {}).get("analysis_scale"):
        _bundle[_k] = {**_bundle[_k], "scale": _ym}
_bundle = {k: v for k, v in _bundle.items() if v is not None}

# Буквы к средним ± SE (Тьюки, Шеффе, Уэлч, treatment_means): те же метки.
_cld = _res.parameters.get("letters")
if _cld and "bar_means" in _bundle and set(_bundle["bar_means"]["labels"]) <= set(_cld):
    _bundle["bar_means"] = {**_bundle["bar_means"], "letters": _cld,
                            "letters_adjusted": bool(_res.parameters.get("letters_adjusted"))}
    if _res.parameters.get("letters_kind"):
        _bundle["bar_means"]["letters_kind"] = _res.parameters["letters_kind"]

# НСР к средним ± SE по остатку (treatment_means): тот же s², что у планок SE.
if (_bundle.get("bar_means") or {}).get("pooled"):
    from core.stats.plotsummary import lsd_of as _lsd_of
    _l = _lsd_of(_res.statistics, _res.parameters)
    if _l:
        _bundle["bar_means"] = {**_bundle["bar_means"], "lsd": _l}

# RCBD: остатки делянок в порядке группировки — строки по ключу делянки.
_used = getattr(builtins, "__biostat_rows", None)
_pp = _res.parameters.get("plots") or {}
_plot_rows = None
if _t is not None and "keys" in _pp and "residual_vs_fitted" in _bundle:
    _kr = plotdata.rows_by_keys(_t, [_cols[r] for r in _pp["key_roles"]], _pp["keys"], _used)
    if all(_kr):
        _plot_rows = [k[0] for k in _kr]  # делянка с подвыборками — её первая строка
        if all(len(k) == 1 for k in _kr):
            _bundle["residual_vs_fitted"] = {**_bundle["residual_vs_fitted"], "rows": _plot_rows}

# Строки Excel у остатков: только при совпадении длины и для методов, у которых
# порядок остатков проверен тестом (tests/test_plots_batch2.py); иначе без номеров.
if _used and "residual_vs_fitted" in _bundle and _method not in plotdata.ROWS_UNVERIFIED \
        and len(_used) == len(_bundle["residual_vs_fitted"]["residuals"]):
    _bundle["residual_vs_fitted"] = {**_bundle["residual_vs_fitted"], "rows": _used}
    for _ex in _bundle.get("extra_scatter") or []:
        if _ex.get("kind") in plotdata.PER_ROW_SCATTERS and len(_ex["points"]) == len(_used):
            _ex["points"] = [p + [r] for p, r in zip(_ex["points"], _used)]

# SuperPlot: измерения внутри экспериментальных единиц (делянка, член группы,
# ферма × вариант) и средние единиц — n в анализе равно числу единиц.
_sp_roles = {"rcbd_subsampling_anova": ("group", "block", "unit"),
             "nested_anova": ("group", None, "member"),
             "mixed_model": ("factor_a", "stratum_1", None)}.get(_method)
if _t is not None and _sp_roles and _cols.get(_sp_roles[0]) and _cols.get("value"):
    _g, _r, _u = (_cols.get(k) if k else None for k in _sp_roles)
    _sp = plotdata.superplot(_t, _cols["value"], _g, _r, _u)
    if _sp:
        _bundle["superplot"] = _sp

# Ротограмма, остатки по интервалам и квантильные остатки (GLM, GLMM, счёты).
_gd = (_res.parameters.get("plots") or {}).get("glm_diagnostics") or {}
for _k in ("rootogram", "binned", "quantile_qq", "mean_variance", "zero_share"):
    if _gd.get(_k):
        _bundle[_k] = _gd[_k]

# Карта остатков на поле: колонки «Ряд/Колонка поля» или строки и столбцы
# латинского квадрата; клетка — делянка, строка файла — из проверенных номеров.
_frow, _fcol = _cols.get("field_row"), _cols.get("field_col")
if _method == "latin_square_anova":
    _frow, _fcol = _cols.get("row"), _cols.get("column")
_rvf = _bundle.get("residual_vs_fitted")
_cell_rows = (_rvf or {}).get("rows") or _plot_rows
if _t is not None and _frow and _fcol and _rvf and _cell_rows \
        and len(_cell_rows) == len(_rvf["residuals"]):
    _lab = [_cols[k] for k in ("group", "factor_a", "factor_b", "factor_c") if _cols.get(k)]
    _fm = plotdata.field_map(_t, _frow, _fcol, _cell_rows, _rvf["residuals"], _lab)
    if _fm:
        _bundle["field_note" if "reason" in _fm else "field_map"] = _fm

# Проверка модели симуляцией: отклик по строкам остатков против откликов из
# модели (только нормальные линейные модели на исходной шкале).
_rv2 = _bundle.get("residual_vs_fitted") or {}
_resp = _cols.get("value") or _cols.get("y")
_tr = _res.parameters.get("transform") or _res.parameters.get("transform_kind")
if _t is not None and _resp and _rv2.get("rows") and _method not in plotdata.PPC_SKIP \
        and (not _tr or _tr in ("none", "identity")):
    _num = _t._row_numbers or list(range(2, _t.n_rows + 2))
    _pos = {n: i for i, n in enumerate(_num)}
    _yv = _t.column_values(_resp)
    from core.validation.types import parse_number as _pn
    _obs = [_pn(_yv[_pos[r]], _t.dialect.decimal) if r in _pos else None for r in _rv2["rows"]]
    if all(v is not None for v in _obs):
        _ppc = plotdata.predictive_check(_obs, _rv2["fitted"])
        if _ppc:
            _bundle["predictive"] = _ppc

# Q-Q: опорная линия по выборке и 95 % полоса; остатки: loess-кривая.
if "qq" in _bundle:
    _bundle["qq"] = plotdata.qq_with_band(_bundle["qq"])
if "residual_vs_fitted" in _bundle:
    _rv = _bundle["residual_vs_fitted"]
    _sm = plotdata.residual_smooth(_rv["fitted"], _rv["residuals"])
    if _sm:
        _bundle["residual_vs_fitted"] = {**_rv, "smooth": _sm}

# Кандидат в выбросы отмечается на графике остатков всегда (тест Бонферрони для
# самого крайнего остатка), даже если карта сигнала о выбросе не показывает.
try:
    from core.stats.outliers import mark_residual_plot as _mark_outlier
    _mark_outlier(_bundle, _method, _res.statistics)
except Exception:
    pass

from core.report.schema import finite_json as _finite
json.dumps(_finite(_bundle), ensure_ascii=False, allow_nan=False)
`;
  return runJson<PlotBundle>(code, {
    __columns_json: JSON.stringify(columns),
  });
}

function formatPythonError(error: unknown): string {
  const text = error instanceof Error ? error.message : String(error);
  const lines = text
    .trim()
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean);

  // Ищем строку вида "SomeError: сообщение" — она несёт суть, а не хвост
  // traceback со ссылкой на документацию.
  const errorLine = [...lines]
    .reverse()
    .find((l) => /^[A-Za-z_.]*(Error|Exception):/.test(l));
  if (errorLine) {
    return errorLine.replace(/^[A-Za-z_.]*(Error|Exception):\s*/, "");
  }
  return lines.filter((l) => !l.startsWith("See http")).slice(-2).join("\n");
}
