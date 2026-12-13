/**
 * Журнал анализа: каждый расчёт по файлу — запись (метод, колонки, параметры, итог).
 *
 * Журнал живёт в памяти вкладки и начинается заново с новым файлом. Методы его не
 * читают: расчёт всегда идёт заново по данным, иначе он зависел бы от прошлых
 * запусков и не повторялся бы по отчёту. Журнал нужен людям и карте:
 * - сравнить прогоны одного вопроса (тот же набор колонок): совпадают ли выводы —
 *   анализ чувствительности (sensitivity analysis), а не выбор теста по P;
 * - отметить смену основного теста после результата — не запрет, а запись с
 *   причиной, которая уходит в отчёт;
 * - подсказать значение поля формы («из журнала»), которое пользователь видит и
 *   подставляет сам.
 *
 * Только чистые функции над данными: без React и без моста (тесты — на Node).
 */

import type { Deviation } from "./plan";
import type { StatResult } from "./pyodide/bridge";

/** Основные тесты различий: смена одного на другой после результата отмечается. */
export const MAIN_TESTS = new Set([
  "two_sample_t", "mann_whitney", "paired_t", "wilcoxon", "one_sample_t", "one_sample_wilcoxon",
  "one_way_anova", "welch_anova", "kruskal_wallis", "anova_permutation_test", "transformed_means",
  "rcbd_anova", "friedman", "rm_anova",
]);

/** Методы отбора: их итог — набор x для сравнения с полной моделью. */
const SELECTION = new Set(["stepwise_selection", "regression_subsets"]);

export interface JournalEntry {
  seq: number;
  /** Время расчёта, ISO с поясом. */
  at: string;
  method: string;
  label: string;
  columns: Record<string, string>;
  params: Record<string, unknown>;
  /** Статистика при P без слов: «F(2, 15) = 48.8» (conclusion.statText). */
  stat: string | null;
  /** Вопрос — набор использованных колонок; прогоны с одним вопросом сравниваются. */
  question: string;
  n: number | null;
  p: number | null;
  alpha: number;
  /** P < α; null — у метода нет одного главного P. */
  significant: boolean | null;
  aic: number | null;
  /** Коды замечаний метода (уровень warning и error): допущения, выбросы, отказы. */
  warnings: string[];
  /** Итог отбора переменных (пошаговый, все подмножества). */
  selected: string[] | null;
  /** Значимые пары сравнений («N2 − N0»); null — у метода нет попарной таблицы. */
  pairs: string[] | null;
  /** Основной тест сменён после результата другого теста того же вопроса. */
  afterResult: boolean;
  reason: string;
  data: RunData | null;
  /** Отклонения от плана: [] — по плану, null — плана не было. */
  plan: Deviation[] | null;
}

export interface EntryInput {
  seq: number;
  at: string;
  method: string;
  label: string;
  columns: Record<string, string | undefined>;
  params: Record<string, unknown>;
  stat?: string | null;
  result: StatResult;
  /** Данные прогона: файл, его отпечаток и число строк; null — планирование без файла. */
  data?: RunData | null;
  /** Отклонения от плана (plan.deviations); null — плана нет. Считает вызывающий:
   *  модули журнала и плана независимы (оба запускаются Node без сборки). */
  plan?: Deviation[] | null;
}

export interface RunData {
  file: string;
  /** SHA-256 файла: тот же отпечаток — тот же файл, даже если имя совпало случайно. */
  sha256: string;
  rows: number;
}

/** Ключ вопроса: разные колонки, без пустых, по алфавиту. */
export function questionKey(columns: Record<string, string | undefined>): string {
  const used = Object.values(columns).filter((v): v is string => Boolean(v));
  return [...new Set(used)].sort().join(" · ");
}

function alphaOf(result: StatResult): number {
  const a = result.parameters?.alpha;
  return typeof a === "number" && a > 0 && a < 1 ? a : 0.05;
}

/** Набор x, выбранный отбором: пошаговый — итог; подмножества — лучшая модель по AIC. */
/** Значимые пары попарной таблицы: «вторая − первая», как в результате. */
export function significantPairs(result: StatResult): string[] | null {
  const rows = (result.parameters ?? {}).comparisons;
  if (!Array.isArray(rows)) return null;
  return rows.filter((r) => r && r.significant === true).map((r) => `${r.group2} − ${r.group1}`);
}

export function selectedOf(result: StatResult): string[] | null {
  const params = result.parameters ?? {};
  if (result.method === "stepwise_selection" && Array.isArray(params.selected)) {
    return params.selected.map(String);
  }
  if (result.method === "regression_subsets" && Array.isArray(params.subsets)) {
    const rows = params.subsets as Array<{ terms?: unknown; aic?: unknown }>;
    const best = rows.filter((r) => typeof r.aic === "number")
      .reduce<typeof rows[number] | null>((a, r) => (!a || (r.aic as number) < (a.aic as number) ? r : a), null);
    return best && Array.isArray(best.terms) ? best.terms.map(String) : null;
  }
  return null;
}

/** Запись из результата; afterResult — по уже записанным прогонам того же вопроса. */
export function makeEntry(previous: JournalEntry[], input: EntryInput): JournalEntry {
  const { result } = input;
  const columns = Object.fromEntries(
    Object.entries(input.columns).filter((e): e is [string, string] => Boolean(e[1])));
  const question = questionKey(columns);
  const alpha = alphaOf(result);
  const p = typeof result.p_value === "number" && Number.isFinite(result.p_value) ? result.p_value : null;
  const aic = result.statistics?.aic;
  return {
    seq: input.seq, at: input.at, method: input.method, label: input.label, columns,
    params: input.params, stat: input.stat ?? null, question, n: result.n, p, alpha,
    significant: p === null ? null : p < alpha,
    aic: typeof aic === "number" && Number.isFinite(aic) ? aic : null,
    warnings: result.warnings.filter((w) => w.severity !== "info").map((w) => w.code),
    selected: selectedOf(result),
    pairs: significantPairs(result),
    afterResult: switchedAfterResult(previous, input.method, question),
    reason: "",
    data: input.data ?? null,
    plan: input.plan ?? null,
  };
}

/** Другой основной тест того же вопроса уже дал P — значит, тест сменён после результата. */
function switchedAfterResult(previous: JournalEntry[], method: string, question: string): boolean {
  if (!MAIN_TESTS.has(method)) return false;
  return previous.some((e) => e.question === question && MAIN_TESTS.has(e.method)
    && e.method !== method && e.p !== null);
}

/** Прогоны того же вопроса, что у записи (включая её), по порядку. */
export function sameQuestion(entries: JournalEntry[], entry: JournalEntry): JournalEntry[] {
  return entries.filter((e) => e.question === entry.question);
}

export type Verdict = "agree" | "disagree" | null;

/**
 * Совпадают ли выводы основных тестов одного вопроса (последний прогон каждого метода).
 * null — меньше двух разных тестов с P.
 */
export function verdict(group: JournalEntry[]): Verdict {
  const last = new Map<string, JournalEntry>();
  for (const e of group) if (MAIN_TESTS.has(e.method) && e.significant !== null) last.set(e.method, e);
  if (last.size < 2) return null;
  const outcomes = new Set([...last.values()].map((e) => e.significant));
  return outcomes.size === 1 ? "agree" : "disagree";
}

export interface FormHint {
  /** Подсказка из плана анализа (а не из прогона журнала). */
  plan?: boolean;
  value: string;
  from?: JournalEntry;
}

/**
 * Подсказки полей формы из журнала: значение видно и подставляется по клику.
 * Множественная регрессия — подмодель из последнего отбора с тем же откликом.
 */
export function formHints(entries: JournalEntry[], method: string,
  columns: Record<string, string | undefined>): Record<string, FormHint> {
  if (method !== "multiple_regression" || !columns.y) return {};
  const from = [...entries].reverse().find((e) => SELECTION.has(e.method) && e.columns.y === columns.y
    && e.selected && e.selected.length > 0);
  if (!from || !from.selected) return {};
  const hints: Record<string, FormHint> = { submodel: { value: from.selected.join(", "), from } };
  const pool = typeof from.params.variables === "string" ? from.params.variables.trim() : "";
  if (pool) hints.variables = { value: pool, from };
  return hints;
}

/** Время записи для подписи: ЧЧ:ММ. */
export function clock(at: string): string {
  const m = /T(\d{2}):(\d{2})/.exec(at);
  return m ? `${m[1]}:${m[2]}` : at;
}

/** Параметры записи строкой «k = v; …» (без пустых). */
export function paramsText(params: Record<string, unknown>): string {
  return Object.entries(params)
    .filter(([, v]) => v !== "" && v !== null && v !== undefined)
    .map(([k, v]) => `${k} = ${Array.isArray(v) ? v.join(", ") : String(v)}`)
    .join("; ");
}

export type Cell = string | number;

/** «урожай.csv · 120 строк · SHA 1a2b3c4d» — короткий отпечаток для сверки файлов. */
export function dataText(data: RunData | null, t: (key: string) => string): string {
  if (!data) return "";
  return `${data.file} · ${data.rows} ${t("journal.rows")} · SHA ${data.sha256.slice(0, 8)}`;
}

/** «по плану» / «отклонение: …» / пусто, если плана не было. */
export function planText(plan: Deviation[] | null, t: (key: string) => string): string {
  if (plan === null) return "";
  if (!plan.length) return t("plan.ok");
  return `${t("plan.off")}: ${plan.map((d) => t(`plan.dev.${d}`)).join(", ")}`;
}

/** Таблица журнала для CSV и Excel: строка на расчёт. ``t`` — переводчик интерфейса. */
export function journalRows(entries: JournalEntry[], t: (key: string) => string): Cell[][] {
  const head = ["seq", "time", "data", "method", "columns", "params", "n", "stat", "p", "alpha", "conclusion",
    "warnings", "after", "reason", "plan"].map((k) => t(`journal.col.${k}`));
  return [head, ...entries.map((e) => [
    e.seq, e.at, dataText(e.data, t), e.label, e.question, paramsText(e.params), e.n ?? "", e.stat ?? "",
    e.p ?? "", e.alpha,
    e.significant === null ? "" : t(e.significant ? "journal.sig" : "journal.nonsig"),
    e.warnings.join(", "), e.afterResult ? t("journal.after") : "", e.reason, planText(e.plan, t),
  ])];
}

/** Заметки прогона для ноутбука журнала: смена теста после результата и её причина, план. */
export function entryNotes(e: JournalEntry, t: (key: string) => string): string[] {
  const notes: string[] = [];
  if (e.afterResult) notes.push(t("journal.after") + (e.reason ? `. ${t("journal.reasonPrefix")}: ${e.reason}` : ""));
  if (e.plan !== null) notes.push(e.plan.length ? planText(e.plan, t) : `${t("journal.planPrefix")}: ${t("plan.ok")}`);
  return notes;
}
