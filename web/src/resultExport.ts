/**
 * Выгрузка результата метода в CSV и Excel (аудит 05-07, 04-12).
 *
 * Один набор на результат: раздел «Итог» (метод, n, P, вывод, статистики с
 * подписями) и по разделу на каждую таблицу — оценки, ANOVA, дополнительные.
 * Excel — лист на раздел; CSV — разделы подряд, между ними пустая строка.
 * CSV собирает csvFile: знаки Excel того же языка и защита от формул (аудит 03-04).
 */

import { batchExportRows } from "./BatchTable";
import { twoBatchSections, twoRows } from "./TwoBatchTable";
import { alphaOf, conclusionLine } from "./conclusion";
import { messageTemplate } from "./coreMessages";
import { csvFile } from "./escape";
import { columnLabel, estimateLabel, extraTitle, statLabel, termLabel } from "./extraLabels";
import type { Lang } from "./i18n";
import type { StatResult } from "./pyodide/bridge";

export type Cell = string | number;
export interface Section {
  title: string;
  rows: Cell[][];
}

type Raw = Record<string, unknown>;
type T = (key: string) => string;

/** Данные графиков и служебные ключи: в таблицы не выгружаются. */
const NOT_TABLES = new Set(["plots", "curve", "curves", "points", "line", "column_names", "anova_table",
  "dendrogram", "surface", "profiles", "measurements"]);

const isObject = (v: unknown): v is Raw => !!v && typeof v === "object" && !Array.isArray(v);
const isScalar = (v: unknown) => v == null || ["number", "string", "boolean"].includes(typeof v);
const isRows = (v: unknown): v is Raw[] => Array.isArray(v) && v.length > 0 && v.every(isObject);

/**
 * Ячейка: числа — 12 значащих цифр (полная точность расчёта без хвостов
 * двоичной арифметики вроде 5.530000000000001), NaN и бесконечность — пусто.
 */
function cell(v: unknown): Cell {
  if (v == null) return "";
  if (typeof v === "number") return Number.isFinite(v) ? Number(v.toPrecision(12)) : "";
  if (typeof v === "boolean") return v ? "✓" : "—";
  if (Array.isArray(v)) return v.every(isScalar) ? v.map((x) => String(cell(x))).join(" ") : `[${v.length}]`;
  if (isObject(v)) return Object.entries(v).map(([k, x]) => `${k}=${cell(x)}`).join(", ");
  return String(v);
}

function summarySection(result: StatResult, t: T, lang: Lang, label: string, caveat: string | null): Section {
  const rows: Cell[][] = [[t("export.item"), t("export.value")], [t("export.method"), label],
    ["n", cell(result.n)]];
  if (result.p_value !== null) rows.push(["P", cell(result.p_value)], ["α", alphaOf(result)]);
  const line = conclusionLine(result, t);
  if (line) rows.push([t("export.conclusion"), line]);
  if (caveat) rows.push([t("export.caveat"), caveat]);
  for (const [k, v] of Object.entries(result.statistics)) rows.push([statLabel(k, lang), cell(v)]);
  return { title: t("export.summary"), rows };
}

function estimatesSection(result: StatResult, t: T, lang: Lang): Section | null {
  if (!result.estimates.length) return null;
  const head = [t("export.estimate"), t("export.value"), t("export.ciLower"), t("export.ciUpper"), "SE"];
  return {
    title: t("export.estimates"),
    rows: [head, ...result.estimates.map((e) => [estimateLabel(e.name, result.parameters?.labels, lang),
      cell(e.value), cell(e.ci_lower),
      cell(e.ci_upper), cell(e.std_error)])],
  };
}

/** Служебные ключи строк: для графиков и связи таблиц между собой. */
const SERVICE_KEYS = new Set(["key", "blk"]);

/** Строки однотипных объектов → таблица; колонки — объединение ключей по порядку. */
function rowsTable(rows: Raw[], lang: Lang): Cell[][] {
  const keys: string[] = [];
  rows.forEach((r) => Object.keys(r).forEach((k) => keys.includes(k) || SERVICE_KEYS.has(k) || keys.push(k)));
  return [keys.map((k) => columnLabel(k, lang)), ...rows.map((r) => keys.map((k) => cell(r[k])))];
}

/**
 * Таблица, в строках которой лежат свои таблицы: у члена модели — средние (rows) и пары (comparisons),
 * у шага отбора — тесты. Раньше на их месте стояло «[6]», и средние двухфакторного ANOVA в файл не попадали.
 */
function nestedSections(rows: Raw[], title: string, lang: Lang): Section[] {
  const inner = [...new Set(rows.flatMap((r) => Object.keys(r).filter((k) => isRows(r[k]))))];
  if (!inner.length) return [{ title, rows: rowsTable(rows, lang) }];
  const flat = rows.map((r) => Object.fromEntries(Object.entries(r).filter(([k]) => !inner.includes(k))));
  const name = (r: Raw, i: number) => String(["term", "factor", "scheme"].map((k) => r[k]).find((v) => typeof v === "string") ?? i + 1);
  return [
    ...(flat.some((r) => Object.keys(r).length > 1) ? [{ title, rows: rowsTable(flat, lang) }] : []),
    ...rows.flatMap((r, i) => inner.flatMap((k) => (isRows(r[k])
      ? [{ title: `${name(r, i)} · ${columnLabel(k, lang)}`, rows: rowsTable(r[k] as Raw[], lang) }] : []))),
  ];
}

/** Словари с одними и теми же числовыми ключами (сводка по колонкам): одна таблица, а не лист на каждую. */
function sameRecords(values: unknown[]): boolean {
  if (!values.every((v) => isObject(v) && Object.values(v).every(isScalar))) return false;
  const keys = (v: unknown) => Object.keys(v as Raw).join("\n");
  return keys(values[0]) !== "" && values.every((v) => keys(v) === keys(values[0]));
}

/** Значение параметра → разделы (вложенные словари — до двух уровней). */
function sectionsOf(value: unknown, title: string, lang: Lang, depth = 0): Section[] {
  if (isRows(value)) return nestedSections(value, title, lang);
  if (isObject(value) && Array.isArray(value.rows) && Array.isArray(value.columns)
      && Array.isArray(value.counts)) {
    const counts = value.counts as unknown[][];
    return [{ title, rows: [["", ...value.columns.map(cell)],
      ...value.rows.map((r, i) => [cell(r), ...(counts[i] ?? []).map(cell)])] }];
  }
  if (!isObject(value)) return [];
  const entries = Object.entries(value);
  if (entries.length && entries.every(([, v]) => isScalar(v))) {
    return [{ title, rows: entries.map(([k, v]) => [columnLabel(k, lang), cell(v)]) }];
  }
  if (entries.length > 1 && sameRecords(entries.map(([, v]) => v))) {
    const keys = Object.keys(entries[0][1] as Raw);
    return [{ title, rows: [["", ...keys.map((k) => columnLabel(k, lang))],
      ...entries.map(([name, v]) => [name, ...keys.map((k) => cell((v as Raw)[k]))])] }];
  }
  if (depth >= 2) return [];
  return entries.flatMap(([k, v]) => sectionsOf(v, `${title} · ${columnLabel(k, lang)}`, lang, depth + 1));
}

/** Страта на языке сайта; без перевода (номер, имя колонки) — как есть. */
const stratumLabel = (name: string, t: T): string => {
  const key = `anova.stratum.${name}`, label = t(key);
  return label === key ? name : label;
};

/** Все разделы результата в порядке экрана. */
export function resultSections(result: StatResult, t: T, lang: Lang, methodLabel?: string,
  caveat: string | null = null): Section[] {
  const params = (result.parameters ?? {}) as Raw;
  const out: Section[] = [summarySection(result, t, lang, methodLabel ?? result.method, caveat)];
  const est = estimatesSection(result, t, lang);
  if (est) out.push(est);
  if (isRows(params.anova_table)) {
    const rows = params.anova_table.map((r) => ({
      ...r, term: termLabel(String(r.term), lang), ...("stratum" in r ? { stratum: stratumLabel(String(r.stratum), t) } : {}) }));
    out.push({ title: t("export.anova"), rows: rowsTable(rows, lang) });
  }
  if (result.method === "batch_group_comparison") {
    if (twoRows(result)) return [...out, ...twoBatchSections(result, t)];
    return [...out, { title: t("batch.export"), rows: batchExportRows(result, t) }];
  }
  for (const [k, v] of Object.entries(params)) {
    if (!NOT_TABLES.has(k)) out.push(...sectionsOf(v, tableTitle(k, result.method, t, lang), lang));
  }
  return out;
}

/** Заголовок таблицы как на экране: попарные сравнения рисует свой блок со своим заголовком. */
function tableTitle(key: string, method: string, t: T, lang: Lang): string {
  return key === "comparisons" ? t("cmp.title") : extraTitle(key, lang, method);
}

/** CSV: разделы подряд, заголовок раздела строкой, пустая строка между. */
export function sectionsToCsv(sections: Section[], lang: Lang): string {
  return csvFile(sections.flatMap((sec, i) => [...(i > 0 ? [[]] : []), [sec.title], ...sec.rows]), lang);
}

/** Имена листов Excel: без []:*?/\, не длиннее 31 знака, без повторов. */
export function sheetNames(sections: Section[]): string[] {
  const used = new Set<string>();
  return sections.map((sec) => {
    const base = sec.title.replace(/[[\]:*?/\\]/g, " ").trim().slice(0, 31) || "Sheet";
    let name = base;
    for (let n = 2; used.has(name.toLowerCase()); n++) name = `${base.slice(0, 31 - `(${n})`.length - 1)} (${n})`;
    used.add(name.toLowerCase());
    return name;
  });
}

/** Подписи для выгруженного скрипта (core/export.py): ключи ядра → названия, как в CSV и Excel. */
export interface ScriptLabels {
  tables: Record<string, string>;
  columns: Record<string, string>;
  terms: Record<string, string>;
  statistics: Record<string, string>;
  /** Код предупреждения → шаблон текста сайта с плейсхолдерами {name}. */
  messages: Record<string, string>;
}

/** Подписи таблиц верхнего уровня result.parameters, их колонок, членов ANOVA и статистик. */
export function scriptLabels(result: StatResult, t: T, lang: Lang): ScriptLabels {
  const out: ScriptLabels = { tables: {}, columns: {}, terms: {}, statistics: {}, messages: {} };
  for (const [k, v] of Object.entries((result.parameters ?? {}) as Raw)) {
    if (!isRows(v)) continue;
    out.tables[k] = k === "anova_table" ? t("export.anova") : tableTitle(k, result.method, t, lang);
    v.forEach((r) => Object.keys(r).forEach((c) => { out.columns[c] = columnLabel(c, lang); }));
    if (k === "anova_table") v.forEach((r) => { out.terms[String(r.term)] = termLabel(String(r.term), lang); });
  }
  for (const k of Object.keys(result.statistics ?? {})) out.statistics[k] = statLabel(k, lang);
  for (const w of result.warnings ?? []) out.messages[w.code] = messageTemplate(w.code, lang) ?? w.message;
  return out;
}
