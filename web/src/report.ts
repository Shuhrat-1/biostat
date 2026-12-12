/**
 * Черновик «Методы и результаты» (этап 6 «Отчёт») по журналу и плану — Markdown.
 *
 * Список содержания — Welham, стр. 539–542: данные, план и стратегия, методы с
 * параметрами, ПО и версия; результаты — статистика, df, P (3 знака, стр. 542);
 * ограничения. Черновик: дизайн опыта и отбор выборки BioStat не знает — их
 * дописывает автор. Только чистые функции без импортов значений (Node-тесты).
 */

import type { JournalEntry } from "./journal";
import type { Plan } from "./plan";

type T = (key: string) => string;

export interface ReportInput {
  entries: JournalEntry[];
  plan: Plan | null;
  /** «observational» — оговорка о причинности (Welham, стр. 3). */
  context: string;
  appVersion: string;
  /** Дата черновика, ISO (YYYY-MM-DD…). */
  date: string;
  /** Подписи слотов и параметров формы по методам; нет — сырые ключи. */
  labels?: Record<string, MethodLabels>;
}

export interface MethodLabels {
  slots: Record<string, string>;
  params: Record<string, string>;
}

const NO_LABELS: MethodLabels = { slots: {}, params: {} };

const fill = (text: string, values: Record<string, string | number>) =>
  Object.entries(values).reduce((s, [k, v]) => s.split(`{${k}}`).join(String(v)), text);

/** P по правилу книги: три знака после запятой (Welham, стр. 542). */
export function pReport(p: number): string {
  return p < 0.001 ? "P < 0.001" : `P = ${p.toFixed(3)}`;
}

/** Подпись варианта списка — как в форме: opt.<параметр>.<значение>, иначе значение. */
function optionText(t: T, param: string, value: unknown): string {
  const raw = Array.isArray(value) ? value.join(", ") : String(value);
  const key = `opt.${param}.${raw}`;
  const label = t(key);
  return label === key ? raw : label;
}

/** Параметры прогона подписями формы, без пустых и без α (α — отдельно). */
function paramsLine(params: Record<string, unknown>, labels: MethodLabels, t: T): string {
  return Object.entries(params)
    .filter(([k, v]) => k !== "alpha" && v !== "" && v !== null && v !== undefined)
    .map(([k, v]) => `${labels.params[k] ?? k}: ${optionText(t, k, v)}`)
    .join("; ");
}

function columnsLine(columns: Record<string, string>, labels: MethodLabels): string {
  return Object.entries(columns).filter(([, v]) => v)
    .map(([k, v]) => `${labels.slots[k] ?? k}: ${v}`).join(", ");
}

/** Файлы, на которых считали: имя, строки, отпечаток — без повторов. */
function dataSection(entries: JournalEntry[], t: T): string[] {
  const seen = new Map<string, string>();
  for (const e of entries) {
    if (e.data && !seen.has(e.data.sha256)) {
      seen.set(e.data.sha256, fill(t("report.data"), { file: e.data.file, rows: e.data.rows,
        sha: e.data.sha256.slice(0, 12) }));
    }
  }
  return [...seen.values()].map((line) => `- ${line}`);
}

function planSection(plan: Plan, entries: JournalEntry[], t: T): string[] {
  const planned = entries.filter((e) => e.plan !== null).length;
  const lines = [
    plan.question && `- ${t("plan.question")}: ${plan.question}`,
    (plan.response || plan.factor) && `- ${t("plan.response")}: ${plan.response || "—"}; ${t("plan.factor")}: ${plan.factor || "—"}`,
    `- α = ${plan.alpha}; H₁: ${t(`plan.dir.${plan.direction}`)}`,
    `- ${t("report.comparisons")}: ${t(`plan.cmp.${plan.comparisons}`)}`
      + (plan.control ? `; ${fill(t("report.control"), { level: plan.control })}` : ""),
    plan.d !== null && `- ${t("plan.d")}: ${plan.d}`,
    `- ${t("plan.goal")}: ${t(`plan.goal.${plan.goal}`)}`,
    `- ${fill(t("report.planRuns"), { k: planned, n: entries.length })}`,
  ];
  return lines.filter((x): x is string => Boolean(x));
}

/** Методы: по строке на прогон — метод, колонки, параметры, α. */
function methodsSection(input: ReportInput, t: T): string[] {
  return input.entries.map((e) => {
    const labels = input.labels?.[e.method] ?? NO_LABELS;
    const params = paramsLine(e.params, labels, t);
    const cols = columnsLine(e.columns, labels);
    return `- ${e.label}${cols ? ` (${cols})` : ""}${params ? `; ${params}` : ""}; α = ${e.alpha}.`
      + (e.afterResult ? ` ${fill(t("report.after"), { reason: e.reason || t("report.noReason") })}` : "");
  });
}

/** Результаты: статистика, n, P и вывод; замечания методов — кодами. */
function resultsSection(entries: JournalEntry[], t: T): string[] {
  return entries.map((e) => {
    const parts = [e.stat, e.p !== null ? pReport(e.p) : null, e.n !== null ? `n = ${e.n}` : null]
      .filter(Boolean).join(", ");
    const verdict = e.significant === null ? "" : ` — ${t(e.significant ? "journal.sig" : "journal.nonsig")}`;
    const selected = e.selected?.length ? `; ${t("report.selected")}: ${e.selected.join(", ")}` : "";
    const pairs = e.pairs === null || e.pairs === undefined ? ""
      : `; ${t("report.pairs")}: ${e.pairs.length ? e.pairs.join(", ") : t("report.noPairs")}`;
    const notes = e.warnings.length ? ` ${t("report.warnings")}: ${e.warnings.join(", ")}.` : "";
    return `- ${e.label}: ${parts || "—"}${verdict}${selected}${pairs}.${notes}`;
  });
}

/** Ограничения: наблюдение, смена теста после результата, отклонения от плана, расхождение выводов. */
function limitsSection(input: ReportInput, t: T): string[] {
  const { entries, context } = input;
  const out: string[] = [];
  if (context === "observational") out.push(t("report.observational"));
  if (entries.some((e) => e.afterResult)) out.push(t("report.switched"));
  const off = entries.filter((e) => e.plan?.length);
  if (off.length) {
    out.push(fill(t("report.deviations"), { runs: off.map((e) =>
      `${e.label} (${e.plan!.map((d) => t(`plan.dev.${d}`)).join(", ")})`).join("; ") }));
  }
  const byQuestion = new Map<string, Set<boolean>>();
  for (const e of entries) {
    if (e.significant === null || !e.question) continue;
    byQuestion.set(e.question, (byQuestion.get(e.question) ?? new Set()).add(e.significant));
  }
  for (const [question, verdicts] of byQuestion) {
    if (verdicts.size > 1) out.push(fill(t("report.disagree"), { question }));
  }
  return out.map((line) => `- ${line}`);
}

/** Весь черновик Markdown. Пустой журнал — пустая строка. */
export function buildReport(input: ReportInput, t: T): string {
  const { entries, plan } = input;
  if (!entries.length) return "";
  const title = plan?.question || t("report.title");
  const blocks: string[][] = [
    [`# ${title}`, "", `_${fill(t("report.draft"), { version: input.appVersion, date: input.date.slice(0, 10) })}_`],
    [`## ${t("report.methods")}`],
    dataSection(entries, t).length ? [`### ${t("report.dataTitle")}`, ...dataSection(entries, t)] : [],
    plan ? [`### ${t("plan.title")}`, ...planSection(plan, entries, t)] : [],
    [`### ${t("report.analysis")}`, ...methodsSection(input, t)],
    [`### ${t("report.software")}`, `- ${fill(t("report.softwareLine"), { version: input.appVersion })}`],
    [`## ${t("report.results")}`, ...resultsSection(entries, t)],
  ];
  const limits = limitsSection(input, t);
  if (limits.length) blocks.push([`## ${t("report.limits")}`, ...limits]);
  blocks.push([`## ${t("report.todo")}`, `- ${t("report.todoDesign")}`, `- ${t("report.todoTables")}`]);
  return blocks.filter((b) => b.length).map((b) => b.join("\n")).join("\n\n") + "\n";
}
