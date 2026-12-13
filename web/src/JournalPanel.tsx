/**
 * Панель «Журнал анализа»: расчёты по файлу, сравнение прогонов одного вопроса,
 * причина смены теста после результата и выгрузка журнала в CSV.
 */

import { useState, type CSSProperties } from "react";
import { pText } from "./conclusion";
import { downloadBlob } from "./download";
import { csvCell } from "./escape";
import { useLang, useT } from "./i18n";
import type { Plan } from "./plan";
import { APP_VERSION } from "./provenance";
import { buildReport, type MethodLabels } from "./report";
import { clock, journalRows, planText, sameQuestion, verdict, type JournalEntry } from "./journal";
import { c, s } from "./styles";

export function JournalPanel({ entries, onReason, plan = null, context = "", labels = {}, onNotebook }: {
  entries: JournalEntry[];
  onReason: (seq: number, reason: string) => void;
  /** Ноутбук журнала (.zip): прогоны повторяются ядром, вывод — в ячейках. */
  onNotebook?: () => Promise<void>;
  /** План, тип исследования и подписи форм — для черновика отчёта (этап 6). */
  plan?: Plan | null;
  context?: string;
  labels?: Record<string, MethodLabels>;
}) {
  const t = useT();
  if (!entries.length) return null;
  const latest = entries[entries.length - 1];
  const group = sameQuestion(entries, latest);
  return (
    <section style={s.panel} aria-labelledby="journal-title">
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "baseline", gap: "0.4rem 1rem" }}>
        <h2 id="journal-title" style={{ ...s.h2, margin: 0, flex: "1 1 auto" }}>
          {t("journal.title")} <span style={{ color: c.muted, fontWeight: 400 }}>({entries.length})</span>
        </h2>
        <button type="button" onClick={() => exportCsv(entries, t)} style={LINK}>
          {t("journal.export")}
        </button>
        {onNotebook && <NotebookButton onNotebook={onNotebook} />}
      </div>
      <p style={{ color: c.muted, fontSize: "0.85rem", margin: "0.3rem 0 0.7rem" }}>{t("journal.lead")}</p>
      <Report entries={entries} plan={plan} context={context} labels={labels} />
      {latest.question && group.length > 1 && <Comparison group={group} />}
      <ol reversed style={{ listStyle: "none", padding: 0, margin: 0 }}>
        {[...entries].reverse().map((e) => <Entry key={e.seq} entry={e} onReason={onReason} />)}
      </ol>
    </section>
  );
}

/** Кнопка «Ноутбук журнала»: пока собирается — «Повторяю прогоны…», ошибка — строкой рядом. */
function NotebookButton({ onNotebook }: { onNotebook: () => Promise<void> }) {
  const t = useT();
  const [state, setState] = useState<"idle" | "busy" | "failed">("idle");
  const run = async () => {
    setState("busy");
    try {
      await onNotebook();
      setState("idle");
    } catch {
      setState("failed");
    }
  };
  return (
    <>
      <button type="button" onClick={run} style={LINK} disabled={state === "busy"} title={t("journal.notebookHint")}>
        {t(state === "busy" ? "journal.notebookBusy" : "journal.notebook")}
      </button>
      {state === "failed" && (
        <span role="alert" style={{ fontSize: "0.8rem", color: c.muted }}>{t("journal.notebookFailed")}</span>
      )}
    </>
  );
}

/** Прогоны одного вопроса рядом: вывод и замечания каждого, совпадают ли выводы. */
function Comparison({ group }: { group: JournalEntry[] }) {
  const t = useT();
  const v = verdict(group);
  return (
    <div style={{ border: `1px solid ${c.border}`, borderRadius: 6, padding: "0.5rem 0.6rem",
      marginBottom: "0.8rem" }}>
      <div style={{ fontSize: "0.85rem", fontWeight: 600, marginBottom: "0.3rem", overflowWrap: "anywhere" }}>
        {t("journal.question").replace("{columns}", group[0].question)}
      </div>
      <ul style={{ listStyle: "none", padding: 0, margin: 0, fontSize: "0.82rem" }}>
        {group.map((e) => (
          <li key={e.seq} style={{ display: "flex", flexWrap: "wrap", gap: "0.1rem 0.6rem", padding: "0.2rem 0",
            borderTop: `1px solid ${c.border}`, overflowWrap: "anywhere" }}>
            <span style={{ color: c.muted }}>№{e.seq}</span>
            <span>{e.label}</span>
            <span style={s.mono}>{statLine(e)}</span>
            {e.significant !== null && <span>{t(e.significant ? "journal.sig" : "journal.nonsig")}</span>}
            <span style={{ color: e.warnings.length ? c.warn : c.muted }}>
              {t("journal.warnings").replace("{n}", String(e.warnings.length))}
            </span>
          </li>
        ))}
      </ul>
      {v && (
        <div style={{ marginTop: "0.4rem", fontSize: "0.85rem", color: v === "agree" ? c.ok : c.warn }}>
          {t(v === "agree" ? "journal.agree" : "journal.disagree")}
        </div>
      )}
    </div>
  );
}

function Entry({ entry: e, onReason }: { entry: JournalEntry; onReason: (seq: number, r: string) => void }) {
  const t = useT();
  return (
    <li style={{ borderTop: `1px solid ${c.border}`, padding: "0.45rem 0", fontSize: "0.85rem" }}>
      <div style={{ overflowWrap: "anywhere" }}>
        <span style={{ color: c.muted }}>№{e.seq} · {clock(e.at)} · </span>
        <b>{e.label}</b>
        {e.question && <span style={{ color: c.muted }}> · {e.question}</span>}
      </div>
      {(e.stat || e.p !== null) && (
        <div style={{ ...s.mono, marginTop: "0.1rem" }}>
          {statLine(e)}
          {e.significant !== null && (
            <span style={{ fontFamily: "inherit", color: c.muted }}>
              {" — "}{t(e.significant ? "journal.sig" : "journal.nonsig")}
            </span>
          )}
        </div>
      )}
      {e.warnings.length > 0 && (
        <div style={{ color: c.warn, marginTop: "0.1rem" }}>
          {t("journal.warnings").replace("{n}", String(e.warnings.length))}
        </div>
      )}
      {e.plan !== null && (
        <div style={{ marginTop: "0.1rem", color: e.plan.length ? c.warn : c.ok }}>
          {e.plan.length ? planText(e.plan, t) : `✓ ${t("plan.ok")}`}
        </div>
      )}
      {e.afterResult && <Reason entry={e} onReason={onReason} />}
    </li>
  );
}

/** Тест сменён после результата: пометка и необязательная причина (уходит в отчёт). */
function Reason({ entry: e, onReason }: { entry: JournalEntry; onReason: (seq: number, r: string) => void }) {
  const t = useT();
  const id = `journal-reason-${e.seq}`;
  return (
    <div style={{ marginTop: "0.3rem", background: c.warnBg, borderLeft: `3px solid ${c.warnLine}`,
      padding: "0.35rem 0.5rem", borderRadius: "0 6px 6px 0" }}>
      <div style={{ color: c.warn, fontWeight: 600 }}>{t("journal.after")}</div>
      <div style={{ color: c.text, fontSize: "0.82rem", margin: "0.15rem 0 0.3rem" }}>{t("journal.afterNote")}</div>
      <label htmlFor={id} style={{ ...s.label, marginBottom: "0.15rem" }}>{t("journal.reason")}</label>
      <input
        id={id}
        type="text"
        value={e.reason}
        placeholder={t("journal.reasonPlaceholder")}
        onChange={(ev) => onReason(e.seq, ev.target.value)}
        style={{ ...s.select, width: "100%", boxSizing: "border-box" }}
      />
    </div>
  );
}

/** «F(2, 15) = 3.4, P = 0.060». */
function statLine(e: JournalEntry): string {
  const p = e.p !== null ? `P ${pText(e.p)}` : "";
  return [e.stat ?? "", p].filter(Boolean).join(", ");
}

const LINK: CSSProperties = {
  border: "none", background: "transparent", color: c.accent, padding: "0.2rem 0", minHeight: 24,
  fontSize: "0.85rem", cursor: "pointer",
};

/** CSV журнала: «;», BOM для Excel, ячейки через csvCell (защита от формул, аудит 03-04). */
function exportCsv(entries: JournalEntry[], t: (key: string) => string): void {
  const text = "\ufeff" + journalRows(entries, t).map((r) => r.map((x) => csvCell(x)).join(";")).join("\n") + "\n";
  downloadBlob(new Blob([text], { type: "text/csv;charset=utf-8" }), "biostat_journal.csv");
}


/** Черновик «Методы и результаты» (report.ts): текст для копирования и файл .md. */
function Report({ entries, plan, context, labels }: {
  entries: JournalEntry[]; plan: Plan | null; context: string; labels: Record<string, MethodLabels>;
}) {
  const t = useT();
  const lang = useLang();
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  const text = open ? buildReport({ entries, plan, context, labels, appVersion: APP_VERSION,
    date: new Date().toISOString() }, t) : "";
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);  // нет доступа к буферу — текст выделяется в поле вручную
    }
  };
  const download = () => downloadBlob(new Blob([text], { type: "text/markdown;charset=utf-8" }),
    `biostat_report_${lang}.md`);
  return (
    <div style={{ marginBottom: "0.8rem" }}>
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} style={LINK}>
        {open ? "▾" : "▸"} {t("report.button")}
      </button>
      {open && (
        <div style={{ marginTop: "0.4rem" }}>
          <p style={{ color: c.muted, fontSize: "0.82rem", margin: "0 0 0.4rem" }}>{t("report.lead")}</p>
          <textarea readOnly value={text} aria-label={t("report.button")} rows={16}
            onFocus={(e) => e.currentTarget.select()}
            style={{ ...s.mono, width: "100%", boxSizing: "border-box", fontSize: "0.8rem",
              border: `1px solid ${c.border}`, borderRadius: 6, padding: "0.5rem", resize: "vertical" }} />
          <div style={{ display: "flex", gap: "1rem", marginTop: "0.3rem" }}>
            <button type="button" onClick={copy} style={LINK}>{t(copied ? "report.copied" : "report.copy")}</button>
            <button type="button" onClick={download} style={LINK}>{t("report.download")}</button>
          </div>
        </div>
      )}
    </div>
  );
}
