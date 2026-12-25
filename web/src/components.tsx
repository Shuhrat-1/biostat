/** Компоненты интерфейса: загрузка, качество данных, предпросмотр,
 *  выбор метода, вывод результата. */

import { useEffect, useId, useRef, useState } from "react";
import { NumberField } from "./NumberField";
import { BatchTable } from "./BatchTable";
import { TWO_WAY_METHOD, TwoWayTables } from "./TwoWayTables";
import { PCA_METHOD, PcaTables } from "./PcaTables";
import { MANOVA_METHOD, ManovaTables } from "./ManovaTables";
import { LDA_METHOD, LdaTables } from "./LdaTables";
import { CLUSTER_METHOD, ClusterTables } from "./ClusterTables";
import { SkTables } from "./SkTables";
import { StabilityTable } from "./StabilityTable";
import { HeritabilityTables } from "./HeritabilityTables";
import { AugmentedTables } from "./AugmentedTables";
import { LinkToPath, PATH_METHOD, PathTables } from "./PathTables";
import { CENSORED_KM_METHOD, CENSORED_METHOD, CensoredKmTables, CensoredTables, LinkCensored } from "./CensoredTables";
import { COX_METHOD, CoxTables, LinkToCox } from "./CoxTables";
import { BLAND_METHOD, BlandTables } from "./BlandTables";
import { COCHRAN_METHOD, CochranTables } from "./CochranTables";
import { KENDALL_METHOD, KendallTables } from "./KendallTables";
import { PARTIAL_METHOD, PartialTables } from "./PartialTables";
import { ICC_METHOD, IccTables } from "./IccTables";
import { KAPPA_METHOD, KappaTables } from "./KappaTables";
import { SERIAL_METHOD, SerialTables } from "./SerialTables";
import { SURVIVAL_METHOD, SurvivalTables } from "./SurvivalTables";
import type {
  ColumnProfile,
  ColumnSelection,
  ColumnType,
  MethodParam,
  MethodSuggestion,
  ParsedTable,
  StatResult,
} from "./pyodide/bridge";
import { exportScript, R_METHODS } from "./pyodide/bridge";
import { useLang, useT } from "./i18n";
import { fixedOrSmall, groupDigits } from "./numberText";
import { fillBlock, fillColumns } from "./columnFill";
import { alphaOf, conclusionLine, pText } from "./conclusion";
import { effectRows } from "./effectSize";
import { csvFile } from "./escape";
import { downloadBlob } from "./download";
import { provenanceLine, provenanceRows, type Provenance } from "./provenance";
import { resultSections, scriptLabels, sectionsToCsv, sheetNames } from "./resultExport";
import { clock, formHints, journalRows, type FormHint, type JournalEntry } from "./journal";
import { differences, planValues, practical, type Plan, type Practical } from "./plan";
import { columnLabel, estimateLabel, extraTitle, statLabel, termLabel } from "./extraLabels";
import { MAX_SHOWN_COLUMNS } from "./limits";
import { useCoreMessage } from "./coreMessages";
import { needsCausalityCaveat, type Context } from "./mapState";
import { c, s, typeBadgeStyle } from "./styles";

/* ------------------------------ Загрузка ------------------------------ */

/* --------------------- Непригодный файл --------------------- */

export function UnusableFile({
  table,
  onReset,
}: {
  table: ParsedTable;
  onReset: () => void;
}) {
  const t = useT();
  const tm = useCoreMessage();
  const reason = table.usability.reason ?? "no_columns";

  return (
    <div style={s.panel}>
      <div
        style={{
          padding: "0.85rem 1rem",
          background: c.warnBg,
          color: c.warn,
          borderRadius: 6,
          fontSize: "0.95rem",
          lineHeight: 1.5,
          marginBottom: "1rem",
        }}
      >
        {tm({ code: reason, message: reason })}
      </div>

      {/* Предупреждения детекции — помогают понять, что пошло не так. */}
      {table.warnings.length > 0 && (
        <ul
          style={{
            margin: "0 0 1rem",
            paddingLeft: "1.1rem",
            fontSize: "0.85rem",
            color: c.muted,
          }}
        >
          {table.warnings.map((w, i) => (
            <li key={i}>{tm(w)}</li>
          ))}
        </ul>
      )}

      <button style={s.button} onClick={onReset}>
        {t("reset")}
      </button>
    </div>
  );
}

/** Имя загруженного файла и справа — «Загрузить другой файл»; на узком экране кнопка уходит вниз. */
function FileRow({ name, onReset }: { name: string; onReset: () => void }) {
  const t = useT();
  return (
    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between",
      gap: "0.5rem 1rem", marginBottom: "0.9rem", fontSize: "0.9rem" }}>
      <span style={{ minWidth: 0, overflowWrap: "anywhere" }}>
        <span style={{ color: c.muted }}>{t("quality.file")}: </span>
        <strong>{name}</strong>
      </span>
      <button
        onClick={onReset}
        style={{ ...s.button, background: "transparent", color: c.accent,
          border: `1px solid ${c.accent}`, padding: "0.35rem 0.8rem", marginLeft: "auto" }}
      >
        {t("reset")}
      </button>
    </div>
  );
}

/* ------------------------- Стартовый экран ------------------------- */

export function WelcomeScreen({
  onFile,
  onExample,
  onPlanning,
  busy,
}: {
  onFile: (file: File) => void;
  onExample: () => void;
  /** Открыть методы, которым не нужны данные (планирование опыта). */
  onPlanning: () => void;
  busy: boolean;
}) {
  const t = useT();
  const points = [
    t("welcome.point.methods"),
    t("welcome.point.formats"),
    t("welcome.point.quality"),
  ];

  return (
    <div>
      <div style={{ maxWidth: 640, marginBottom: "1.5rem" }}>
        <h2 style={{ fontSize: "1.3rem", margin: "0 0 0.6rem", lineHeight: 1.3 }}>
          {t("welcome.title")}
        </h2>
        <p style={{ color: c.text, lineHeight: 1.55, margin: "0 0 0.9rem" }}>
          {t("welcome.lead")}
        </p>
        <ul
          style={{
            margin: "0 0 1rem",
            paddingLeft: "1.1rem",
            color: c.muted,
            fontSize: "0.9rem",
            lineHeight: 1.6,
          }}
        >
          {points.map((p, i) => (
            <li key={i}>{p}</li>
          ))}
        </ul>
        <div
          style={{
            padding: "0.6rem 0.85rem",
            background: c.okBg,
            color: c.ok,
            borderRadius: 6,
            fontSize: "0.85rem",
            lineHeight: 1.5,
          }}
        >
          {t("welcome.privacy")}
        </div>
      </div>

      <FileDrop onFile={onFile} busy={busy} />

      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "0.7rem",
          margin: "1rem 0 0",
        }}
      >
        <span style={{ color: c.muted, fontSize: "0.85rem" }}>
          {t("welcome.or")}
        </span>
        <button
          onClick={onExample}
          disabled={busy}
          style={{
            ...s.button,
            ...(busy ? s.buttonDisabled : {}),
            background: "transparent",
            color: c.accent,
            border: `1px solid ${c.accent}`,
          }}
        >
          {t("welcome.tryExample")}
        </button>
        <button
          onClick={onPlanning}
          disabled={busy}
          title={t("welcome.planningHint")}
          style={{
            ...s.button,
            ...(busy ? s.buttonDisabled : {}),
            background: "transparent",
            color: c.muted,
            border: `1px solid ${c.border}`,
          }}
        >
          {t("welcome.planning")}
        </button>
      </div>
    </div>
  );
}

/* ------------------------------ Загрузка ------------------------------ */

export function FileDrop({
  onFile,
  busy,
}: {
  onFile: (file: File) => void;
  busy: boolean;
}) {
  const t = useT();
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  return (
    <div
      role="button"
      tabIndex={0}
      aria-disabled={busy}
      style={{ ...s.drop, ...(over ? s.dropActive : {}) }}
      onClick={() => !busy && input.current?.click()}
      onKeyDown={(e) => {
        // С клавиатуры зона — кнопка: Enter и пробел открывают выбор файла (аудит 04-01).
        if (e.key !== "Enter" && e.key !== " ") return;
        e.preventDefault();
        if (!busy) input.current?.click();
      }}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const file = e.dataTransfer.files[0];
        if (file && !busy) onFile(file);
      }}
    >
      <input
        ref={input}
        type="file"
        accept=".csv,.txt,.tsv"
        style={{ display: "none" }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onFile(file);
          e.target.value = "";
        }}
      />
      <div style={{ fontSize: "1rem", marginBottom: "0.3rem" }}>
        {busy ? t("drop.parsing") : t("drop.hint")}
      </div>
      <div style={{ color: c.muted, fontSize: "0.85rem" }}>
        {t("drop.privacy")}
      </div>
    </div>
  );
}

/* --------------------------- Качество данных -------------------------- */

const VERDICT_STYLE: Record<string, { bg: string; fg: string }> = {
  ok: { bg: c.okBg, fg: c.ok },
  warnings: { bg: c.warnBg, fg: c.warn },
  problems: { bg: c.badBg, fg: c.bad },
};

export function QualityPanel({ table, fileName, onReset, onMakeCategory }: {
  table: ParsedTable;
  fileName: string;
  onReset: () => void;
  /** Числовые коды вариантов → категория (тип колонки, как в «Предпросмотре»). */
  onMakeCategory?: (column: string) => void;
}) {
  const t = useT();
  const tm = useCoreMessage();
  const q = table.quality;
  const v = VERDICT_STYLE[q.verdict] ?? VERDICT_STYLE.warnings;
  const d = table.dialect;

  return (
    <div style={s.panel}>
      <h2 style={s.h2}>{t("quality.title")}</h2>
      <FileRow name={fileName} onReset={onReset} />
      <div
        style={{
          padding: "0.7rem 0.9rem",
          background: v.bg,
          color: v.fg,
          borderRadius: 6,
          fontWeight: 600,
          marginBottom: "0.9rem",
        }}
      >
        {t(`quality.${q.verdict}`)}
      </div>

      <div style={{ ...s.row, gap: "1.5rem", fontSize: "0.85rem" }}>
        <Stat label={t("quality.rows")} value={groupDigits(q.n_rows)} />
        <Stat label={t("quality.columns")} value={q.n_columns} />
        <Stat label={t("quality.missing")} value={q.n_missing} />
        <Stat label={t("quality.mismatch")} value={q.n_type_mismatch} />
      </div>

      <div
        style={{
          marginTop: "0.9rem",
          fontSize: "0.8rem",
          color: c.muted,
          ...s.mono,
        }}
      >
        {d.encoding} · {t("dialect.delimiter")} {JSON.stringify(d.delimiter)} ·{" "}
        {t("dialect.decimal")} {JSON.stringify(d.decimal)} · {t("dialect.header")}{" "}
        {d.has_header ? t("dialect.header.yes") : t("dialect.header.no")}
      </div>

      {q.top_issues.length > 0 && (
        <ul style={{ margin: "0.9rem 0 0", paddingLeft: "1.1rem", fontSize: "0.85rem" }}>
          {q.top_issues.map((it, i) => (
            <li key={i} style={{ marginBottom: "0.25rem" }}>
              <strong>{it.column}</strong>: {tm(it)}
              {it.code === "likely_categorical" && onMakeCategory && (
                <button type="button" onClick={() => onMakeCategory(it.column)}
                  style={{ ...s.button, padding: "0.15rem 0.55rem", fontSize: "0.8rem", marginLeft: 8 }}>
                  {t("quality.makeCategory")}
                </button>
              )}
            </li>
          ))}
        </ul>
      )}

      {table.warnings.map((w, i) => (
        <div key={i} style={{ marginTop: "0.5rem", fontSize: "0.85rem", color: c.warn }}>
          {tm(w)}
        </div>
      ))}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div>
      <div style={{ color: c.muted, fontSize: "0.78rem" }}>{label}</div>
      <div style={{ fontSize: "1.15rem", fontWeight: 600 }}>{value}</div>
    </div>
  );
}

/* ---------------------------- Предпросмотр ---------------------------- */

export function PreviewPanel({
  table,
  overrides,
  onTypeChange,
  onLoadRows,
  busy,
  folded = false,
  onToggleFold,
}: {
  table: ParsedTable;
  overrides: Record<string, ColumnType>;
  onTypeChange: (column: string, type: ColumnType) => void;
  onLoadRows: (start: number, count: number) => Promise<string[][]>;
  busy: boolean;
  /** Свёрнут до заголовка (после первого расчёта, аудит 05-03). */
  folded?: boolean;
  onToggleFold?: () => void;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [pageSize, setPageSize] = useState(10);
  const [rows, setRows] = useState<string[][]>(table.preview_rows.slice(0, 10));
  const [loading, setLoading] = useState(false);
  const byName = new Map(table.profiles.map((p) => [p.name, p]));
  // Широкий файл: рисуем первые MAX_SHOWN_COLUMNS колонок, остальные доступны в расчётах.
  const shownHeader = table.header.slice(0, MAX_SHOWN_COLUMNS);

  // При смене таблицы (новый файл, смена типа) — сброс к первой странице.
  useEffect(() => {
    setRows(table.preview_rows.slice(0, pageSize));
  }, [table]);

  const hasMore = rows.length < table.n_rows;

  const loadMore = async () => {
    if (loading || !hasMore) return;
    setLoading(true);
    try {
      const next = await onLoadRows(rows.length, pageSize);
      setRows((prev) => [...prev, ...next]);
    } finally {
      setLoading(false);
    }
  };

  // Автоподгрузка при прокрутке к низу контейнера.
  const onScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const el = e.currentTarget;
    if (el.scrollHeight - el.scrollTop - el.clientHeight < 80) {
      void loadMore();
    }
  };

  const changePageSize = (size: number) => {
    setPageSize(size);
    // Перезагружаем первую порцию нового размера с начала.
    void (async () => {
      setLoading(true);
      try {
        const first = await onLoadRows(0, size);
        setRows(first);
      } finally {
        setLoading(false);
      }
    })();
  };

  return (
    <div style={s.panel}>
      <div style={{ display: "flex", alignItems: "baseline", gap: "0.75rem", flexWrap: "wrap" }}>
        <h2 style={{ ...s.h2, ...(folded ? { marginBottom: 0 } : {}) }}>
          {t("preview.title")}
          <span style={{ fontWeight: 400, color: c.muted, fontSize: "0.85rem" }}>
            {" "}
            · {t("preview.shown")} {rows.length} {t("preview.of")}{" "}
            {groupDigits(table.n_rows)}
          </span>
        </h2>
        {onToggleFold && (
          <button
            onClick={onToggleFold}
            aria-expanded={!folded}
            aria-controls="preview-body"
            style={{ ...s.button, background: "transparent", color: c.accent, padding: "0.3rem 0",
              minHeight: 24 }}
          >
            {folded ? t("preview.unfold") : t("preview.fold")}
          </button>
        )}
      </div>
      {!folded && (
        <div id="preview-body">
          <CodeColumnsHint table={table} overrides={overrides} onTypeChange={onTypeChange} busy={busy} />
          {table.header.length > MAX_SHOWN_COLUMNS && (
            <div style={{ color: c.muted, fontSize: "0.85rem", marginBottom: "0.5rem" }}>
              {t("preview.columnsCapped")
                .replace("{shown}", String(MAX_SHOWN_COLUMNS))
                .replace("{total}", groupDigits(table.header.length))}
            </div>
          )}

          <div style={{ ...s.row, marginBottom: "0.6rem" }}>
            <label style={{ fontSize: "0.82rem", color: c.muted }}>
              {t("preview.pageSize")}:{" "}
              <select
                value={pageSize}
                onChange={(e) => changePageSize(Number(e.target.value))}
                style={{ ...s.select, minWidth: 70, padding: "0.2rem 0.4rem" }}
              >
                {[10, 25, 50, 100].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div style={{ maxHeight: 420, overflow: "auto" }} onScroll={onScroll}>
            <table style={s.table}>
              <thead>
                <tr>
                  {/* Индикатор номера строки */}
                  <th
                    style={{
                      ...s.th,
                      position: "sticky",
                      top: 0,
                      background: c.panel,
                      color: c.muted,
                      textAlign: "right",
                      width: 1,
                    }}
                  >
                    #
                  </th>
                  {shownHeader.map((h) => {
                    const p = byName.get(h);
                    return (
                      <th
                        key={h}
                        style={{ ...s.th, position: "sticky", top: 0, background: c.panel }}
                      >
                        <div>{h}</div>
                        {p && (
                          <span style={typeBadgeStyle(p.detected_type)}>
                            {t(`type.${p.detected_type}`)}
                          </span>
                        )}
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, i) => (
                  <tr key={i}>
                    <td
                      style={{
                        ...s.td,
                        ...s.mono,
                        color: c.muted,
                        textAlign: "right",
                        userSelect: "none",
                      }}
                    >
                      {i + 1}
                    </td>
                    {shownHeader.map((_, j) => (
                      <td key={j} style={{ ...s.td, ...s.mono }}>
                        {row[j] ?? ""}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            {loading && (
              <div style={{ padding: "0.6rem", color: c.muted, fontSize: "0.82rem" }}>
                {t("preview.loading")}
              </div>
            )}
          </div>

          <div>
            <button
              onClick={() => setOpen(!open)}
              style={{
                ...s.button,
                background: "transparent",
                color: c.accent,
                padding: "0.5rem 0",
                marginTop: "0.4rem",
              }}
            >
              {open ? t("preview.hideDetails") : t("preview.details")}
            </button>
          </div>

          {open && (
            <ColumnDetails
              profiles={table.profiles}
              overrides={overrides}
              onTypeChange={onTypeChange}
              busy={busy}
            />
          )}
        </div>
      )}
    </div>
  );
}

/**
 * Числовые колонки, похожие на коды групп (Casta = 1, 2, 3): спросить на
 * этапе «Данные», а не молча считать числом. Коды классифицируют — среднее,
 * корреляция и регрессия по ним не имеют смысла (Witte, стр. 8).
 */
function CodeColumnsHint({ table, overrides, onTypeChange, busy }: {
  table: ParsedTable;
  overrides: Record<string, ColumnType>;
  onTypeChange: (column: string, type: ColumnType) => void;
  busy: boolean;
}) {
  const t = useT();
  const [kept, setKept] = useState<string[]>([]);
  const codes = table.profiles.filter((p) => p.likely_categorical && p.detected_type === "numeric"
    && overrides[p.name] === undefined && !kept.includes(p.name));
  if (!codes.length) return null;
  return (
    <div role="note" style={{ border: `1px solid ${c.warnLine}`, background: c.warnBg, borderRadius: 6,
      padding: "0.5rem 0.75rem", marginBottom: "0.6rem", fontSize: "0.88rem" }}>
      <div style={{ marginBottom: "0.35rem" }}>{t("codes.lead")}</div>
      {codes.map((p) => {
        const levels = String(p.issues.find((i) => i.code === "likely_categorical")?.params?.levels ?? "");
        return (
          <div key={p.name} style={{ display: "flex", gap: "0.6rem", alignItems: "center", flexWrap: "wrap",
            padding: "0.2rem 0" }}>
            <span><strong>{p.name}</strong>: {t("codes.values").replace("{levels}", levels)
              .replace("{n}", String(p.n_total - p.n_missing))}</span>
            <button type="button" disabled={busy} style={{ ...s.button, padding: "0.2rem 0.6rem", minHeight: 26 }}
              onClick={() => onTypeChange(p.name, "categorical")}>{t("codes.toCategory")}</button>
            <button type="button" disabled={busy} style={{ ...s.button, background: "transparent", color: c.accent,
              padding: "0.2rem 0.4rem", minHeight: 26 }}
              onClick={() => setKept([...kept, p.name])}>{t("codes.keep")}</button>
          </div>
        );
      })}
    </div>
  );
}

function ColumnDetails({
  profiles,
  overrides,
  onTypeChange,
  busy,
}: {
  profiles: ColumnProfile[];
  overrides: Record<string, ColumnType>;
  onTypeChange: (column: string, type: ColumnType) => void;
  busy: boolean;
}) {
  const t = useT();
  const tm = useCoreMessage();
  // Проблемные колонки и колонки с подсказкой — наверх.
  const hint = (p: ColumnProfile) =>
    Number(p.likely_categorical || p.likely_id);
  const sorted = [...profiles].sort(
    (a, b) => hint(b) - hint(a) || b.issues.length - a.issues.length,
  ).slice(0, MAX_SHOWN_COLUMNS);
  const TYPES: ColumnType[] = ["numeric", "categorical", "date", "id"];

  return (
    <div style={{ marginTop: "0.6rem", display: "grid", gap: "0.35rem" }}>
      {profiles.length > MAX_SHOWN_COLUMNS && (
        <div style={{ color: c.muted, fontSize: "0.85rem" }}>
          {t("preview.detailsCapped")
            .replace("{shown}", String(MAX_SHOWN_COLUMNS))
            .replace("{total}", groupDigits(profiles.length))}
        </div>
      )}
      {sorted.map((p) => {
        const highlight =
          p.issues.length > 0 || p.likely_categorical || p.likely_id;
        const current = overrides[p.name] ?? p.detected_type;
        return (
          <div
            key={p.name}
            style={{
              border: `1px solid ${highlight ? c.warnLine : c.border}`,
              background: highlight ? c.warnBg : c.panel,
              borderRadius: 6,
              padding: "0.4rem 0.7rem",
            }}
          >
            <div
              style={{
                display: "flex",
                gap: "0.5rem",
                alignItems: "center",
                flexWrap: "wrap",
              }}
            >
              <strong>{p.name}</strong>
              <span style={typeBadgeStyle(p.detected_type)}>
                {t(`type.${p.detected_type}`)}
              </span>
              <span style={{ color: c.muted, fontSize: "0.8rem" }}>
                {t("col.confidence")} {(p.confidence * 100).toFixed(0)}% ·{" "}
                {t("col.missing")} {p.n_missing} (
                {(p.missing_ratio * 100).toFixed(0)}%) · {t("col.unique")}{" "}
                {p.n_unique}
              </span>
              <label
                style={{
                  marginLeft: "auto",
                  fontSize: "0.8rem",
                  color: c.muted,
                  display: "flex",
                  alignItems: "center",
                  gap: "0.35rem",
                }}
              >
                {t("col.type")}:
                <select
                  value={current}
                  disabled={busy}
                  onChange={(e) =>
                    onTypeChange(p.name, e.target.value as ColumnType)
                  }
                  style={{ ...s.select, minWidth: 130, padding: "0.25rem 0.4rem" }}
                >
                  {TYPES.map((tp) => (
                    <option key={tp} value={tp}>
                      {t(`type.${tp}`)}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            {p.issues.map((issue, i) => (
              <div key={i} style={{ fontSize: "0.85rem", marginTop: "0.2rem" }}>
                {tm(issue)}
              </div>
            ))}
            {p.mismatch_examples.length > 0 && (
              <div
                style={{
                  fontSize: "0.8rem",
                  marginTop: "0.3rem",
                  color: c.muted,
                  ...s.mono,
                }}
              >
                {t("col.examples")}:{" "}
                {p.mismatch_examples.map((e) => JSON.stringify(e)).join(", ")}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

/* --------------------------- Выбор и запуск --------------------------- */

/** Запрос карты: выбрать метод в форме (и подставить пресет листа). */
export interface MethodRequest {
  method: string;
  preset?: Record<string, string>;
  /** Роли колонок, известные карте: из них заполняются пустые слоты формы. */
  roles?: ColumnSelection;
  /** Растёт с каждым кликом — повторный клик по тому же листу тоже запрос. */
  seq: number;
}

/** Колонки, которые подходят и новому методу, сохраняются при его смене. */
function carryColumns(
  columns: ColumnSelection,
  spec: MethodSuggestion | undefined,
): ColumnSelection {
  const kept: ColumnSelection = {};
  for (const [slot, name] of Object.entries(columns)) {
    if (name && spec?.needs[slot]?.includes(name)) {
      kept[slot as keyof ColumnSelection] = name;
    }
  }
  return kept;
}

/** Слоты расположения делянок: в свёрнутом блоке, на расчёт не влияют. */
const FIELD_SLOTS = ["field_row", "field_col"];

export function MethodPanel({
  suggestions,
  summaryValues,
  onRun,
  busy,
  running = false,
  onCancel,
  blockHint,
  tableKey,
  request,
  onSelection,
  journal = [],
  plan = null,
}: {
  /** Методы, применимые к данным (или методы без данных — планирование). */
  suggestions: MethodSuggestion[];
  /** Сводка по числовым колонкам для подстановки в параметры; {} без файла. */
  summaryValues: ParsedTable["summary_values"];
  onRun: (
    method: string,
    columns: ColumnSelection,
    kwargs: Record<string, unknown>,
  ) => void;
  busy: boolean;
  /** Идёт расчёт: через 1 с «Рассчитать» становится «Остановить» (аудит 05-08). */
  running?: boolean;
  onCancel?: () => void;
  /** Единственная колонка, похожая на блоки (B1.1), — для подстановки (05-10). */
  blockHint?: string;
  /**
   * Меняется с новой таблицей (файл, пример, тип колонки, сброс), но не со сменой
   * языка: тогда выбор метода сохраняется, обновляются только подписи.
   */
  tableKey?: number;
  request?: MethodRequest | null;
  /** Сообщает карте текущий метод, колонки и параметры формы. */
  onSelection?: (
    method: string,
    columns: ColumnSelection,
    params: Record<string, unknown>,
  ) => void;
  /** Журнал анализа: подсказки полей «из журнала» (значение подставляет пользователь). */
  journal?: JournalEntry[];
  /** План анализа: подсказки полей «из плана» (α, сторона H₁, сравнения, d). */
  plan?: Plan | null;
}) {
  const t = useT();
  const uid = useId();
  // Группируем методы по категориям, сохраняя порядок появления.
  const byGroup = new Map<string, MethodSuggestion[]>();
  for (const sug of suggestions) {
    const list = byGroup.get(sug.group) ?? [];
    list.push(sug);
    byGroup.set(sug.group, list);
  }
  const groups = [...byGroup.keys()];

  const [activeGroup, setActiveGroup] = useState(groups[0] ?? "");
  const [method, setMethod] = useState(suggestions[0]?.method ?? "");
  const [columns, setColumns] = useState<ColumnSelection>({});
  const [params, setParams] = useState<Record<string, unknown>>({});
  // Слоты, заполненные картой (не пользователем): под формой — просьба проверить.
  const [autoFilled, setAutoFilled] = useState<string[]>([]);
  // Через секунду расчёта кнопка «Рассчитать» сама становится «Остановить»:
  // путь указателя 0 вместо ~880 px до плашки (аудит 05-08). Быстрые расчёты не мигают.
  const [canStop, setCanStop] = useState(false);
  useEffect(() => {
    if (!running) {
      setCanStop(false);
      return;
    }
    const id = window.setTimeout(() => setCanStop(true), 1000);
    return () => window.clearTimeout(id);
  }, [running]);
  // Список методов свёрнут до выбранной карточки: 30 невыбранных карточек стояли
  // между вкладками и формой (аудит 05-01, раскладка C). Раскрывает «Сменить метод».
  const [listOpen, setListOpen] = useState(false);

  // При смене таблицы (новый файл, смена типа колонки) состав методов
  // меняется — возвращаемся к первой вкладке и первому методу. При смене языка
  // таблица та же: остаёмся на своём методе, вкладка — та же под новым именем.
  const lastTable = useRef(tableKey);
  useEffect(() => {
    const sameTable = lastTable.current === tableKey;
    lastTable.current = tableKey;
    const current = suggestions.find((sg) => sg.method === method);
    if (sameTable && current) {
      setActiveGroup(current.group);
      setColumns((cols) => carryColumns(cols, current));
      return;
    }
    setActiveGroup(groups[0] ?? "");
    setMethod(suggestions[0]?.method ?? "");
    setListOpen(false);
    setColumns({});
    const defaults: Record<string, unknown> = {};
    suggestions[0]?.params.forEach((p) => (defaults[p.name] = p.default));
    setParams(defaults);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [suggestions]);

  const suggestion = suggestions.find((x) => x.method === method);
  const fromPlan = plan ? Object.fromEntries(Object.entries(
    planValues(plan, method, suggestion?.params.map((p) => p.name) ?? []))
    .map(([k, v]): [string, FormHint] => [k, { value: v, plan: true }])) : {};
  const hints = { ...fromPlan, ...formHints(journal, method, columns as Record<string, string | undefined>) };
  const slots = suggestion ? Object.keys(suggestion.needs) : [];
  const optional = new Set(suggestion?.optional_slots ?? []);
  const ready = slots.every(
    (slot) => optional.has(slot) || columns[slot as keyof ColumnSelection],
  );
  const missing = slots
    .filter((slot) => !optional.has(slot) && !columns[slot as keyof ColumnSelection])
    .map((slot) => suggestion?.slot_labels[slot] ?? slot);

  const selectMethod = (next: string, preset: Record<string, unknown> = {}) => {
    const spec = suggestions.find((x) => x.method === next);
    setMethod(next);
    const block = fillBlock(carryColumns(columns, spec), spec, blockHint);
    setColumns(block.columns);
    setAutoFilled(block.filled);
    const defaults: Record<string, unknown> = {};
    spec?.params.forEach((p) => (defaults[p.name] = p.default));
    setParams({ ...defaults, ...preset });
  };

  // Клик по листу карты: вкладка, метод, пресет и колонки из ролей карты.
  useEffect(() => {
    if (!request) return;
    const spec = suggestions.find((x) => x.method === request.method);
    if (!spec) return;
    setActiveGroup(spec.group);
    setListOpen(false);
    if (request.method === method) setParams((p) => ({ ...p, ...request.preset }));
    else selectMethod(request.method, request.preset);
    const fill = fillColumns(columns, request.roles ?? {}, spec);
    setColumns(fill.columns);
    setAutoFilled(fill.filled);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [request?.seq]);

  useEffect(() => {
    onSelection?.(method, columns, params);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [method, columns, params]);

  const selectGroup = (group: string) => {
    setActiveGroup(group);
    setListOpen(false);
    // При переходе на вкладку выбираем первый метод этой группы.
    const first = byGroup.get(group)?.[0];
    if (first) selectMethod(first.method);
  };

  if (suggestions.length === 0) {
    return (
      <div id="calc" tabIndex={-1} style={s.panel}>
        <h2 style={s.h2}>{t("method.title")}</h2>
        <div style={{ color: c.muted }}>{t("method.none")}</div>
      </div>
    );
  }

  const groupMethods = byGroup.get(activeGroup) ?? [];
  const others = groupMethods.filter((m) => m.method !== method).length;
  const shownMethods = listOpen ? groupMethods : groupMethods.filter((m) => m.method === method);

  return (
    <div style={s.panel}>
      <h2 style={s.h2}>{t("method.title")}</h2>

      {/* Вкладки категорий: role="tablist", стрелки ←/→, Home/End (аудит 04-04) */}
      <div
        role="tablist"
        aria-label={t("method.title")}
        onKeyDown={(e) => {
          const i = groups.indexOf(activeGroup);
          const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: groups.length - 1 }[e.key];
          if (next === undefined) return;
          e.preventDefault();
          const g = groups[(next + groups.length) % groups.length];
          selectGroup(g);
          document.getElementById(`${uid}-tab-${groups.indexOf(g)}`)?.focus();
        }}
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "0.4rem",
          borderBottom: `1px solid ${c.border}`,
          marginBottom: "0.9rem",
        }}
      >
        {groups.map((g, i) => {
          const active = g === activeGroup;
          return (
            <button
              key={g}
              id={`${uid}-tab-${i}`}
              role="tab"
              aria-selected={active}
              aria-controls={`${uid}-panel`}
              tabIndex={active ? 0 : -1}
              onClick={() => selectGroup(g)}
              style={{
                border: "none",
                background: "transparent",
                padding: "0.5rem 0.7rem",
                fontSize: "0.88rem",
                cursor: "pointer",
                color: active ? c.accent : c.muted,
                fontWeight: active ? 600 : 400,
                borderBottom: `2px solid ${active ? c.accent : "transparent"}`,
                marginBottom: -1,
              }}
            >
              {g}
            </button>
          );
        })}
      </div>

      <div role="tabpanel" id={`${uid}-panel`}
        aria-labelledby={`${uid}-tab-${Math.max(0, groups.indexOf(activeGroup))}`}>
      {/* Карточки методов активной категории: свёрнуты до выбранной */}
      <div
        id="method-list"
        style={{
          display: "grid",
          gridTemplateColumns: listOpen ? "repeat(auto-fill, minmax(240px, 1fr))" : "1fr",
          gap: "0.5rem",
          marginBottom: others > 0 ? "0.5rem" : "1rem",
        }}
      >
        {shownMethods.map((m) => {
          const selected = m.method === method;
          return (
            <button
              key={m.method}
              aria-pressed={selected}
              onClick={() => {
                selectMethod(m.method);
                setListOpen(false);
              }}
              style={{
                textAlign: "left",
                border: `1px solid ${selected ? c.accent : c.border}`,
                background: selected ? c.selectedBg : c.panel,
                borderRadius: 6,
                padding: "0.6rem 0.75rem",
                cursor: "pointer",
              }}
            >
              <div style={{ fontWeight: 600, fontSize: "0.9rem", color: c.text }}>
                {m.label}
              </div>
              <div
                style={{ fontSize: "0.78rem", color: c.muted, marginTop: "0.2rem" }}
              >
                {m.description}
              </div>
            </button>
          );
        })}
      </div>

      {others > 0 && (
        <button
          onClick={() => setListOpen(!listOpen)}
          aria-expanded={listOpen}
          aria-controls="method-list"
          style={{
            display: "block",
            width: "100%",
            minHeight: 40,
            marginBottom: "1rem",
            border: `1px solid ${c.borderInput}`,
            borderRadius: 6,
            background: c.panel,
            color: c.accent,
            fontSize: "0.88rem",
            fontWeight: 600,
            cursor: "pointer",
          }}
        >
          {listOpen ? t("method.hideList") : t("method.change").replace("{n}", String(others))}
        </button>
      )}

      {/* Колонки и параметры выбранного метода; сюда ведёт ссылка «К расчёту» */}
      <div id="calc" tabIndex={-1} style={{ ...s.row, outline: "none", scrollMarginTop: "0.75rem" }}>
        {slots.filter((slot) => !FIELD_SLOTS.includes(slot)).map((slot) => (
          <div key={slot}>
            <label style={s.label} htmlFor={`${uid}-slot-${slot}`}>
              {suggestion?.slot_labels[slot] ?? slot}
            </label>
            <select
              id={`${uid}-slot-${slot}`}
              style={s.select}
              value={columns[slot as keyof ColumnSelection] ?? ""}
              onChange={(e) => {
                setColumns({ ...columns, [slot]: e.target.value });
                setAutoFilled(autoFilled.filter((x) => x !== slot));
              }}
            >
              <option value="">{t("method.choose")}</option>
              {/* Колонку, выбранную в другом списке, здесь не предлагаем (аудит 04-10). */}
              {(suggestion?.needs[slot] ?? []).filter((name) => name === columns[slot as keyof ColumnSelection]
                || !Object.entries(columns).some(([other, v]) => other !== slot && v === name)).map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>
        ))}
        {slots.some((slot) => FIELD_SLOTS.includes(slot)) && (
          <details open={FIELD_SLOTS.some((k) => columns[k as keyof ColumnSelection])}
            style={{ flexBasis: "100%" }}>
            <summary style={{ fontSize: "0.85rem", color: c.accent, cursor: "pointer" }}>
              {t("method.fieldSlots")}
            </summary>
            <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", marginTop: "0.4rem" }}>
              {FIELD_SLOTS.filter((slot) => slots.includes(slot)).map((slot) => (
                <div key={slot}>
                  <label style={s.label} htmlFor={`${uid}-slot-${slot}`}>
                    {suggestion?.slot_labels[slot] ?? slot}
                  </label>
                  <select id={`${uid}-slot-${slot}`} style={s.select}
                    value={columns[slot as keyof ColumnSelection] ?? ""}
                    onChange={(e) => setColumns({ ...columns, [slot]: e.target.value })}>
                    <option value="">—</option>
                    {(suggestion?.needs[slot] ?? []).map((name) => <option key={name} value={name}>{name}</option>)}
                  </select>
                </div>
              ))}
            </div>
            <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t("method.fieldHint")}</p>
          </details>
        )}

        {suggestion?.params.map((p) => (
          <ParamField
            key={p.name}
            param={p}
            value={params[p.name]}
            onChange={(v) => setParams({ ...params, [p.name]: v })}
            summaryValues={summaryValues}
            selectedColumn={columns.value}
            taken={Object.values(columns).filter((v): v is string => Boolean(v))}
            hint={hints[p.name]}
          />
        ))}

        {canStop && onCancel ? (
          <button
            style={{ ...s.button, background: c.panel, color: c.accent, border: `1px solid ${c.accent}` }}
            onClick={onCancel}
          >
            {t("run.cancel")}
          </button>
        ) : (
          <button
            style={{ ...s.button, ...(ready && !busy ? {} : s.buttonDisabled) }}
            disabled={!ready || busy}
            aria-describedby={missing.length > 0 ? `${uid}-missing` : undefined}
            onClick={() => onRun(method, columns, params)}
          >
            {busy ? t("method.running") : t("method.run")}
          </button>
        )}
      </div>

      {/* Почему кнопка неактивна (аудит 04-10). */}
      {missing.length > 0 && !busy && (
        <div id={`${uid}-missing`} style={{ marginTop: "0.6rem", fontSize: "0.85rem", color: c.muted }}>
          {t("method.missing").replace("{list}", missing.join(", "))}
        </div>
      )}

      {autoFilled.length > 0 && (
        <div style={{ marginTop: "0.7rem", fontSize: "0.85rem", color: c.warn }}>
          {t("method.autoFilled")}{" "}
          {autoFilled.map((slot) => suggestion?.slot_labels[slot] ?? slot).join(", ")}
        </div>
      )}

      {suggestion?.n_groups === 2 && (
        <div style={{ marginTop: "0.7rem", fontSize: "0.85rem", color: c.muted }}>
          {t("method.twoGroups")}
        </div>
      )}
      </div>
    </div>
  );
}

/** Поле ввода параметра метода: число, дробь или выбор из вариантов. */
/** «Из журнала: x1, x2, x6, x9 — Пошаговый отбор, 01:52. Подставить». */
function JournalHint({ hint, onUse }: { hint: FormHint; onUse: (v: string) => void }) {
  const t = useT();
  const text = hint.from
    ? t("journal.hint").replace("{value}", hint.value).replace("{method}", hint.from.label)
      .replace("{time}", clock(hint.from.at))
    : t("plan.formHint").replace("{value}", hint.value);
  return (
    <div style={{ fontSize: "0.82rem", color: c.muted, marginTop: "0.2rem", overflowWrap: "anywhere" }}>
      {text}{" "}
      <button type="button" onClick={() => onUse(hint.value)}
        style={{ border: "none", background: "transparent", color: c.accent, padding: "0.1rem 0",
          minHeight: 24, fontSize: "0.82rem", cursor: "pointer", fontWeight: 600 }}>
        {t("journal.apply")}
      </button>
    </div>
  );
}

/** Подпись варианта списка: перевод по ключу opt.<параметр>.<значение>, иначе само значение. */
function optionLabel(t: (key: string) => string, param: string, value: string): string {
  const key = `opt.${param}.${value}`;
  const label = t(key);
  return label === key ? value : label;
}

/**
 * Отклики пакетного режима: чипы числовых колонок. Пусто («все числовые») — ядро берёт все
 * числовые колонки, кроме групп и блоков; выбор — по строке на отклик (в имени бывает запятая).
 */
function ResponsesField({ numeric, value, onChange, label, optional = false }: {
  numeric: string[]; value: string; onChange: (v: string) => void; label: string;
  /** Пусто — «ни одной» (ковариаты Кокса), а не «все числовые». */
  optional?: boolean;
}) {
  const t = useT();
  const picked = value.trim() ? value.split("\n").filter((x) => numeric.includes(x)) : optional ? [] : numeric;
  const all = !value.trim() || picked.length === numeric.length;
  const toggle = (col: string) => {
    const next = picked.includes(col) ? picked.filter((x) => x !== col) : [...picked, col];
    if (!next.length && !optional) return; // последний отклик не снимается: пусто значило бы «все»
    const ordered = numeric.filter((x) => next.includes(x));
    onChange(ordered.length === numeric.length && !optional ? "" : ordered.join("\n"));
  };
  const chip = (on: boolean) => ({
    border: `1px ${on ? "solid" : "dashed"} ${on ? c.accent : c.borderInput}`, borderRadius: 999,
    background: on ? c.selectedBg : c.panel, color: c.text, padding: "0.15rem 0.6rem", minHeight: 28,
    fontSize: "0.82rem", cursor: "pointer",
  });
  return (
    <fieldset style={{ flexBasis: "100%", border: "none", padding: 0, margin: 0 }}>
      <legend style={s.label}>{t(label).replace("{n}", String(picked.length))}</legend>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
        {numeric.map((col) => (
          <button key={col} type="button" aria-pressed={picked.includes(col)} onClick={() => toggle(col)}
            style={chip(picked.includes(col))}>
            {col}{picked.includes(col) ? " ✓" : ""}
          </button>
        ))}
        {!optional && (
          <button type="button" aria-pressed={all} onClick={() => onChange("")} style={chip(false)}>
            {t("param.responsesAll")}
          </button>
        )}
      </div>
    </fieldset>
  );
}

function ParamField({
  param,
  value,
  onChange,
  summaryValues,
  selectedColumn,
  taken = [],
  hint,
}: {
  param: MethodParam;
  value: unknown;
  onChange: (v: unknown) => void;
  summaryValues: Record<string, Record<string, number>>;
  selectedColumn?: string;
  /** Колонки, занятые ролями формы (группы, блоки): не отклики. */
  taken?: string[];
  /** Значение из журнала анализа: видно под полем, подставляется по клику. */
  hint?: FormHint;
}) {
  const t = useT();
  // Подпись связана с полем через id: экранный диктор читает её (аудит 04-04).
  const id = useId();
  // Источник подстановки: "" = ручной ввод, иначе имя колонки.
  const [source, setSource] = useState<string>("");

  if (param.name === "covariates" || param.name === "measures") {
    const numeric = Object.keys(summaryValues).filter((col) => !taken.includes(col));
    return numeric.length ? <ResponsesField numeric={numeric} value={String(value ?? "")} onChange={onChange}
      label={`param.${param.name}`} optional /> : null;
  }

  if (param.name === "responses" || param.name === "variables") {
    const numeric = Object.keys(summaryValues).filter((col) => !taken.includes(col));
    return <ResponsesField numeric={numeric} value={String(value ?? "")} onChange={onChange}
      label={param.name === "variables" ? "param.variables" : "param.responses"} />;
  }

  if (param.kind === "text") {
    return (
      <div style={{ flex: "1 1 18rem" }}>
        <label style={s.label} htmlFor={id}>{param.label}</label>
        <input
          id={id}
          type="text"
          // border-box: поле с width 100 % не налезает на соседнее (аудит 04-09)
          style={{ ...s.select, width: "100%", boxSizing: "border-box" }}
          placeholder={param.example ? `${t("param.example")}: ${param.example}` : undefined}
          value={String(value ?? param.default ?? "")}
          onChange={(e) => onChange(e.target.value)}
        />
        {hint && String(value ?? "") !== hint.value && <JournalHint hint={hint} onUse={onChange} />}
        {param.example && (
          <button
            type="button"
            onClick={() => onChange(param.example)}
            style={{ border: "none", background: "transparent", color: c.accent, padding: "0.2rem 0",
              minHeight: 24, fontSize: "0.82rem", cursor: "pointer" }}
          >
            {t("param.useExample")}
          </button>
        )}
      </div>
    );
  }

  if (param.kind === "select") {
    return (
      // maxWidth: список с длинными вариантами не шире экрана телефона
      <div style={{ maxWidth: "100%" }}>
        <label style={s.label} htmlFor={id}>{param.label}</label>
        <select
          id={id}
          style={s.select}
          value={String(value ?? param.default)}
          onChange={(e) => onChange(e.target.value)}
        >
          {param.options.map((opt) => (
            <option key={opt} value={opt}>
              {optionLabel(t, param.name, opt)}
            </option>
          ))}
        </select>
      </div>
    );
  }

  // Колонки, у которых есть нужная метрика для подстановки.
  const metric = param.from_summary;
  const sources = metric
    ? Object.keys(summaryValues).filter(
        (col) => summaryValues[col]?.[metric] !== undefined,
      )
    : [];

  const applySource = (col: string) => {
    setSource(col);
    if (col && summaryValues[col]?.[metric] !== undefined) {
      onChange(summaryValues[col][metric]);
    }
  };

  // Подстановка среднего той же колонки в popmean — вырожденный тест.
  const sameColumnWarning =
    param.name === "popmean" &&
    source &&
    selectedColumn &&
    source === selectedColumn;

  return (
    <div>
      <label style={s.label} htmlFor={id}>{param.label}</label>
      {sources.length > 0 && (
        <select
          aria-label={`${param.label}: ${t("param.source")}`}
          style={{ ...s.select, minWidth: 200, marginBottom: "0.3rem" }}
          value={source}
          onChange={(e) => applySource(e.target.value)}
        >
          <option value="">{t("param.manual")}</option>
          {sources.map((col) => (
            <option key={col} value={col}>
              {t(`m.${metric}`)} · {col} ={" "}
              {fixedOrSmall(summaryValues[col][metric], 3)}
            </option>
          ))}
        </select>
      )}
      <NumberField
        id={id}
        style={{ ...s.select, minWidth: 120, display: "block" }}
        value={typeof value === "number" ? value : Number(value ?? param.default)}
        onChange={(v) => {
          setSource(""); // ручная правка сбрасывает источник
          if (v !== null) onChange(v);
        }}
      />
      {sameColumnWarning && (
        <div
          style={{
            fontSize: "0.75rem",
            color: c.warn,
            marginTop: "0.2rem",
            maxWidth: 220,
          }}
        >
          {t("param.sameColumnWarning")}
        </div>
      )}
    </div>
  );
}

/* ----------------------------- Результаты ----------------------------- */

const SEVERITY_STYLE: Record<string, { bg: string; fg: string }> = {
  info: { bg: c.infoBg, fg: c.info },
  warning: { bg: c.warnBg, fg: c.warn },
  error: { bg: c.badBg, fg: c.bad },
};

/** Строка таблицы ANOVA, как её отдаёт ядро (core/stats/*). */
interface AnovaRow {
  term: string;
  df: number;
  ss?: number;
  ms?: number;
  F?: number;
  p?: number;
  stratum?: string;
  parent?: string;
}

/** Страты-разбиения: строки с отступом под родительским членом. */
const SUB_STRATA = new Set(["within_term", "within_group"]);

/** Достать anova_table из parameters, если она там есть и непуста. */
function anovaRows(result: StatResult): AnovaRow[] | null {
  const rows = result.parameters?.anova_table;
  return Array.isArray(rows) && rows.length > 0 ? (rows as AnovaRow[]) : null;
}

/** Таблица ANOVA с группировкой по стратам и отступом для разбиений. */
/** Многосредовые методы: из результата одного — ссылки на регрессию стабильности и наследуемость. */
const MET_METHODS = ["ammi_analysis", "gge_biplot", "stability_regression", "heritability"];

/** Полосы: SED и df пяти видов сравнения (core/stats/strip_plot.py). */
function StripSed({ rows }: { rows: Raw[] }) {
  const t = useT();
  return (
    <div style={{ overflowX: "auto", marginTop: "0.6rem" }}>
      <h3 style={{ fontSize: "0.95rem", margin: "0.3rem 0" }}>{t("strip.sed")}</h3>
      <table style={s.table}>
        <thead><tr>{[t("strip.kind"), "SED", "df"].map((h) => <th key={h} style={s.th}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={String(r.comparison)}>
            <td style={s.td}>{t(`strip.kind.${r.comparison}`)}</td>
            <td style={{ ...s.td, ...s.mono }}>{formatNumber(Number(r.sed))}</td>
            <td style={{ ...s.td, ...s.mono }}>{formatNumber(Number(r.df))}</td>
          </tr>
        ))}</tbody>
      </table>
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t("strip.sedNote")}</p>
    </div>
  );
}

function AnovaTable({ rows }: { rows: AnovaRow[] }) {
  const t = useT();
  const lang = useLang();
  const main = rows.filter((r) => !SUB_STRATA.has(r.stratum ?? ""));
  const strata = new Set(main.map((r) => r.stratum).filter(Boolean));
  const showStrata = strata.size > 1;
  const num = (v: number | undefined) => (v == null ? "—" : formatNumber(v));
  const cols = ["anova.term", "anova.df", "anova.ss", "anova.ms", "anova.F", "anova.p"];

  let prevStratum: string | undefined;
  const body: JSX.Element[] = [];
  rows.forEach((r, i) => {
    const sub = SUB_STRATA.has(r.stratum ?? "");
    // Строка «Total» страты не имеет: заголовок страты для неё не нужен.
    if (showStrata && !sub && r.stratum && r.stratum !== prevStratum) {
      prevStratum = r.stratum;
      body.push(
        <tr key={`s${i}`}>
          <td colSpan={6} style={{ ...s.td, fontWeight: 600, background: "#f8fafc" }}>
            {t(`anova.stratum.${r.stratum}`)}
          </td>
        </tr>,
      );
    }
    const sig = r.p != null && r.p < 0.05;
    body.push(
      <tr key={i} style={sub ? { color: c.muted, fontSize: "0.82rem" } : undefined}>
        <td style={sub ? { ...s.td, paddingLeft: "1.6rem" } : s.td}>{termLabel(r.term, lang)}</td>
        <td style={{ ...s.td, ...s.mono }}>{r.df}</td>
        <td style={{ ...s.td, ...s.mono }}>{num(r.ss)}</td>
        <td style={{ ...s.td, ...s.mono }}>{num(r.ms)}</td>
        <td style={{ ...s.td, ...s.mono }}>{num(r.F)}</td>
        <td style={{ ...s.td, ...s.mono, fontWeight: sig ? 700 : 400 }}>{formatP(r.p)}</td>
      </tr>,
    );
  });

  return (
    <div style={{ overflowX: "auto", marginBottom: "0.9rem" }}>
      <table style={s.table}>
        <thead>
          <tr>
            {cols.map((k) => (
              <th key={k} style={s.th}>{t(k)}</th>
            ))}
          </tr>
        </thead>
        <tbody>{body}</tbody>
      </table>
    </div>
  );
}

/** P в книжном виде: «< 0.001» для малых, иначе три знака. */
function formatP(p: number | undefined): string {
  if (p == null) return "—";
  return p < 0.001 ? "< 0.001" : p.toFixed(3);
}

/** Ключи плоской статистики, которые уже показаны в таблице ANOVA. */
/**
 * Плашка повторяет таблицу ANOVA: ключ F/P/SS/MS/df, и его число есть в таблице
 * (аудит 04-02). Статистики, которых в таблице нет (ss_total без строки Total,
 * F неадекватности), остаются.
 */
function duplicatesAnova(key: string, value: unknown, rows: AnovaRow[]): boolean {
  if (typeof value !== "number" || !/^(F|p|ss|ms|df)(_|$)/.test(key)) return false;
  const same = (x: number | undefined) =>
    x != null && Math.abs(x - value) <= 1e-9 * Math.max(1, Math.abs(value));
  return rows.some((r) => [r.F, r.p, r.ss, r.ms, r.df].some(same));
}

/** Коды предупреждений, помечающих метод как экспериментальный. */
const EXPERIMENTAL_CODES = new Set(["glmm_experimental"]);

/* -------------------- Средние и попарные сравнения -------------------- */

type Raw = Record<string, any>;

/** Сравнение в общем виде: шесть схем ядра приводятся к этим полям. */
interface CompRow {
  pair: string;
  diff?: number;
  se?: number;
  stat?: number;
  p?: number;
  lo?: number;
  hi?: number;
  ratio?: number;
  rlo?: number;
  rhi?: number;
}

/**
 * Привести строку сравнения к CompRow. В ядре разность всегда
 * group2 − group1 (как в statsmodels), поэтому пара подписана так же.
 */
function normComparison(x: Raw): CompRow {
  const pair = x.pair ?? x.contrast ?? `${x.group2} − ${x.group1}`;
  return {
    pair: x.factor ? `${x.factor}: ${pair}` : pair,
    diff: x.mean_diff ?? x.difference ?? x.rank_diff,
    se: x.sed ?? x.se,
    stat: x.t ?? x.statistic ?? x.z,
    p: x.p_adjusted ?? x.p_adj ?? x.p ?? x.p_unadjusted,
    lo: x.ci_lower ?? x.lower,
    hi: x.ci_upper ?? x.upper,
    ratio: x.ratio,
    rlo: x.ratio_lower ?? x.ratio_ci_lower,
    rhi: x.ratio_upper ?? x.ratio_ci_upper,
  };
}

/** Отношения transformed_means: ДИ относится к самому отношению. */
function normRatio(x: Raw): CompRow {
  return { pair: `${x.group2} / ${x.group1}`, ratio: x.ratio, rlo: x.ci_lower, rhi: x.ci_upper };
}

const ci = (lo?: number, hi?: number) =>
  lo == null || hi == null ? "—" : `[${formatNumber(lo)}, ${formatNumber(hi)}]`;
const numOrDash = (v?: number) => (v == null ? "—" : formatNumber(v));

/** Длинные списки сворачиваются, короткие видны сразу. */
const FOLD_AFTER = 10;

/** Таблица попарных сравнений: показываются только непустые колонки. */
function ComparisonsTable({ rows, ratioLabel }: { rows: CompRow[]; ratioLabel?: string }) {
  const t = useT();
  const has = (k: keyof CompRow) => rows.some((r) => r[k] != null);
  const cols: Array<[string, (r: CompRow) => string, boolean?]> = [
    [t("cmp.pair"), (r) => r.pair],
    ...(has("diff") ? [[t("cmp.diff"), (r: CompRow) => numOrDash(r.diff), true]] : []),
    ...(has("se") ? [[t("cmp.se"), (r: CompRow) => numOrDash(r.se), true]] : []),
    ...(has("stat") ? [[t("cmp.stat"), (r: CompRow) => numOrDash(r.stat), true]] : []),
    ...(has("lo") ? [[t("result.ci"), (r: CompRow) => ci(r.lo, r.hi), true]] : []),
    ...(has("ratio") ? [[ratioLabel ?? t("cmp.ratio"), (r: CompRow) => numOrDash(r.ratio), true]] : []),
    ...(has("rlo") ? [[t("cmp.ratioCi"), (r: CompRow) => ci(r.rlo, r.rhi), true]] : []),
    ...(has("p") ? [["P", (r: CompRow) => formatP(r.p), true]] : []),
  ] as Array<[string, (r: CompRow) => string, boolean?]>;

  const table = (
    <div style={{ overflowX: "auto" }}>
      <table style={s.table}>
        <thead>
          <tr>{cols.map(([h]) => <th key={h} style={s.th}>{h}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {cols.map(([h, get, mono]) => (
                <td
                  key={h}
                  style={{
                    ...s.td,
                    ...(mono ? s.mono : {}),
                    fontWeight: h === "P" && r.p != null && r.p < 0.05 ? 700 : 400,
                  }}
                >
                  {get(r)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );

  return <Fold count={rows.length}>{table}</Fold>;
}

/** Короткие таблицы видны сразу, длинные свёрнуты под «показать все». */
function Fold({ count, children }: { count: number; children: JSX.Element }) {
  const t = useT();
  if (count <= FOLD_AFTER) return <div style={{ marginBottom: "0.9rem" }}>{children}</div>;
  return (
    <details style={{ marginBottom: "0.9rem" }}>
      <summary style={{ cursor: "pointer", color: c.accent, fontSize: "0.88rem" }}>
        {t("cmp.showAll")} ({count})
      </summary>
      {children}
    </details>
  );
}

/** Таблица средних одного члена модели: средние, SE, ДИ, подвал SED/LSD. */
function MeansTable({ table }: { table: Raw }) {
  const t = useT();
  // «Species=vit» → «vit»: имя члена уже стоит в заголовке таблицы.
  const pre = `${table.term}=`;
  const strip = (v: unknown) => (typeof v === "string" ? v.split(pre).join("") : v);
  const rows: Raw[] = table.rows.map((r: Raw) => ({ ...r, label: strip(r.label) }));
  const comps: Raw[] = (Array.isArray(table.comparisons) ? table.comparisons : []).map(
    (x: Raw) => ({ ...x, group1: strip(x.group1), group2: strip(x.group2) }),
  );
  const back = rows.some((r) => r.back_mean != null);
  const letters = rows.some((r) => typeof r.letters === "string");
  const foot: Array<[string, number]> = (
    [["SED", table.sed], ["LSD", table.lsd], [t("cmp.lsdFactor"), table.lsd_factor]] as Array<
      [string, number | undefined]
    >
  ).filter((x): x is [string, number] => x[1] != null);

  return (
    <div style={{ marginBottom: "1rem" }}>
      <h3 style={{ fontSize: "0.95rem", margin: "0.4rem 0" }}>
        {t("cmp.meansOf")} {table.term}
      </h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead>
            <tr>
              {[t("cmp.level"), t("cmp.mean"), "SE", t("result.ci")].map((h) => (
                <th key={h} style={s.th}>{h}</th>
              ))}
              {back && <th style={s.th}>{t("cmp.backMean")}</th>}
              {back && <th style={s.th}>{t("cmp.backCi")}</th>}
              {letters && <th style={s.th}>{t("cmp.letters")}</th>}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td style={s.td}>{r.label}</td>
                <td style={{ ...s.td, ...s.mono }}>{numOrDash(r.mean)}</td>
                <td style={{ ...s.td, ...s.mono }}>{numOrDash(r.se)}</td>
                <td style={{ ...s.td, ...s.mono }}>{ci(r.ci_lower, r.ci_upper)}</td>
                {back && <td style={{ ...s.td, ...s.mono }}>{numOrDash(r.back_mean)}</td>}
                {back && <td style={{ ...s.td, ...s.mono }}>{ci(r.back_ci_lower, r.back_ci_upper)}</td>}
                {letters && <td style={{ ...s.td, fontWeight: 600 }}>{r.letters ?? "—"}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {foot.length > 0 && (
        <div style={{ fontSize: "0.83rem", color: c.muted, margin: "0.35rem 0 0.6rem" }}>
          {foot.map(([k, v]) => `${k} = ${formatNumber(v)}`).join(" · ")}
        </div>
      )}
      {comps.length > 0 && <ComparisonsTable rows={comps.map(normComparison)} />}
    </div>
  );
}

/** Все сравнения и таблицы средних из parameters в одном блоке. */
function ComparisonsBlock({ params }: { params: Raw }) {
  const t = useT();
  const list = (k: string): Raw[] =>
    Array.isArray(params[k]) && params[k].length > 0 ? params[k] : [];
  const tables = list("tables").filter((x) => Array.isArray(x.rows) && x.rows[0]?.mean != null);
  const comps = list("comparisons");
  const ratios = list("ratios");
  const intercepts = list("intercept_differences");
  const letters = isKv(params.letters) ? Object.entries(params.letters as Raw) : [];
  if (Array.isArray(params.sk_steps)) return <SkTables params={params} />;
  if (!tables.length && !comps.length && !ratios.length && !intercepts.length) return null;

  const odds = comps.some((x) => x.ratio_kind === "odds_ratio");
  const ranks = comps.some((x) => x.rank_diff != null); // тест Данна: буквы по средним рангам
  return (
    <div>
      {tables.map((tb, i) => <MeansTable key={i} table={tb} />)}
      {letters.length > 0 && (
        <div style={{ marginBottom: "0.8rem" }}>
          <h3 style={{ fontSize: "0.95rem", margin: "0.4rem 0" }}>{t(ranks ? "cmp.lettersTitleRanks" : "cmp.lettersTitle")}</h3>
          <table style={s.table}>
            <tbody>
              {letters.map(([lab, v]) => (
                <tr key={lab}><td style={s.td}>{lab}</td><td style={{ ...s.td, fontWeight: 600 }}>{String(v)}</td></tr>
              ))}
            </tbody>
          </table>
          <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>
            {t(ranks ? "plots.note.cldRanks" : params.letters_adjusted ? "plots.note.cldAdjusted" : "plots.note.cldLsd")}
          </p>
        </div>
      )}
      {comps.length > 0 && (
        <>
          <h3 style={{ fontSize: "0.95rem", margin: "0.4rem 0" }}>{t("cmp.title")}</h3>
          <ComparisonsTable
            rows={comps.map(normComparison)}
            ratioLabel={odds ? t("cmp.oddsRatio") : undefined}
          />
        </>
      )}
      {ratios.length > 0 && (
        <>
          <h3 style={{ fontSize: "0.95rem", margin: "0.4rem 0" }}>{t("cmp.ratiosTitle")}</h3>
          <ComparisonsTable rows={ratios.map(normRatio)} />
        </>
      )}
      {intercepts.length > 0 && (
        <>
          <h3 style={{ fontSize: "0.95rem", margin: "0.4rem 0" }}>{t("cmp.interceptsTitle")}</h3>
          <ComparisonsTable rows={intercepts.map(normComparison)} />
        </>
      )}
    </div>
  );
}

/* ---------------------------- Предсказания ---------------------------- */

/** Предсказание в общем виде: шесть схем ядра приводятся к этим полям. */
interface PredRow {
  label: string;
  fit?: number;
  se?: number;
  lo?: number;
  hi?: number;
  nlo?: number;
  nhi?: number;
}

/** Подпись точки: уровень фактора, ячейка, набор x или одно значение x. */
function predLabel(x: Raw): string {
  if (x.factor != null) return `${x.factor}: ${x.level}`;
  if (x.cell != null) return String(x.cell);
  if (x.point && typeof x.point === "object") {
    return Object.entries(x.point as Raw)
      .map(([k, v]) => `${k} = ${typeof v === "number" ? formatNumber(v) : v}`)
      .join(", ");
  }
  const base = typeof x.x === "number" ? formatNumber(x.x) : String(x.x ?? "");
  return x.group != null ? `${x.group}: ${base}` : base;
}

/**
 * Привести предсказание к PredRow. У GLM/GLMM eta, se, lower, upper —
 * на шкале линейного предиктора, поэтому берутся natural_*: исходная шкала.
 */
function normPrediction(x: Raw): PredRow {
  const glm = x.natural != null;
  return {
    label: predLabel(x),
    fit: glm ? x.natural : x.fitted ?? x.predicted ?? x.mean,
    se: glm ? x.natural_se : x.se_mean ?? x.se,
    lo: glm ? x.natural_lower : x.mean_lower ?? x.mean_ci_lower,
    hi: glm ? x.natural_upper : x.mean_upper ?? x.mean_ci_upper,
    nlo: x.new_lower ?? x.obs_ci_lower,
    nhi: x.new_upper ?? x.obs_ci_upper,
  };
}

/** Таблица предсказаний: только непустые колонки. */
function PredictionsTable({ rows }: { rows: PredRow[] }) {
  const t = useT();
  const has = (k: keyof PredRow) => rows.some((r) => r[k] != null);
  const cols: Array<[string, (r: PredRow) => string]> = [
    [t("pred.point"), (r) => r.label],
    [t("pred.fit"), (r) => numOrDash(r.fit)],
  ];
  if (has("se")) cols.push(["SE", (r) => numOrDash(r.se)]);
  if (has("lo")) cols.push([t("pred.meanCi"), (r) => ci(r.lo, r.hi)]);
  if (has("nlo")) cols.push([t("pred.newCi"), (r) => ci(r.nlo, r.nhi)]);

  return (
    <Fold count={rows.length}>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead>
            <tr>{cols.map(([h]) => <th key={h} style={s.th}>{h}</th>)}</tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {cols.map(([h, get], j) => (
                  <td key={h} style={j === 0 ? s.td : { ...s.td, ...s.mono }}>{get(r)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Fold>
  );
}

/** Средние по уровням факторов (GLM/GLMM) и предсказания в точках. */
function PredictionsBlock({ params }: { params: Raw }) {
  const t = useT();
  const list = (k: string): Raw[] =>
    Array.isArray(params[k]) && params[k].length > 0 ? params[k] : [];
  const byLevel = list("factor_predictions");
  const points = list("predictions");
  if (!byLevel.length && !points.length) return null;
  const h3 = { fontSize: "0.95rem", margin: "0.4rem 0" };
  return (
    <div>
      {byLevel.length > 0 && (
        <>
          <h3 style={h3}>{t("pred.levelsTitle")}</h3>
          <PredictionsTable rows={byLevel.map(normPrediction)} />
        </>
      )}
      {points.length > 0 && (
        <>
          <h3 style={h3}>{t("pred.title")}</h3>
          <PredictionsTable rows={points.map(normPrediction)} />
        </>
      )}
    </div>
  );
}

/* ------------------- Остальные таблицы из parameters ------------------- */

/** Ключи, показанные другими блоками, и служебные (эхо входа, сводка). */
const SHOWN_ELSEWHERE = new Set([
  "anova_table", "tables", "comparisons", "ratios", "intercept_differences", "letters", "letters_adjusted",
  "letters_kind", "sk_steps", "sk_groups", "sk_r", "strip_sed", "stability_rows", "environment_index",
  "cell_means", "margins", "pooled_error", "components", "blups", "lrt", "h2_standard", "h2_cullis", "multi_environment",
  "reml", "efficiency", "sed_min", "sed_max", "sed_mean", "lsd", "letters_procedure", "treatment_name",
  "checks", "n_new", "check_means", "new_entries", "augmented_sed", "genotype_name", "critical",
  "predictions", "factor_predictions", "plots", "curve", "curves", "points", "line",
  "column_names", "summary",
]);

/** Длиннее не рендерим: полная таблица есть в JSON-выгрузке. */
const MAX_ROWS = 200;

const H3 = { fontSize: "0.95rem", margin: "0.6rem 0 0.4rem" };
const isScalar = (v: unknown) =>
  v == null || ["number", "string", "boolean"].includes(typeof v);
const isObject = (v: unknown): v is Raw => !!v && typeof v === "object" && !Array.isArray(v);
const isRows = (v: unknown): v is Raw[] =>
  Array.isArray(v) && v.length > 0 && v.every(isObject);
const isKv = (v: unknown): v is Raw => isObject(v) && Object.values(v).every(isScalar);
const isPKey = (k: string) => k === "p" || k.startsWith("p_") || k.endsWith("_p");

/** Таблица сопряжённости ядра: {rows, columns, counts[][]}. */
interface Crosstab {
  rows: unknown[];
  columns: unknown[];
  counts: number[][];
}
const isCrosstab = (v: unknown): v is Crosstab =>
  isObject(v) && Array.isArray(v.rows) && Array.isArray(v.columns) && Array.isArray(v.counts);

/** Есть ли что показать (на глубине не больше двух уровней). */
function renderable(v: unknown, depth: number): boolean {
  if (isCrosstab(v) || isRows(v)) return true;
  if (isKv(v)) return Object.keys(v).length > 0;
  if (isObject(v) && depth < 2) return Object.values(v).some((x) => renderable(x, depth + 1));
  return false;
}

/** Значение ячейки в текст: числа, флаги, короткие списки. */
function cellText(v: unknown): string {
  if (v == null) return "—";
  if (typeof v === "number") return formatNumber(v);
  if (typeof v === "boolean") return v ? "✓" : "—";
  if (Array.isArray(v)) return v.every(isScalar) ? v.map(cellText).join(" ") : `[${v.length}]`;
  if (isObject(v)) {
    return Object.entries(v).slice(0, 4).map(([k, x]) => `${k}=${cellText(x)}`).join(", ");
  }
  return String(v);
}

/** Пары границ, которые сливаются в одну колонку «ДИ». */
const CI_PAIRS: Array<[string, string]> = [["ci_lower", "ci_upper"], ["lower", "upper"]];

/** Колонки: объединение ключей строк в порядке появления; ДИ — одной колонкой. */
function tableColumns(rows: Raw[]): Array<{ key: string; hi?: string }> {
  const keys: string[] = [];
  rows.forEach((r) => Object.keys(r).forEach((k) => keys.includes(k) || keys.push(k)));
  const pairs = CI_PAIRS.filter(([lo, hi]) => keys.includes(lo) && keys.includes(hi));
  const his = new Set(pairs.map(([, hi]) => hi));
  // Колонки из вложенных списков объектов в таблице не читаются — они в JSON.
  const nested = (k: string) =>
    rows.every((r) => Array.isArray(r[k]) && !(r[k] as unknown[]).every(isScalar));
  return keys
    .filter((k) => k !== "key" && !his.has(k) && !nested(k))
    .map((k) => ({ key: k, hi: pairs.find(([lo]) => lo === k)?.[1] }));
}

/** Текст и стиль одной ячейки общей таблицы. */
function cellView(r: Raw, key: string, hi?: string): [string, React.CSSProperties] {
  const v = r[key];
  if (hi) return [ci(v, r[hi]), { ...s.td, ...s.mono }];
  if (isPKey(key) && typeof v === "number") {
    return [formatP(v), { ...s.td, ...s.mono, fontWeight: v < 0.05 ? 700 : 400 }];
  }
  return [cellText(v), typeof v === "number" ? { ...s.td, ...s.mono } : s.td];
}

/**
 * Словарь чисел в ячейке (вероятности категорий, наклоны) — отдельными колонками: в одной ячейке видны только четыре.
 * Невидимый знак перед именем: иначе объект ставит баллы «0», «1» впереди фактора, а категория «p» читается как P.
 */
function spread(rows: Raw[]): Raw[] {
  const wide = (k: string) => rows.every((r) => isKv(r[k]))
    && new Set(rows.flatMap((r) => Object.keys(r[k] as Raw))).size <= 12;
  return rows.map((r) => Object.fromEntries(Object.entries(r).flatMap(([k, v]) => (wide(k) ? Object.entries(v as Raw).map(([x, y]) => [`\u200b${x}`, y]) : [[k, v]]))));
}

/** Общая таблица из списка однотипных строк. */
function RowsTable({ rows: given }: { rows: Raw[] }) {
  const t = useT();
  const lang = useLang();
  const rows = spread(given);
  const cols = tableColumns(rows);
  return (
    <Fold count={rows.length}>
      <>
        <div style={{ overflowX: "auto" }}>
          <table style={s.table}>
            <thead>
              <tr>
                {cols.map(({ key, hi }) => (
                  <th key={key} style={s.th}>{hi ? t("result.ci") : columnLabel(key, lang)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, MAX_ROWS).map((r, i) => (
                <tr key={i}>
                  {cols.map(({ key, hi }) => {
                    const [text, style] = cellView(r, key, hi);
                    return <td key={key} style={style}>{text}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {rows.length > MAX_ROWS && (
          <div style={{ fontSize: "0.82rem", color: c.muted, marginTop: "0.3rem" }}>
            {t("extra.truncated")
              .replace("{shown}", String(MAX_ROWS))
              .replace("{total}", String(rows.length))}
          </div>
        )}
      </>
    </Fold>
  );
}

/** Плоский словарь: сетка «подпись значение». */
function KvGrid({ data }: { data: Raw }) {
  const lang = useLang();
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fill, minmax(180px, 1fr))",
        gap: "0.35rem 0.8rem",
        fontSize: "0.85rem",
        marginBottom: "0.9rem",
      }}
    >
      {Object.entries(data).map(([k, v]) => {
        const p = isPKey(k) && typeof v === "number";
        return (
          <div key={k}>
            <span style={{ color: c.muted }}>{columnLabel(k, lang)}</span>{" "}
            <span style={{ ...s.mono, fontWeight: p && v < 0.05 ? 700 : 400 }}>
              {p ? formatP(v) : cellText(v)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/** Таблица сопряжённости матрицей, с итогами по строкам и столбцам. */
function CrosstabView({ table }: { table: Crosstab }) {
  const rowSums = table.counts.map((r) => r.reduce((a, b) => a + b, 0));
  const colSums = table.columns.map((_, j) => table.counts.reduce((a, r) => a + (r[j] ?? 0), 0));
  const total = rowSums.reduce((a, b) => a + b, 0);
  const num = { ...s.td, ...s.mono };
  return (
    <div style={{ overflowX: "auto", marginBottom: "0.9rem" }}>
      <table style={s.table}>
        <thead>
          <tr>
            <th style={s.th} />
            {table.columns.map((col, j) => <th key={j} style={s.th}>{String(col)}</th>)}
            <th style={s.th}>Σ</th>
          </tr>
        </thead>
        <tbody>
          {table.counts.map((r, i) => (
            <tr key={i}>
              <td style={{ ...s.td, fontWeight: 600 }}>{String(table.rows[i])}</td>
              {r.map((v, j) => <td key={j} style={num}>{formatNumber(v)}</td>)}
              <td style={{ ...num, color: c.muted }}>{formatNumber(rowSums[i])}</td>
            </tr>
          ))}
          <tr>
            <td style={{ ...s.td, color: c.muted }}>Σ</td>
            {colSums.map((v, j) => <td key={j} style={{ ...num, color: c.muted }}>{formatNumber(v)}</td>)}
            <td style={{ ...num, fontWeight: 600 }}>{formatNumber(total)}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

/** Любое значение parameters: матрица, таблица, сетка или вложенный раздел. */
function ExtraValue({ value, depth }: { value: unknown; depth: number }) {
  const lang = useLang();
  if (isCrosstab(value)) return <CrosstabView table={value} />;
  if (isRows(value)) return <RowsTable rows={value} />;
  if (isKv(value)) return <KvGrid data={value} />;
  if (!isObject(value)) return null;
  const scalars = Object.fromEntries(Object.entries(value).filter(([, v]) => isScalar(v)));
  const parts = Object.entries(value).filter(([, v]) => !isScalar(v) && renderable(v, depth + 1));
  return (
    <div style={{ paddingLeft: depth > 0 ? "0.8rem" : 0 }}>
      {Object.keys(scalars).length > 0 && <KvGrid data={scalars} />}
      {parts.map(([k, v]) => (
        <div key={k}>
          <h4 style={{ fontSize: "0.88rem", margin: "0.4rem 0 0.3rem", color: c.muted }}>
            {extraTitle(k, lang)}
          </h4>
          <ExtraValue value={v} depth={depth + 1} />
        </div>
      ))}
    </div>
  );
}

/** Все остальные структуры результата, в порядке, заданном ядром. */
function ExtraTables({ params, method }: { params: Raw; method: string }) {
  const lang = useLang();
  const items = Object.entries(params).filter(
    // Скотт–Нотт: средние уже в таблице групп.
    ([k, v]) => !SHOWN_ELSEWHERE.has(k) && !(k === "means" && params.sk_steps) && renderable(v, 0),
  );
  if (!items.length) return null;
  return (
    <div>
      {items.map(([k, v]) => (
        <div key={k}>
          <h3 style={H3}>{extraTitle(k, lang, method)}</h3>
          <ExtraValue value={v} depth={0} />
        </div>
      ))}
    </div>
  );
}

const P_METHODS = new Set(["ties", "exact", "normal"]);

export function ResultPanel({ result, context, methodLabel, provenance = null, journal = [], plan = null,
  onRScript, onOpenMethod }: {
  result: StatResult;
  /** Переход к другому методу с колонками (и пресетом параметров): из сводной таблицы, MANOVA. */
  onOpenMethod?: (method: string, columns: ColumnSelection, preset?: Record<string, string>) => void;
  /** R-скрипт журнала (независимая перепроверка); активен для методов с R-шаблоном. */
  onRScript?: () => Promise<void>;
  context: Context;
  /** План анализа: разности сравниваются с наименьшей важной d; план — в выгрузке. */
  plan?: Plan | null;
  /** Журнал анализа: уходит в выгрузку (JSON, CSV, Excel) вместе с результатом. */
  journal?: JournalEntry[];
  /** Название метода на языке интерфейса; нет — показывается id метода. */
  methodLabel?: string;
  /** Сведения о расчёте (P4): строка под результатом, JSON и лист «Сведения». */
  provenance?: Provenance | null;
}) {
  const t = useT();
  const lang = useLang();
  // Наблюдение, а не эксперимент: связь не доказывает причину [кн. стр. 3].
  const caveat = needsCausalityCaveat(result.method, context) ? t("result.observational") : null;

  // Сводная статистика — особый рендер: таблица метрик по колонкам.
  if (result.method === "describe_all") {
    return <SummaryTable result={result} />;
  }

  // Способ получения P у ранговых тестов: точное или нормальное (аудит 02-02)
  const rawMethod = (result.parameters as Record<string, unknown>).p_method;
  const pMethod = P_METHODS.has(rawMethod as string) ? (rawMethod as string) : null;

  const anova = anovaRows(result);
  const experimental = result.warnings.some((w) => EXPERIMENTAL_CODES.has(w.code));
  // Размеры эффекта показаны блоком выше — в плашках их не повторяем (аудит 04-02).
  const effectKeys = new Set(effectRows(result.statistics).map((r) => r.key));
  // Пакетный режим: число откликов и значимых — в строке вывода под сводной таблицей.
  const batch = result.method === "batch_group_comparison";
  const pca = result.method === PCA_METHOD; // числа PCA и MANOVA — в строке вывода и таблицах
  const manova = result.method === MANOVA_METHOD;
  const lda = result.method === LDA_METHOD;
  const clusters = result.method === CLUSTER_METHOD;
  const stats = batch || pca || manova || lda || clusters ? [] : Object.entries(result.statistics).filter(
    ([k, v]) => !(anova && duplicatesAnova(k, v, anova)) && !effectKeys.has(k),
  );
  const alpha = alphaOf(result);
  const conclusion = conclusionLine(result, t);

  return (
    <div style={s.panel}>
      <h2 style={s.h2}>
        {t("result.title")}
        <span style={{ fontWeight: 400, color: c.muted, fontSize: "0.85rem" }}>
          {" "}
          · {methodLabel ?? result.method}{result.n != null && ` · n = ${result.n}`}
        </span>
        {experimental && (
          <span
            title={t("result.experimentalHint")}
            style={{
              marginLeft: "0.6rem",
              padding: "0.1rem 0.5rem",
              borderRadius: 999,
              background: c.warnBg,
              color: c.warn,
              fontSize: "0.72rem",
              fontWeight: 600,
              verticalAlign: "middle",
            }}
          >
            {t("result.experimental")}
          </span>
        )}
      </h2>

      {result.p_value !== null && (
        <div
          style={{
            padding: "0.7rem 0.9rem",
            background: c.subtle,
            borderRadius: 6,
            marginBottom: "0.9rem",
            fontSize: "1.05rem",
          }}
        >
          <strong>P {pText(result.p_value)}</strong>
          <span style={{ color: c.muted, fontSize: "0.85rem" }}>
            {" · "}
            {conclusion
              ? `α = ${alpha}`
              : t(result.p_value < alpha ? "result.significant" : "result.notSignificant")
                .replace("{a}", String(alpha))}
          </span>
          {conclusion && (
            <div style={{ fontSize: "0.95rem", marginTop: "0.25rem", color: c.text }}>
              {conclusion}
            </div>
          )}
          {pMethod && (
            <div style={{ color: c.muted, fontSize: "0.8rem", marginTop: "0.2rem" }}>
              {t(`result.pMethod.${pMethod}`)}
            </div>
          )}
        </div>
      )}
      {plan?.d ? <PracticalNote result={result} d={plan.d} /> : null}

      {/* Своя прокрутка: на 375 px таблица оценок раздвигала страницу до 650 px. */}
      {result.estimates.length > 0 && (
        <div style={{ overflowX: "auto", marginBottom: "0.9rem" }}>
        <table style={s.table}>
          <thead>
            <tr>
              <th style={s.th}>{t("result.estimate")}</th>
              <th style={s.th}>{t("result.value")}</th>
              <th style={s.th}>{t("result.ci")}</th>
              <th style={s.th}>{t("result.se")}</th>
            </tr>
          </thead>
          <tbody>
            {result.estimates.map((e) => (
              <tr key={e.name}>
                <td style={s.td}>{estimateLabel(e.name, result.parameters?.labels, lang)}</td>
                <td style={{ ...s.td, ...s.mono }}>{formatNumber(e.value)}</td>
                <td style={{ ...s.td, ...s.mono }}>
                  {e.ci_lower !== null && e.ci_upper !== null
                    ? `[${formatNumber(e.ci_lower)}, ${formatNumber(e.ci_upper)}]`
                    : "—"}
                </td>
                <td style={{ ...s.td, ...s.mono }}>
                  {e.std_error !== null ? formatNumber(e.std_error) : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {result.parameters?.se_basis === "pooled" && (
          <div style={{ fontSize: "0.8rem", color: c.muted, marginTop: "0.3rem" }}>{t("result.sePooled")}</div>
        )}
        </div>
      )}

      {anova && <AnovaTable rows={anova} />}
      {Array.isArray(result.parameters?.strip_sed) && <StripSed rows={result.parameters.strip_sed as Raw[]} />}
      {Array.isArray(result.parameters?.stability_rows) && <StabilityTable params={result.parameters} />}
      {result.method === "heritability" && (
        <HeritabilityTables params={result.parameters ?? {}} statistics={result.statistics ?? {}} />
      )}
      {result.method === "augmented_rcbd" && Array.isArray(result.parameters?.new_entries) && (
        <AugmentedTables params={result.parameters} />
      )}
      {MET_METHODS.includes(result.method) && onOpenMethod && (
        <p style={{ margin: "0.4rem 0 0.8rem", fontSize: "0.88rem", display: "flex", gap: "1.2rem", flexWrap: "wrap" }}>
          {MET_METHODS.filter((m) => m !== result.method && m !== "ammi_analysis" && m !== "gge_biplot").map((m) => (
            <button key={m} type="button" onClick={() => onOpenMethod(m, {})}
              style={{ border: "none", background: "transparent", color: c.accent, textDecoration: "underline",
                cursor: "pointer", padding: 0, font: "inherit" }}>{t(`met.to.${m}`)}</button>
          ))}
        </p>
      )}
      {onOpenMethod && <LinkCensored result={result} columns={provenance?.columns} parameters={provenance?.parameters} onOpenMethod={onOpenMethod} />}
      {onOpenMethod && <LinkToCox result={result} columns={provenance?.columns} onOpenMethod={onOpenMethod} />}
      {onOpenMethod && <LinkToPath result={result} columns={provenance?.columns} onOpenMethod={onOpenMethod} />}
      <ComparisonsBlock params={result.parameters ?? {}} />
      <PredictionsBlock params={result.parameters ?? {}} />
      {result.method === TWO_WAY_METHOD && <TwoWayTables result={result} />}
      {batch ? <BatchTable result={result} onOpenMethod={onOpenMethod} />
        : pca ? <PcaTables result={result} />
        : manova ? <ManovaTables result={result} onOpenMethod={onOpenMethod} />
        : lda ? <LdaTables result={result} />
        : clusters ? <ClusterTables result={result} />
        : result.method === PATH_METHOD ? <PathTables result={result} />
        : result.method === SURVIVAL_METHOD ? <SurvivalTables result={result} />
        : result.method === COX_METHOD ? <CoxTables result={result} />
        : result.method === CENSORED_METHOD ? <CensoredTables result={result} />
        : result.method === BLAND_METHOD ? <BlandTables result={result} />
        : result.method === COCHRAN_METHOD ? <CochranTables result={result} />
        : result.method === KENDALL_METHOD ? <KendallTables result={result} />
        : result.method === PARTIAL_METHOD ? <PartialTables result={result} />
        : result.method === ICC_METHOD ? <IccTables result={result} />
        : result.method === KAPPA_METHOD ? <KappaTables result={result} />
        : result.method === SERIAL_METHOD ? <SerialTables result={result} />
        : result.method === CENSORED_KM_METHOD ? <CensoredKmTables result={result} />
        : <ExtraTables params={result.parameters ?? {}} method={result.method} />}

      <EffectSizes statistics={result.statistics} />

      {stats.length > 0 && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))",
            gap: "0.5rem",
            fontSize: "0.85rem",
          }}
        >
          {stats.map(([k, v]) => (
            <div key={k}>
              <span style={{ color: c.muted }}>{statLabel(k, lang)}</span>{" "}
              <span style={s.mono}>{isPKey(k) ? formatP(v) : formatNumber(v)}</span>
            </div>
          ))}
        </div>
      )}

      <WarningList warnings={result.warnings} />

      {caveat && (
        <div
          style={{
            marginTop: "0.6rem",
            padding: "0.55rem 0.8rem",
            background: SEVERITY_STYLE.info.bg,
            color: SEVERITY_STYLE.info.fg,
            borderRadius: 6,
            fontSize: "0.85rem",
          }}
        >
          {caveat}
        </div>
      )}

      <ExportButtons result={result} context={context} caveat={caveat} methodLabel={methodLabel}
        provenance={provenance} journal={journal} plan={plan} onRScript={onRScript} />
      {provenance && (
        <div style={{ fontSize: "0.75rem", color: c.muted, marginTop: "0.4rem", overflowWrap: "anywhere" }}>
          {provenanceLine(provenance, t)}
        </div>
      )}
    </div>
  );
}

/** Размеры эффекта с подписью по ориентирам Коэна и источником ориентиров. */
function EffectSizes({ statistics }: { statistics: Record<string, unknown> }) {
  const t = useT();
  const rows = effectRows(statistics);
  if (!rows.length) return null;
  const sources = [...new Set(rows.map((r) => r.source))].join("; ");
  return (
    <div style={{ margin: "0.4rem 0 0.9rem", fontSize: "0.88rem" }}>
      <div style={{ fontWeight: 600, marginBottom: "0.3rem" }}>{t("effect.title")}</div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem 1.2rem" }}>
        {rows.map((r) => (
          <span key={r.key}>
            <span style={{ color: c.muted }}>{t(`effect.key.${r.key.startsWith("eta_p_") || r.key === "eta_squared_partial" ? "eta_p" : r.key}`)}
              {r.key.startsWith("eta_p_") ? ` (${r.key.slice(6)})` : ""}</span>{" "}
            <span style={s.mono}>{formatNumber(r.value)}</span>{" "}
            <span style={{ color: c.muted }}>— {t(`effect.${r.size}`)}</span>
          </span>
        ))}
      </div>
      <div style={{ color: c.muted, fontSize: "0.78rem", marginTop: "0.3rem" }}>
        {t("effect.note")} ({sources})
      </div>
    </div>
  );
}

/** Порядок метрик в сводной таблице — от центра к форме и выбросам. */
const SUMMARY_ROWS = [
  "n",
  "missing",
  "mean",
  "median",
  "std",
  "variance",
  "sem",
  "min",
  "q1",
  "q3",
  "max",
  "range",
  "iqr",
  "mad",
  "cv_pct",
  "relative_iqr_pct",
  "skewness",
  "kurtosis",
  "zero_count",
  "zero_pct",
  "outliers_iqr",
  "outliers_zscore",
];

/** Сводная описательная статистика: метрики слева, колонки датасета сверху. */
/** Сообщения ядра к результату (отказы, предупреждения, заметки), по одному в строке. */
/** Важность — значком и словом, не только цветом (WCAG 1.4.1, аудит 04-05). */
const SEVERITY_ICON: Record<string, string> = { info: "ℹ", warning: "⚠", error: "✕" };

function WarningList({ warnings }: { warnings: StatResult["warnings"] }) {
  const tm = useCoreMessage();
  const t = useT();
  if (warnings.length === 0) return null;
  return (
    <div style={{ marginTop: "1rem", display: "grid", gap: "0.4rem" }}>
      {warnings.map((w, i) => {
        const st = SEVERITY_STYLE[w.severity] ?? SEVERITY_STYLE.warning;
        return (
          <div
            key={i}
            style={{
              padding: "0.55rem 0.8rem",
              background: st.bg,
              color: st.fg,
              borderRadius: 6,
              fontSize: "0.85rem",
            }}
          >
            <span aria-hidden="true">{SEVERITY_ICON[w.severity] ?? SEVERITY_ICON.warning} </span>
            <strong>{t(`severity.${w.severity in SEVERITY_ICON ? w.severity : "warning"}`)}:</strong>{" "}
            {tm(w)}
          </div>
        );
      })}
    </div>
  );
}

function SummaryTable({ result }: { result: StatResult }) {
  const t = useT();
  const summary = result.parameters.summary as
    | Record<string, Record<string, number>>
    | undefined;
  const columns = (result.parameters.columns as string[] | undefined) ?? [];

  const allMetrics = SUMMARY_ROWS.filter((m) =>
    columns.some((col) => summary?.[col]?.[m] !== undefined),
  );

  // Транспонирование: колонки сверху (по умолчанию) или метрики сверху.
  const [transposed, setTransposed] = useState(false);
  // Какие метрики показывать (галочки). По умолчанию все.
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [pickerOpen, setPickerOpen] = useState(false);

  if (!summary || columns.length === 0) {
    return (
      <div style={s.panel}>
        <h2 style={s.h2}>{t("summary.title")}</h2>
        <div style={{ color: c.muted }}>{t("method.none")}</div>
      </div>
    );
  }

  const metrics = allMetrics.filter((m) => !hidden.has(m));
  const toggleMetric = (m: string) => {
    const next = new Set(hidden);
    next.has(m) ? next.delete(m) : next.add(m);
    setHidden(next);
  };

  // Данные таблицы в выбранной ориентации.
  const rowKeys = transposed ? columns : metrics;
  const colKeys = transposed ? metrics : columns;
  const cell = (rowKey: string, colKey: string): number | undefined => {
    const [colName, metric] = transposed ? [rowKey, colKey] : [colKey, rowKey];
    return summary[colName]?.[metric];
  };
  const colLabel = (k: string) => (transposed ? t(`m.${k}`) : k);
  const rowLabel = (k: string) => (transposed ? k : t(`m.${k}`));

  const ctrlBtn: React.CSSProperties = {
    ...s.button,
    background: "transparent",
    color: c.accent,
    border: `1px solid ${c.accent}`,
    padding: "0.3rem 0.7rem",
    fontSize: "0.82rem",
  };

  return (
    <div style={s.panel}>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexWrap: "wrap",
          gap: "0.5rem",
        }}
      >
        <h2 style={{ ...s.h2, margin: 0 }}>{t("summary.title")}</h2>
        <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
          <button onClick={() => setTransposed(!transposed)} style={ctrlBtn}>
            {t("summary.transpose")}
          </button>
          <button onClick={() => setPickerOpen(!pickerOpen)} style={ctrlBtn}>
            {t("summary.columns")}
          </button>
        </div>
      </div>

      {pickerOpen && (
        <div
          style={{
            marginTop: "0.6rem",
            padding: "0.6rem 0.8rem",
            border: `1px solid ${c.border}`,
            borderRadius: 6,
            display: "flex",
            flexWrap: "wrap",
            gap: "0.5rem 1rem",
          }}
        >
          {allMetrics.map((m) => (
            <label
              key={m}
              style={{
                fontSize: "0.82rem",
                display: "flex",
                alignItems: "center",
                gap: "0.3rem",
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={!hidden.has(m)}
                onChange={() => toggleMetric(m)}
              />
              {t(`m.${m}`)}
            </label>
          ))}
        </div>
      )}

      <div style={{ overflowX: "auto", marginTop: "0.8rem" }}>
        <table style={s.table}>
          <thead>
            <tr>
              <th style={stickyCol(c)}>{""}</th>
              {colKeys.map((ck) => (
                <th key={ck} style={{ ...s.th, textAlign: "right" }}>
                  {colLabel(ck)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rowKeys.map((rk) => (
              <tr key={rk}>
                <td
                  style={{
                    ...stickyCol(c),
                    ...s.td,
                    position: "sticky",
                    left: 0,
                    fontWeight: 500,
                    color: c.muted,
                  }}
                >
                  {rowLabel(rk)}
                </td>
                {colKeys.map((ck) => (
                  <td key={ck} style={{ ...s.td, ...s.mono, textAlign: "right" }}>
                    {fmtSummary(cell(rk, ck))}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {/* Заметки ядра: колонки без данных, колонки без вариации. */}
      <WarningList warnings={result.warnings} />
      <SummaryExport
        summary={summary}
        columns={columns}
        metrics={metrics}
        metricLabel={(m) => t(`m.${m}`)}
      />
    </div>
  );
}

/** Округление до 3 знаков; целые — без дробной части. */
/** Стиль зафиксированного левого столбца: фон, z-index, тень-индикатор
 *  прокрутки справа (намекает, что таблица шире экрана). */
function stickyCol(colors: typeof c): React.CSSProperties {
  return {
    ...s.th,
    position: "sticky",
    left: 0,
    background: colors.panel,
    zIndex: 1,
    boxShadow: "2px 0 4px -2px rgba(0,0,0,0.12)",
  };
}

function fmtSummary(v: number | undefined): string {
  if (v === undefined || !Number.isFinite(v)) return "—";
  if (Number.isInteger(v)) return v.toString();
  return fixedOrSmall(v, 3);
}

/** Экспорт сводной таблицы: CSV, Excel, PNG. */
function SummaryExport({
  summary,
  columns,
  metrics,
  metricLabel,
}: {
  summary: Record<string, Record<string, number>>;
  columns: string[];
  metrics: string[];
  metricLabel: (m: string) => string;
}) {
  const lang = useLang();
  // Матрица для экспорта: первая колонка — метрики, дальше — колонки данных.
  const buildMatrix = (): (string | number)[][] => {
    const header = ["", ...columns];
    const body = metrics.map((m) => [
      metricLabel(m),
      ...columns.map((col) => {
        const v = summary[col]?.[m];
        // Полная точность: при трёх знаках после запятой 0.0004 моль/л уходило в файл нулём.
        return v === undefined || !Number.isFinite(v) ? "" : Number(v.toPrecision(12));
      }),
    ]);
    return [header, ...body];
  };

  const downloadBlob = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportCsv = () => {
    downloadBlob(new Blob([csvFile(buildMatrix(), lang)], { type: "text/csv;charset=utf-8" }), "biostat_summary.csv");
  };

  const exportExcel = async () => {
    const XLSX = await import("xlsx");
    const ws = XLSX.utils.aoa_to_sheet(buildMatrix());
    const wb = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(wb, ws, "Summary");
    XLSX.writeFile(wb, "biostat_summary.xlsx");
  };

  const exportPng = () => renderTablePng(buildMatrix(), "biostat_summary.png");

  const btn: React.CSSProperties = {
    ...s.button,
    background: "transparent",
    color: c.accent,
    padding: "0.4rem 0.8rem",
    marginTop: "0.8rem",
    marginRight: "0.5rem",
    fontSize: "0.85rem",
  };

  return (
    <div>
      <button onClick={exportCsv} style={btn}>
        CSV
      </button>
      <button onClick={exportExcel} style={btn}>
        Excel
      </button>
      <button onClick={exportPng} style={btn}>
        PNG
      </button>
    </div>
  );
}

/** Нарисовать таблицу на canvas и скачать как PNG. */
function renderTablePng(matrix: (string | number)[][], filename: string): void {
  const padding = 12;
  const cellH = 28;
  const fontSize = 13;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.font = `${fontSize}px system-ui, sans-serif`;
  const nCols = matrix[0].length;
  const colW: number[] = [];
  for (let j = 0; j < nCols; j++) {
    let max = 0;
    for (const row of matrix) {
      const w = ctx.measureText(String(row[j] ?? "")).width;
      if (w > max) max = w;
    }
    colW.push(max + padding * 2);
  }
  const totalW = colW.reduce((a, b) => a + b, 0);
  const totalH = matrix.length * cellH;

  // Ретина: рисуем в 2x для чёткости.
  const scale = 2;
  canvas.width = totalW * scale;
  canvas.height = totalH * scale;
  ctx.scale(scale, scale);
  ctx.font = `${fontSize}px system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, totalW, totalH);

  matrix.forEach((row, i) => {
    const y = i * cellH;
    if (i === 0) {
      ctx.fillStyle = "#f4f4f5";
      ctx.fillRect(0, y, totalW, cellH);
    }
    let x = 0;
    row.forEach((cellVal, j) => {
      ctx.fillStyle = i === 0 || j === 0 ? "#18181b" : "#334155";
      ctx.font =
        i === 0 || j === 0
          ? `600 ${fontSize}px system-ui, sans-serif`
          : `${fontSize}px system-ui, sans-serif`;
      const text = String(cellVal ?? "");
      if (j === 0 || i === 0) {
        ctx.textAlign = "left";
        ctx.fillText(text, x + padding, y + cellH / 2);
      } else {
        ctx.textAlign = "right";
        ctx.fillText(text, x + colW[j] - padding, y + cellH / 2);
      }
      x += colW[j];
    });
    ctx.strokeStyle = "#e4e4e7";
    ctx.beginPath();
    ctx.moveTo(0, y + cellH);
    ctx.lineTo(totalW, y + cellH);
    ctx.stroke();
  });

  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }, "image/png");
}

function ExportButtons({
  result,
  context,
  caveat,
  methodLabel,
  provenance,
  journal,
  plan,
  onRScript,
}: {
  onRScript?: () => Promise<void>;
  result: StatResult;
  context: Context;
  caveat: string | null;
  methodLabel?: string;
  provenance: Provenance | null;
  journal: JournalEntry[];
  plan: Plan | null;
}) {
  const t = useT();
  const lang = useLang();
  const name = `biostat_${result.method}`;
  const download = () => {
    // Тип исследования и оговорка о причинности уходят в файл вместе с результатом.
    const report = { ...result, study_context: context, ...(caveat ? { causality_note: caveat } : {}),
      ...(provenance ? { provenance } : {}), ...(journal.length ? { journal } : {}), ...(plan ? { plan } : {}) };
    downloadBlob(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }), `${name}.json`);
  };
  // Таблицы для статьи (аудит 05-07, 04-12): один набор на результат.
  // Журнал анализа — последним разделом: как пришли к этому результату.
  const sections = () => [...resultSections(result, t, lang, methodLabel, caveat),
    ...(plan ? [{ title: t("plan.title"), rows: planRows(plan, t) }] : []),
    ...(journal.length ? [{ title: t("journal.title"), rows: journalRows(journal, t) }] : [])];
  const exportCsv = () =>
    downloadBlob(new Blob([sectionsToCsv(sections(), lang)], { type: "text/csv;charset=utf-8" }), `${name}.csv`);
  const exportExcel = async () => {
    const XLSX = await import("xlsx");
    const all = sections();
    const wb = XLSX.utils.book_new();
    // Лист «Сведения» — последний: чем, когда и на каком файле посчитано (P4).
    if (provenance) all.push({ title: t("provenance.sheet"), rows: provenanceRows(provenance, t) });
    sheetNames(all).forEach((sheet, i) =>
      XLSX.utils.book_append_sheet(wb, XLSX.utils.aoa_to_sheet(all[i].rows), sheet));
    XLSX.writeFile(wb, `${name}.xlsx`);
  };

  // Скрипт и ноутбук: тот же файл, ядро и вызов, что на сайте (core/export.py).
  const [scriptState, setScriptState] = useState<"idle" | "busy" | "failed">("idle");
  const exportCode = async () => {
    setScriptState("busy");
    try {
      const at = provenance?.computed_at ?? new Date().toISOString();
      const zip = await exportScript(result, {
        label: methodLabel ?? result.method, file: provenance?.input_file?.name ?? null,
        computed_at: at, lang, labels: { ...scriptLabels(result, t, lang) } });
      downloadBlob(new Blob([zip], { type: "application/zip" }), `biostat-${result.method}-${at.slice(0, 10)}.zip`);
      setScriptState("idle");
    } catch {
      setScriptState("failed");
    }
  };

  const btn: React.CSSProperties = {
    ...s.button, background: "transparent", color: c.accent, padding: "0.5rem 0.8rem 0.5rem 0",
    marginTop: "0.8rem",
  };
  return (
    <div role="group" aria-label={t("export.group")} style={{ display: "flex", flexWrap: "wrap", gap: "0.6rem",
      alignItems: "baseline" }}>
      <button onClick={exportCsv} style={btn}>CSV</button>
      <button onClick={exportExcel} style={btn}>Excel</button>
      <button onClick={download} style={btn}>{t("result.download")}</button>
      <button onClick={exportCode} style={btn} disabled={scriptState === "busy"} title={t("export.scriptHint")}>
        {t(scriptState === "busy" ? "export.scriptBusy" : "export.script")}
      </button>
      {scriptState === "failed" && (
        <span role="alert" style={{ fontSize: "0.8rem", color: c.muted }}>{t("export.scriptFailed")}</span>
      )}
      {onRScript && <RScriptButton ready={R_METHODS.has(result.method)} onRScript={onRScript} style={btn} />}
    </div>
  );
}

/** «R-скрипт (.R)»: без R-шаблона для метода — видна, но неактивна, с подсказкой. */
function RScriptButton({ ready, onRScript, style }: {
  ready: boolean; onRScript: () => Promise<void>; style: React.CSSProperties;
}) {
  const t = useT();
  const [state, setState] = useState<"idle" | "busy" | "failed">("idle");
  const run = async () => {
    setState("busy");
    try {
      await onRScript();
      setState("idle");
    } catch {
      setState("failed");
    }
  };
  return (
    <>
      <button onClick={run} disabled={!ready || state === "busy"} title={t(ready ? "export.rHint" : "export.rNone")}
        style={{ ...style, ...(ready ? {} : { color: c.muted, cursor: "not-allowed" }) }}>
        {t(state === "busy" ? "export.rBusy" : "export.r")}
      </button>
      {!ready && <span style={{ fontSize: "0.8rem", color: c.muted }}>{t("export.rNone")}</span>}
      {state === "failed" && <span role="alert" style={{ fontSize: "0.8rem", color: c.muted }}>{t("export.rFailed")}</span>}
    </>
  );
}

/** Формат числа: значимые знаки без длинных хвостов. */
function formatNumber(v: number): string {
  if (!Number.isFinite(v)) return "—";
  if (Number.isInteger(v)) return v.toString();
  if (Math.abs(v) < 0.0001) return v.toExponential(3);
  return v.toPrecision(6).replace(/\.?0+$/, "");
}


/** План для выгрузки: поле — значение (CSV, Excel). */
function planRows(plan: Plan, t: (key: string) => string): (string | number)[][] {
  return [
    [t("plan.question"), plan.question], [t("plan.response"), plan.response], [t("plan.factor"), plan.factor],
    [t("plan.alpha"), plan.alpha], [t("plan.direction"), t(`plan.dir.${plan.direction}`)],
    [t("plan.comparisons"), t(`plan.cmp.${plan.comparisons}`)], [t("plan.control"), plan.control],
    [t("plan.d"), plan.d ?? ""], [t("plan.goal"), t(`plan.goal.${plan.goal}`)],
  ];
}

const PRACTICAL_ORDER: Practical[] = ["important", "unclear", "small", "not_excluded", "within"];

/**
 * Разности с ДИ против наименьшей важной разности d из плана (Welham, стр. 84, 253):
 * по строке на категорию, с перечнем пар.
 */
function PracticalNote({ result, d }: { result: StatResult; d: number }) {
  const t = useT();
  const rows = differences(result as never);
  if (!rows.length) return null;
  const groups = new Map<Practical, string[]>();
  for (const r of rows) {
    const kind = practical(d, r.lower, r.upper);
    const text = `${r.label ? `${r.label} = ` : ""}${fmtNum(r.diff)} [${fmtNum(r.lower)}; ${fmtNum(r.upper)}]`;
    groups.set(kind, [...(groups.get(kind) ?? []), text]);
  }
  const warn = (k: Practical) => k === "not_excluded" || k === "unclear";
  return (
    <div style={{ marginBottom: "0.9rem" }}>
      <div style={{ fontSize: "0.85rem", fontWeight: 600, marginBottom: "0.3rem" }}>
        {t("plan.practical").replace("{d}", fmtNum(d))
          .replace("{level}", String(Number(((1 - alphaOf(result)) * 100).toPrecision(3))))}
      </div>
      {PRACTICAL_ORDER.filter((k) => groups.has(k)).map((k) => (
        <div key={k} style={{ borderLeft: `3px solid ${warn(k) ? c.warn : c.accent}`,
          background: warn(k) ? c.warnBg : c.selectedBg, padding: "0.4rem 0.6rem", fontSize: "0.85rem",
          marginBottom: 4, overflowWrap: "anywhere" }}>
          <b>{t(`plan.pr.${k}`)}</b>{" "}<span style={{ color: c.muted }}>{groups.get(k)!.join(" · ")}</span>
        </div>
      ))}
    </div>
  );
}

function fmtNum(v: number): string {
  return Math.abs(v) >= 1000 || v === 0 ? String(Math.round(v)) : String(Number(v.toPrecision(3)));
}
