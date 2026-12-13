/**
 * Панель «План анализа» (этап 1, необязательный): заполняется до расчёта.
 * Журнал отмечает прогоны, разошедшиеся с планом; разности сравниваются с d.
 */

import { useState, type CSSProperties } from "react";
import { NumberField } from "./NumberField";
import { useT } from "./i18n";
import { EMPTY_PLAN, type Comparisons, type Direction, type Plan } from "./plan";
import { c, s } from "./styles";

const LABEL: CSSProperties = { fontSize: "0.8rem", color: c.muted, display: "block", marginBottom: 3 };
const GRID: CSSProperties = { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(200px, 1fr))",
  gap: "0.8rem", marginBottom: "0.8rem" };
const INPUT: CSSProperties = { ...s.select, width: "100%", boxSizing: "border-box", minWidth: 0 };
const SECONDARY: CSSProperties = { ...s.button, background: c.panel, color: c.accent,
  border: `1px solid ${c.accent}` };
const LINK: CSSProperties = { border: "none", background: "transparent", color: c.accent, padding: 0,
  cursor: "pointer", textDecoration: "underline", fontSize: "0.85rem", minHeight: 24 };

const DIRECTIONS: Direction[] = ["two-sided", "greater", "less"];
const COMPARISONS: Comparisons[] = ["all", "control", "planned", "trend", "none"];

function Choice<T extends string>({ label, values, value, onChange, prefix }: {
  label: string; values: T[]; value: T; onChange: (v: T) => void; prefix: string;
}) {
  const t = useT();
  return (
    <fieldset style={{ border: "none", padding: 0, margin: "0 0 0.8rem" }}>
      <legend style={LABEL}>{label}</legend>
      {values.map((v) => (
        <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)} style={{
          border: `1px solid ${c.accent}`, borderRadius: 6, padding: "0.3rem 0.6rem", fontSize: "0.82rem",
          marginRight: 6, marginBottom: 6, cursor: "pointer", minHeight: 32,
          background: v === value ? c.accent : c.panel, color: v === value ? c.panel : c.accent,
        }}>{t(`${prefix}.${v}`)}</button>
      ))}
    </fieldset>
  );
}

function Field({ id, label, children }: { id: string; label: string; children: React.ReactNode }) {
  return <div><label htmlFor={id} style={LABEL}>{label}</label>{children}</div>;
}

/** Колонка из файла: список, если файл есть, иначе свободный текст. */
function ColumnInput({ id, value, columns, onChange }: {
  id: string; value: string; columns: string[]; onChange: (v: string) => void;
}) {
  if (!columns.length) return <input id={id} style={INPUT} value={value} onChange={(e) => onChange(e.target.value)} />;
  return (
    <select id={id} style={INPUT} value={value} onChange={(e) => onChange(e.target.value)}>
      <option value="">—</option>
      {columns.map((name) => <option key={name} value={name}>{name}</option>)}
    </select>
  );
}

export function PlanPanel({ plan, columns, hasData, onSave, onClear, onOpenMethod }: {
  plan: Plan | null;
  columns: string[];
  /** Файл загружен: повторность — по пилоту; без файла — по заданной вариации. */
  hasData: boolean;
  onSave: (plan: Plan) => void;
  onClear: () => void;
  /** Открыть метод в форме (расчёт повторности, эквивалентность) — значения подставит план. */
  onOpenMethod: (method: string) => void;
}) {
  const t = useT();
  const [draft, setDraft] = useState<Plan>(plan ?? EMPTY_PLAN);
  const set = <K extends keyof Plan>(key: K, value: Plan[K]) => setDraft({ ...draft, [key]: value });
  const d = draft.d !== null && draft.d > 0 ? draft.d : null;
  const alphaOk = draft.alpha > 0 && draft.alpha < 0.5;
  return (
    <section style={s.panel} aria-labelledby="plan-title">
      <h2 id="plan-title" style={{ ...s.h2, marginBottom: "0.2rem" }}>
        {t("plan.title")} <span style={{ fontWeight: 400, color: c.muted, fontSize: "0.85rem" }}>— {t("plan.optional")}</span>
      </h2>
      <p style={{ fontSize: "0.85rem", color: c.muted, margin: "0 0 0.9rem" }}>{t("plan.lead")}</p>
      <div style={{ marginBottom: "0.8rem" }}>
        <Field id="plan-question" label={t("plan.question")}>
          <input id="plan-question" style={INPUT} value={draft.question}
            onChange={(e) => set("question", e.target.value)} />
        </Field>
      </div>
      <div style={GRID}>
        <Field id="plan-response" label={t("plan.response")}>
          <ColumnInput id="plan-response" value={draft.response} columns={columns} onChange={(v) => set("response", v)} />
        </Field>
        <Field id="plan-factor" label={t("plan.factor")}>
          <ColumnInput id="plan-factor" value={draft.factor} columns={columns} onChange={(v) => set("factor", v)} />
        </Field>
        <Field id="plan-alpha" label={t("plan.alpha")}>
          <NumberField id="plan-alpha" style={INPUT} value={draft.alpha}
            onChange={(v) => v !== null && set("alpha", v)} />
        </Field>
      </div>
      <Choice label={t("plan.direction")} values={DIRECTIONS} value={draft.direction}
        onChange={(v) => set("direction", v)} prefix="plan.dir" />
      <Choice label={t("plan.comparisons")} values={COMPARISONS} value={draft.comparisons}
        onChange={(v) => set("comparisons", v)} prefix="plan.cmp" />
      <div style={GRID}>
        <Field id="plan-control" label={t("plan.control")}>
          <input id="plan-control" style={INPUT} value={draft.control} onChange={(e) => set("control", e.target.value)} />
        </Field>
        <Field id="plan-d" label={t("plan.d")}>
          <NumberField id="plan-d" style={INPUT} value={draft.d} allowEmpty
            onChange={(v) => set("d", v)} />
          <span style={{ fontSize: "0.75rem", color: c.muted }}>{t("plan.dUnits")}</span>
        </Field>
        <Field id="plan-goal" label={t("plan.goal")}>
          <select id="plan-goal" style={INPUT} value={draft.goal}
            onChange={(e) => set("goal", e.target.value as Plan["goal"])}>
            <option value="difference">{t("plan.goal.difference")}</option>
            <option value="equivalence">{t("plan.goal.equivalence")}</option>
          </select>
        </Field>
      </div>
      <div style={{ borderTop: `1px solid ${c.border}`, paddingTop: "0.7rem", display: "flex", flexWrap: "wrap",
        gap: "0.5rem 1rem", alignItems: "center" }}>
        {d !== null && (
          <>
            <button type="button" style={LINK} onClick={() => { onSave(draft); onOpenMethod(hasData ? "replication_power" : "replication_plan"); }}>
              {t("plan.toPower").replace("{d}", String(d))}
            </button>
            {hasData && (
              <button type="button" style={LINK} onClick={() => { onSave(draft); onOpenMethod("equivalence_test"); }}>
                {t("plan.toEquivalence")}
              </button>
            )}
          </>
        )}
        <span style={{ flex: "1 1 auto" }} />
        {plan && <button type="button" style={SECONDARY} onClick={onClear}>{t("plan.clear")}</button>}
        <button type="button" style={alphaOk ? s.button : { ...s.button, ...s.buttonDisabled }} disabled={!alphaOk} onClick={() => onSave(draft)}>
          {t(plan ? "plan.update" : "plan.save")}
        </button>
      </div>
    </section>
  );
}
