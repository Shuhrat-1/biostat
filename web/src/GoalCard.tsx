/**
 * «Что вы хотите узнать?» — цель анализа над картой (этап 0 плана автопилота).
 * Цель выбирает ветку карты; после главных ролей форма открывается на методе,
 * куда ведёт эта ветка. Остальные роли (блок, ковариата) — в форме.
 */

import type { CSSProperties } from "react";
import type { ColumnSelection, ColumnType, ParsedTable } from "./pyodide/bridge";
import { useT } from "./i18n";
import { c, s } from "./styles";

export type Goal = "describe" | "compare" | "relate" | "mcompare" | "structure" | "survival" | "agreement" | "response" | "plan";

const GOALS: Goal[] = ["describe", "compare", "relate", "mcompare", "structure", "survival", "agreement", "response", "plan"];

/** Узел карты, который открывает цель. */
export const GOAL_NODE: Record<Goal, string> = {
  describe: "D", compare: "B0", relate: "A0", mcompare: "R2.multivariate", structure: "R2.multivariate",
  survival: "R2.survival", agreement: "M", response: "R2", plan: "P",
};

type Slot = "value" | "group" | "y" | "x" | "response" | "event";

/** Главные роли цели и типы колонок, годные для каждой. */
const GOAL_SLOTS: Record<Goal, Array<[Slot, ColumnType[]]>> = {
  describe: [],
  compare: [["value", ["numeric"]], ["group", ["categorical"]]],
  relate: [["y", ["numeric"]], ["x", ["numeric"]]],
  mcompare: [["group", ["categorical"]]],
  structure: [],
  survival: [["value", ["numeric"]], ["event", ["numeric", "categorical"]], ["group", ["categorical"]]],
  agreement: [],
  response: [["response", ["numeric", "categorical"]]],
  plan: [],
};

/** Больше значений — это уже измерение, а не доза или код варианта (как _MAX_CODE_LEVELS у правил карты). */
const GROUP_LEVELS = 10;

/** Числовая колонка с немногими повторяющимися значениями (доза, год) тоже делит строки на группы. */
const fewLevels = (p: ParsedTable["profiles"][number]) =>
  p.detected_type === "numeric" && p.n_unique >= 2 && p.n_unique <= GROUP_LEVELS && 2 * p.n_unique <= p.n_total - p.n_missing;

/** Колонки, которые делят строки на группы: категории хотя бы с двумя уровнями, дозы, годы. */
export const factorColumns = (table: ParsedTable): string[] =>
  table.profiles.filter((p) => (p.detected_type === "categorical" && p.n_unique >= 2) || fewLevels(p)).map((p) => p.name);

/** Роли, без которых цель тоже работает: у времени до события без групп — одна кривая. */
const optional = (goal: Goal, slot: Slot) => goal === "survival" && slot === "group";

/** Все главные роли цели заполнены. */
export function goalReady(goal: Goal, roles: ColumnSelection): boolean {
  return GOAL_SLOTS[goal].every(([slot]) => optional(goal, slot) || Boolean(roles[slot]));
}

/**
 * Метод формы для цели с заполненными ролями; null — метод выбирают на карте
 * (тип отклика решают её распознаватели: доля, счёт, балл).
 */
export function goalMethod(goal: Goal, roles: ColumnSelection, table: ParsedTable): string | null {
  if (!goalReady(goal, roles)) return null;
  const pick = (method: string) => (table.suggestions.some((m) => m.method === method) ? method : null);
  if (goal === "describe") return pick("describe_all");
  if (goal === "plan") return pick("replication_power");
  if (goal === "relate") return pick("simple_linear_regression");
  if (goal === "mcompare") return pick("manova");
  if (goal === "structure") return pick("principal_components");
  if (goal === "survival") return pick("kaplan_meier");
  if (goal === "compare") return pick(levels(table, roles.group) === 2 ? "two_sample_t" : "one_way_anova");
  return null;
}

function levels(table: ParsedTable, column: string | undefined): number {
  return table.profiles.find((p) => p.name === column)?.n_unique ?? 0;
}

const tile = (on: boolean): CSSProperties => ({
  textAlign: "left", border: `1px solid ${on ? c.accent : c.border}`, background: on ? c.selectedBg : c.panel,
  borderRadius: 8, padding: "0.6rem 0.75rem", cursor: "pointer", font: "inherit", color: c.text,
});

export function GoalCard({ table, goal, roles, onGoal, onRoles, goals = GOALS }: {
  /** Какие цели показать (автопилот умеет не все). */
  goals?: Goal[];
  table: ParsedTable;
  goal: Goal | null;
  roles: ColumnSelection;
  onGoal: (goal: Goal) => void;
  onRoles: (roles: ColumnSelection) => void;
}) {
  const t = useT();
  return (
    <section style={{ ...s.panel, borderColor: goal ? c.border : c.accent }} aria-labelledby="goal-title">
      <h2 id="goal-title" style={s.h2}>{t("goal.title")}</h2>
      <p style={{ margin: "0 0 0.8rem", color: c.muted, fontSize: "0.9rem" }}>{t("goal.lead")}</p>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: "0.5rem" }}>
        {goals.map((g) => (
          <button key={g} type="button" style={tile(goal === g)} aria-pressed={goal === g} onClick={() => onGoal(g)}>
            <div style={{ fontWeight: 600, fontSize: "0.92rem" }}>{t(`goal.${g}`)}</div>
            <div style={{ color: c.muted, fontSize: "0.8rem", marginTop: 2 }}>{t(`goal.${g}.sub`)}</div>
          </button>
        ))}
      </div>
      {goal && GOAL_SLOTS[goal].length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem", marginTop: "1rem" }}>
          {GOAL_SLOTS[goal].map(([slot, types]) => (
            <RoleSelect key={slot} slot={slot} types={types} table={table} value={roles[slot] ?? ""} goal={goal}
              onChange={(name) => onRoles({ ...roles, [slot]: name || undefined })} />
          ))}
        </div>
      )}
      {goal === "response" && goalReady(goal, roles) && (
        <p style={{ margin: "0.8rem 0 0", fontSize: "0.85rem", color: c.muted }}>{t("goal.responseNext")}</p>
      )}
    </section>
  );
}

function RoleSelect({ slot, types, table, value, onChange, goal }: {
  slot: Slot;
  goal: Goal;
  types: ColumnType[];
  table: ParsedTable;
  value: string;
  onChange: (name: string) => void;
}) {
  const t = useT();
  // Событие — колонка из двух значений: остальные только мешали бы выбору.
  const columns = table.profiles.filter((p) => (types.includes(p.detected_type) || (goal === "compare" && slot === "group" && fewLevels(p))) && (slot !== "event" || p.n_unique <= 2)).map((p) => p.name);
  const id = `goal-role-${slot}`;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.25rem", fontSize: "0.85rem", minWidth: 220 }}>
      <label htmlFor={id} style={{ color: c.muted }}>{t(goal === "survival" ? `goal.role.survival.${slot}` : `goal.role.${slot}`)}</label>
      <select id={id} style={{ ...s.select, padding: "0.35rem 0.5rem" }} value={value}
        onChange={(e) => onChange(e.target.value)}>
        <option value="">{t(optional(goal, slot) ? "ap.st.none" : "goal.pick")}</option>
        {columns.map((name) => <option key={name} value={name}>{name}</option>)}
      </select>
      {slot === "group" && columns.length === 0 && !optional(goal, slot) && (
        <span style={{ fontSize: "0.78rem", color: c.warn, maxWidth: 420 }}>{t("goal.noGroups")}</span>
      )}
      {slot === "group" && value && (
        <span style={{ fontSize: "0.78rem", color: c.muted }}>
          {t("goal.levels").replace("{k}", String(levels(table, value)))}
        </span>
      )}
    </div>
  );
}
