/** Поля автопилота для целей «время до события» и «проверить измерения» (core/autopilot_survival.py, core/autopilot_agreement.py). */
import type { AutopilotPrep, ParsedTable } from "./pyodide/bridge";
import type { Goal } from "./GoalCard";
import { useT } from "./i18n";
import { c, s } from "./styles";

const field = { display: "flex", flexDirection: "column", gap: "0.2rem", fontSize: "0.85rem", minWidth: 220 } as const;

/** Какое значение колонки события значит «случилось» и учитывать ли чашки, клетки, делянки. */
export function SurvivalOptions({ prep, event, onEvent, useUnit, onUnit }: {
  prep: AutopilotPrep | null; event: string; onEvent: (v: string) => void; useUnit: boolean; onUnit: (v: boolean) => void;
}) {
  const t = useT();
  const levels = prep?.event_levels ?? [];
  return (
    <>
      {prep?.unit && (
        <label style={{ fontSize: "0.88rem", display: "flex", gap: "0.4rem", alignItems: "center" }}>
          <input type="checkbox" checked={useUnit} onChange={(e) => onUnit(e.target.checked)} />
          {t("ap.sv.unit").replace("{c}", prep.unit)}
        </label>
      )}
      {levels.length > 0 && (
        <label style={{ ...field, maxWidth: 320 }}>
          <span style={{ color: c.muted }}>{t("ap.sv.eventValue")}</span>
          <select style={{ ...s.select, padding: "0.3rem 0.5rem" }} value={event} onChange={(e) => onEvent(e.target.value)}>
            {!event && <option value="">{t("ap.sv.eventPick")}</option>}
            {levels.map((v) => <option key={v} value={v}>{v}</option>)}
          </select>
        </label>
      )}
    </>
  );
}

/** Допустимая разница двух приборов: без неё пределы согласия есть, а вывода о замене нет. */
export function LimitField({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  const t = useT();
  return (
    <label style={{ ...field, maxWidth: 420 }}>
      <span style={{ color: c.muted }}>{t("ap.ag.limit")}</span>
      <input type="text" inputMode="decimal" style={{ ...s.select, padding: "0.3rem 0.5rem", maxWidth: 140 }} value={value}
        onChange={(e) => onChange(e.target.value)} />
      <span style={{ fontSize: "0.78rem", color: c.muted }}>{t("ap.ag.limitHint")}</span>
    </label>
  );
}

/** Колонки, которые можно отметить: у цели «проверить измерения» — числа и оценки, у остальных — числа. */
export function pickable(goal: Goal, table: ParsedTable, taken: Array<string | null | undefined>): string[] {
  const types = goal === "agreement" ? ["numeric", "categorical"] : ["numeric"];
  return table.profiles.filter((p) => types.includes(p.detected_type) && !taken.includes(p.name)).map((p) => p.name);
}

/** Почему запускать рано (ключ текста) или null: одинаковый тип, хотя бы две колонки, оценок — ровно две. */
export function agreementProblem(table: ParsedTable, picked: string[]): string | null {
  const types = new Set(table.profiles.filter((p) => picked.includes(p.name)).map((p) => p.detected_type));
  if (picked.length < 2) return "ap.ag.needTwo";
  if (types.size > 1) return "ap.ag.mixed";
  return types.has("categorical") && picked.length > 2 ? "ap.ag.twoRaters" : null;
}
