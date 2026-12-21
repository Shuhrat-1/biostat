/**
 * Результат MANOVA: вывод по следу Пиллаи, таблица четырёх статистик, тест Бокса (диагностика,
 * порог 0.001) и переходы: каждый отклик отдельно (сводная таблица) и главные компоненты.
 */
import type { ColumnSelection, StatResult } from "./pyodide/bridge";
import { pText } from "./conclusion";
import { useT } from "./i18n";
import { c, s } from "./styles";

export const MANOVA_METHOD = "manova";

interface TestRow { test: string; value: number; F: number; df1: number; df2: number; p: number }
interface Box { M: number; chi2: number; df: number; p: number; alpha: number }

const n3 = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(1) : String(Number(v.toPrecision(4))));
const df = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(2));
const pCell = (p: number) => (p < 0.001 ? "< 0.001" : p.toFixed(3));

export function manovaConclusion(result: StatResult, t: (k: string) => string): string {
  const par = result.parameters as Record<string, unknown>;
  const pillai = (par.tests as TestRow[])[0];
  const alpha = typeof par.alpha === "number" ? par.alpha : 0.05;
  const m = (par.variables as string[]).length;
  const eta = Number((result.statistics as Record<string, number>).eta2_mult);
  return t(pillai.p < alpha ? "manova.differ" : "manova.same")
    .replace("{m}", String(m)).replace("{V}", n3(pillai.value)).replace("{F}", n3(pillai.F))
    .replace("{df1}", df(pillai.df1)).replace("{df2}", df(pillai.df2)).replace("{p}", pText(pillai.p))
    .replace("{eta}", eta.toFixed(3));
}

export function ManovaTables({ result, onOpenMethod }: {
  result: StatResult;
  onOpenMethod?: (method: string, columns: ColumnSelection, preset?: Record<string, string>) => void;
}) {
  const t = useT();
  const par = result.parameters as Record<string, unknown>;
  const tests = (par.tests as TestRow[] | undefined) ?? [];
  if (!tests.length) return null;
  const box = par.box as Box | null;
  const cols: ColumnSelection = { group: String(par.group), ...(par.block ? { block: String(par.block) } : {}) };
  const responses = ((par.variables as string[]) ?? []).join("\n");
  const right = { ...s.th, textAlign: "right" as const };
  const num = { ...s.td, ...s.mono, textAlign: "right" as const };
  const link = { border: "none", background: "transparent", color: c.accent, textDecoration: "underline",
    cursor: "pointer", padding: 0, font: "inherit", fontSize: "0.88rem" } as const;
  return (
    <div style={{ marginBottom: "0.9rem" }}>
      <p style={{ fontSize: "0.95rem", margin: "0 0 0.5rem", fontWeight: 600 }}>{manovaConclusion(result, t)}</p>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr>
            <th style={s.th}>{t("manova.statistic")}</th><th style={right}>{t("manova.value")}</th>
            <th style={right}>F</th><th style={right}>df1</th><th style={right}>df2</th><th style={right}>P</th>
          </tr></thead>
          <tbody>{tests.map((r, i) => (
            <tr key={r.test}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: i === 0 ? 700 : 500 }}>
                {t(`manova.test.${r.test}`)}{i === 0 ? ` — ${t("manova.main")}` : ""}
              </th>
              <td style={num}>{n3(r.value)}</td><td style={num}>{n3(r.F)}</td>
              <td style={num}>{df(r.df1)}</td><td style={num}>{df(r.df2)}</td><td style={num}>{pCell(r.p)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t("manova.note")}</p>
      <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("manova.boxTitle")}</h3>
      {box ? (
        <p style={{ margin: 0, fontSize: "0.88rem" }}>
          M = {n3(box.M)}, χ²({df(box.df)}) = {n3(box.chi2)}, P {pText(box.p)}. {t(box.p < box.alpha ? "manova.boxUnequal" : "manova.boxEqual")}
        </p>
      ) : <p style={{ margin: 0, fontSize: "0.88rem", color: c.muted }}>{t("manova.boxSkipped")}</p>}
      {onOpenMethod && (
        <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", marginTop: "0.7rem" }}>
          <button type="button" style={link}
            onClick={() => onOpenMethod("batch_group_comparison", cols, { responses })}>{t("manova.toBatch")}</button>
          <button type="button" style={link}
            onClick={() => onOpenMethod("discriminant_analysis", { group: cols.group }, { responses })}>
            {t("manova.toLda")}</button>
          <button type="button" style={link}
            onClick={() => onOpenMethod("principal_components", { group: cols.group }, { variables: responses })}>
            {t("manova.toPca")}</button>
        </div>
      )}
    </div>
  );
}
