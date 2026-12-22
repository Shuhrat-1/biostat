/**
 * Путевой анализ (core/stats/path_analysis.py): прямой и косвенный эффект каждого признака и
 * разложение корреляции по путям. LinkToPath — переход сюда из корреляции и множественной регрессии.
 */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { ColumnSelection, StatResult } from "./pyodide/bridge";
import { c, s } from "./styles";

type Raw = Record<string, any>;
export const PATH_METHOD = "path_analysis";

const f3 = (v: number) => (Number.isFinite(v) ? v.toFixed(3).replace("-", "−") : "—");
const H3 = { fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" };
const NOTE = { fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" };

export function PathTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  const rows: Raw[] = par.effects ?? [];
  if (!rows.length) return null;
  const st = result.statistics as Record<string, number>;
  const right = { ...s.th, textAlign: "right" as const };
  const cell = { ...s.td, ...s.mono, textAlign: "right" as const };
  const names: string[] = par.variables;
  const level = Math.round(100 * (1 - Number(par.alpha ?? 0.05)));
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <h3 style={H3}>{t("path.effects")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr><th style={s.th}>{t("path.trait")}</th>{[`r (${par.response})`, t("path.direct"),
            t("path.ci").replace("{level}", String(level)), "P", t("path.indirect"), "VIF"].map((h) => (
            <th key={h} style={right}>{h}</th>))}</tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.variable}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{r.variable}</th>
              <td style={cell}>{f3(r.r)}</td>
              <td style={{ ...cell, fontWeight: r.p < Number(par.alpha ?? 0.05) ? 700 : 400 }}>{f3(r.direct)}</td>
              <td style={cell}>{f3(r.ci_lower)} … {f3(r.ci_upper)}</td>
              <td style={cell}>{pText(r.p).replace(/^= /, "")}</td>
              <td style={cell}>{f3(r.indirect)}</td>
              <td style={cell}>{r.vif >= 100 ? r.vif.toFixed(0) : r.vif.toFixed(2)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={NOTE}>{t("path.effectsNote").replace("{r2}", f3(st.r_squared)).replace("{u}", f3(st.residual_effect))}</p>
      <h3 style={H3}>{t("path.decomposition")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr><th style={s.th}>{t("path.trait")}</th>{names.map((nm) => (
            <th key={nm} style={right}>{t("path.via")} {nm}</th>))}<th style={right}>{t("path.sum")}</th></tr></thead>
          <tbody>{(par.paths as number[][]).map((row, i) => (
            <tr key={names[i]}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{names[i]}</th>
              {row.map((v, j) => <td key={names[j]} style={{ ...cell, ...(i === j ? { fontWeight: 700, background: "#f0fdfa" } : {}) }}>{f3(v)}</td>)}
              <td style={cell}>{f3(rows[i].r)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={NOTE}>{t("path.decompositionNote")}</p>
    </div>
  );
}

/** Кнопка под корреляцией (отклик — вторая колонка) и множественной регрессией (те же колонки). */
export function LinkToPath({ result, columns, onOpenMethod }: {
  result: StatResult; columns?: Record<string, unknown>;
  onOpenMethod: (method: string, columns: ColumnSelection, preset?: Record<string, string>) => void;
}) {
  const t = useT();
  const par = result.parameters as Raw;
  const regression = result.method === "multiple_regression";
  if (!regression && result.method !== "pearson_correlation") return null;
  const y = regression ? par.response : columns?.y;
  const names: string[] = regression ? par.variables ?? [] : [];
  if (typeof y !== "string" || (regression && names.length < 2)) return null;
  return (
    <p style={{ margin: "0.4rem 0 0.8rem", fontSize: "0.88rem" }}>
      <button type="button" onClick={() => onOpenMethod(PATH_METHOD, { y }, { variables: names.join("\n") })}
        style={{ border: "none", background: "transparent", color: c.accent, textDecoration: "underline",
          cursor: "pointer", padding: 0, font: "inherit" }}>{t(regression ? "path.fromRegression" : "path.fromCorrelation")}</button>
    </p>
  );
}
