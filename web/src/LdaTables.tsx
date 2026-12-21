/**
 * Результат дискриминантного анализа: вывод, таблица функций (доля следа, каноническая r,
 * χ² Бартлетта), стандартизованные и структурные коэффициенты, центроиды групп и таблица
 * классификации по скользящему исключению. Сырые коэффициенты и счета — в выгрузке.
 */
import type { StatResult } from "./pyodide/bridge";
import { pText } from "./conclusion";
import { useT } from "./i18n";
import { c, s } from "./styles";

export const LDA_METHOD = "discriminant_analysis";

interface Fn { function: string; eigenvalue: number; percent: number; cancor: number; wilks: number;
  chi2: number; df: number; p: number }
type Row = Record<string, number | string>;

const STRONG = 0.5;
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);
const n3 = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(1) : String(Number(v.toPrecision(4))));

export function ldaConclusion(result: StatResult, t: (k: string) => string): string {
  const par = result.parameters as Record<string, unknown>;
  const fns = par.functions as Fn[];
  const alpha = typeof par.alpha === "number" ? par.alpha : 0.05;
  const sig = fns.filter((f) => f.p < alpha).length;
  const head = t("lda.conclusion").replace("{s}", String(fns.length)).replace("{pct}", f2(fns[0].percent))
    .replace("{r}", f3(fns[0].cancor)).replace("{sig}", String(sig));
  const acc = Number(par.loo_accuracy) * 100;
  return `${head} ${t("lda.loo").replace("{k}", String(par.loo_correct)).replace("{n}", String(result.n))
    .replace("{acc}", acc.toFixed(1))}`;
}

function CoefTable({ rows, lds, title }: { rows: Row[]; lds: string[]; title: string }) {
  const t = useT();
  const right = { ...s.th, textAlign: "right" as const };
  return (
    <>
      <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{title}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr><th style={s.th}>{t("pca.variable")}</th>{lds.map((k) => <th key={k} style={right}>{k}</th>)}</tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={String(r.variable)}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{String(r.variable)}</th>
              {lds.map((k) => {
                const v = Number(r[k]);
                return <td key={k} style={{ ...s.td, ...s.mono, textAlign: "right",
                  fontWeight: Math.abs(v) >= STRONG ? 700 : 400, color: Math.abs(v) >= STRONG ? c.text : c.muted }}>{f3(v)}</td>;
              })}
            </tr>
          ))}</tbody>
        </table>
      </div>
    </>
  );
}

export function LdaTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Record<string, unknown>;
  const fns = (par.functions as Fn[] | undefined) ?? [];
  if (!fns.length) return null;
  const lds = fns.slice(0, 3).map((f) => f.function);
  const right = { ...s.th, textAlign: "right" as const };
  const num = { ...s.td, ...s.mono, textAlign: "right" as const };
  const conf = par.confusion as { levels: string[]; counts: number[][] };
  const cents = (par.centroids as Row[]) ?? [];
  return (
    <div style={{ marginBottom: "0.9rem" }}>
      <p style={{ fontSize: "0.95rem", margin: "0 0 0.5rem", fontWeight: 600 }}>{ldaConclusion(result, t)}</p>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr>
            <th style={s.th}>{t("lda.function")}</th><th style={right}>ℓ</th><th style={right}>{t("lda.trace")}</th>
            <th style={right}>{t("lda.cancor")}</th><th style={right}>{t("lda.wilks")}</th>
            <th style={right}>χ²</th><th style={right}>df</th><th style={right}>P</th>
          </tr></thead>
          <tbody>{fns.map((f) => (
            <tr key={f.function}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 600 }}>{f.function}</th>
              <td style={num}>{n3(f.eigenvalue)}</td><td style={num}>{f2(f.percent)}</td>
              <td style={num}>{f3(f.cancor)}</td><td style={num}>{n3(f.wilks)}</td>
              <td style={num}>{n3(f.chi2)}</td><td style={num}>{String(f.df)}</td>
              <td style={num}>{pText(f.p).replace(/^= /, "")}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t("lda.fnNote")}</p>
      <CoefTable rows={par.standardized as Row[]} lds={lds} title={t("lda.standardized")} />
      <CoefTable rows={par.structure as Row[]} lds={lds} title={t("lda.structure")} />
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t("lda.coefNote")}</p>
      <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("lda.centroids")}</h3>
      <table style={s.table}>
        <thead><tr><th style={s.th}>{t("pca.group")}</th>{lds.map((k) => <th key={k} style={right}>{k}</th>)}</tr></thead>
        <tbody>{cents.map((r) => (
          <tr key={String(r.group)}>
            <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{String(r.group)}</th>
            {lds.map((k) => <td key={k} style={num}>{f2(Number(r[k]))}</td>)}
          </tr>
        ))}</tbody>
      </table>
      <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("lda.confusion")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr><th style={s.th}>{t("lda.actual")}</th>
            {conf.levels.map((lv) => <th key={lv} style={right}>{lv}</th>)}<th style={right}>{t("lda.right")}</th></tr></thead>
          <tbody>{conf.counts.map((row, i) => (
            <tr key={conf.levels[i]}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{conf.levels[i]}</th>
              {row.map((v, j) => <td key={j} style={{ ...num, fontWeight: i === j ? 700 : 400 }}>{v}</td>)}
              <td style={num}>{f2((100 * row[i]) / Math.max(1, row.reduce((a, b) => a + b, 0)))} %</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t("lda.looNote")}</p>
    </div>
  );
}
