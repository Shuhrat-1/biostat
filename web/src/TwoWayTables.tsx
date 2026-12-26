/**
 * Два фактора: средние ячеек с буквами (A при каждом уровне B) и главные эффекты — из simple_effects.
 * Общие для ручного режима и отчёта автопилота.
 */

import type { CSSProperties } from "react";
import type { StatResult } from "./pyodide/bridge";
import { pText } from "./conclusion";
import { useT } from "./i18n";
import { fmtValue, useTf } from "./textParams";
import { c } from "./styles";

export const TWO_WAY_METHOD = "simple_effects";

interface Cell { a: string; b: string; n: number; mean: number; letters?: string }
interface Margin {
  factor: string; F: number; df: number; ddf: number; p: number;
  means: { level: string; mean: number; se: number; letters: string }[];
}
interface Effect { effect_of: string; at: string; level: string; p: number }

const cell: CSSProperties = { padding: "0.25rem 0.6rem", borderBottom: `1px solid ${c.border}`, textAlign: "right" };
const head: CSSProperties = { ...cell, color: c.muted, fontWeight: 500 };
const table: CSSProperties = { borderCollapse: "collapse", fontSize: "0.84rem", margin: "0.3rem 0" };
const title: CSSProperties = { margin: "0.8rem 0 0.2rem", fontSize: "0.95rem" };
const note: CSSProperties = { margin: "0.1rem 0 0.4rem", fontSize: "0.82rem", color: c.muted };
const shortP = (p: number) => pText(p).replace(/^= /, "");

export function TwoWayTables({ result, depends: known }: {
  result: StatResult;
  /** Взаимодействие уже решено снаружи: в сводной таблице — по P с поправкой на число откликов. */
  depends?: boolean;
}) {
  const t = useT();
  const tf = useTf();
  const p = result.parameters as unknown as { cell_means?: Cell[]; margins?: Margin[]; simple_effects?: Effect[]; alpha: number };
  if (!p.cell_means?.length || p.margins?.length !== 2) return null;
  const [a, b] = p.margins;
  const at = new Map(p.cell_means.map((x) => [`${x.a}\u0000${x.b}`, x]));
  const effect = new Map((p.simple_effects ?? []).filter((e) => e.effect_of === a.factor && e.at === b.factor).map((e) => [e.level, e.p]));
  const depends = known ?? Number(result.statistics.p_interaction) < p.alpha;
  return (
    <>
      <h4 style={title}>{tf("two.cells", { a: a.factor, b: b.factor })}</h4>
      <div style={{ overflowX: "auto" }}>
        <table style={table}>
          <thead><tr>
            <th style={{ ...head, textAlign: "left" }}>{a.factor} \ {b.factor}</th>
            {b.means.map((m) => <th key={m.level} style={head} scope="col">{m.level}</th>)}
          </tr></thead>
          <tbody>
            {a.means.map((row) => (
              <tr key={row.level}>
                <th scope="row" style={{ ...cell, textAlign: "left", fontWeight: 400 }}>{row.level}</th>
                {b.means.map((col) => {
                  const x = at.get(`${row.level}\u0000${col.level}`);
                  return <td key={col.level} style={cell}>{x ? <>{fmtValue(x.mean)} <b>{x.letters}</b></> : "—"}</td>;
                })}
              </tr>
            ))}
            <tr>
              <th scope="row" style={{ ...cell, textAlign: "left", color: c.muted, fontWeight: 400 }}>{t("two.p")}</th>
              {b.means.map((m) => <td key={m.level} style={{ ...cell, color: c.muted }}>{effect.has(m.level) ? shortP(effect.get(m.level)!) : "—"}</td>)}
            </tr>
          </tbody>
        </table>
      </div>
      <p style={note}>{t("two.letters")}</p>
      <h4 style={title}>{t("two.margins")}</h4>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem 2rem" }}>
        {p.margins.map((m) => <MarginTable key={m.factor} margin={m} />)}
      </div>
      {depends && <p style={note}>{t("two.marginsCaution")}</p>}
    </>
  );
}

function MarginTable({ margin }: { margin: Margin }) {
  const t = useT();
  return (
    <table style={table}>
      <thead><tr>
        {[margin.factor, t("ap.col.mean"), t("ap.col.se"), t("ap.col.letter")].map((h, i) => (
          <th key={i} style={{ ...head, textAlign: i ? "right" : "left" }} scope="col">{h}</th>
        ))}
      </tr></thead>
      <tbody>{margin.means.map((m) => (
        <tr key={m.level}>
          <td style={{ ...cell, textAlign: "left" }}>{m.level}</td>
          <td style={cell}>{fmtValue(m.mean)}</td><td style={cell}>{fmtValue(m.se)}</td>
          <td style={{ ...cell, fontWeight: 600 }}>{m.letters}</td>
        </tr>
      ))}</tbody>
      <tfoot><tr><td colSpan={4} style={{ ...cell, textAlign: "left", color: c.muted, borderBottom: "none" }}>
        F({fmtValue(margin.df)}; {fmtValue(Number(margin.ddf.toFixed(1)))}) = {fmtValue(margin.F)}, P {pText(margin.p)}
      </td></tr></tfoot>
    </table>
  );
}
