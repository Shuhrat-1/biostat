/**
 * Каплан–Мейер (core/stats/survival.py): медианы и средние до τ, события «было / ожидалось», пары
 * групп и S(t) в заданные моменты. Сама кривая по моментам — в графике и в выгрузке.
 */
import type { ReactNode } from "react";
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { c, s } from "./styles";

type Raw = Record<string, any>;
export const SURVIVAL_METHOD = "kaplan_meier";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const num = (v: unknown) => (known(v) ? String(Number(v.toPrecision(4))) : "—");
const f3 = (v: unknown) => (known(v) ? v.toFixed(3) : "—");
const f2 = (v: unknown) => (known(v) ? v.toFixed(2) : "—");
const range = (a: unknown, b: unknown, f: (v: unknown) => string) => (known(a) || known(b) ? `${f(a)} … ${f(b)}` : "—");
const p = (v: unknown) => (known(v) ? pText(v).replace(/^= /, "") : "—");
const NOTE = { fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" };

/** Таблица: первая колонка — заголовки строк (нет групп — без неё), остальное — числа. */
export function Table({ title, head, rows, note }: { title: string; head: string[]; rows: ReactNode[][]; note?: string }) {
  const named = rows.some((r) => r[0] !== "");
  return (
    <>
      <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{title}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr>{(named ? head : head.slice(1)).map((h, i) => (
            <th key={i} style={{ ...s.th, textAlign: named && i === 0 ? "left" : "right" }}>{h}</th>))}</tr></thead>
          <tbody>{rows.map((r, k) => (
            <tr key={k}>
              {named && <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{r[0]}</th>}
              {r.slice(1).map((v, i) => <td key={i} style={{ ...s.td, ...s.mono, textAlign: "right" }}>{v}</td>)}
            </tr>
          ))}</tbody>
        </table>
      </div>
      {note && <p style={NOTE}>{note}</p>}
    </>
  );
}

export function SurvivalTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  if (!par.groups?.length) return null;
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const tau = num(par.tau);
  const strata = par.n_strata ? ` ${t("km.strata").replace("{n}", String(par.n_strata))}` : "";
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("km.groups")} note={t("km.groupsNote").replace("{tau}", tau)}
        head={[t("km.group"), "n", t("km.events"), t("km.censored"), t("km.median"), ci,
          t("km.rmst").replace("{tau}", tau), ci]}
        rows={par.groups.map((g: Raw) => [g.group, g.n, g.events, g.censored, num(g.median),
          range(g.median_lower, g.median_upper, num), num(g.rmst), range(g.rmst_lower, g.rmst_upper, num)])} />
      {par.observed_expected && (
        <Table title={t("km.test")} note={t("km.testNote") + strata}
          head={[t("km.group"), t("km.observed"), t("km.expected"), t("km.ratio")]}
          rows={par.observed_expected.map((r: Raw) => [r.group, num(r.observed), f2(r.expected), f2(r.ratio)])} />
      )}
      {par.pairwise && (
        <Table title={t("km.pairs")} head={[t("km.pair"), "χ²", "P", t("km.pAdj")]}
          rows={par.pairwise.map((r: Raw) => [`${r.group1} – ${r.group2}`, f3(r.chi2), p(r.p), p(r.p_adjusted)])} />
      )}
      {par.at_times && (
        <Table title={t("km.at")} head={[t("km.group"), t("km.time"), t("km.risk"), t("km.surv"), ci]}
          rows={par.at_times.map((r: Raw) => [r.group, num(r.time), r.at_risk, f3(r.survival), range(r.ci_lower, r.ci_upper, f3)])} />
      )}
    </div>
  );
}
