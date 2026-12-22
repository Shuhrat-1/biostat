/** τ Кендалла (core/stats/kendall.py): τ-b с ДИ, пары точек и наклон Тейла–Сена. */
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const KENDALL_METHOD = "kendall_correlation";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const num = (v: unknown, digits = 3) => (known(v) ? String(Number(v.toPrecision(digits))).replace("-", "−") : "—");
const r2 = (v: unknown) => (known(v) ? v.toFixed(2).replace("-", "−") : "—");

export function KendallTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  const st = result.statistics as Raw;
  if (!par.tau) return null;
  const ci = t("km.ci").replace("{level}", String(Number((100 * Number(par.ci_level)).toFixed(1))));
  const range = (r: Raw, f: (v: unknown) => string) => (known(r.ci_lower) ? `${f(r.ci_lower)} … ${f(r.ci_upper)}` : "—");
  const untied = st.n_concordant + st.n_discordant;
  const text = t("kt.pairs").replace("{c}", String(st.n_concordant)).replace("{d}", String(st.n_discordant))
    .replace("{pct}", String(Math.round((100 * st.n_concordant) / Math.max(1, untied))));
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("kt.title")} head={["", t("kt.estimate"), ci]}
        rows={[["τ-b", r2(par.tau.estimate), range(par.tau, r2)],
          ...(par.line ? [[t("kt.slope"), num(par.line.slope), range(par.line, num)]] : [])]}
        note={par.line ? t("kt.slopeNote") : undefined} />
      <p style={{ fontSize: "0.86rem", color: c.muted, margin: "0.5rem 0 0" }}>
        {text}{st.n_tied > 0 ? ` ${t("kt.tied").replace("{n}", String(st.n_tied))}` : ""}
      </p>
    </div>
  );
}
