/** Q Кокрена (core/stats/cochran.py): доли по условиям с буквами и пары условий (точный Мак-Немар). */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const COCHRAN_METHOD = "cochran_q";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const pct = (v: unknown) => (known(v) ? `${(100 * v).toFixed(1).replace("-", "−")}%` : "—");
const p = (v: unknown) => (known(v) ? pText(v).replace(/^= /, "") : "—");

export function CochranTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  const st = result.statistics as Raw;
  if (!par.shares) return null;
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const lettered = par.shares.some((r: Raw) => r.letters);
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("cq.title").replace("{level}", par.success)} note={t("cq.note")}
        head={[t("cq.condition"), t("cq.yes"), t("cq.share"), ci, ...(lettered ? [t("cq.letters")] : [])]}
        rows={par.shares.map((r: Raw) => [r.condition, `${r.n_yes} / ${result.n}`, pct(r.proportion),
          `${pct(r.ci_lower)} … ${pct(r.ci_upper)}`, ...(lettered ? [r.letters] : [])])} />
      <p style={{ fontSize: "0.86rem", color: c.muted, margin: "0.5rem 0 0" }}>
        {t("cq.info").replace("{k}", String(st.n_informative)).replace("{n}", String(result.n))}{" "}
        {known(st.p_exact) ? t("cq.exact").replace("{p}", p(st.p_chi2)) : t("cq.chi2")}
      </p>
      <Table title={t("cq.pairs")} note={t("cq.pairsNote")}
        head={[t("cq.pair"), t("cq.up"), t("cq.down"), t("cq.diff"), ci, t("cq.p")]}
        rows={par.pairwise.map((r: Raw) => [`${r.group2} − ${r.group1}`, r.n_up, r.n_down, pct(r.difference),
          `${pct(r.ci_lower)} … ${pct(r.ci_upper)}`, p(r.p_adj)])} />
    </div>
  );
}
