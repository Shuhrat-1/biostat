/**
 * Регрессия с пределом обнаружения (core/stats/tobit.py): средние групп, сравнения, числовые
 * переменные и равенство разброса. При логнормальном распределении эффекты — отношения.
 */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const CENSORED_METHOD = "censored_regression";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const num = (v: unknown) => (known(v) ? String(Number(v.toPrecision(4))).replace("-", "−") : "—");
const p = (v: unknown) => (known(v) ? pText(v).replace(/^= /, "") : "—");
const range = (r: Raw) => (known(r.ci_lower) ? `${num(r.ci_lower)} … ${num(r.ci_upper)}` : "—");
const share = (r: Raw) => `${r.below} (${Math.round(100 * r.share)}%)`;

export function CensoredTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  if (!par.groups?.length) return null;
  const logs = par.distribution === "lognormal";
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const adjusted = par.variables?.length || par.term_tests ? ` ${t("lod.adjusted")}` : "";
  const arrow = (r: Raw) => (r.direction ? t(logs ? `cox.${r.direction}` : r.direction === "up" ? "cox.up" : "lod.minus") : num(r.estimate));
  const spread = par.equal_spread as Raw | undefined;
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("lod.groups")} note={t(logs ? "lod.geoNote" : "lod.meanNote") + adjusted}
        head={[t("km.group"), "n", t("lod.below"), t(logs ? "lod.geo" : "lod.mean"), ci]}
        rows={par.groups.map((g: Raw) => [g.group, g.n, share(g), known(g.estimate) ? num(g.estimate) : t("lod.all"), range(g)])} />
      {par.pairwise?.length > 0 && (
        <Table title={t("lod.pairs")} note={t("lod.pairsNote")}
          head={[t("km.pair"), t(logs ? "lod.ratio" : "lod.diff"), ci, "P", t("km.pAdj")]}
          rows={par.pairwise.map((r: Raw) => [`${r.group2} ${logs ? "/" : "−"} ${r.group1}`, arrow(r), range(r), p(r.p), p(r.p_adjusted)])} />
      )}
      {par.effects?.length > 0 && (
        <Table title={t("lod.effects")} head={[t("cox.term"), t(logs ? "lod.effectRatio" : "lod.effectDiff"), ci, "P"]}
          rows={par.effects.map((r: Raw) => [r.term, num(r.estimate), range(r), p(r.p)])} />
      )}
      {par.term_tests && (
        <Table title={t("cox.terms")} note={t("cox.termsNoteLr")} head={[t("cox.term"), "χ²", "df", "P"]}
          rows={par.term_tests.map((r: Raw) => [r.term, r.chi2.toFixed(3), r.df, p(r.p)])} />
      )}
      {spread && (
        <p style={{ fontSize: "0.84rem", color: c.muted, margin: "0.6rem 0 0" }}>
          {t("lod.spread").replace("{df}", String(spread.df)).replace("{chi2}", spread.chi2.toFixed(2)).replace("{p}", pText(spread.p))}
        </p>
      )}
    </div>
  );
}
