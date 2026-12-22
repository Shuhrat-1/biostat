/** Каппа Коэна (core/stats/kappa.py): согласие сверх случайного, его же по категориям и частоты категорий. */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const KAPPA_METHOD = "cohen_kappa";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const f3 = (v: unknown) => (known(v) ? v.toFixed(3).replace("-", "−") : "—");
const pct = (v: unknown) => (known(v) ? `${Math.round(100 * v)}%` : "—");
const p = (v: unknown) => (known(v) ? pText(v).replace(/^= /, "") : "—");

/** Условная шкала Landis & Koch (1977). */
export function level(kappa: number): string {
  if (kappa < 0) return "less";
  const names = ["slight", "fair", "moderate", "substantial", "perfect"];
  return names[Math.min(4, Math.max(0, Math.ceil(kappa / 0.2 - 1e-9) - 1))];
}

export function KappaTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  const st = result.statistics as Raw;
  const a = par.agreement as Raw | undefined;
  if (!a) return null;
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const weighted = par.weights !== "none";
  const test = par.marginal_test as Raw | undefined;
  const range = known(a.ci_lower) ? `${f3(a.ci_lower)} … ${f3(a.ci_upper)}` : "—";
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("kap.title")} note={t("kap.note") + (weighted ? ` ${t("kap.weightedNote")}` : "")}
        head={["", t("ar.value"), ci]}
        rows={[
          [t(weighted ? "kap.weighted" : "kap.kappa"), f3(a.kappa), range],
          [t("kap.level"), t(`kap.level.${level(a.kappa)}`), known(a.ci_lower) && level(a.ci_lower) !== level(a.ci_upper)
            ? `${t(`kap.level.${level(a.ci_lower)}`)} … ${t(`kap.level.${level(a.ci_upper)}`)}` : "—"],
          [t("kap.share"), `${a.matches} / ${result.n} (${pct(a.match_share)})`, `${pct(a.share_lower)} … ${pct(a.share_upper)}`],
          [t("kap.expected"), pct(st.expected_agreement), "—"],
          [t("kap.max"), f3(st.kappa_max), "—"],
        ]} />
      <Table title={t("kap.categories")} note={t("kap.categoriesNote")}
        head={[t("kap.category"), t("kap.first"), t("kap.second"), t("kap.both"), t("kap.specific")]}
        rows={par.categories.map((r: Raw) => [r.category, r.n_first, r.n_second, r.n_both, pct(r.agreement)])} />
      {test && (
        <p style={{ fontSize: "0.86rem", color: c.muted, margin: "0.5rem 0 0" }}>
          {t("kap.bias").replace("{df}", String(test.df)).replace("{q}", String(Number(test.chi2.toPrecision(4)))).replace("{p}", p(test.p).replace(/^(?=\d)/, "= "))}
        </p>
      )}
    </div>
  );
}
