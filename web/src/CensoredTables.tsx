/**
 * Предел обнаружения: регрессия Тобита (core/stats/tobit.py) — средние групп, сравнения, числовые
 * переменные, равенство разброса; Каплан–Мейер (core/stats/censored_km.py) — квантили, доли выше порогов,
 * пары групп. LinkCensored — переход между ними с теми же колонками.
 */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { ColumnSelection, StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const CENSORED_METHOD = "censored_regression";
export const CENSORED_KM_METHOD = "censored_km";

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

/** Квантиль или «< наименьшего предела», когда ниже него слишком много проб. */
const quantile = (v: unknown, g: Raw) => (known(v) ? num(v) : `< ${num(g.floor)}`);

function mean(g: Raw): string {
  if (!known(g.mean_low)) return `≤ ${num(g.mean_high)}`;
  const [low, high] = [num(g.mean_low), num(g.mean_high)];
  return low === high ? low : `${low} … ${high}`;
}

const percent = (v: unknown) => (known(v) ? `${(100 * v).toFixed(1)}%` : "—");

export function CensoredKmTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  if (!par.groups?.length) return null;
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const shareAbove = (r: Raw) => (known(r.share_above) ? percent(r.share_above)
    : t("lod.atLeast").replace("{p}", (100 * Number(r.at_least ?? 0)).toFixed(0)));
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("lod.quantiles")} note={t("lod.quantilesNote")
        + (par.n_strata ? ` ${t("km.strata").replace("{n}", String(par.n_strata))}` : "")}
        head={[t("km.group"), "n", t("lod.below"), "25%", t("lod.median"), ci, "75%", t("lod.arith")]}
        rows={par.groups.map((g: Raw) => [g.group, g.n, share(g), quantile(g.q25, g), quantile(g.median, g),
          known(g.ci_upper) ? (known(g.ci_lower) ? `${num(g.ci_lower)} … ${num(g.ci_upper)}` : `≤ ${num(g.ci_upper)}`) : "—",
          quantile(g.q75, g), mean(g)])} />
      {par.above?.length > 0 && (
        <Table title={t("lod.above")} note={par.above.some((r: Raw) => !known(r.share_above)) ? t("lod.aboveNote") : undefined}
          head={[t("km.group"), t("lod.threshold"), t("lod.share"), ci]}
          rows={par.above.map((r: Raw) => [r.group, num(r.threshold), shareAbove(r),
            known(r.ci_lower) && known(r.ci_upper) ? `${percent(r.ci_lower)} … ${percent(r.ci_upper)}` : "—"])} />
      )}
      {par.pairwise && (
        <Table title={t("km.pairs")} head={[t("km.pair"), "χ²", "P", t("km.pAdj")]}
          rows={par.pairwise.map((r: Raw) => [`${r.group1} – ${r.group2}`, known(r.chi2) ? r.chi2.toFixed(3) : "—", p(r.p), p(r.p_adjusted)])} />
      )}
    </div>
  );
}

/** Кнопка под результатом: другой метод с теми же колонками, пределом и значением признака. */
export function LinkCensored({ result, columns, parameters, onOpenMethod }: {
  result: StatResult; columns?: Record<string, unknown>; parameters?: Record<string, unknown>;
  onOpenMethod: (method: string, columns: ColumnSelection, preset?: Record<string, string>) => void;
}) {
  const t = useT();
  const toKm = result.method === CENSORED_METHOD;
  if ((!toKm && result.method !== CENSORED_KM_METHOD) || !columns || !(result.parameters as Raw).groups) return null;
  const preset = Object.fromEntries(["lod", "below_value"].map((k) => [k, String(parameters?.[k] ?? "")]));
  return (
    <p style={{ margin: "0.4rem 0 0.8rem", fontSize: "0.88rem" }}>
      <button type="button" onClick={() => onOpenMethod(toKm ? CENSORED_KM_METHOD : CENSORED_METHOD, columns as ColumnSelection, preset)}
        style={{ border: "none", background: "transparent", color: c.accent, textDecoration: "underline",
          cursor: "pointer", padding: 0, font: "inherit" }}>{t(toKm ? "lod.toKm" : "lod.toTobit")}</button>
    </p>
  );
}
