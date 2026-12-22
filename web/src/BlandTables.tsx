/** Бланд–Альтман (core/stats/bland_altman.py): вывод по допуску, сдвиг и пределы, зависимость ошибки от величины. */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const BLAND_METHOD = "bland_altman";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const num = (v: unknown) => (known(v) ? String(Number(v.toPrecision(4))).replace("-", "−") : "—");
const p = (v: unknown) => (known(v) ? pText(v).replace(/^= /, "") : "—");

export function BlandTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  if (!par.limits) return null;
  const ratio = par.scale === "ratio";
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const line = { fontSize: "0.86rem", color: c.muted, margin: "0.5rem 0 0" };
  const verdict = par.verdict as Raw | undefined;
  const slopes = [["ba.trend", par.trend], ["ba.spread", par.spread_trend]].filter(([, r]) => r) as [string, Raw][];
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      {verdict && (
        <p style={{ margin: "0 0 0.6rem", fontWeight: 600 }}>
          {t(`ba.${verdict.answer}`).replace("{lo}", num(verdict.allowed_lower)).replace("{hi}", num(verdict.allowed_upper))}
        </p>
      )}
      <Table title={t("ba.title")} note={t(ratio ? "ba.noteRatio" : "ba.note")}
        head={[t("ba.line"), t(ratio ? "ba.ratio" : "ba.diff").replace("{a}", par.first).replace("{b}", par.second), ci]}
        rows={par.limits.map((r: Raw) => [t(`ba.${r.line}`), num(r.estimate), `${num(r.ci_lower)} … ${num(r.ci_upper)}`])} />
      <p style={line}>
        {t("ba.inside").replace("{k}", String(par.inside)).replace("{n}", String(result.n))}
        {known(par.correlation) ? ` ${t("ba.corr").replace("{r}", num(Number(par.correlation.toFixed(3))))}` : ""}
      </p>
      {par.repeats && !ratio && (
        <p style={{ ...line, margin: "0.15rem 0 0" }}>
          {t("ba.repeats").replace("{n}", String(par.objects)).replace("{m}", String(result.n))
            .replace("{b}", num(par.repeats.between_sd)).replace("{w}", num(par.repeats.within_sd))}
        </p>
      )}
      {slopes.length > 0 && (
        <Table title={t("ba.checks")} note={t("ba.checksNote")} head={[t("ba.what"), t("ba.slope"), ci, "P"]}
          rows={slopes.map(([key, r]) => [t(key), num(r.slope), `${num(r.ci_lower)} … ${num(r.ci_upper)}`, p(r.p)])} />
      )}
    </div>
  );
}
