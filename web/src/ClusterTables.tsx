/**
 * Результат кластерного анализа: вывод (k, силуэт, кофенетическая корреляция), силуэт по k,
 * состав кластеров, «портреты» (средние колонок на z-шкале) и кластеры против групп
 * (таблица и скорректированный индекс Рэнда). Принадлежность каждой строки — в выгрузке.
 */
import type { StatResult } from "./pyodide/bridge";
import { useT } from "./i18n";
import { fixedOrSmall } from "./numberText";
import { c, s } from "./styles";

export const CLUSTER_METHOD = "cluster_analysis";

type Row = Record<string, number | string>;
const STRONG = 0.5;
const SHOW_NAMES = 25;
const f3 = (v: number) => v.toFixed(3);

export function clusterConclusion(result: StatResult, t: (k: string) => string): string {
  const st = result.statistics as Record<string, number>;
  const par = result.parameters as Record<string, unknown>;
  const auto = Number(par.k) === Number(par.k_auto);
  const head = t(auto ? "cluster.conclusionAuto" : "cluster.conclusionSet").replace("{k}", String(st.k))
    .replace("{w}", f3(st.silhouette)).replace("{n}", String(st.n_objects)).replace("{auto}", String(par.k_auto));
  const coph = t("cluster.cophenetic").replace("{r}", f3(st.cophenetic));
  const ari = typeof st.ari === "number" ? ` ${t("cluster.ari").replace("{ari}", f3(st.ari))}` : "";
  return `${head} ${coph}${ari}`;
}

export function ClusterTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Record<string, unknown>;
  const means = (par.means as Row[] | undefined) ?? [];
  if (!means.length) return null;
  const names = par.variables as string[];
  const sil = (par.silhouette as { k: number; width: number }[]) ?? [];
  const members = (par.membership as { object: string; cluster: number }[]) ?? [];
  const cross = par.crosstab as { levels: string[]; clusters: number[]; counts: number[][] } | undefined;
  const k = Number(par.k);
  const right = { ...s.th, textAlign: "right" as const };
  const num = { ...s.td, ...s.mono, textAlign: "right" as const };
  const named = !members.every((m, i) => m.object === String(i + 1)) || members.length <= SHOW_NAMES;
  return (
    <div style={{ marginBottom: "0.9rem" }}>
      <p style={{ fontSize: "0.95rem", margin: "0 0 0.5rem", fontWeight: 600 }}>{clusterConclusion(result, t)}</p>
      <p style={{ fontSize: "0.82rem", color: c.muted, margin: "0 0 0.6rem" }}>
        {t(`cluster.link.${String(par.method)}`)} · {t(`cluster.scale.${String(par.scale)}`)}
      </p>
      {sil.length > 0 && (
        <div style={{ overflowX: "auto" }}>
          <table style={s.table}>
            <tbody>
              <tr><th style={s.th}>k</th>{sil.map((r) => <th key={r.k} style={right}>{r.k}</th>)}</tr>
              <tr><th scope="row" style={{ ...s.td, textAlign: "left" }}>{t("cluster.width")}</th>
                {sil.map((r) => <td key={r.k} style={{ ...num, fontWeight: r.k === k ? 700 : 400 }}>{f3(r.width)}</td>)}</tr>
            </tbody>
          </table>
        </div>
      )}
      <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("cluster.profiles")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr><th style={s.th}>{t("pca.variable")}</th>
            {means.map((m) => <th key={String(m.cluster)} style={right}>{t("cluster.k")} {m.cluster} (n = {m.n})</th>)}</tr></thead>
          <tbody>{names.map((nm) => (
            <tr key={nm}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{nm}</th>
              {means.map((m) => {
                const v = Number(m[nm]);
                const strong = par.scale === "correlation" && Math.abs(v) >= STRONG;
                return <td key={String(m.cluster)} style={{ ...num, fontWeight: strong ? 700 : 400 }}>{fixedOrSmall(v, 2)}</td>;
              })}
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>
        {t(par.scale === "correlation" ? "cluster.profilesZ" : "cluster.profilesRaw")}</p>
      {named && (
        <>
          <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("cluster.members")}</h3>
          <ul style={{ margin: 0, paddingLeft: "1.1rem", fontSize: "0.88rem" }}>
            {Array.from({ length: k }, (_, i) => i + 1).map((cl) => {
              const objs = members.filter((m) => m.cluster === cl).map((m) => m.object);
              return <li key={cl}><strong>{t("cluster.k")} {cl}:</strong> {objs.slice(0, SHOW_NAMES).join(", ")}
                {objs.length > SHOW_NAMES ? ` … (+${objs.length - SHOW_NAMES})` : ""}</li>;
            })}
          </ul>
        </>
      )}
      {cross && (
        <>
          <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("cluster.cross")}</h3>
          <div style={{ overflowX: "auto" }}>
            <table style={s.table}>
              <thead><tr><th style={s.th}>{t("pca.group")}</th>
                {cross.clusters.map((cl) => <th key={cl} style={right}>{t("cluster.k")} {cl}</th>)}</tr></thead>
              <tbody>{cross.counts.map((row, i) => (
                <tr key={cross.levels[i]}>
                  <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{cross.levels[i]}</th>
                  {row.map((v, j) => <td key={j} style={num}>{v}</td>)}
                </tr>
              ))}</tbody>
            </table>
          </div>
        </>
      )}
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.5rem 0 0" }}>{t("cluster.note")}</p>
    </div>
  );
}
