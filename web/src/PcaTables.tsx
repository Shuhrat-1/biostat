/**
 * Результат PCA на экране: вывод о числе компонент, собственные значения с двумя правилами
 * (Кайзер, сломанная трость), нагрузки первых компонент и средние счета групп. Собственные
 * векторы и счета наблюдений — только в выгрузке CSV/Excel.
 */
import type { StatResult } from "./pyodide/bridge";
import { useT } from "./i18n";
import { fixedOrSmall } from "./numberText";
import { c, s } from "./styles";

export const PCA_METHOD = "principal_components";

interface EigenRow {
  component: string; eigenvalue: number; percent: number; cumulative: number;
  broken_stick: number; kaiser: boolean; stick: boolean;
}
type Row = Record<string, number | string>;

const MAX_SHOWN = 5;
const STRONG = 0.5; // |нагрузка| ≥ 0.5 выделяется
const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);

/** Сколько компонент показать в нагрузках: по Кайзеру, не меньше 2 и не больше 5. */
export function shownComponents(eigen: EigenRow[]): number {
  return Math.min(MAX_SHOWN, eigen.length, Math.max(2, eigen.filter((e) => e.kaiser).length));
}

export function pcaConclusion(eigen: EigenRow[], t: (k: string) => string): string {
  const two = eigen.length > 1 ? eigen[1].cumulative : eigen[0]?.cumulative ?? 0;
  return t("pca.conclusion").replace("{pct}", f2(two))
    .replace("{kaiser}", String(eigen.filter((e) => e.kaiser).length))
    .replace("{stick}", String(eigen.filter((e) => e.stick).length));
}

export function PcaTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Record<string, unknown>;
  const eigen = (par.eigen as EigenRow[] | undefined) ?? [];
  if (!eigen.length) return null;
  const loadings = (par.loadings as Row[] | undefined) ?? [];
  const groups = (par.group_scores as Row[] | undefined) ?? [];
  const k = shownComponents(eigen);
  const comps = eigen.slice(0, k).map((e) => e.component);
  const right = { ...s.th, textAlign: "right" as const };
  const num = { ...s.td, ...s.mono, textAlign: "right" as const };
  return (
    <div style={{ marginBottom: "0.9rem" }}>
      <p style={{ fontSize: "0.95rem", margin: "0 0 0.4rem", fontWeight: 600 }}>{pcaConclusion(eigen, t)}</p>
      <p style={{ fontSize: "0.82rem", color: c.muted, margin: "0 0 0.6rem" }}>
        {t(`pca.scale.${String(par.scale ?? "correlation")}`)}
      </p>
      <h3 style={{ fontSize: "0.95rem", margin: "0.3rem 0" }}>{t("pca.eigenTitle")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr>
            <th style={s.th}>{t("pca.component")}</th><th style={right}>λ</th><th style={right}>%</th>
            <th style={right}>{t("pca.cumulative")}</th><th style={right}>{t("pca.stick")}</th>
            <th style={s.th}>{t("pca.rules")}</th>
          </tr></thead>
          <tbody>{eigen.map((e) => (
            <tr key={e.component}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 600 }}>{e.component}</th>
              <td style={num}>{fixedOrSmall(e.eigenvalue, 3)}</td><td style={num}>{f2(e.percent)}</td>
              <td style={num}>{f2(e.cumulative)}</td><td style={num}>{f2(e.broken_stick)}</td>
              <td style={{ ...s.td, fontSize: "0.82rem" }}>
                {[e.kaiser && t("pca.kaiserMark"), e.stick && t("pca.stickMark")].filter(Boolean).join(" · ")}
              </td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("pca.loadingsTitle")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr><th style={s.th}>{t("pca.variable")}</th>
            {comps.map((cmp) => <th key={cmp} style={right}>{cmp}</th>)}</tr></thead>
          <tbody>{loadings.map((r) => (
            <tr key={String(r.variable)}>
              <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{String(r.variable)}</th>
              {comps.map((cmp) => {
                const v = Number(r[cmp]);
                return <td key={cmp} style={{ ...num, fontWeight: Math.abs(v) >= STRONG ? 700 : 400,
                  color: Math.abs(v) >= STRONG ? c.text : c.muted }}>{f3(v)}</td>;
              })}
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t("pca.loadingsNote")}</p>
      {groups.length > 0 && (
        <>
          <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("pca.groupsTitle")}</h3>
          <table style={s.table}>
            <thead><tr><th style={s.th}>{t("pca.group")}</th><th style={right}>n</th>
              <th style={right}>PC1</th><th style={right}>PC2</th></tr></thead>
            <tbody>{groups.map((g) => (
              <tr key={String(g.group)}>
                <th scope="row" style={{ ...s.td, textAlign: "left", fontWeight: 500 }}>{String(g.group)}</th>
                <td style={num}>{String(g.n)}</td><td style={num}>{fixedOrSmall(Number(g.PC1), 2)}</td>
                <td style={num}>{fixedOrSmall(Number(g.PC2), 2)}</td>
              </tr>
            ))}</tbody>
          </table>
          <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t("pca.groupsNote")}</p>
        </>
      )}
    </div>
  );
}
