/**
 * Augmented RCBD (core/stats/augmented.py): стандарты, рейтинг новых сортов (BLUP и скорректированное
 * среднее) и SED четырёх видов пар. Сравнения с выбранным стандартом рисует ComparisonsBlock.
 */
import { useT } from "./i18n";
import { c, s } from "./styles";

type Raw = Record<string, any>;
type Col = [string, (r: Raw) => string, boolean?];

/** Как formatNumber результата: значимые знаки без длинных хвостов. */
const num = (v?: number | null) =>
  v == null || !Number.isFinite(v) ? "—" : Number.isInteger(v) ? String(v) : v.toPrecision(5).replace(/\.?0+$/, "");
const H3 = { fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" };

function Table({ cols, rows }: { cols: Col[]; rows: Raw[] }) {
  return (
    <div style={{ overflow: "auto", maxHeight: 440 }}>
      <table style={s.table}>
        <thead><tr>{cols.map(([h]) => <th key={h} style={s.th}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => (
          <tr key={i}>{cols.map(([h, get, text]) => (
            <td key={h} style={text ? s.td : { ...s.td, ...s.mono }}>{get(r)}</td>
          ))}</tr>
        ))}</tbody>
      </table>
    </div>
  );
}

export function AugmentedTables({ params }: { params: Raw }) {
  const t = useT();
  const entries: Raw[] = params.new_entries ?? [];
  const hasBlup = entries.some((r) => r.blup != null);
  const name = String(params.genotype_name ?? t("h2.genotype"));
  const means: Col[] = [[t("aug.adjusted"), (r) => num(r.mean)], ["SE", (r) => num(r.se)], [t("aug.raw"), (r) => num(r.raw_mean)]];
  const blup: Col[] = hasBlup
    ? [["BLUP", (r) => num(r.blup)], [t("h2.sePred"), (r) => num(r.se_pred)]] : [];
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <h3 style={H3}>{t("aug.checks")}</h3>
      <Table rows={params.check_means ?? []} cols={[[name, (r) => String(r.level), true], ...means, ["n", (r) => String(r.n)]]} />
      <h3 style={H3}>{t("aug.ranking")}</h3>
      <Table rows={entries} cols={[[t("h2.rank"), (r) => String(r.rank)], [name, (r) => String(r.level), true],
        [t("aug.block"), (r) => String(r.block), true], ...blup, ...means]} />
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>{t(hasBlup ? "aug.rankingNote" : "aug.rankingNoteFixed")}</p>
      <h3 style={H3}>{t("aug.sed")}</h3>
      <Table rows={params.augmented_sed ?? []} cols={[[t("strip.kind"), (r) => t(`aug.kind.${r.kind}`), true],
        ["SED", (r) => num(r.sed)], ["LSD", (r) => num(r.lsd)], ["df", (r) => String(r.df)]]} />
      {params.control && <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.5rem 0 0" }}>
        {t("aug.dunnettNote").replace("{c}", String(params.control))}</p>}
    </div>
  );
}
