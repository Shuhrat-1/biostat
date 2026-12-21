/**
 * GGE-биплот (Yan & Kang 2003; Yan & Tinker 2006): четыре вида из одного SVD.
 * Оси в одном масштабе — квадратная сетка, иначе углы и расстояния лгут.
 */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { c, chart } from "./styles";

type T = (key: string) => string;
type Option = echarts.EChartsCoreOption;
export type Gge = NonNullable<PlotBundle["gge"]>;
type Pt = number[];

/** Сторона квадратной сетки: не шире окна телефона. */
const side = () => Math.max(260, Math.min(440, (typeof window === "undefined" ? 1000 : window.innerWidth) - 80));
export const GGE_HEIGHT = () => side() + 70;

const AXIS = { axisLabel: { show: false }, axisTick: { show: false }, splitLine: { show: false },
  nameTextStyle: { color: chart.axis }, axisLine: { onZero: true, lineStyle: { color: chart.axisLine } } };
const LABEL = { show: true, fontSize: 11 };

const fmt = (x: number) => (Math.abs(x) >= 100 ? x.toFixed(0) : x.toPrecision(3));
const dot = (a: Pt, b: Pt) => a[0] * b[0] + a[1] * b[1];
const pcName = (g: Gge, i: number) => `PC${i + 1} (${(g.pct[i] ?? 0).toFixed(1)}%)`;

/** Квадратная сетка и равные пределы осей по всем точкам вида. */
function frame(g: Gge, pts: Pt[]): Option {
  const m = Math.max(...pts.flat().map(Math.abs), 1e-9) * 1.18;
  const s = side();
  const axis = (i: number) => ({ type: "value", min: -m, max: m, name: pcName(g, i), nameLocation: "middle",
    nameGap: 14, ...AXIS });
  return { grid: { width: s, height: s, left: "center", top: 24 }, xAxis: axis(0), yAxis: axis(1),
    tooltip: { trigger: "item", formatter: (p: any) => p.name ? esc(String(p.name)) : "" }, animation: false };
}

const segment = (data: Pt[], style: Record<string, unknown>, extra: Record<string, unknown> = {}) => ({
  type: "line", data, symbol: "none", silent: true, lineStyle: { width: 1, ...style }, ...extra });

function genotypes(g: Gge, pts: Pt[], winners?: Set<string>) {
  return { type: "scatter", symbol: "circle", symbolSize: 6, z: 4, labelLayout: { moveOverlap: "shiftY" },
    data: pts.map((p, i) => {
      const win = winners?.has(g.genotypes[i]);
      return { value: p, name: g.genotypes[i], itemStyle: { color: win ? c.accent : chart.ref },
        label: { ...LABEL, position: "right", color: c.text, fontWeight: win ? 700 : 400,
          formatter: g.genotypes[i] } };
    }) };
}

function environments(g: Gge, pts: Pt[], vectors = false) {
  return { type: "scatter", symbol: "rect", symbolSize: 7, z: 5, itemStyle: { color: chart.fit },
    labelLayout: { moveOverlap: "shiftY" },
    data: pts.map((p, i) => ({ value: p, name: g.environments[i] })),
    label: { ...LABEL, position: "top", color: chart.fit, fontWeight: 600, formatter: (p: any) => p.name },
    markLine: vectors ? { silent: true, symbol: ["none", "arrow"], symbolSize: 7, label: { show: false },
      lineStyle: { color: chart.fit, type: "solid", width: 1 },
      data: pts.map((p) => [{ coord: [0, 0] }, { coord: p }]) } : undefined };
}

/** Кто где выиграл: многоугольник по крайним сортам, лучи — перпендикуляры к его сторонам. */
function whichWonWhere(g: Gge): Option {
  const G = g.scores.symmetric.genotypes, E = g.scores.symmetric.environments;
  const base = frame(g, [...G, ...E]);
  const far = Math.max(...[...G, ...E].flat().map(Math.abs)) * 2;
  const hull = [...g.which_won_where.hull, g.which_won_where.hull[0]].map((i) => G[i]);
  const rays = g.which_won_where.rays.map((r) => {
    const k = far / Math.hypot(r[0], r[1]);
    return segment([[0, 0], [r[0] * k, r[1] * k]], { color: chart.ref, type: "dashed" });
  });
  const winners = new Set(Object.values(g.which_won_where.winners));
  return { ...base, series: [segment(hull, { color: c.text, width: 1.2 }), ...rays,
    genotypes(g, G, winners), environments(g, E)] };
}

/** Ось средней среды (AEC): стрелка к большему среднему и ортогональ через начало. */
function aecLines(a: Pt, m: number) {
  return [
    { type: "line", data: [], silent: true, markLine: { silent: true, symbol: ["none", "arrow"], symbolSize: 10,
      label: { show: false }, lineStyle: { color: c.text, type: "solid", width: 1.5 },
      data: [[{ coord: [-a[0] * m, -a[1] * m] }, { coord: [a[0] * m, a[1] * m] }]] } },
    segment([[a[1] * m, -a[0] * m], [-a[1] * m, a[0] * m]], { color: chart.ref, type: "dashed" }),
  ];
}

/** Среднее против стабильности: проекция на AEC — среднее, перпендикуляр — нестабильность. */
function meanStability(g: Gge): Option {
  const G = g.scores.genotype.genotypes, a = g.mean_stability.aec;
  const m = Math.max(...G.flat().map(Math.abs)) * 1.15;
  const drops = G.map((p) => {
    const t = dot(p, a);
    return segment([p, [t * a[0], t * a[1]]], { color: chart.ref, width: 0.8, type: "dotted" });
  });
  return { ...frame(g, G), series: [...aecLines(a, m), ...drops, genotypes(g, G)] };
}

/** Круг радиуса r вокруг точки — ломаная (в равном масштабе осей это круг). */
const circle = (o: Pt, r: number): Pt[] =>
  Array.from({ length: 73 }, (_, i) => [o[0] + r * Math.cos(i * Math.PI / 36), o[1] + r * Math.sin(i * Math.PI / 36)]);

/** Ранжирование относительно идеального сорта: концентрические круги вокруг идеала. */
function idealRanking(g: Gge, t: T): Option {
  const G = g.scores.genotype.genotypes, { aec, ideal } = g.mean_stability;
  const dmax = Math.max(...G.map((p) => Math.hypot(p[0] - ideal[0], p[1] - ideal[1])));
  const step = dmax / 4;
  const rings = [1, 2, 3, 4].map((k) => segment(circle(ideal, k * step), { color: chart.grid, width: 1 }));
  const m = Math.max(...[...G, ideal].flat().map(Math.abs)) * 1.15;
  const best = { type: "scatter", symbol: "pin", symbolSize: 22, z: 6, itemStyle: { color: c.accent },
    data: [{ value: ideal, name: t("plots.ggeIdealPoint") }] };
  return { ...frame(g, [...G, ideal]), series: [...rings, ...aecLines(aec, m), genotypes(g, G), best] };
}

/** Векторы сред: длина — различающая способность, угол с AEC — представительность. */
function environmentVectors(g: Gge): Option {
  const E = g.scores.environment.environments;
  const m = Math.max(...E.flat().map(Math.abs)) * 1.15;
  const mean = E.reduce((s, p) => [s[0] + p[0] / E.length, s[1] + p[1] / E.length], [0, 0]);
  const n = Math.hypot(mean[0], mean[1]) || 1;
  return { ...frame(g, E), series: [aecLines([mean[0] / n, mean[1] / n], m)[0], environments(g, E, true)] };
}

/* ------------------------------- AMMI -------------------------------- */

export type Ammi = NonNullable<PlotBundle["ammi"]>;
const ipcaName = (a: Ammi, i: number) => `IPCA${i + 1} (${(a.pct[i] ?? 0).toFixed(1)}%)`;

/** AMMI1: среднее (главные эффекты) против IPCA1; пунктиры — общее среднее и IPCA1 = 0. */
function ammi1(a: Ammi, t: T): Option {
  const ga = { genotypes: a.genotypes, environments: a.environments } as Gge;
  const G = a.genotype_means.map((m, i) => [m, a.scores.genotypes[i][0]]);
  const E = a.environment_means.map((m, j) => [m, a.scores.environments[j][0]]);
  const ref = { silent: true, symbol: "none", label: { show: false }, lineStyle: { color: chart.ref, type: "dashed" },
    data: [{ yAxis: 0 }, { xAxis: a.grand_mean }] };
  return { grid: { left: 56, right: 28, top: 20, bottom: 48 }, animation: false,
    tooltip: { trigger: "item", formatter: (p: any) => p.name ? esc(String(p.name)) : "" },
    xAxis: { type: "value", scale: true, name: t("axis.mean"), nameLocation: "middle", nameGap: 28,
      ...AXIS, axisLabel: { color: chart.axis }, axisLine: { onZero: false, lineStyle: { color: chart.axisLine } } },
    yAxis: { type: "value", name: ipcaName(a, 0), nameLocation: "middle", nameGap: 40,
      ...AXIS, axisLabel: { color: chart.axis }, axisLine: { onZero: false, lineStyle: { color: chart.axisLine } } },
    series: [{ ...genotypes(ga, G), markLine: ref }, environments(ga, E)] };
}

/** AMMI2: IPCA1 против IPCA2 — только взаимодействие; векторы сред из начала координат. */
function ammi2(a: Ammi): Option {
  const ga = { genotypes: a.genotypes, environments: a.environments, pct: a.pct } as Gge;
  const G = a.scores.genotypes, E = a.scores.environments;
  const base = frame(ga, [...G, ...E]) as any;
  base.xAxis.name = ipcaName(a, 0);
  base.yAxis.name = ipcaName(a, 1);
  return { ...base, series: [genotypes(ga, G), environments(ga, E, true)] };
}

export function ammiItems(a: Ammi, t: T): GgeItem[] {
  return [
    { key: "ammi1", title: t("plots.ammi1"), option: ammi1(a, t), height: 420 },
    { key: "ammi2", title: t("plots.ammi2"), option: ammi2(a), height: GGE_HEIGHT() },
  ];
}

export interface GgeItem { key: string; title: string; option: Option; height: number }

/** Четыре вида биплота в порядке чтения: где кто лучший → какой сорт брать → какие среды держать. */
export function ggeItems(g: Gge, t: T): GgeItem[] {
  const h = GGE_HEIGHT();
  return [
    { key: "gge_www", title: t("plots.gge_www"), option: whichWonWhere(g), height: h },
    { key: "gge_mean", title: t("plots.gge_mean"), option: meanStability(g), height: h },
    { key: "gge_ideal", title: t("plots.gge_ideal"), option: idealRanking(g, t), height: h },
    { key: "gge_env", title: t("plots.gge_env"), option: environmentVectors(g), height: h },
  ];
}

/** Текстовая сводка вида для диктора и подписи. */
export function ammiSummary(key: string, a: Ammi, t: T): string | null {
  const pct = `IPCA1 = ${fmt(a.pct[0] ?? 0)}%, IPCA2 = ${fmt(a.pct[1] ?? 0)}%`;
  const near = a.genotypes.map((g, i) => ({ g, d: Math.abs(a.scores.genotypes[i][0]) }))
    .sort((x, y) => x.d - y.d).slice(0, 3).map((x) => x.g).join(", ");
  return key === "ammi1" || key === "ammi2" ? `${pct}. ${t("plots.sum.ammiStable")}: ${near}` : null;
}

export function ggeSummary(key: string, g: Gge, t: T): string | null {
  const pct = `PC1 + PC2 = ${fmt((g.pct[0] ?? 0) + (g.pct[1] ?? 0))}%`;
  if (key === "gge_www") {
    const by: Record<string, string[]> = {};
    Object.entries(g.which_won_where.winners).forEach(([e, w]) => { (by[w] ??= []).push(e); });
    return `${pct}. ${t("plots.sum.ggeWinners")}: `
      + Object.entries(by).map(([w, es]) => `${w} — ${es.join(", ")}`).join("; ");
  }
  if (key === "gge_mean" || key === "gge_ideal") {
    const top = g.mean_stability.table.slice(0, 3).map((r) => r.genotype).join(", ");
    return `${pct}. ${t("plots.sum.ggeIdeal")}: ${top}`;
  }
  if (key === "gge_env") {
    const best = [...g.environment_vectors].sort((a, b) => b.length - a.length)[0];
    return `${pct}. ${t("plots.sum.ggeEnv")}: ${best?.environment ?? "—"}`;
  }
  return null;
}

/* ------------------------ Регрессия стабильности ------------------------ */

export type Stability = NonNullable<PlotBundle["stability"]>;
const VALUE_AXIS = { ...AXIS, axisLabel: { color: chart.axis }, axisLine: { onZero: false, lineStyle: { color: chart.axisLine } } };

/** Финли–Уилкинсон: средние сорта по средам против индекса среды и линия mᵢ + bᵢI;
 *  пунктир — b = 1 (среднее всех сортов). Подписаны сорта с крайними b. */
function fwLines(st: Stability, t: T): Option {
  const lo = Math.min(...st.index), hi = Math.max(...st.index);
  const order = st.b.map((b, i) => ({ b, i })).sort((x, y) => x.b - y.b);
  const marked = new Set([order[0].i, order[order.length - 1].i]);
  const lines = st.genotypes.map((g, i) => ({
    type: "line", name: g, symbol: "none", z: marked.has(i) ? 4 : 2,
    lineStyle: { width: marked.has(i) ? 2 : 1, color: marked.has(i) ? c.accent : chart.ref },
    data: [[lo, st.mean[i] + st.b[i] * lo], [hi, st.mean[i] + st.b[i] * hi]],
    endLabel: { show: marked.has(i), formatter: g, color: c.text, fontSize: 11 },
  }));
  const points = { type: "scatter", symbolSize: 4, z: 3, itemStyle: { color: chart.ref, opacity: 0.6 },
    data: st.cell_means.flatMap((row, i) => row.map((y, j) => ({
      value: [st.index[j], y], name: `${st.genotypes[i]} · ${st.environments[j]}` }))) };
  const ref = { type: "line", symbol: "none", silent: true, z: 1, lineStyle: { color: chart.fit, type: "dashed" },
    data: [[lo, st.grand_mean + lo], [hi, st.grand_mean + hi]] };
  return { grid: { left: 56, right: 90, top: 20, bottom: 48 }, animation: false,
    tooltip: { trigger: "item", formatter: (p: any) => (p.name ? esc(String(p.name)) : "") },
    xAxis: { type: "value", scale: true, name: t("axis.envIndex"), nameLocation: "middle", nameGap: 28, ...VALUE_AXIS },
    yAxis: { type: "value", scale: true, name: t("axis.mean"), nameLocation: "middle", nameGap: 40, ...VALUE_AXIS },
    series: [ref, points, ...lines] };
}

/** bᵢ против среднего сорта: пунктиры — b = 1 и общее среднее; правый верх — отзывчивые урожайные. */
function bMean(st: Stability, t: T): Option {
  const ref = { silent: true, symbol: "none", label: { show: false }, lineStyle: { color: chart.ref, type: "dashed" },
    data: [{ yAxis: 1 }, { xAxis: st.grand_mean }] };
  return { grid: { left: 56, right: 70, top: 20, bottom: 48 }, animation: false,
    tooltip: { trigger: "item", formatter: (p: any) => (p.name ? `${esc(String(p.name))}: b = ${fmt(p.value[1])}` : "") },
    xAxis: { type: "value", scale: true, name: t("axis.mean"), nameLocation: "middle", nameGap: 28, ...VALUE_AXIS },
    yAxis: { type: "value", scale: true, name: "b", nameLocation: "middle", nameGap: 40, ...VALUE_AXIS },
    series: [{ type: "scatter", symbolSize: 6, itemStyle: { color: c.accent }, labelLayout: { moveOverlap: "shiftY" },
      label: { ...LABEL, position: "right", color: c.text, formatter: (p: any) => p.name },
      data: st.genotypes.map((g, i) => ({ value: [st.mean[i], st.b[i]], name: g })), markLine: ref }] };
}

export function stabilityItems(st: Stability, t: T): GgeItem[] {
  return [
    { key: "stab_fw", title: t("plots.stab_fw"), option: fwLines(st, t), height: 420 },
    { key: "stab_bmean", title: t("plots.stab_bmean"), option: bMean(st, t), height: 400 },
  ];
}

export function stabilitySummary(key: string, st: Stability, t: T): string | null {
  const order = st.b.map((b, i) => ({ b, g: st.genotypes[i] })).sort((x, y) => x.b - y.b);
  const lo = order[0], hi = order[order.length - 1];
  return key === "stab_fw" || key === "stab_bmean"
    ? `${t("plots.sum.stabRange")}: ${lo.g} (b = ${fmt(lo.b)}) — ${hi.g} (b = ${fmt(hi.b)})` : null;
}
