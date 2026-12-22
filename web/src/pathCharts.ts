/**
 * Путевой анализ: диаграмма (признаки слева, отклик справа; стрелки — прямые эффекты, дуги —
 * корреляции признаков, снизу — остаточный эффект) и разложение корреляций на прямой и косвенные вклады.
 */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { chart } from "./styles";

type T = (key: string) => string;
type Option = echarts.EChartsCoreOption;
export type Path = NonNullable<PlotBundle["path"]>;
interface PathItem { key: string; title: string; option: Option; height: number }

const f2 = (v: number) => v.toFixed(2).replace("-", "−");
const AXIS = { axisLabel: { color: chart.axis }, nameTextStyle: { color: chart.axis },
  axisLine: { lineStyle: { color: chart.axisLine } } };
const NEGATIVE = chart.categorical[1];
const POSITIVE = chart.categorical[0];
const MAX_ARCS = 5; // признаков больше — только дуги |r| ≥ 0.5, иначе они закрывают друг друга
const color = (v: number) => (v < 0 ? NEGATIVE : POSITIVE);
/** Толщина стрелки — по |p|; эффекты больше 1 бывают при коллинеарности, шире 7 px не рисуем. */
const width = (v: number) => 1 + 6 * Math.min(1, Math.abs(v));

interface Rect { x: number; y: number; width: number; height: number }
type Point = [number, number];

const label = (text: string, [x, y]: Point, fill: string, size: number, z2 = 3) => ({ type: "text", z2, silent: true,
  style: { text, x, y, fill, font: `600 ${size}px sans-serif`, textAlign: "center", textVerticalAlign: "middle",
    backgroundColor: "#fff", padding: [1, 3] } });

const nodeBox = (text: string, r: Rect, fill: string) => [
  { type: "rect", z2: 4, shape: { ...r, r: 4 }, style: { fill } },
  { type: "text", z2: 5, style: { text, x: r.x + r.width / 2, y: r.y + r.height / 2, fill: "#fff", width: r.width - 12,
    overflow: "truncate", ellipsis: "…", font: "600 12px sans-serif", textAlign: "center", textVerticalAlign: "middle" } }];

/** Наконечник в точке at, направление — от from. */
function head(from: Point, at: Point, size: number, fill: string) {
  const a = Math.atan2(at[1] - from[1], at[0] - from[0]);
  const wing = (d: number): Point => [at[0] - size * Math.cos(a + d), at[1] - size * Math.sin(a + d)];
  return { type: "polygon", z2: 2, shape: { points: [at, wing(0.42), wing(-0.42)] }, style: { fill } };
}

/** Вся диаграмма в пикселях области r: ширины блоков и поля под дуги зависят от экрана. */
function shapes(p: Path, r: Rect, t: T): object[] {
  const k = p.variables.length, narrow = r.width < 560;
  const boxW = narrow ? 92 : 150, boxH = 28, gutter = narrow ? 58 : 150;
  const step = (r.height - 50) / k;
  const left = r.x + gutter, right = r.x + r.width - boxW;
  const y = (i: number) => r.y + step * (i + 0.5);
  const mid = r.y + (step * k) / 2;
  const out: object[] = [];
  p.variables.forEach((v, i) => {
    const from: Point = [left + boxW, y(i)];
    const to: Point = [right - 3, mid + (i - (k - 1) / 2) * Math.min(5, (boxH - 6) / k)];
    const w = width(p.direct[i]), fill = color(p.direct[i]), size = 9 + w;
    const a = Math.atan2(to[1] - from[1], to[0] - from[0]);
    out.push({ type: "line", z2: 1, shape: { x1: from[0], y1: from[1], x2: to[0] - size * 0.8 * Math.cos(a),
      y2: to[1] - size * 0.8 * Math.sin(a) }, style: { stroke: fill, lineWidth: w } }, head(from, to, size, fill),
    label(f2(p.direct[i]), [from[0] + (to[0] - from[0]) * 0.4, from[1] + (to[1] - from[1]) * 0.4], fill, 12),
    ...nodeBox(v, { x: left, y: y(i) - boxH / 2, width: boxW, height: boxH }, chart.categorical[6]));
  });
  for (let i = 0; i < k; i += 1) {
    for (let j = i + 1; j < k; j += 1) {
      const c = p.correlations[i][j];
      if (k > MAX_ARCS && Math.abs(c) < 0.5) continue;
      // Чем дальше признаки, тем дальше уходит дуга: у соседних самая короткая.
      const reach = (gutter - 24) * (k > 2 ? 0.35 + (0.65 * (j - i - 1)) / (k - 2) : 0.5);
      const shift = k > 2 ? 5 : 0;
      const a: Point = [left - 2, y(i) + shift], b: Point = [left - 2, y(j) - shift];
      const bend = left - 2 - reach * (4 / 3);
      out.push({ type: "bezierCurve", z2: 1, shape: { x1: a[0], y1: a[1], cpx1: bend, cpy1: a[1], cpx2: bend, cpy2: b[1],
        x2: b[0], y2: b[1] }, style: { stroke: chart.ref, lineWidth: 1, fill: "none" } },
      head([a[0] - 10, a[1]], a, 7, chart.ref), head([b[0] - 10, b[1]], b, 7, chart.ref));
      // На телефоне числам четырёх и более признаков не хватает места: они закрывали бы друг друга.
      if (!narrow || k <= 3) out.push(label(f2(c), [left - 2 - reach, (a[1] + b[1]) / 2], chart.axis, narrow ? 10 : 11));
    }
  }
  const center = right + boxW / 2, foot = r.y + r.height - 22;
  out.push(...nodeBox(p.response, { x: right, y: mid - boxH / 2, width: boxW, height: boxH }, POSITIVE),
    { type: "line", z2: 1, shape: { x1: center, y1: foot, x2: center, y2: mid + boxH / 2 + 8 },
      style: { stroke: chart.ref, lineWidth: 1.5, lineDash: [5, 4] } },
    head([center, foot], [center, mid + boxH / 2 + 2], 9, chart.ref),
    { type: "text", z2: 3, style: { text: `${t("path.residual")} ${f2(p.residual)}`, x: r.x + r.width, y: foot + 11,
      fill: chart.axis, font: "12px sans-serif", textAlign: "right", textVerticalAlign: "middle" } });
  return out;
}

function diagram(p: Path, t: T): Option {
  const hidden = { type: "value", min: 0, max: 1, show: false };
  return { animation: false, grid: { left: 8, right: 8, top: 8, bottom: 8 }, xAxis: hidden, yAxis: hidden,
    series: [{ type: "custom", silent: true, clip: false, data: [[0, 0]],
      renderItem: (params: any) => ({ type: "group", children: shapes(p, params.coordSys as Rect, t) }) }] };
}

/** Строка признака: прямой вклад и вклады через остальные; ромб — их сумма, корреляция с откликом. */
function decomposition(p: Path, t: T): Option {
  const rows = p.variables;
  const bar = (name: string, data: number[], fill: string, decal?: object) => ({ name, type: "bar", stack: "r",
    barMaxWidth: 26, data, itemStyle: { color: fill, borderColor: "#fff", borderWidth: 1, ...(decal ? { decal } : {}) } });
  const others = chart.categorical.filter((_, i) => i !== 0 && i !== 6);
  return {
    animation: false, legend: { type: "scroll", top: 0, textStyle: { color: chart.axis } },
    grid: { left: 10, right: 24, top: 40, bottom: 40, containLabel: true },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, formatter: (qs: any[]) =>
      `<b>${esc(String(qs[0]?.name ?? ""))}</b><br/>` + qs.filter((q) => q.value !== 0)
        .map((q) => `${q.marker}${esc(q.seriesName)}: ${f2(Number(q.value))}`).join("<br/>") },
    xAxis: { type: "value", name: t("path.axis"), nameLocation: "middle", nameGap: 26, ...AXIS,
      splitLine: { lineStyle: { color: chart.grid } } },
    yAxis: { type: "category", inverse: true, data: rows, ...AXIS },
    series: [
      bar(t("path.direct"), p.direct, POSITIVE),
      ...rows.map((v, j) => bar(`${t("path.via")} ${v}`, p.paths.map((row, i) => (i === j ? 0 : row[j])),
        others[j % others.length], j >= others.length ? { symbol: "rect", dashArrayX: [1, 0], dashArrayY: [2, 5],
          rotation: -Math.PI / 4, color: "rgba(255,255,255,0.75)" } : undefined)),
      { name: t("path.r"), type: "scatter", symbol: "diamond", symbolSize: 13, z: 5, data: p.r,
        itemStyle: { color: "#fff", borderColor: chart.categorical[6], borderWidth: 2.5 } },
    ],
  };
}

export function pathItems(p: Path, t: T): PathItem[] {
  const k = p.variables.length;
  return [
    { key: "path_diagram", title: t("plots.path_diagram"), option: diagram(p, t), height: Math.max(280, 68 * k + 66) },
    { key: "path_parts", title: t("plots.path_parts"), option: decomposition(p, t), height: 110 + 46 * k },
  ];
}

/** Сводка для диктора: прямой эффект и корреляция каждого признака, остаточный эффект. */
export function pathSummary(key: string, p: Path, t: T): string | null {
  if (key !== "path_diagram" && key !== "path_parts") return null;
  return p.variables.map((v, i) => `${v}: ${t("path.direct")} ${f2(p.direct[i])}, r = ${f2(p.r[i])}`).join("; ")
    + `. ${t("path.residual")} ${f2(p.residual)}`;
}
