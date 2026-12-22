/**
 * Каплан–Мейер (core/stats/survival.py): ступеньки S(t) с поточечными ДИ, отметки цензуры и под осью —
 * число объектов, ещё остающихся под наблюдением (под риском).
 */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type Survival = NonNullable<PlotBundle["survival"]>;
type Group = Survival["groups"][number];

const MAX_BANDS = 3; // полос больше — они закрывают кривые
const LEFT = 112; // место под имена групп в строках «под риском»
const ROW = 17;
const f3 = (v: number) => v.toFixed(3);
const short = (v: number) => String(Number(v.toPrecision(4)));

/** Углы ступенчатой линии: значение держится до следующего момента. */
function corners(points: [number, number][]): [number, number][] {
  return points.flatMap(([t, y], i) => (i ? [[t, points[i - 1][1]], [t, y]] : [[t, y]]) as [number, number][]);
}

/** Граница ДИ (2 — нижняя, 3 — верхняя); после S = 0 границ нет. */
function bound(g: Group, i: 2 | 3): [number, number][] {
  const rows = g.steps.filter((r) => r[i] !== null).map((r) => [r[0], r[i]] as [number, number]);
  return corners([[0, 1], ...rows]);
}

function valueAt(g: Group, time: number): number | null {
  const past = g.steps.filter((r) => (r[0] as number) <= time);
  if (!past.length) return 1;
  const s = past[past.length - 1][1] as number;
  return time > (g.steps[g.steps.length - 1][0] as number) && s > 0 ? null : s;
}

function band(g: Group, color: string): object {
  const outline = [...bound(g, 3), ...bound(g, 2).reverse()];
  return { type: "custom", silent: true, z: 1, clip: true, data: [[0, 0]],
    renderItem: (_: unknown, api: any) => ({ type: "polygon", shape: { points: outline.map((q) => api.coord(q)) },
      style: { fill: color, opacity: 0.13 } }) };
}

/** Строки «под риском»: имя группы слева, числа — под делениями оси. */
function riskRows(p: Survival, t: T): object {
  const text = (value: string, x: number, y: number, fill: string, more: object = {}) => ({ type: "text", silent: true,
    style: { text: value, x, y, fill, font: "12px sans-serif", textAlign: "center", textVerticalAlign: "middle", ...more } });
  return { type: "custom", silent: true, clip: false, z: 3, data: [[0, 0]],
    renderItem: (params: any, api: any) => {
      const { x, y, height } = params.coordSys;
      const top = y + height + 62;
      const rows = p.groups.flatMap((g, i) => {
        const line = top + ROW * (i + 1);
        return [text(g.name, x - 32, line, chart.axis, { textAlign: "right", width: LEFT - 36, overflow: "truncate", ellipsis: "…" }),
          { type: "circle", silent: true, shape: { cx: x - 22, cy: line, r: 4 }, style: { fill: seriesStyle(i).color } },
          ...p.ticks.map((at, j) => text(String(g.at_risk[j]), api.coord([at, 0])[0], line, chart.axis))];
      });
      return { type: "group", children: [text(t("plots.survival.risk"), x - 16, top, chart.axis, { textAlign: "right" }), ...rows] };
    } };
}

function curve(g: Group, i: number, single: boolean, t: T): object[] {
  const { color, lineType } = seriesStyle(i);
  const name = single ? t("km.surv") : g.name;
  return [
    { name, type: "line", z: 3, showSymbol: false, data: corners([[0, 1], ...g.steps.map((r) => [r[0], r[1]] as [number, number])]),
      lineStyle: { color, width: 2.2, type: lineType }, itemStyle: { color } },
    { name, type: "scatter", z: 4, symbol: "rect", symbolSize: [1.6, 11], data: g.censored, silent: true, itemStyle: { color } },
  ];
}

function option(p: Survival, t: T): echarts.EChartsCoreOption {
  const single = p.groups.length === 1;
  const axis = { axisLabel: { color: chart.axis }, nameTextStyle: { color: chart.axis },
    axisLine: { lineStyle: { color: chart.axisLine } }, splitLine: { lineStyle: { color: chart.grid } } };
  const half = { silent: true, symbol: "none", label: { show: false }, data: [{ yAxis: 0.5 }],
    lineStyle: { color: chart.ref, type: "dashed", width: 1 } };
  const bands = p.groups.length <= MAX_BANDS ? p.groups.map((g, i) => band(g, seriesStyle(i).color)) : [];
  const lines = p.groups.flatMap((g, i) => curve(g, i, single, t));
  lines[0] = { ...lines[0], markLine: half };
  return {
    animation: false,
    legend: { show: !single, type: "scroll", top: 0, textStyle: { color: chart.axis }, data: p.groups.map((g) => g.name) },
    grid: { left: LEFT, right: 24, top: single ? 16 : 36, bottom: 82 + ROW * p.groups.length },
    tooltip: { trigger: "axis", axisPointer: { type: "line", snap: false }, formatter: (qs: any) => {
      const at = Number((Array.isArray(qs) ? qs[0] : qs)?.axisValue);
      if (!Number.isFinite(at)) return "";
      return `<b>${esc(p.time_name || t("km.time"))} ${short(at)}</b><br/>` + p.groups.map((g, i) => {
        const v = valueAt(g, at);
        const dot = `<span style="color:${seriesStyle(i).color}">●</span>`;
        return `${dot} ${single ? "" : `${esc(g.name)}: `}S = ${v === null ? "—" : f3(v)}`;
      }).join("<br/>");
    } },
    xAxis: { type: "value", min: 0, max: Math.max(p.max, p.ticks[p.ticks.length - 1]), interval: p.step, name: p.time_name,
      nameLocation: "middle", nameGap: 28, ...axis, splitLine: { show: false },
      axisLabel: { color: chart.axis, showMaxLabel: p.ticks[p.ticks.length - 1] >= p.max } },
    yAxis: { type: "value", min: 0, max: 1, name: t("plots.survival.y"), nameLocation: "middle", nameGap: 36, ...axis },
    series: [...bands, ...lines, riskRows(p, t)],
  };
}

export function survivalItems(p: Survival, t: T) {
  return [{ key: "survival", title: t("plots.survival"), option: option(p, t), height: 400 + ROW * p.groups.length }];
}

/** Сводка для диктора: медиана и S(t) в конце наблюдения каждой группы. */
export function survivalSummary(p: Survival, t: T): string {
  return p.groups.map((g) => {
    const last = g.steps[g.steps.length - 1];
    return `${g.name ? `${g.name}: ` : ""}${t("km.median")} ${g.median === null ? "—" : short(g.median)}, `
      + `S(${short(last[0] as number)}) = ${f3(last[1] as number)}`;
  }).join("; ");
}
