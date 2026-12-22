/** Частная корреляция (core/stats/partial.py): x и y как есть и после вычитания учтённого. */
import type * as echarts from "echarts/core";
import { pText } from "./conclusion";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { c, chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type PartialPlot = NonNullable<PlotBundle["partial"]>;

const MAX_LEVELS = 8; // групп больше — один цвет: цвета не различить
const short = (v: number) => String(Number(v.toPrecision(4))).replace("-", "−");
const axis = { axisLabel: { color: chart.axis, hideOverlap: true }, nameTextStyle: { color: chart.axis },
  axisLine: { onZero: false, lineStyle: { color: chart.axisLine } }, splitLine: { show: false } };
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

/** Прямая наименьших квадратов на отрезке данных. */
function fit(x: number[], y: number[]): number[][] {
  const [mx, my] = [mean(x), mean(y)];
  const slope = x.reduce((a, v, i) => a + (v - mx) * (y[i] - my), 0) / x.reduce((a, v) => a + (v - mx) ** 2, 0);
  return [Math.min(...x), Math.max(...x)].map((v) => [v, my + slope * (v - mx)]);
}

/** Части точек одного цвета: группы или пять равных по числу точек долей числовой переменной. */
function parts(p: PartialPlot): Array<{ name: string; index: number[]; color: string; symbol: string }> {
  const all = p.x.map((_, i) => i);
  if (p.groups) {
    const levels = [...new Set(p.groups)];
    if (levels.length > MAX_LEVELS) return [{ name: "", index: all, color: seriesStyle(0).color, symbol: "circle" }];
    return levels.map((lv, k) => ({ name: lv, index: all.filter((i) => p.groups![i] === lv), color: seriesStyle(k).color, symbol: "circle" }));
  }
  const order = [...all].sort((a, b) => p.z![a] - p.z![b]);
  const shades = chart.sequential.slice(1);
  const step = (i: number) => Math.min(shades.length - 1, Math.floor((shades.length * i) / order.length));
  return shades.map((color, k) => ({ name: String(k), color, symbol: "circle", index: order.filter((_, i) => step(i) === k) }));
}

function option(p: PartialPlot, after: boolean, t: T): echarts.EChartsCoreOption {
  const [x, y] = after ? [p.ex, p.ey] : [p.x, p.y];
  const label = (v: string) => `${p.ranks ? `${t("plots.partial.rank")} ` : ""}${v}${after ? `: ${t("plots.partial.left")}` : ""}`;
  const groups = parts(p);
  const legend = Boolean(p.groups) && groups.length > 1;
  const tip = (i: number) => [`${esc(p.x_name)}: ${short(p.x[i])}`, `${esc(p.y_name)}: ${short(p.y[i])}`,
    `${esc(p.controls[p.groups ? p.controls.length - 1 : 0])}: ${p.groups ? esc(p.groups[i]) : short(p.z![i])}`].join("<br/>");
  return {
    animation: false,
    ...(legend ? { legend: { top: 0, type: "scroll", textStyle: { color: chart.axis }, data: groups.map((g) => g.name) } } : {}),
    grid: { left: 24, right: 20, top: legend ? 56 : 34, bottom: 40, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => (q.seriesType === "scatter" ? tip(q.value[2]) : "") },
    xAxis: { type: "value", scale: true, name: label(p.x_name), nameLocation: "middle", nameGap: 28, ...axis },
    yAxis: { type: "value", scale: true, name: label(p.y_name), ...axis, nameTextStyle: { color: chart.axis, align: "left" } },
    series: [
      ...groups.map((g) => ({ type: "scatter", name: g.name, symbol: g.symbol, symbolSize: 10, data: g.index.map((i) => [x[i], y[i], i]),
        itemStyle: { color: g.color, borderColor: p.groups ? c.panel : chart.categorical[0], borderWidth: 1, opacity: 0.9 } })),
      { type: "line", silent: true, showSymbol: false, data: fit(x, y), lineStyle: { color: chart.fit, width: 2 } },
    ],
  };
}

const caption = (p: PartialPlot, k: number) => `${p.ranks ? "ρ" : "r"} = ${p.r[k].toFixed(2).replace("-", "−")}${p.p[k] === null ? "" : `, P ${pText(p.p[k] as number)}`}`;

export function partialItems(p: PartialPlot, t: T) {
  return [
    { key: "partial_before", title: `${t("plots.partial_before")}: ${caption(p, 0)}`, option: option(p, false, t), height: 360 },
    { key: "partial_after", title: `${t("plots.partial_after")}: ${caption(p, 1)}`, option: option(p, true, t), height: 360 },
  ];
}

/** Пояснение под графиком: что значит цвет. */
export function partialNote(key: string, p: PartialPlot, t: T): string {
  const shade = !p.groups ? ` ${t("plots.partial.shade").replace("{z}", p.controls[0])}` : "";
  return `${t(`plots.note.${key}`).replace("{z}", p.controls.join(", "))}${shade}`;
}

/** Сводка для диктора. */
export function partialSummary(key: string, p: PartialPlot): string {
  return `${p.x_name}, ${p.y_name}: ${caption(p, key === "partial_after" ? 1 : 0)}, n = ${p.x.length}`;
}
