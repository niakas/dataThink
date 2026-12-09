// Biểu đồ tương tác dùng lightweight-charts (TradingView, Apache-2.0): zoom/kéo, crosshair, tooltip.
import { useEffect, useMemo, useRef, useState } from "react";
import {
  AreaSeries, CandlestickSeries, ColorType, CrosshairMode, HistogramSeries, LineSeries, LineStyle, createChart,
  type IChartApi, type ISeriesApi, type MouseEventParams, type SeriesType, type Time,
} from "lightweight-charts";
import type { ChartData } from "../api";

// Bảng màu phân loại (thứ tự cố định, đã kiểm tra an toàn mù màu trên nền tối)
export const SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
const INK = "#efefef", INK2 = "#9c9c9c", GRID = "#303030", AXIS = "#474747", SURFACE = "#191919";
const UP = "#0aac23", DOWN = "#dc3c3d";

/** Màu gắn với mô hình (theo vị trí cố định trong danh sách của lần chạy), không đổi khi bật/tắt. */
export function modelColor(models: string[], m: string) {
  const i = models.indexOf(m);
  return i >= 0 && i < SERIES.length ? SERIES[i] : "#7a7a7a";
}

/** Gỡ series an toàn: chart có thể đã bị huỷ trước (thứ tự cleanup của React). */
function safeRemove(chart: IChartApi, ss: ISeriesApi<SeriesType>[]) {
  for (const s of ss) {
    try { chart.removeSeries(s); } catch { /* chart đã bị huỷ */ }
  }
}

function useChart(height: number) {
  const ref = useRef<HTMLDivElement>(null);
  const [chart, setChart] = useState<IChartApi | null>(null);
  useEffect(() => {
    if (!ref.current) return;
    const c = createChart(ref.current, {
      height,
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: SURFACE }, textColor: INK2, fontSize: 11,
        attributionLogo: false },
      grid: { vertLines: { color: GRID }, horzLines: { color: GRID } },
      rightPriceScale: { borderColor: AXIS },
      timeScale: { borderColor: AXIS },
      crosshair: { mode: CrosshairMode.Normal },
    });
    setChart(c);
    return () => { c.remove(); setChart(null); };
  }, [height]);
  return { ref, chart };
}

/** Tooltip nổi đi theo crosshair. */
function useTooltip(chart: IChartApi | null, render: (p: MouseEventParams<Time>) => string | null) {
  const [tip, setTip] = useState<{ x: number; y: number; html: string } | null>(null);
  const renderRef = useRef(render);
  renderRef.current = render;
  useEffect(() => {
    if (!chart) return;
    const h = (p: MouseEventParams<Time>) => {
      if (!p.point || !p.time) return setTip(null);
      const html = renderRef.current(p);
      setTip(html ? { x: p.point.x, y: p.point.y, html } : null);
    };
    chart.subscribeCrosshairMove(h);
    return () => chart.unsubscribeCrosshairMove(h);
  }, [chart]);
  return tip && (
    <div className="tooltip" style={{ left: tip.x + 14, top: Math.max(0, tip.y - 10) }}
      dangerouslySetInnerHTML={{ __html: tip.html }} />
  );
}

const fmt = (v: number | undefined, d = 2) => (v == null || Number.isNaN(v) ? "–" : v.toLocaleString("vi-VN", { maximumFractionDigits: d }));

// ---------------------------------------------------------------------------- giá (nến)

export function PriceChart({ data, height = 360 }: { data: ChartData["prices"]; height?: number }) {
  const { ref, chart } = useChart(height);
  const hasOHLC = data.length > 0 && data[0].open != null && data[0].high != null && data[0].low != null;
  const hasVol = data.some((d) => (d.volume ?? 0) > 0);
  const byTime = useMemo(() => new Map(data.map((d) => [d.date, d])), [data]);

  useEffect(() => {
    if (!chart) return;
    const series: ISeriesApi<SeriesType>[] = [];
    if (hasOHLC) {
      const s = chart.addSeries(CandlestickSeries, {
        upColor: UP, downColor: DOWN, borderUpColor: UP, borderDownColor: DOWN, wickUpColor: UP, wickDownColor: DOWN,
      });
      s.setData(data.map((d) => ({ time: d.date as Time, open: d.open!, high: d.high!, low: d.low!, close: d.close })));
      series.push(s);
    } else {
      const s = chart.addSeries(AreaSeries, {
        lineColor: SERIES[0], lineWidth: 2, topColor: "rgba(51,140,237,0.25)", bottomColor: "rgba(51,140,237,0)",
      });
      s.setData(data.map((d) => ({ time: d.date as Time, value: d.close })));
      series.push(s);
    }
    if (hasVol) {
      const v = chart.addSeries(HistogramSeries, { priceScaleId: "vol", priceFormat: { type: "volume" }, color: "#3a3a3a" });
      chart.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
      v.setData(data.map((d) => ({ time: d.date as Time, value: d.volume ?? 0 })));
      series.push(v);
    }
    chart.timeScale().fitContent();
    return () => safeRemove(chart, series);
  }, [chart, data, hasOHLC, hasVol]);

  const tooltip = useTooltip(chart, (p) => {
    const d = byTime.get(String(p.time));
    if (!d) return null;
    const ohlc = hasOHLC
      ? `<div>Mở ${fmt(d.open)} · Cao ${fmt(d.high)}</div><div>Thấp ${fmt(d.low)} · Đóng <b>${fmt(d.close)}</b></div>`
      : `<div>Đóng <b>${fmt(d.close)}</b></div>`;
    return `<div class="tt-date">${d.date}</div>${ohlc}${hasVol ? `<div>KL ${fmt(d.volume, 0)}</div>` : ""}`;
  });

  return <div className="chart" ref={ref} style={{ height }}>{tooltip}</div>;
}

// ---------------------------------------------------------------------------- equity

export function EquityChart({ equity, models, visible, height = 380 }: {
  equity: ChartData["equity"]; models: string[]; visible: Set<string>; height?: number;
}) {
  const { ref, chart } = useChart(height);
  const dates = (equity.__dates__ ?? []) as string[];
  const lines = useMemo(() => {
    const out: { key: string; label: string; color: string; width: 1 | 2 | 3; dashed: boolean; values: number[] }[] = [];
    if (equity.__bh__) out.push({ key: "__bh__", label: "Mua & Giữ", color: INK, width: 3, dashed: false, values: equity.__bh__ as number[] });
    models.filter((m) => visible.has(m) && equity[m]).forEach((m) => {
      const i = models.indexOf(m);
      out.push({ key: m, label: m, color: modelColor(models, m), width: 2, dashed: i >= SERIES.length, values: equity[m] as number[] });
    });
    return out;
  }, [equity, models, visible]);

  useEffect(() => {
    if (!chart) return;
    const ss = lines.map((l) => {
      const s = chart.addSeries(LineSeries, {
        color: l.color, lineWidth: l.width, lineStyle: l.dashed ? LineStyle.Dashed : LineStyle.Solid,
        priceLineVisible: false, lastValueVisible: false, crosshairMarkerRadius: 4,
      });
      s.setData(l.values.map((v, i) => ({ time: dates[i] as Time, value: v })));
      return s;
    });
    chart.timeScale().fitContent();
    return () => safeRemove(chart, ss);
  }, [chart, lines, dates]);

  const tooltip = useTooltip(chart, (p) => {
    const i = dates.indexOf(String(p.time));
    if (i < 0) return null;
    const rows = lines
      .map((l) => ({ l, v: l.values[i] }))
      .sort((a, b) => b.v - a.v)
      .map(({ l, v }) => `<div><i style="background:${l.color}"></i>${l.label} <b>${fmt(v, 3)}</b></div>`)
      .join("");
    return `<div class="tt-date">${dates[i]}</div>${rows}`;
  });

  return <div className="chart" ref={ref} style={{ height }}>{tooltip}</div>;
}

// ---------------------------------------------------------------------------- dự báo vs thực tế

export function PredChart({ rows, height = 300 }: { rows: { date: string; pred: number; actual: number }[]; height?: number }) {
  const { ref, chart } = useChart(height);
  useEffect(() => {
    if (!chart) return;
    const a = chart.addSeries(LineSeries, { color: "#6f6f6f", lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
    a.setData(rows.filter((r) => r.actual != null).map((r) => ({ time: r.date as Time, value: 100 * r.actual })));
    const p = chart.addSeries(LineSeries, { color: SERIES[0], lineWidth: 2, priceLineVisible: false, lastValueVisible: false });
    p.setData(rows.map((r) => ({ time: r.date as Time, value: 100 * r.pred })));
    chart.timeScale().fitContent();
    return () => safeRemove(chart, [a, p]);
  }, [chart, rows]);
  const byDate = useMemo(() => new Map(rows.map((r) => [r.date, r])), [rows]);
  const tooltip = useTooltip(chart, (p) => {
    const r = byDate.get(String(p.time));
    if (!r) return null;
    return `<div class="tt-date">${r.date}</div><div><i style="background:${SERIES[0]}"></i>Dự báo <b>${fmt(100 * r.pred, 2)}%</b></div>` +
      `<div><i style="background:#6f6f6f"></i>Thực tế <b>${fmt(100 * r.actual, 2)}%</b></div>`;
  });
  return <div className="chart" ref={ref} style={{ height }}>{tooltip}</div>;
}
