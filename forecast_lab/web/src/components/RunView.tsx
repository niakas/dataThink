import { useEffect, useMemo, useRef, useState } from "react";
import { api, STATUS_VI, type ChartData, type Job, type Results, type Row } from "../api";
import { EquityChart, PredChart, PriceChart, modelColor } from "./charts";
import DataTable, { fmtCell, type Col } from "./DataTable";

const DISCLAIMER = "Kết quả chỉ mang tính tham khảo/học tập, KHÔNG phải khuyến nghị đầu tư. Hiệu quả trong quá khứ không đảm bảo tương lai.";

const METRIC_COLS: Col[] = [
  { key: "ic", label: "IC", digits: 4, title: "Tương quan hạng dự báo–thực tế. 0,02–0,05 đã tốt", good: (v) => v > 0.03, bad: (v) => v < 0 },
  { key: "hit_rate", label: "Hit rate", kind: "pct", title: "Tỷ lệ đoán đúng chiều", good: (v) => v > 0.52 },
  { key: "r2_oos", label: "R² OOS", digits: 4, title: "> 0 nghĩa là thắng dự báo 0", good: (v) => v > 0, bad: (v) => v < -0.05 },
  { key: "rmse", label: "RMSE", digits: 4 },
  { key: "strat_sharpe", label: "Sharpe CL", digits: 2, title: "Sharpe chiến lược long-only sau phí", good: (v) => v > 0.5, bad: (v) => v < 0 },
  { key: "strat_ann_return", label: "LN năm CL", kind: "pct", good: (v) => v > 0, bad: (v) => v < 0 },
  { key: "strat_max_drawdown", label: "Max DD", kind: "pct" },
  { key: "bh_sharpe", label: "Sharpe M&G", digits: 2, title: "Sharpe Mua & Giữ cùng giai đoạn" },
];

type Tab = "signals" | "leaderboard" | "charts" | "preds" | "detail" | "files" | "log";
const TABS: [Tab, string][] = [
  ["signals", "Tín hiệu"], ["leaderboard", "Xếp hạng mô hình"], ["charts", "Biểu đồ"], ["preds", "Dự báo vs thực tế"],
  ["detail", "Chi tiết theo mã"], ["files", "Tải về"], ["log", "Log"],
];

export default function RunView({ job: initial, onChange }: { job: Job; onChange: () => void }) {
  const [job, setJob] = useState<Job>(initial);
  const [results, setResults] = useState<Results | null>(null);
  const [tab, setTab] = useState<Tab>("signals");
  const [err, setErr] = useState<string | null>(null);
  const active = job.status === "queued" || job.status === "running";

  // tải đầy đủ (kèm log) khi đổi lần chạy
  useEffect(() => {
    setJob(initial);
    setResults(null);
    setErr(null);
    api.run(initial.id).then(setJob).catch(() => {});
  }, [initial.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // realtime: SSE khi job đang chạy
  useEffect(() => {
    if (!active) return;
    return api.events(job.id, (d) => {
      setJob((j) => ({ ...j, ...d, logs: [...(j.logs ?? []).slice(0, d.log_start), ...d.new_logs] }));
      if (!["queued", "running"].includes(d.status)) onChange();
    });
  }, [job.id, active]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (job.status === "done" && !results) api.results(job.id).then(setResults).catch((e) => setErr(e.message));
  }, [job.status, job.id, results]);

  const c = job.config;
  return (
    <div className="runview">
      <header className="run-head">
        <div>
          <h2>{job.name}</h2>
          <div className="muted small">
            {c.models.join(", ")} · horizon {c.horizon} · {c.start}{c.end ? ` → ${c.end}` : ""} · min_train {c.min_train} · step {c.step} · phí {c.cost_bps}bps
            {c.exog !== "none" ? ` · exog ${c.exog}` : ""}
          </div>
        </div>
        <div className="row">
          <span className={`badge ${job.status}`}>{STATUS_VI[job.status]}</span>
          {active && <button className="ghost small" onClick={() => api.cancel(job.id)}>Huỷ</button>}
          {!active && (
            <button className="ghost small" onClick={async () => {
              if (confirm("Xoá lần chạy này?")) { await api.remove(job.id); onChange(); }
            }}>Xoá</button>
          )}
        </div>
      </header>

      {active && (
        <div className="progress-box">
          <div className="progress"><div style={{ width: `${Math.round(job.progress * 100)}%` }} /></div>
          <div className="row between small"><span>{job.message}</span><span>{Math.round(job.progress * 100)}%</span></div>
          <LogBox lines={job.logs ?? []} />
        </div>
      )}
      {job.status === "failed" && (<><div className="error">{job.error}</div><LogBox lines={job.logs ?? []} /></>)}
      {job.status === "cancelled" && <LogBox lines={job.logs ?? []} />}
      {err && <div className="error">{err}</div>}

      {job.status === "done" && results && (
        <>
          <nav className="tabs">
            {TABS.map(([k, l]) => <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>{l}</button>)}
          </nav>
          {tab === "signals" && <Signals rows={results.signals} />}
          {tab === "leaderboard" && <Leaderboard results={results} />}
          {tab === "charts" && <Charts jobId={job.id} results={results} />}
          {tab === "preds" && <Preds jobId={job.id} results={results} />}
          {tab === "detail" && <Detail results={results} />}
          {tab === "files" && (
            <div className="files">
              {results.files.map((f) => <a key={f} className="file" href={api.fileUrl(job.id, f)}>⬇ {f}</a>)}
              {results.files.includes("equity_curves.png") && <img src={api.fileUrl(job.id, "equity_curves.png")} alt="equity" />}
            </div>
          )}
          {tab === "log" && <LogBox lines={job.logs ?? []} tall />}
        </>
      )}
    </div>
  );
}

function LogBox({ lines, tall }: { lines: string[]; tall?: boolean }) {
  const ref = useRef<HTMLPreElement>(null);
  useEffect(() => { ref.current?.scrollTo(0, ref.current.scrollHeight); }, [lines.length]);
  return <pre ref={ref} className={`log ${tall ? "tall" : ""}`}>{lines.join("\n") || "…"}</pre>;
}

// ---------------------------------------------------------------------------- tín hiệu

function actionKind(a: string) {
  if (a.startsWith("MUA")) return { cls: "buy", icon: "▲" };
  if (a.startsWith("TRÁNH")) return { cls: "sell", icon: "▼" };
  return { cls: "hold", icon: "■" };
}

function Signals({ rows }: { rows: Row[] }) {
  if (!rows.length) return <p className="muted">Lần chạy này không tạo tín hiệu.</p>;
  return (
    <>
      <p className="disclaimer">⚠️ {DISCLAIMER}</p>
      <div className="cards">
        {rows.map((r, i) => {
          const a = actionKind(String(r.action));
          const weak = String(r.action).includes("yếu");
          return (
            <div key={String(r.ticker)} className="card">
              <div className="row between">
                <span className="rank">#{i + 1}</span>
                <span className={`action ${a.cls} ${weak ? "weak" : ""}`}>{a.icon} {r.action}</span>
              </div>
              <div className="ticker">{r.ticker}</div>
              <div className="muted small">Đóng cửa {fmtCell(r.close, { digits: 2 })} · {String(r.date).slice(0, 10)}</div>
              <div className="kpis">
                <Kpi label={`Kỳ vọng ${r.horizon_days} phiên`} value={`${Number(r.exp_return_pct) >= 0 ? "+" : ""}${fmtCell(r.exp_return_pct, { digits: 2 })}%`} />
                <Kpi label="Biến động" value={`${fmtCell(r.vol_pct, { digits: 2 })}%`} />
                <Kpi label="Score" value={fmtCell(r.score, { digits: 3 })} />
                <Kpi label="Xác suất tăng" value={fmtCell(r.prob_up, { kind: "pct" })} />
              </div>
              <div className="muted small">Gộp: {r.models} · IC tốt nhất {fmtCell(r.best_ic, { digits: 3 })}</div>
            </div>
          );
        })}
      </div>
    </>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return <div className="kpi"><div className="kpi-v">{value}</div><div className="kpi-l">{label}</div></div>;
}

// ---------------------------------------------------------------------------- xếp hạng

function Leaderboard({ results }: { results: Results }) {
  const cols: Col[] = [
    { key: "model", label: "Mô hình", kind: "text", render: (r) => <ModelName models={results.models} m={String(r.model)} /> },
    ...METRIC_COLS,
    { key: "dm_win_share", label: "Thắng DM", kind: "pct", title: "Tỷ lệ mã mô hình thắng random walk có ý nghĩa (DM test 5%)" },
    { key: "n_tickers", label: "Số mã", digits: 0 },
  ];
  return (
    <>
      <p className="hint">Trung bình qua {results.tickers.length} mã. Luôn so với <b>naive_zero</b>: R² OOS ≤ 0 nghĩa là không tốt hơn “không biết gì”. Bấm tiêu đề cột để sắp xếp.</p>
      <DataTable rows={results.leaderboard} cols={cols} initialSort={{ key: "ic", desc: true }} highlight={(r) => r.model === "naive_zero"} />
    </>
  );
}

function ModelName({ models, m }: { models: string[]; m: string }) {
  return <span className="model"><i style={{ background: modelColor(models, m) }} />{m}</span>;
}

function Detail({ results }: { results: Results }) {
  const [tk, setTk] = useState(results.tickers[0]);
  const rows = results.comparison.filter((r) => r.ticker === tk);
  const cols: Col[] = [
    { key: "model", label: "Mô hình", kind: "text", render: (r) => <ModelName models={results.models} m={String(r.model)} /> },
    ...METRIC_COLS,
    { key: "dm_pvalue", label: "DM p", digits: 3, good: (v) => v < 0.05 },
    { key: "exposure", label: "Tỷ lệ cầm", kind: "pct" },
  ];
  return (
    <>
      <TickerPicker tickers={results.tickers} value={tk} onChange={setTk} />
      <DataTable rows={rows} cols={cols} initialSort={{ key: "ic", desc: true }} highlight={(r) => r.model === "naive_zero"} />
    </>
  );
}

function TickerPicker({ tickers, value, onChange }: { tickers: string[]; value: string; onChange: (t: string) => void }) {
  return (
    <div className="row wrap picker">
      {tickers.map((t) => <button key={t} className={`ghost small ${t === value ? "on" : ""}`} onClick={() => onChange(t)}>{t}</button>)}
    </div>
  );
}

// ---------------------------------------------------------------------------- biểu đồ

function Charts({ jobId, results }: { jobId: string; results: Results }) {
  const [tk, setTk] = useState(results.tickers[0]);
  const [data, setData] = useState<ChartData | null>(null);
  const tkRows = useMemo(() => results.comparison.filter((r) => r.ticker === tk), [results, tk]);
  const [visible, setVisible] = useState<Set<string>>(new Set());

  useEffect(() => {
    setData(null);
    api.chart(jobId, tk).then(setData);
    // mặc định hiện 4 mô hình IC cao nhất của mã này
    const top = [...tkRows].filter((r) => r.ic != null).sort((a, b) => Number(b.ic) - Number(a.ic)).slice(0, 4).map((r) => String(r.model));
    setVisible(new Set(top));
  }, [jobId, tk]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (m: string) => setVisible((s) => { const n = new Set(s); n.has(m) ? n.delete(m) : n.add(m); return n; });
  const sharpe = (m: string) => tkRows.find((r) => r.model === m)?.strat_sharpe;

  return (
    <>
      <TickerPicker tickers={results.tickers} value={tk} onChange={setTk} />
      {!data ? <p className="muted">Đang tải…</p> : (
        <>
          <h4>Giá {tk}</h4>
          <PriceChart data={data.prices} />
          <h4>Giá trị danh mục giả lập (long-only, sau phí) so với Mua &amp; Giữ</h4>
          <div className="legend">
            <span className="lg on"><i style={{ background: "#efefef" }} />Mua &amp; Giữ</span>
            {results.models.filter((m) => data.equity[m]).map((m) => (
              <button key={m} className={`lg ${visible.has(m) ? "on" : ""}`} onClick={() => toggle(m)}
                title={`Sharpe ${fmtCell(sharpe(m), { digits: 2 })}`}>
                <i style={{ background: modelColor(results.models, m) }} />{m}
              </button>
            ))}
          </div>
          <EquityChart equity={data.equity} models={results.models} visible={visible} />
          <p className="hint">Cuộn để zoom, kéo để di chuyển. Bấm tên mô hình để bật/tắt đường.</p>
        </>
      )}
    </>
  );
}

function Preds({ jobId, results }: { jobId: string; results: Results }) {
  const [tk, setTk] = useState(results.tickers[0]);
  const nonZero = results.models.filter((m) => m !== "naive_zero");
  const [model, setModel] = useState(nonZero[0] ?? results.models[0]);
  const [rows, setRows] = useState<{ date: string; pred: number; actual: number }[] | null>(null);
  useEffect(() => { setRows(null); api.predictions(jobId, tk, model).then(setRows); }, [jobId, tk, model]);
  const stats = results.comparison.find((r) => r.ticker === tk && r.model === model);
  return (
    <>
      <TickerPicker tickers={results.tickers} value={tk} onChange={setTk} />
      <div className="row wrap picker">
        {results.models.map((m) => (
          <button key={m} className={`ghost small ${m === model ? "on" : ""}`} onClick={() => setModel(m)}>
            <span className="model"><i style={{ background: modelColor(results.models, m) }} />{m}</span>
          </button>
        ))}
      </div>
      {stats && (
        <div className="kpis wide">
          <Kpi label="IC" value={fmtCell(stats.ic, { digits: 4 })} />
          <Kpi label="Hit rate" value={fmtCell(stats.hit_rate, { kind: "pct" })} />
          <Kpi label="R² OOS" value={fmtCell(stats.r2_oos, { digits: 4 })} />
          <Kpi label="Sharpe chiến lược" value={fmtCell(stats.strat_sharpe, { digits: 2 })} />
        </div>
      )}
      <h4>Lợi suất log dự báo (xanh) vs thực tế (xám), % trong horizon</h4>
      {rows ? <PredChart rows={rows} /> : <p className="muted">Đang tải…</p>}
      <p className="hint">Dự báo ngoài mẫu (out-of-sample) từ walk-forward: mỗi điểm chỉ dùng dữ liệu đến ngày đó.</p>
    </>
  );
}
