import { useCallback, useEffect, useState } from "react";
import { api, STATUS_VI, type Job, type Meta } from "./api";
import RunForm from "./components/RunForm";
import RunView from "./components/RunView";

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null);
  const [runs, setRuns] = useState<Job[]>([]);
  const [selected, setSelected] = useState<string | null>(() => new URLSearchParams(location.search).get("run"));
  const [showForm, setShowForm] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const refresh = useCallback(() => api.runs().then(setRuns).catch((e) => setErr(e.message)), []);

  useEffect(() => {
    api.meta().then(setMeta).catch((e) => setErr(`Không kết nối được API: ${e.message}. Backend đã chạy chưa?`));
    refresh();
  }, [refresh]);

  // danh sách cập nhật nhẹ khi còn job đang chạy
  useEffect(() => {
    if (!runs.some((r) => r.status === "queued" || r.status === "running")) return;
    const t = setInterval(refresh, 2000);
    return () => clearInterval(t);
  }, [runs, refresh]);

  const select = (id: string | null) => {
    setSelected(id);
    setShowForm(false);
    history.replaceState(null, "", id ? `?run=${id}` : location.pathname);
  };

  const job = runs.find((r) => r.id === selected);
  const formOpen = showForm || (!job && runs.length === 0);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">Forecast Lab<span>dự báo giá cổ phiếu &amp; vàng</span></div>
        <button className="primary" onClick={() => { setShowForm(true); setSelected(null); }}>+ Lần chạy mới</button>
        <div className="runs">
          {runs.map((r) => (
            <button key={r.id} className={`run-item ${r.id === selected && !formOpen ? "on" : ""}`} onClick={() => select(r.id)}>
              <div className="row between">
                <b>{r.name}</b>
                <span className={`dot ${r.status}`} title={STATUS_VI[r.status]} />
              </div>
              <div className="muted small">
                {new Date(r.created * 1000).toLocaleString("vi-VN")} · h{r.config.horizon}
                {(r.status === "running" || r.status === "queued") && ` · ${Math.round(r.progress * 100)}%`}
              </div>
            </button>
          ))}
          {!runs.length && <p className="muted small">Chưa có lần chạy nào.</p>}
        </div>
      </aside>
      <main>
        {err && <div className="error">{err}</div>}
        {formOpen && meta && (
          <>
            <h2>Lần chạy mới</h2>
            <RunForm meta={meta} onCreated={(j) => { setRuns((rs) => [j, ...rs]); select(j.id); }} />
          </>
        )}
        {!formOpen && job && <RunView key={job.id} job={job} onChange={() => { refresh(); if (!runs.some((r) => r.id === job.id)) select(null); }} />}
        {!formOpen && !job && <p className="muted">Chọn một lần chạy bên trái, hoặc tạo lần chạy mới.</p>}
      </main>
    </div>
  );
}
