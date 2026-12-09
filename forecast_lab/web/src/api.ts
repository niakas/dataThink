// Gọi FastAPI backend. Khi dev, Vite proxy /api -> http://127.0.0.1:8000

export type Status = "queued" | "running" | "done" | "failed" | "cancelled";

export interface ModelInfo { name: string; family: string; doc: string; available: boolean }
export interface Meta {
  models: ModelInfo[];
  groups: Record<string, string[]>;
  watchlists: Record<string, string[]>;
  exog: Record<string, Record<string, string>>;
  manual_files: string[];
  defaults: RunConfig;
}
export interface RunConfig {
  tickers: string[]; labels: Record<string, string>; models: string[]; horizon: number; start: string;
  end: string | null; min_train: number; step: number; max_train: number | null; cost_bps: number;
  exog: string; top_k: number; views: Record<string, { expected_pct: number; confidence: number }>; signals: boolean;
}
export interface Job {
  id: string; name: string; config: RunConfig; status: Status; progress: number; message: string;
  logs?: string[]; created: number; started: number | null; finished: number | null; error: string | null;
}
export type Row = Record<string, string | number | null>;
export interface Results {
  tickers: string[]; models: string[]; leaderboard: Row[]; comparison: Row[]; signals: Row[]; files: string[];
}
export interface ChartData {
  prices: { date: string; open?: number; high?: number; low?: number; close: number; volume?: number }[];
  equity: Record<string, number[] | string[]>;
}
export interface Upload { path: string; label: string; rows: number; start: string; end: string; columns: string[] }

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    } catch { /* giữ msg mặc định */ }
    throw new Error(msg);
  }
  return r.json();
}
const json = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const api = {
  meta: () => req<Meta>("/api/meta"),
  runs: () => req<Job[]>("/api/runs"),
  run: (id: string) => req<Job>(`/api/runs/${id}`),
  createRun: (body: unknown) => req<Job>("/api/runs", json(body)),
  cancel: (id: string) => req(`/api/runs/${id}/cancel`, { method: "POST" }),
  remove: (id: string) => req(`/api/runs/${id}`, { method: "DELETE" }),
  results: (id: string) => req<Results>(`/api/runs/${id}/results`),
  chart: (id: string, t: string) => req<ChartData>(`/api/runs/${id}/chart/${encodeURIComponent(t)}`),
  predictions: (id: string, t: string, m: string) =>
    req<{ date: string; pred: number; actual: number }[]>(
      `/api/runs/${id}/predictions?ticker=${encodeURIComponent(t)}&model=${encodeURIComponent(m)}`),
  upload: (f: File) => {
    const fd = new FormData();
    fd.append("file", f);
    return req<Upload>("/api/uploads", { method: "POST", body: fd });
  },
  fileUrl: (id: string, name: string) => `/api/runs/${id}/files/${name}`,
  // Server-Sent Events: nhận tiến độ realtime
  events: (id: string, onMsg: (j: Job & { new_logs: string[]; log_start: number }) => void) => {
    const es = new EventSource(`/api/runs/${id}/events`);
    es.onmessage = (e) => {
      const d = JSON.parse(e.data);
      onMsg(d);
      if (!["queued", "running"].includes(d.status)) es.close();
    };
    es.onerror = () => es.close();
    return () => es.close();
  },
};

export const STATUS_VI: Record<Status, string> = {
  queued: "Đang chờ", running: "Đang chạy", done: "Hoàn tất", failed: "Lỗi", cancelled: "Đã huỷ",
};
