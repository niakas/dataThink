import { useMemo, useRef, useState } from "react";
import { api, type Job, type Meta } from "../api";

interface Asset { value: string; label: string; note?: string }

const FAMILY_VI: Record<string, string> = { naive: "Baseline", statistical: "Thống kê", ml: "Machine learning", deep: "Deep learning" };

export default function RunForm({ meta, onCreated }: { meta: Meta; onCreated: (j: Job) => void }) {
  const d = meta.defaults;
  const [assets, setAssets] = useState<Asset[]>(meta.watchlists.demo.map((t) => ({ value: t, label: t })));
  const [tickerText, setTickerText] = useState("");
  const [models, setModels] = useState<Set<string>>(new Set(meta.groups.fast.filter((m) => isAvail(meta, m))));
  const [horizon, setHorizon] = useState(d.horizon);
  const [start, setStart] = useState(d.start);
  const [end, setEnd] = useState("");
  const [minTrain, setMinTrain] = useState(d.min_train);
  const [step, setStep] = useState(d.step);
  const [maxTrain, setMaxTrain] = useState("");
  const [cost, setCost] = useState(d.cost_bps);
  const [exog, setExog] = useState("none");
  const [topK, setTopK] = useState(d.top_k);
  const [signals, setSignals] = useState(true);
  const [views, setViews] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const byFamily = useMemo(() => {
    const g: Record<string, typeof meta.models> = {};
    meta.models.forEach((m) => (g[m.family] ??= []).push(m));
    return g;
  }, [meta]);

  const addAssets = (list: Asset[]) =>
    setAssets((cur) => [...cur, ...list.filter((a) => !cur.some((c) => c.value === a.value))]);

  const addTyped = () => {
    const ts = tickerText.split(/[\s,;]+/).map((t) => t.trim()).filter(Boolean);
    addAssets(ts.map((t) => ({ value: t, label: t })));
    setTickerText("");
  };

  const onUpload = async (f: File | undefined) => {
    if (!f) return;
    setErr(null);
    try {
      const u = await api.upload(f);
      addAssets([{ value: u.path, label: u.label, note: `${u.rows} phiên, ${u.start} → ${u.end}` }]);
      // dữ liệu tự nhập thường ngắn: gợi ý giảm min_train/step
      if (u.rows < minTrain + 300) { setMinTrain(Math.max(250, Math.floor(u.rows * 0.4))); setStep(21); }
      if (u.start < start) setStart(u.start);
    } catch (e) {
      setErr(String((e as Error).message));
    }
    if (fileRef.current) fileRef.current.value = "";
  };

  const toggleModel = (m: string) =>
    setModels((s) => { const n = new Set(s); n.has(m) ? n.delete(m) : n.add(m); return n; });

  const submit = async () => {
    setErr(null);
    if (!assets.length) return setErr("Chọn ít nhất một tài sản");
    if (!models.size) return setErr("Chọn ít nhất một mô hình");
    const labelOf = Object.fromEntries(assets.map((a) => [a.value, a.label]));
    const v: Record<string, { expected_pct: number; confidence: number }> = {};
    for (const line of views.split("\n").map((l) => l.trim()).filter(Boolean)) {
      const [tk, pct, conf] = line.split(":");
      if (!tk || isNaN(Number(pct))) return setErr(`Quan điểm sai cú pháp: "${line}" (đúng: MÃ:+2:0.3)`);
      v[tk] = { expected_pct: Number(pct), confidence: conf ? Number(conf) : 0.3 };
    }
    setBusy(true);
    try {
      const job = await api.createRun({
        name: name || undefined, tickers: assets.map((a) => a.value), labels: labelOf, models: [...models],
        horizon, start, end: end || null, min_train: minTrain, step, max_train: maxTrain ? Number(maxTrain) : null,
        cost_bps: cost, exog, top_k: topK, views: v, signals,
      });
      onCreated(job);
    } catch (e) {
      setErr(String((e as Error).message));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="form">
      <section>
        <h3>1. Tài sản</h3>
        <div className="chips">
          {assets.map((a) => (
            <span key={a.value} className="chip" title={a.note ?? a.value}>
              {a.label}
              <button onClick={() => setAssets(assets.filter((x) => x !== a))}>×</button>
            </span>
          ))}
          {!assets.length && <span className="muted">Chưa chọn</span>}
        </div>
        <div className="row">
          <input placeholder="AAPL, GC=F, FPT.VN…" value={tickerText} onChange={(e) => setTickerText(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && addTyped()} />
          <button onClick={addTyped}>Thêm</button>
        </div>
        <div className="row wrap">
          {Object.entries(meta.watchlists).map(([k, ts]) => (
            <button key={k} className="ghost small" title={ts.join(", ")}
              onClick={() => addAssets(ts.map((t) => ({ value: t, label: t })))}>+ {k}</button>
          ))}
          {meta.manual_files.map((f) => (
            <button key={f} className="ghost small" title={f}
              onClick={() => addAssets([{ value: f, label: f.split("/").pop()!.replace(".csv", "") }])}>+ {f.split("/").pop()}</button>
          ))}
          <button className="ghost small" onClick={() => fileRef.current?.click()}>⬆ Tải CSV lên</button>
          <input ref={fileRef} type="file" accept=".csv,text/csv" hidden onChange={(e) => onUpload(e.target.files?.[0])} />
          {assets.length > 0 && <button className="ghost small" onClick={() => setAssets([])}>Xoá hết</button>}
        </div>
        <p className="hint">CSV tối thiểu 2 cột <code>date,close</code>. Mã .VN cần cài vnstock; mã khác lấy từ yfinance (cần mạng). SYN_* là dữ liệu mô phỏng.</p>
      </section>

      <section>
        <h3>2. Mô hình</h3>
        <div className="row wrap">
          {Object.keys(meta.groups).map((g) => (
            <button key={g} className="ghost small"
              onClick={() => setModels(new Set(meta.groups[g].filter((m) => isAvail(meta, m))))}>{g}</button>
          ))}
        </div>
        {Object.entries(byFamily).map(([fam, ms]) => (
          <div key={fam} className="family">
            <div className="muted small">{FAMILY_VI[fam] ?? fam}</div>
            <div className="row wrap">
              {ms.map((m) => (
                <label key={m.name} className={`check ${m.available ? "" : "disabled"}`}
                  title={m.available ? m.doc : "Chưa cài thư viện cần thiết"}>
                  <input type="checkbox" disabled={!m.available} checked={models.has(m.name)} onChange={() => toggleModel(m.name)} />
                  {m.name}
                </label>
              ))}
            </div>
          </div>
        ))}
        <p className="hint">naive_zero luôn được thêm làm mốc so sánh.</p>
      </section>

      <section>
        <h3>3. Tham số</h3>
        <div className="grid2">
          <Field label="Horizon (phiên)" hint="5 ≈ 1 tuần, 20 ≈ 1 tháng">
            <input type="number" min={1} value={horizon} onChange={(e) => setHorizon(+e.target.value)} />
          </Field>
          <Field label="Phí (bps)"><input type="number" min={0} value={cost} onChange={(e) => setCost(+e.target.value)} /></Field>
          <Field label="Từ ngày"><input type="date" value={start} onChange={(e) => setStart(e.target.value)} /></Field>
          <Field label="Đến ngày"><input type="date" value={end} onChange={(e) => setEnd(e.target.value)} /></Field>
          <Field label="Min train" hint="phiên huấn luyện lần đầu">
            <input type="number" min={100} value={minTrain} onChange={(e) => setMinTrain(+e.target.value)} />
          </Field>
          <Field label="Step" hint="huấn luyện lại mỗi … phiên">
            <input type="number" min={5} value={step} onChange={(e) => setStep(+e.target.value)} />
          </Field>
          <Field label="Feature ngoại sinh">
            <select value={exog} onChange={(e) => setExog(e.target.value)}>
              {Object.keys(meta.exog).map((k) => <option key={k} value={k}>{k}</option>)}
            </select>
          </Field>
          <Field label="Top-k gộp"><input type="number" min={1} max={10} value={topK} onChange={(e) => setTopK(+e.target.value)} /></Field>
        </div>
        <details>
          <summary>Nâng cao</summary>
          <Field label="Max train" hint="để trống = cửa sổ mở rộng">
            <input type="number" value={maxTrain} onChange={(e) => setMaxTrain(e.target.value)} />
          </Field>
          <Field label="Quan điểm chủ quan" hint="mỗi dòng MÃ:%kỳ_vọng:tin_cậy, vd GC=F:+3:0.4">
            <textarea rows={2} value={views} onChange={(e) => setViews(e.target.value)} />
          </Field>
          <label className="check"><input type="checkbox" checked={signals} onChange={(e) => setSignals(e.target.checked)} /> Tạo tín hiệu MUA/GIỮ/TRÁNH</label>
          <Field label="Tên lần chạy"><input value={name} onChange={(e) => setName(e.target.value)} placeholder="tuỳ chọn" /></Field>
        </details>
      </section>

      {err && <div className="error">{err}</div>}
      <button className="primary" disabled={busy} onClick={submit}>{busy ? "Đang gửi…" : "▶ Chạy backtest"}</button>
    </div>
  );
}

function isAvail(meta: Meta, m: string) {
  return meta.models.find((x) => x.name === m)?.available ?? false;
}

function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="field">
      <span>{label}{hint && <em> · {hint}</em>}</span>
      {children}
    </label>
  );
}
