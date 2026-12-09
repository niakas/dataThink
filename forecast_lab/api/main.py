"""FastAPI cho Forecast Lab.

Chạy (từ thư mục forecast_lab/):
    uvicorn api.main:app --reload --port 8000
Tài liệu API tự sinh: http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forecast_lab import models as M  # noqa: E402
from forecast_lab.data.loaders import guess_source, load_csv  # noqa: E402

from .jobs import JobManager  # noqa: E402
from .pipeline import EXOG, WATCHLISTS, RunConfig  # noqa: E402

DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = ROOT / "outputs" / "web"
DOWNLOADABLE = {"report.md", "signals.csv", "model_comparison.csv", "leaderboard.csv", "oos_predictions.csv",
                "equity_curves.png", "prices.csv"}
TICKER_RE = re.compile(r"^[A-Za-z0-9^=._\-]{1,24}$")

app = FastAPI(title="Forecast Lab API", version="0.1.0",
              description="Backtest walk-forward nhiều mô hình dự báo giá. KHÔNG phải lời khuyên đầu tư.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])
jobs = JobManager(RUNS_DIR)


# ----------------------------------------------------------------------------- tiện ích

def _records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> list dict, NaN/inf -> null."""
    df = df.replace([np.inf, -np.inf], np.nan)
    return json.loads(df.to_json(orient="records", date_format="iso", force_ascii=False))


def _job_or_404(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Không tìm thấy lần chạy")
    return job


def _done_dir(job_id: str) -> Path:
    job = _job_or_404(job_id)
    if job.status != "done":
        raise HTTPException(409, f"Lần chạy chưa xong (trạng thái: {job.status})")
    return jobs.dir(job_id)


def _safe_ticker(t: str) -> str:
    """Chỉ chấp nhận mã hợp lệ, hoặc file CSV nằm trong thư mục data/."""
    if guess_source(t) == "csv":
        p = (ROOT / t).resolve() if not Path(t).is_absolute() else Path(t).resolve()
        if DATA_DIR.resolve() not in p.parents or not p.is_file():
            raise HTTPException(400, f"File CSV không hợp lệ: {t}")
        return str(p)
    if not TICKER_RE.match(t):
        raise HTTPException(400, f"Mã không hợp lệ: {t}")
    return t


# ----------------------------------------------------------------------------- meta

@app.get("/api/meta")
def meta():
    return {
        "models": [{"name": n, "family": cls.family, "doc": cls.doc, "available": M.available(n)}
                   for n, cls in M.REGISTRY.items()],
        "groups": M.GROUPS,
        "watchlists": WATCHLISTS,
        "exog": {"none": {}, **EXOG},
        "manual_files": [f"data/manual/{p.name}" for p in sorted((DATA_DIR / "manual").glob("*.csv"))],
        "defaults": RunConfig().to_dict(),
    }


# ----------------------------------------------------------------------------- upload CSV

@app.post("/api/uploads")
async def upload(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "File quá lớn (tối đa 20MB)")
    stem = re.sub(r"[^A-Za-z0-9_\-]", "_", Path(file.filename or "data").stem)[:40] or "data"
    path = UPLOAD_DIR / f"{stem}__{uuid.uuid4().hex[:6]}.csv"
    path.write_bytes(raw)
    try:
        df = load_csv(str(path))
    except Exception as e:
        path.unlink(missing_ok=True)
        raise HTTPException(400, f"Không đọc được CSV: {e}. Cần tối thiểu cột date,close.")
    if len(df) < 50:
        path.unlink(missing_ok=True)
        raise HTTPException(400, f"CSV chỉ có {len(df)} dòng hợp lệ")
    return {"path": str(path.relative_to(ROOT)), "label": stem, "rows": len(df),
            "start": str(df.index[0].date()), "end": str(df.index[-1].date()), "columns": list(df.columns)}


# ----------------------------------------------------------------------------- runs

class ViewIn(BaseModel):
    expected_pct: float
    confidence: float = Field(0.3, ge=0, le=1)


class RunRequest(BaseModel):
    name: str | None = None
    tickers: list[str] = Field(default_factory=list, description="Mã (AAPL, GC=F, FPT.VN, SYN_A) hoặc đường dẫn CSV đã upload")
    watchlist: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    models: list[str] = Field(default_factory=lambda: ["fast"])
    horizon: int = Field(5, ge=1, le=120)
    start: str = "2012-01-01"
    end: str | None = None
    min_train: int = Field(756, ge=100)
    step: int = Field(63, ge=5)
    max_train: int | None = Field(None, ge=100)
    cost_bps: float = Field(10.0, ge=0, le=500)
    exog: str = "none"
    top_k: int = Field(3, ge=1, le=10)
    views: dict[str, ViewIn] = Field(default_factory=dict)
    signals: bool = True


@app.post("/api/runs", status_code=201)
def create_run(req: RunRequest):
    tickers = list(req.tickers)
    if req.watchlist:
        if req.watchlist not in WATCHLISTS:
            raise HTTPException(400, f"Watchlist không tồn tại: {req.watchlist}")
        tickers += WATCHLISTS[req.watchlist]
    tickers = list(dict.fromkeys(t.strip() for t in tickers if t.strip()))
    if not tickers:
        raise HTTPException(400, "Cần ít nhất một mã hoặc file CSV")
    if len(tickers) > 30:
        raise HTTPException(400, "Tối đa 30 mã mỗi lần chạy")
    safe, labels = [], {}
    for t in tickers:
        s = _safe_ticker(t)
        safe.append(s)
        if s != t or guess_source(t) == "csv":
            labels[s] = req.labels.get(t) or Path(t).stem.split("__")[0]
    if req.exog not in ("none", *EXOG):
        raise HTTPException(400, f"exog không hợp lệ: {req.exog}")
    try:
        names = M.resolve(req.models)
    except KeyError as e:
        raise HTTPException(400, str(e))
    if not names:
        raise HTTPException(400, "Không có mô hình khả dụng nào")
    for d in (req.start, req.end):
        if d:
            try:
                pd.Timestamp(d)
            except Exception:
                raise HTTPException(400, f"Ngày không hợp lệ: {d}")
    cfg = RunConfig(tickers=safe, labels=labels, models=req.models, horizon=req.horizon, start=req.start, end=req.end,
                    min_train=req.min_train, step=req.step, max_train=req.max_train, cost_bps=req.cost_bps,
                    exog=req.exog, top_k=req.top_k, views={k: v.model_dump() for k, v in req.views.items()},
                    signals=req.signals)
    return jobs.submit(cfg, req.name).public()


@app.get("/api/runs")
def list_runs():
    return jobs.list()


@app.get("/api/runs/{job_id}")
def get_run(job_id: str):
    return _job_or_404(job_id).public()


@app.get("/api/runs/{job_id}/events")
async def run_events(job_id: str):
    """Server-Sent Events: đẩy trạng thái + log mới mỗi 0,5 giây cho tới khi job kết thúc."""
    job = _job_or_404(job_id)

    async def gen():
        sent = 0
        while True:
            new_logs = job.logs[sent:]
            payload = job.public(logs=False) | {"new_logs": new_logs, "log_start": sent}
            sent += len(new_logs)
            yield f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
            if job.status not in ("queued", "running"):
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/runs/{job_id}/cancel")
def cancel_run(job_id: str):
    _job_or_404(job_id)
    if not jobs.cancel(job_id):
        raise HTTPException(409, "Lần chạy đã kết thúc")
    return {"ok": True}


@app.delete("/api/runs/{job_id}")
def delete_run(job_id: str):
    _job_or_404(job_id)
    if not jobs.delete(job_id):
        raise HTTPException(409, "Không xoá được lần chạy đang chạy; hãy huỷ trước")
    return {"ok": True}


@app.get("/api/runs/{job_id}/results")
def run_results(job_id: str):
    d = _done_dir(job_id)
    lb = pd.read_csv(d / "leaderboard.csv")
    table = pd.read_csv(d / "model_comparison.csv")
    sig = pd.read_csv(d / "signals.csv", index_col=0) if (d / "signals.csv").exists() else None
    return {
        "tickers": list(dict.fromkeys(table.ticker)),
        "models": list(dict.fromkeys(table.model)),
        "leaderboard": _records(lb),
        "comparison": _records(table),
        "signals": _records(sig) if sig is not None else [],
        "files": sorted(p.name for p in d.iterdir() if p.name in DOWNLOADABLE),
    }


@app.get("/api/runs/{job_id}/chart/{ticker}")
def run_chart(job_id: str, ticker: str):
    d = _done_dir(job_id)
    px = pd.read_csv(d / "prices.csv", parse_dates=["date"])
    px = px[px.ticker == ticker]
    if px.empty:
        raise HTTPException(404, f"Không có mã {ticker}")
    eq = json.loads((d / "equity.json").read_text()).get(ticker, {})
    px = px.assign(date=px.date.dt.strftime("%Y-%m-%d")).drop(columns="ticker")
    return {"prices": _records(px), "equity": eq}


@app.get("/api/runs/{job_id}/predictions")
def run_predictions(job_id: str, ticker: str, model: str):
    d = _done_dir(job_id)
    p = pd.read_csv(d / "oos_predictions.csv")
    p = p[(p.ticker == ticker) & (p.model == model)][["date", "pred", "actual"]]
    return _records(p)


@app.get("/api/runs/{job_id}/files/{name}")
def run_file(job_id: str, name: str):
    d = _done_dir(job_id)
    if name not in DOWNLOADABLE or not (d / name).exists():
        raise HTTPException(404, "Không có file")
    return FileResponse(d / name, filename=f"{job_id}_{name}")


# ----------------------------------------------------------------------------- frontend đã build (tuỳ chọn)

_dist = ROOT / "web" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")
