"""Quản lý job backtest chạy nền (thread pool), lưu trạng thái ra đĩa để xem lại sau khi khởi động lại."""
from __future__ import annotations

import io
import json
import shutil
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .pipeline import Cancelled, RunConfig, run_pipeline

MAX_LOG = 500


class _ThreadStdout(io.TextIOBase):
    """Chuyển print() của từng job (chạy trong thread riêng) vào log của job đó.

    Mã lõi (backtest, models...) dùng print; cách này bắt được log mà không phải sửa mã lõi.
    """

    def __init__(self, real):
        self.real = real
        self.local = threading.local()

    def write(self, s):
        sink = getattr(self.local, "sink", None)
        if sink is None:
            return self.real.write(s)
        sink(s)
        return len(s)

    def flush(self):
        self.real.flush()


_stdout = _ThreadStdout(sys.stdout)
sys.stdout = _stdout


@dataclass
class Job:
    id: str
    name: str
    config: dict
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    message: str = "Đang chờ"
    logs: list[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    result: dict | None = None

    def public(self, logs: bool = True) -> dict:
        d = asdict(self)
        if not logs:
            d.pop("logs")
        return d


class JobManager:
    def __init__(self, root: Path, workers: int = 2):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.cancel_flags: dict[str, threading.Event] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="backtest")
        self._load()

    # ------------------------------------------------------------------ lưu/tải
    def _load(self):
        for f in sorted(self.root.glob("*/run.json")):
            try:
                job = Job(**json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                continue
            if job.status in ("queued", "running"):  # server tắt giữa chừng
                job.status, job.error, job.message = "failed", "Server khởi động lại khi job đang chạy", "Bị gián đoạn"
            self.jobs[job.id] = job

    def _save(self, job: Job):
        d = self.dir(job.id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps(job.public(), ensure_ascii=False, default=str), encoding="utf-8")

    def dir(self, job_id: str) -> Path:
        return self.root / job_id

    # ------------------------------------------------------------------ API
    def list(self) -> list[dict]:
        return [j.public(logs=False) for j in sorted(self.jobs.values(), key=lambda j: -j.created)]

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def submit(self, cfg: RunConfig, name: str | None = None) -> Job:
        job_id = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        labels = [cfg.labels.get(t, t) for t in cfg.tickers]
        job = Job(id=job_id, name=name or ", ".join(labels[:4]) + (" …" if len(labels) > 4 else ""), config=cfg.to_dict())
        with self.lock:
            self.jobs[job_id] = job
            self.cancel_flags[job_id] = threading.Event()
        self._save(job)
        self.pool.submit(self._run, job, cfg)
        return job

    def cancel(self, job_id: str) -> bool:
        ev = self.cancel_flags.get(job_id)
        job = self.jobs.get(job_id)
        if not ev or not job or job.status not in ("queued", "running"):
            return False
        ev.set()
        job.message = "Đang huỷ…"
        return True

    def delete(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job or job.status in ("queued", "running"):
            return False
        self.jobs.pop(job_id, None)
        shutil.rmtree(self.dir(job_id), ignore_errors=True)
        return True

    # ------------------------------------------------------------------ worker
    def _log(self, job: Job, line: str):
        line = line.rstrip()
        if not line:
            return
        job.logs.append(time.strftime("%H:%M:%S ") + line)
        if len(job.logs) > MAX_LOG:
            del job.logs[: len(job.logs) - MAX_LOG]

    def _run(self, job: Job, cfg: RunConfig):
        ev = self.cancel_flags[job.id]
        if ev.is_set():
            job.status, job.message, job.finished = "cancelled", "Đã huỷ", time.time()
            self._save(job)
            return
        buf = []

        def sink(s: str):
            buf.append(s)
            text = "".join(buf)
            if "\n" in text:
                *lines, rest = text.split("\n")
                buf.clear()
                buf.append(rest)
                for ln in lines:
                    self._log(job, ln)

        def progress(p: float, msg: str):
            job.progress = max(job.progress, min(1.0, p))
            job.message = msg
            self._log(job, msg)

        _stdout.local.sink = sink
        job.status, job.started = "running", time.time()
        self._save(job)
        try:
            job.result = run_pipeline(cfg, self.dir(job.id), progress, ev.is_set)
            job.status, job.progress = "done", 1.0
        except Cancelled:
            job.status, job.message = "cancelled", "Đã huỷ"
        except Exception as e:
            job.status, job.error, job.message = "failed", str(e), f"Lỗi: {e}"
            self._log(job, traceback.format_exc(limit=3))
        finally:
            _stdout.local.sink = None
            job.finished = time.time()
            self._save(job)
