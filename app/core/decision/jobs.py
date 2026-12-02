"""Tâches longues (entraînement, benchmark) exécutées dans un thread, avec progression et annulation coopérative."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Any, Callable


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, kind: str, params: dict[str, Any]):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.params = kind, params
        self.status = "pending"  # pending | running | done | error | cancelled
        self.progress = 0.0
        self.message = ""
        self.result: Any = None
        self.error: str | None = None
        self.log: list[str] = []
        self.created = time.time()
        self.finished: float | None = None
        self._cancel = threading.Event()

    def update(self, progress: float | None = None, message: str | None = None) -> None:
        if self._cancel.is_set():
            raise Cancelled()
        if progress is not None:
            self.progress = round(max(0.0, min(1.0, progress)), 4)
        if message:
            self.message = message
            self.log.append(message)
            del self.log[:-200]

    def to_dict(self, with_result: bool = True) -> dict[str, Any]:
        out = {"id": self.id, "kind": self.kind, "status": self.status, "progress": self.progress,
               "message": self.message, "error": self.error, "log": self.log[-30:],
               "elapsed_s": round((self.finished or time.time()) - self.created, 2)}
        if with_result and self.status == "done":
            out["result"] = self.result
        return out


class JobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable[[Job], Any], params: dict[str, Any] | None = None) -> Job:
        job = Job(kind, params or {})
        with self._lock:
            self._jobs[job.id] = job
            for old in sorted(self._jobs.values(), key=lambda j: j.created)[:-30]:  # borne la mémoire
                if old.status in ("done", "error", "cancelled"):
                    self._jobs.pop(old.id, None)

        def run() -> None:
            job.status = "running"
            try:
                job.result = fn(job)
                job.status, job.progress = "done", 1.0
            except Cancelled:
                job.status = "cancelled"
            except Exception as e:  # noqa: BLE001 - exposée à l'utilisateur
                job.status, job.error = "error", f"{type(e).__name__}: {e}"
                job.log.append(traceback.format_exc(limit=3))
            finally:
                job.finished = time.time()

        threading.Thread(target=run, name=f"job-{job.id}", daemon=True).start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if job is None or job.status not in ("pending", "running"):
            return False
        job._cancel.set()
        return True

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict(with_result=False) for j in sorted(self._jobs.values(), key=lambda j: -j.created)]


JOBS = JobRegistry()
