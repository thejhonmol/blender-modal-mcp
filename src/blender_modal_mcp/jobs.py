from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any
import uuid


def generate_job_id(prefix: str = "render") -> str:
    """Generate a unique job identifier safe for POSIX and Windows paths."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    clean_prefix = "".join(c for c in prefix.lower() if c.isalnum() or c in {"-", "_"}) or "render"
    return f"{clean_prefix}_{stamp}_{suffix}"


class JobStore:
    """Persistent local registry of render jobs in `<state_dir>/jobs.json`."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.db_path = state_dir / "jobs.json"
        self._lock = threading.Lock()

    def _read_all_unlocked(self) -> dict[str, dict[str, Any]]:
        if not self.db_path.is_file():
            return {}
        try:
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {}

    def _write_all_unlocked(self, records: dict[str, dict[str, Any]]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.db_path.with_name(f"{self.db_path.name}.{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self.db_path)

    def create_job(self, record: dict[str, Any]) -> dict[str, Any]:
        job_id = str(record["job_id"])
        now = datetime.now(timezone.utc).isoformat()
        entry = {
            "created_at": now,
            "updated_at": now,
            **record,
        }
        with self._lock:
            records = self._read_all_unlocked()
            records[job_id] = entry
            self._write_all_unlocked(records)
        return dict(entry)

    def update_job(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            records = self._read_all_unlocked()
            existing = records.get(job_id)
            if existing is None:
                return None
            existing.update(fields)
            existing["updated_at"] = datetime.now(timezone.utc).isoformat()
            records[job_id] = existing
            self._write_all_unlocked(records)
            return dict(existing)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            records = self._read_all_unlocked()
            item = records.get(job_id)
            return dict(item) if item is not None else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            records = self._read_all_unlocked()
            items = list(records.values())
        items.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
        if limit > 0:
            items = items[:limit]
        return [dict(item) for item in items]

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            records = self._read_all_unlocked()
            if job_id not in records:
                return False
            del records[job_id]
            self._write_all_unlocked(records)
            return True
