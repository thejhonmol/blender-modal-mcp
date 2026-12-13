from __future__ import annotations

from pathlib import Path
import time

from blender_modal_mcp.jobs import JobStore, generate_job_id


def test_generate_job_id() -> None:
    jid = generate_job_id("Anim Test!")
    assert jid.startswith("animtest_")
    assert "/" not in jid
    assert " " not in jid


def test_job_store_crud(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "state")
    assert store.list_jobs() == []

    first = store.create_job({"job_id": "job_1", "status": "running"})
    assert first["job_id"] == "job_1"
    assert "created_at" in first

    time.sleep(0.01)
    store.create_job({"job_id": "job_2", "status": "running"})

    listed = store.list_jobs(limit=10)
    assert [j["job_id"] for j in listed] == ["job_2", "job_1"]

    updated = store.update_job("job_1", status="completed", rendered_count=5)
    assert updated is not None
    assert updated["status"] == "completed"
    assert updated["rendered_count"] == 5

    fetched = store.get_job("job_1")
    assert fetched is not None
    assert fetched["status"] == "completed"

    assert store.delete_job("job_1") is True
    assert store.delete_job("job_1") is False
    assert store.get_job("job_1") is None
