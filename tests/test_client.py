from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal.exception as modal_exc
import modal.types as modal_types
import pytest

from blender_modal_mcp.client import BlenderModalClient
from blender_modal_mcp.config import Settings


@dataclass
class FakeEntry:
    path: str
    type: Any = modal_types.FileEntryType.FILE


class FakeUploadContext:
    def __init__(self, volume: FakeVolume) -> None:
        self.volume = volume

    def __enter__(self) -> FakeUploadContext:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def put_file(self, local_file: Path | str, remote_path: str) -> None:
        self.volume.files[remote_path] = Path(local_file).read_bytes()

    def put_directory(self, local_path: Path | str, remote_path: str, recursive: bool = True) -> None:
        base = Path(local_path)
        for p in base.rglob("*"):
            if p.is_file():
                rel = p.relative_to(base).as_posix()
                self.volume.files[f"{remote_path}/{rel}"] = p.read_bytes()


class FakeVolume:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.removed: list[str] = []

    def hydrate(self) -> None:
        return None

    def batch_upload(self, force: bool = False) -> FakeUploadContext:
        return FakeUploadContext(self)

    def read_file(self, path: str):
        if path not in self.files:
            raise FileNotFoundError(path)
        yield self.files[path]

    def read_file_into_fileobj(self, path: str, fileobj: Any) -> int:
        data = self.files[path]
        fileobj.write(data)
        return len(data)

    def listdir(self, path: str, *, recursive: bool = False) -> list[FakeEntry]:
        prefix = path.rstrip("/") + "/"
        entries: list[FakeEntry] = []
        seen_dirs: set[str] = set()
        for fpath in sorted(self.files):
            if not fpath.startswith(prefix):
                continue
            rest = fpath[len(prefix) :]
            if "/" not in rest:
                entries.append(FakeEntry(path=fpath, type=modal_types.FileEntryType.FILE))
            else:
                subdir = rest.split("/", 1)[0]
                dir_path = f"{prefix}{subdir}"
                if dir_path not in seen_dirs:
                    seen_dirs.add(dir_path)
                    entries.append(FakeEntry(path=dir_path, type=modal_types.FileEntryType.DIRECTORY))
        return entries

    def remove_file(self, path: str, recursive: bool = False) -> None:
        self.removed.append(path)
        prefix = path.rstrip("/") + "/"
        for k in list(self.files):
            if k == path or k.startswith(prefix):
                del self.files[k]


class FakeFunctionCall:
    REGISTRY: dict[str, FakeFunctionCall] = {}

    def __init__(self, call_id: str, result: Any = None, exc_on_get: Exception | None = None, graph: list[Any] | None = None) -> None:
        self.object_id = call_id
        self._result = result
        self._exc_on_get = exc_on_get
        self._graph = graph or []
        self.cancelled_with: list[bool] = []
        FakeFunctionCall.REGISTRY[call_id] = self

    def get(self, timeout: float | None = None) -> Any:
        if self._exc_on_get is not None:
            raise self._exc_on_get
        return self._result

    def get_dashboard_url(self) -> str:
        return f"https://modal.com/apps/calls/{self.object_id}"

    def get_call_graph(self) -> list[Any]:
        return self._graph

    def cancel(self, terminate_containers: bool = False) -> None:
        self.cancelled_with.append(terminate_containers)


class FakeFunction:
    def __init__(self, name: str, spawn_factory: Any = None, remote_factory: Any = None) -> None:
        self.name = name
        self._spawn_factory = spawn_factory
        self._remote_factory = remote_factory

    def hydrate(self) -> None:
        return None

    def spawn(self, *args: Any, **kwargs: Any) -> FakeFunctionCall:
        return self._spawn_factory(*args, **kwargs)

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        return self._remote_factory(*args, **kwargs)


def _make_client(tmp_path: Path, fake_vol: FakeVolume, fn_map: dict[str, FakeFunction], monkeypatch: pytest.MonkeyPatch) -> BlenderModalClient:
    settings = Settings(
        app_name="test-app",
        volume_name="test-vol",
        default_gpu="L4",
        blender_version="5.2.0",
        local_blender_path=None,
        state_dir=tmp_path / ".state",
        modal_app_path=Path(__file__),
    )
    client = BlenderModalClient(settings)

    fake_modal = SimpleNamespace(
        types=modal_types,
        Volume=SimpleNamespace(from_name=lambda name, create_if_missing=True: fake_vol),
        Function=SimpleNamespace(from_name=lambda app_name, fn_name: fn_map[fn_name]),
        FunctionCall=SimpleNamespace(from_id=lambda cid: FakeFunctionCall.REGISTRY[cid]),
    )
    monkeypatch.setattr(BlenderModalClient, "_import_modal", staticmethod(lambda: (fake_modal, modal_exc)))
    return client


def test_upload_with_assets_dir_and_render_still_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeFunctionCall.REGISTRY.clear()
    fake_vol = FakeVolume()

    project_dir = tmp_path / "project"
    textures_dir = project_dir / "textures"
    textures_dir.mkdir(parents=True)
    blend_file = project_dir / "car.blend"
    blend_file.write_bytes(b"BLENDER_FAKE")
    (textures_dir / "paint.png").write_bytes(b"PNGDATA")

    captured_cfg: dict[str, Any] = {}

    def spawn_run(job_config: dict[str, Any]) -> FakeFunctionCall:
        captured_cfg.update(job_config)
        jid = job_config["job_id"]
        fake_vol.files[f"jobs/{jid}/frames/frame_000005.png"] = b"RENDERED_PNG"
        return FakeFunctionCall(
            "fc-still-1",
            result={
                "job_id": jid,
                "status": "completed",
                "active_backends": ["OPTIX"],
                "active_devices": ["NVIDIA L4"],
                "rendered_frames": [{"frame": 5, "file": "frame_000005.png"}],
                "total_duration_seconds": 3.2,
            },
        )

    client = _make_client(tmp_path, fake_vol, {"run_render_job": FakeFunction("run_render_job", spawn_factory=spawn_run)}, monkeypatch)
    res = client.render_still(
        str(blend_file),
        frame=5,
        assets_dir=str(project_dir),
        wait=True,
    )

    assert res["status"] == "completed"
    assert res["gpu"] == "L4"
    assert captured_cfg["blend_relpath"] == "car.blend"
    jid = res["job_id"]
    assert f"jobs/{jid}/input/textures/paint.png" in fake_vol.files
    out_path = Path(res["downloaded_file"])
    assert out_path.is_file()
    assert out_path.read_bytes() == b"RENDERED_PNG"


def test_animation_async_status_polling_download_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeFunctionCall.REGISTRY.clear()
    fake_vol = FakeVolume()
    blend_file = tmp_path / "anim.blend"
    blend_file.write_bytes(b"BLENDER_FAKE")

    child_fc = FakeFunctionCall("fc-child-1")
    root_fc = FakeFunctionCall(
        "fc-anim-1",
        exc_on_get=modal_exc.TimeoutError("still running"),
        graph=[SimpleNamespace(function_call_id="fc-child-1", children=[])],
    )

    def spawn_anim(job_config: dict[str, Any]) -> FakeFunctionCall:
        return root_fc

    client = _make_client(
        tmp_path,
        fake_vol,
        {"run_render_job": FakeFunction("run_render_job", spawn_factory=spawn_anim)},
        monkeypatch,
    )
    launched = client.render_animation(
        str(blend_file),
        frame_start=1,
        frame_end=4,
        gpu="L40S",
        max_containers=2,
        wait=False,
    )
    jid = launched["job_id"]
    assert launched["status"] == "running"
    assert launched["gpu"] == "L40S"

    # Simular progreso de 2 de 4 frames mientras Modal sigue ejecutando
    fake_vol.files[f"jobs/{jid}/progress/chunk_0000.json"] = json.dumps({"completed_frames": 2}).encode()
    status = client.get_render_status(jid)
    assert status["status"] == "running"
    assert status["progress"]["completed_frames"] == 2
    assert status["progress"]["total_frames"] == 4
    assert status["progress"]["progress_percent"] == 50.0

    # Simular finalización y descarga
    fake_vol.files[f"jobs/{jid}/output/render_{jid}.mp4"] = b"MP4DATA"
    fake_vol.files[f"jobs/{jid}/frames/frame_000001.png"] = b"F1"
    fake_vol.files[f"jobs/{jid}/frames/frame_000002.png"] = b"F2"
    dl_dir = tmp_path / "downloads"
    dl = client.download_result(jid, output_dir=str(dl_dir))
    assert dl["files_count"] == 3
    assert (dl_dir / f"render_{jid}.mp4").read_bytes() == b"MP4DATA"
    assert (dl_dir / "frames" / "frame_000001.png").read_bytes() == b"F1"

    # Cancelación recursiva (hijos + raíz)
    cancelled = client.cancel_render(jid, terminate_containers=True)
    assert cancelled["status"] == "cancelled"
    assert child_fc.cancelled_with == [True]
    assert root_fc.cancelled_with == [True]

    # Limpieza remota sin tocar descargas locales
    cleaned = client.cleanup_job(jid, delete_remote=True, delete_local_record=True)
    assert cleaned["remote_deleted"] is True
    assert cleaned["local_record_deleted"] is True
    assert f"jobs/{jid}" in fake_vol.removed
    assert (dl_dir / f"render_{jid}.mp4").is_file()
