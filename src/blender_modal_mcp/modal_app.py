"""Self-contained Modal application for distributed Blender 5.2 rendering.

IMPORTANT: Keep this file strictly self-contained (stdlib + `modal` only)
so it can be deployed directly with `modal deploy`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time
from typing import Any

import modal

APP_NAME = os.environ.get("BLENDER_MODAL_APP_NAME", "blender-modal-render")
VOLUME_NAME = os.environ.get("BLENDER_MODAL_VOLUME_NAME", "blender-modal-renders")
BLENDER_VERSION = os.environ.get("BLENDER_MODAL_VERSION", "5.2.0")
BLENDER_MAJOR_MINOR = ".".join(BLENDER_VERSION.split(".")[:2])
VOLUME_MOUNT = "/vol"
BLENDER_BIN = "/opt/blender/blender"
REMOTE_SCRIPTS_DIR = "/opt/blender_modal_scripts"
LOCAL_SCRIPTS_DIR = Path(__file__).resolve().parent / "blender_scripts"

IMAGE_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".exr"}
FRAME_NUM_RE = re.compile(r"frame_(\d+)")

render_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

blender_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "curl",
        "ca-certificates",
        "xz-utils",
        "ffmpeg",
        "xvfb",
        "libx11-6",
        "libxxf86vm1",
        "libxfixes3",
        "libxi6",
        "libxrender1",
        "libxkbcommon0",
        "libsm6",
        "libice6",
        "libgl1",
        "libglu1-mesa",
        "libegl1",
        "libgles2",
        "libglvnd0",
        "libgomp1",
        "libglib2.0-0",
        "libfontconfig1",
        "libfreetype6",
        "libdbus-1-3",
        "libvulkan1",
        "mesa-vulkan-drivers",
        "libegl-mesa0",
        "libglx-mesa0",
    )
    .env(
        {
            "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics",
            "BLENDER_BIN": BLENDER_BIN,
            "BLENDER_VERSION": BLENDER_VERSION,
        }
    )
    .run_commands(
        f'curl -fL "https://download.blender.org/release/Blender{BLENDER_MAJOR_MINOR}/blender-{BLENDER_VERSION}-linux-x64.tar.xz" -o /tmp/blender.tar.xz '
        "&& mkdir -p /opt/blender "
        "&& tar -xJf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 "
        "&& rm -f /tmp/blender.tar.xz "
        f"&& {BLENDER_BIN} --version"
    )
    .add_local_dir(LOCAL_SCRIPTS_DIR, remote_path=REMOTE_SCRIPTS_DIR)
)

app = modal.App(APP_NAME)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def partition_frames(
    frames: list[int],
    max_containers: int,
    frames_per_worker: int | None = None,
) -> list[list[int]]:
    """Split a frame list into contiguous batches for parallel execution."""
    if not frames:
        return []

    if frames_per_worker is not None and frames_per_worker >= 1:
        return [frames[i : i + frames_per_worker] for i in range(0, len(frames), frames_per_worker)]

    effective_max = max(1, int(max_containers))
    if len(frames) >= effective_max * 4:
        num_chunks = min(len(frames), effective_max * 2)
    else:
        num_chunks = min(len(frames), effective_max)

    base, extra = divmod(len(frames), num_chunks)
    chunks: list[list[int]] = []
    idx = 0
    for i in range(num_chunks):
        size = base + (1 if i < extra else 0)
        if size > 0:
            chunks.append(frames[idx : idx + size])
            idx += size
    return chunks


def build_ffmpeg_command(
    concat_file: Path,
    output_file: Path,
    fps: float,
    video_codec: str,
    video_crf: int,
) -> list[str]:
    """Build an FFmpeg command that stitches frames with even-dimension scaling."""
    codec = video_codec.strip().lower()
    base = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-vsync",
        "vfr",
        "-r",
        f"{fps:g}",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
    ]

    if codec == "h264":
        codec_args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(video_crf), "-preset", "medium", "-movflags", "+faststart"]
    elif codec == "h265":
        codec_args = ["-c:v", "libx265", "-pix_fmt", "yuv420p", "-crf", str(video_crf), "-tag:v", "hvc1", "-movflags", "+faststart"]
    elif codec == "vp9":
        codec_args = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-crf", str(video_crf), "-b:v", "0"]
    elif codec == "prores":
        codec_args = ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuva444p10le"]
    else:
        raise ValueError(f"Unsupported video codec: '{video_codec}'")

    return [*base, *codec_args, str(output_file)]


def _commit_with_retry(vol: modal.Volume, attempts: int = 5) -> None:
    last_exc: Exception | None = None
    for i in range(attempts):
        try:
            vol.commit()
            return
        except Exception as exc:  # pragma: no cover - Modal network/concurrency retries
            last_exc = exc
            if i == attempts - 1:
                break
            delay = 0.4 * (2**i) + random.uniform(0.0, 0.3)
            time.sleep(delay)
    if last_exc is not None:
        raise last_exc


def _detect_gpu() -> bool:
    try:
        proc = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False, timeout=15)
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def _run_blender_command(cmd: list[str], use_eevee_fallback: bool) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        return proc

    combined = f"{proc.stdout}\n{proc.stderr}".lower()
    display_keywords = ("display", "egl", "opengl", "vulkan", "unable to open", "glfw", "x11")
    if use_eevee_fallback and any(kw in combined for kw in display_keywords):
        xvfb_cmd = ["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24", *cmd]
        retry_proc = subprocess.run(xvfb_cmd, capture_output=True, text=True, check=False)
        if retry_proc.returncode == 0:
            return retry_proc
        raise RuntimeError(
            f"Blender failed even with xvfb-run (exit code {retry_proc.returncode}):\n"
            f"{retry_proc.stdout[-2000:]}\n{retry_proc.stderr[-2000:]}"
        )

    raise RuntimeError(
        f"Blender exited with code {proc.returncode}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    )


def _inspect_blend_impl(blend_file: Path, scene_name: str | None = None) -> dict[str, Any]:
    if not blend_file.is_file():
        raise FileNotFoundError(f".blend file not found on Modal Volume: {blend_file}")

    result_json = Path("/tmp") / f"inspect_{os.getpid()}_{int(time.time() * 1000)}.json"
    cmd = [
        BLENDER_BIN,
        "-b",
        str(blend_file),
        "--python-exit-code",
        "1",
        "-P",
        f"{REMOTE_SCRIPTS_DIR}/inspect_scene.py",
        "--",
        "--result-json",
        str(result_json),
    ]
    if scene_name:
        cmd.extend(["--scene", scene_name])

    _run_blender_command(cmd, use_eevee_fallback=False)
    data = json.loads(result_json.read_text(encoding="utf-8"))
    result_json.unlink(missing_ok=True)
    return data


def _extract_frame_number(path: Path) -> int:
    match = FRAME_NUM_RE.search(path.stem)
    if match:
        return int(match.group(1))
    digits = re.findall(r"\d+", path.stem)
    return int(digits[-1]) if digits else 0


def _assemble_video_impl(
    job_id: str,
    fps: float = 24.0,
    video_codec: str = "h264",
    video_crf: int = 18,
    output_filename: str | None = None,
) -> dict[str, Any]:
    job_dir = Path(VOLUME_MOUNT) / "jobs" / job_id
    frames_dir = job_dir / "frames"
    output_dir = job_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not frames_dir.is_dir():
        raise FileNotFoundError(f"Frames directory does not exist for job '{job_id}'.")

    frame_files = sorted(
        (p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_FRAME_EXTS),
        key=_extract_frame_number,
    )
    if not frame_files:
        raise FileNotFoundError(f"No rendered frame images found in {frames_dir}.")

    codec = video_codec.strip().lower()
    ext_map = {"h264": ".mp4", "h265": ".mp4", "vp9": ".webm", "prores": ".mov"}
    if codec not in ext_map:
        raise ValueError(f"Unsupported video codec: '{video_codec}'")

    filename = output_filename or f"render_{job_id}{ext_map[codec]}"
    output_file = output_dir / filename
    concat_file = Path("/tmp") / f"concat_{job_id}_{os.getpid()}.txt"

    frame_duration = 1.0 / max(0.001, float(fps))
    lines: list[str] = []
    for frame_path in frame_files:
        safe_path = str(frame_path).replace("'", "'\\''")
        lines.append(f"file '{safe_path}'")
        lines.append(f"duration {frame_duration:.8f}")
    # Repeat the final file per FFmpeg concat demuxer spec so its duration is preserved
    last_safe = str(frame_files[-1]).replace("'", "'\\''")
    lines.append(f"file '{last_safe}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = build_ffmpeg_command(concat_file, output_file, fps=float(fps), video_codec=codec, video_crf=int(video_crf))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    concat_file.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed (exit code {proc.returncode}):\n{proc.stderr[-2000:]}")

    video_info = {
        "video_filename": output_file.name,
        "video_relpath": f"jobs/{job_id}/output/{output_file.name}",
        "size_bytes": output_file.stat().st_size,
        "frame_count": len(frame_files),
        "fps": float(fps),
        "codec": codec,
        "crf": int(video_crf),
        "duration_seconds": round(len(frame_files) / max(0.001, float(fps)), 3),
    }

    manifest_path = job_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["video"] = video_info
        manifest["updated_at"] = _utc_now()
        _atomic_write_json(manifest_path, manifest)

    _commit_with_retry(render_volume)
    return video_info


@app.function(
    image=blender_image,
    volumes={VOLUME_MOUNT: render_volume},
    cpu=2.0,
    memory=4096,
    timeout=600,
)
def inspect_blend_worker(job_id: str, blend_relpath: str, scene_name: str | None = None) -> dict[str, Any]:
    render_volume.reload()
    blend_file = Path(VOLUME_MOUNT) / "jobs" / job_id / "input" / blend_relpath
    return _inspect_blend_impl(blend_file, scene_name=scene_name)


@app.function(
    image=blender_image,
    volumes={VOLUME_MOUNT: render_volume},
    cpu=4.0,
    memory=16384,
    timeout=3600,
)
def render_batch_worker(payload: dict[str, Any]) -> dict[str, Any]:
    render_volume.reload()

    job_id = str(payload["job_id"])
    chunk_index = int(payload["chunk_index"])
    frames = [int(f) for f in payload["frames"]]
    blend_file = Path(VOLUME_MOUNT) / "jobs" / job_id / "input" / str(payload["blend_relpath"])
    if not blend_file.is_file():
        raise FileNotFoundError(f".blend file not found: {blend_file}")

    job_dir = Path(VOLUME_MOUNT) / "jobs" / job_id
    frames_dir = job_dir / "frames"
    progress_dir = job_dir / "progress"
    frames_dir.mkdir(parents=True, exist_ok=True)
    progress_dir.mkdir(parents=True, exist_ok=True)

    has_gpu = _detect_gpu()
    progress_path = progress_dir / f"chunk_{chunk_index:04d}.json"
    worker_config = {
        "frames": frames,
        "output_dir": str(frames_dir),
        "progress_path": str(progress_path),
        "engine": payload.get("engine"),
        "compute_device": payload.get("compute_device", "AUTO"),
        "has_gpu": has_gpu,
        "samples": payload.get("samples"),
        "resolution_x": payload.get("resolution_x"),
        "resolution_y": payload.get("resolution_y"),
        "resolution_percentage": payload.get("resolution_percentage"),
        "file_format": payload.get("file_format"),
        "denoise": payload.get("denoise"),
        "scene_name": payload.get("scene_name"),
        "camera_name": payload.get("camera_name"),
        "transparent_bg": payload.get("transparent_bg"),
    }

    cfg_path = Path("/tmp") / f"cfg_{job_id}_{chunk_index}_{os.getpid()}.json"
    res_path = Path("/tmp") / f"res_{job_id}_{chunk_index}_{os.getpid()}.json"
    cfg_path.write_text(json.dumps(worker_config, indent=2), encoding="utf-8")

    cmd = [
        BLENDER_BIN,
        "-b",
        str(blend_file),
        "--python-exit-code",
        "1",
        "-P",
        f"{REMOTE_SCRIPTS_DIR}/render_worker.py",
        "--",
        "--config-json",
        str(cfg_path),
        "--result-json",
        str(res_path),
    ]
    engine_hint = str(payload.get("engine") or "").upper()
    use_eevee_fallback = engine_hint in {"", "BLENDER_EEVEE", "EEVEE", "BLENDER_EEVEE_NEXT", "WORKBENCH", "BLENDER_WORKBENCH"}

    try:
        _run_blender_command(cmd, use_eevee_fallback=use_eevee_fallback)
        result = json.loads(res_path.read_text(encoding="utf-8"))
        result["chunk_index"] = chunk_index
        result["has_gpu"] = has_gpu
    finally:
        cfg_path.unlink(missing_ok=True)
        res_path.unlink(missing_ok=True)

    _commit_with_retry(render_volume)
    return result


@app.function(
    image=blender_image,
    volumes={VOLUME_MOUNT: render_volume},
    cpu=4.0,
    memory=8192,
    timeout=1800,
)
def assemble_video_worker(
    job_id: str,
    fps: float = 24.0,
    video_codec: str = "h264",
    video_crf: int = 18,
    output_filename: str | None = None,
) -> dict[str, Any]:
    render_volume.reload()
    return _assemble_video_impl(
        job_id=job_id,
        fps=fps,
        video_codec=video_codec,
        video_crf=video_crf,
        output_filename=output_filename,
    )


@app.function(
    image=blender_image,
    volumes={VOLUME_MOUNT: render_volume},
    cpu=2.0,
    memory=4096,
    timeout=7200,
)
def run_render_job(job_config: dict[str, Any]) -> dict[str, Any]:
    render_volume.reload()

    job_id = str(job_config["job_id"])
    blend_relpath = str(job_config["blend_relpath"])
    job_dir = Path(VOLUME_MOUNT) / "jobs" / job_id
    blend_file = job_dir / "input" / blend_relpath
    manifest_path = job_dir / "manifest.json"

    started_at = _utc_now()
    t0 = time.monotonic()

    try:
        scene_info = _inspect_blend_impl(blend_file, scene_name=job_config.get("scene_name"))
        frames = job_config.get("frames")
        if not frames:
            f_info = scene_info["frames"]
            frames = list(range(int(f_info["frame_start"]), int(f_info["frame_end"]) + 1, max(1, int(f_info["frame_step"]))))
        else:
            frames = [int(f) for f in frames]

        if not frames:
            raise ValueError("No frames to render.")

        effective_fps = float(job_config.get("fps") or scene_info["render"]["effective_fps"] or 24.0)
        effective_engine = job_config.get("engine") or scene_info["render"]["engine"]
        gpu = job_config.get("gpu")
        max_containers = max(1, int(job_config.get("max_containers", 4)))
        worker_timeout = max(60, int(job_config.get("worker_timeout", 3600)))
        cpu_cores = float(job_config.get("cpu_cores", 8.0))

        manifest: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "blend_relpath": blend_relpath,
            "engine": effective_engine,
            "gpu": gpu or "CPU",
            "frames": frames,
            "total_frames": len(frames),
            "fps": effective_fps,
            "max_containers": max_containers,
            "started_at": started_at,
            "updated_at": started_at,
            "scene_info": scene_info,
        }
        _atomic_write_json(manifest_path, manifest)
        _commit_with_retry(render_volume)

        chunks = partition_frames(
            frames,
            max_containers=max_containers,
            frames_per_worker=job_config.get("frames_per_worker"),
        )
        chunk_payloads = [
            {
                "job_id": job_id,
                "chunk_index": idx,
                "frames": chunk,
                "blend_relpath": blend_relpath,
                "engine": effective_engine,
                "compute_device": job_config.get("compute_device", "AUTO"),
                "samples": job_config.get("samples"),
                "resolution_x": job_config.get("resolution_x"),
                "resolution_y": job_config.get("resolution_y"),
                "resolution_percentage": job_config.get("resolution_percentage"),
                "file_format": job_config.get("file_format"),
                "denoise": job_config.get("denoise"),
                "scene_name": job_config.get("scene_name"),
                "camera_name": job_config.get("camera_name"),
                "transparent_bg": job_config.get("transparent_bg"),
            }
            for idx, chunk in enumerate(chunks)
        ]

        if gpu:
            worker = render_batch_worker.with_options(
                gpu=gpu,
                max_containers=max_containers,
                timeout=worker_timeout,
            )
        else:
            worker = render_batch_worker.with_options(
                cpu=cpu_cores,
                max_containers=max_containers,
                timeout=worker_timeout,
            )

        chunk_results = list(worker.map(chunk_payloads))
        render_volume.reload()

        all_rendered: list[dict[str, Any]] = []
        backends: set[str] = set()
        devices: set[str] = set()
        for cr in chunk_results:
            all_rendered.extend(cr.get("rendered_files", []))
            if cr.get("active_backend"):
                backends.add(str(cr["active_backend"]))
            for d in cr.get("active_devices", []):
                devices.add(str(d))
        all_rendered.sort(key=lambda item: int(item["frame"]))

        video_info = None
        if job_config.get("assemble_video") and len(all_rendered) > 1:
            video_info = _assemble_video_impl(
                job_id=job_id,
                fps=effective_fps,
                video_codec=str(job_config.get("video_codec", "h264")),
                video_crf=int(job_config.get("video_crf", 18)),
                output_filename=job_config.get("output_filename"),
            )

        manifest.update(
            {
                "status": "completed",
                "finished_at": _utc_now(),
                "updated_at": _utc_now(),
                "total_duration_seconds": round(time.monotonic() - t0, 3),
                "chunks_count": len(chunks),
                "active_backends": sorted(backends),
                "active_devices": sorted(devices),
                "rendered_frames": all_rendered,
                "rendered_count": len(all_rendered),
                "video": video_info,
            }
        )
        _atomic_write_json(manifest_path, manifest)
        _commit_with_retry(render_volume)
        return manifest
    except Exception as exc:
        error_manifest = {
            "job_id": job_id,
            "status": "failed",
            "blend_relpath": blend_relpath,
            "started_at": started_at,
            "finished_at": _utc_now(),
            "updated_at": _utc_now(),
            "total_duration_seconds": round(time.monotonic() - t0, 3),
            "error": str(exc),
        }
        try:
            _atomic_write_json(manifest_path, error_manifest)
            _commit_with_retry(render_volume)
        except Exception:
            pass
        raise
