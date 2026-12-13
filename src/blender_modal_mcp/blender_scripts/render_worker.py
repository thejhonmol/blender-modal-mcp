"""Render worker script executed inside headless Blender."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import bpy

ENGINE_ALIASES: dict[str, str] = {
    "CYCLES": "CYCLES",
    "EEVEE": "BLENDER_EEVEE",
    "BLENDER_EEVEE": "BLENDER_EEVEE",
    "BLENDER_EEVEE_NEXT": "BLENDER_EEVEE",
    "WORKBENCH": "BLENDER_WORKBENCH",
    "BLENDER_WORKBENCH": "BLENDER_WORKBENCH",
}


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Blender Modal Render Worker")
    parser.add_argument("--config-json", required=True, help="Input job config JSON path")
    parser.add_argument("--result-json", required=True, help="Output result JSON path")
    return parser.parse_args(argv)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _normalize_engine(engine: str | None) -> str | None:
    if not engine:
        return None
    key = engine.strip().upper()
    if key not in ENGINE_ALIASES:
        raise ValueError(f"Unsupported render engine: '{engine}'")
    return ENGINE_ALIASES[key]


def _configure_cycles_devices(scene: bpy.types.Scene, compute_device: str, has_gpu: bool) -> tuple[str, list[str]]:
    cycles_addon = bpy.context.preferences.addons.get("cycles")
    if cycles_addon is None:
        scene.cycles.device = "CPU"
        return "CPU", ["CPU"]

    cycles_prefs = cycles_addon.preferences
    requested = (compute_device or "AUTO").strip().upper()

    if has_gpu and requested != "CPU":
        candidates = ["OPTIX", "CUDA"] if requested == "AUTO" else [requested]
        for candidate in candidates:
            try:
                cycles_prefs.compute_device_type = candidate
                cycles_prefs.refresh_devices()
                matching = [d for d in cycles_prefs.devices if d.type == candidate]
                if matching:
                    for dev in cycles_prefs.devices:
                        dev.use = dev.type == candidate
                    scene.cycles.device = "GPU"
                    return candidate, [dev.name for dev in cycles_prefs.devices if dev.use]
            except Exception:
                continue

        # Fall back to CPU if the GPU did not expose compatible compute devices
        cycles_prefs.compute_device_type = "NONE"
        scene.cycles.device = "CPU"
        return "CPU_FALLBACK", ["CPU"]

    cycles_prefs.compute_device_type = "NONE"
    scene.cycles.device = "CPU"
    return "CPU", ["CPU"]


def main() -> None:
    args = _parse_args()
    cfg = json.loads(Path(args.config_json).read_text(encoding="utf-8"))

    frames: list[int] = [int(f) for f in cfg["frames"]]
    if not frames:
        raise ValueError("Frame list to render is empty.")

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = Path(cfg["progress_path"]) if cfg.get("progress_path") else None

    scene_name = cfg.get("scene_name")
    if scene_name:
        if scene_name not in bpy.data.scenes:
            raise ValueError(f"Scene '{scene_name}' not found in the .blend file.")
        scene = bpy.data.scenes[scene_name]
        if bpy.context.window is not None:
            bpy.context.window.scene = scene
    else:
        scene = bpy.context.scene

    camera_name = cfg.get("camera_name")
    if camera_name:
        cam_obj = scene.objects.get(camera_name) or bpy.data.objects.get(camera_name)
        if cam_obj is None or cam_obj.type != "CAMERA":
            raise ValueError(f"Camera '{camera_name}' was not found or is not a CAMERA object.")
        scene.camera = cam_obj

    if scene.camera is None:
        raise ValueError("Scene has no active camera (scene.camera is None).")

    engine = _normalize_engine(cfg.get("engine"))
    if engine:
        scene.render.engine = engine

    if cfg.get("resolution_x") is not None:
        scene.render.resolution_x = int(cfg["resolution_x"])
    if cfg.get("resolution_y") is not None:
        scene.render.resolution_y = int(cfg["resolution_y"])
    if cfg.get("resolution_percentage") is not None:
        scene.render.resolution_percentage = int(cfg["resolution_percentage"])
    if cfg.get("transparent_bg") is not None:
        scene.render.film_transparent = bool(cfg["transparent_bg"])
    img_settings = scene.render.image_settings
    requested_fmt = str(cfg["file_format"]).upper() if cfg.get("file_format") else None
    if requested_fmt:
        if hasattr(img_settings, "media_type"):
            if requested_fmt == "OPEN_EXR_MULTILAYER":
                img_settings.media_type = "MULTI_LAYER_IMAGE"
            elif requested_fmt == "FFMPEG":
                img_settings.media_type = "VIDEO"
            else:
                img_settings.media_type = "IMAGE"
        img_settings.file_format = requested_fmt
    elif getattr(img_settings, "media_type", None) == "VIDEO" or img_settings.file_format == "FFMPEG":
        if hasattr(img_settings, "media_type"):
            img_settings.media_type = "IMAGE"
        img_settings.file_format = "PNG"

    active_engine = scene.render.engine
    active_backend = "RASTERIZER"
    active_devices: list[str] = []

    if active_engine == "CYCLES":
        if cfg.get("samples") is not None:
            scene.cycles.samples = int(cfg["samples"])
        active_backend, active_devices = _configure_cycles_devices(
            scene,
            compute_device=str(cfg.get("compute_device", "AUTO")),
            has_gpu=bool(cfg.get("has_gpu", False)),
        )
        if cfg.get("denoise") is not None:
            scene.cycles.use_denoising = bool(cfg["denoise"])
        # Avoid Cycles error when a .blend uses OPTIX denoiser on CUDA/CPU
        if scene.cycles.use_denoising and active_backend != "OPTIX":
            if getattr(scene.cycles, "denoiser", "") == "OPTIX":
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
    elif active_engine == "BLENDER_EEVEE":
        if cfg.get("samples") is not None and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = int(cfg["samples"])
        active_backend = "EEVEE_GPU" if cfg.get("has_gpu") else "EEVEE_CPU"
    elif active_engine == "BLENDER_WORKBENCH":
        active_backend = "WORKBENCH"

    rendered_files: list[dict[str, Any]] = []
    job_t0 = time.monotonic()

    for idx, frame_num in enumerate(frames, start=1):
        t0 = time.monotonic()
        scene.frame_set(frame_num)
        scene.render.use_file_extension = True
        stem = f"frame_{frame_num:06d}"
        scene.render.filepath = str(output_dir / stem)
        bpy.ops.render.render(write_still=True, scene=scene.name)

        matches = sorted(
            (p for p in output_dir.glob(f"{stem}.*") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not matches:
            raise RuntimeError(
                f"Blender finished frame {frame_num}, but no '{stem}.*' output file was found in {output_dir}"
            )

        out_file = matches[0]
        duration = round(time.monotonic() - t0, 3)
        rendered_files.append(
            {
                "frame": frame_num,
                "file": out_file.name,
                "path": str(out_file),
                "size_bytes": out_file.stat().st_size,
                "duration_seconds": duration,
            }
        )

        if progress_path is not None:
            _atomic_write_json(
                progress_path,
                {
                    "completed_frames": idx,
                    "total_chunk_frames": len(frames),
                    "last_frame": frame_num,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )

    fps_base = float(scene.render.fps_base) if scene.render.fps_base else 1.0
    result = {
        "rendered_files": rendered_files,
        "active_engine": active_engine,
        "active_backend": active_backend,
        "active_devices": active_devices,
        "resolution": {
            "x": int(scene.render.resolution_x),
            "y": int(scene.render.resolution_y),
            "percentage": int(scene.render.resolution_percentage),
        },
        "fps": round(float(scene.render.fps) / fps_base, 4),
        "blender_version": ".".join(map(str, bpy.app.version)),
        "total_duration_seconds": round(time.monotonic() - job_t0, 3),
    }

    _atomic_write_json(Path(args.result_json), result)


if __name__ == "__main__":
    main()
