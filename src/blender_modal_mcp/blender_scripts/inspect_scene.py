"""Inspect a .blend scene inside Blender and write metadata to JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import bpy


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Inspect Blender scene metadata")
    parser.add_argument("--result-json", required=True, help="Output JSON file path")
    parser.add_argument("--scene", default=None, help="Optional scene name to inspect")
    return parser.parse_args(argv)


def _collect_external_files() -> dict[str, Any]:
    packed_count = 0
    unpacked_items: list[dict[str, Any]] = []

    def _inspect_collection(collection: Any, kind: str, *, skip_generated_images: bool = False) -> None:
        nonlocal packed_count
        for item in collection:
            if skip_generated_images and getattr(item, "source", "") in {"GENERATED", "VIEWER"}:
                continue
            raw_path = getattr(item, "filepath", "") or ""
            is_packed = getattr(item, "packed_file", None) is not None
            if is_packed:
                packed_count += 1
                continue
            if not raw_path.strip():
                continue
            abs_path = bpy.path.abspath(raw_path)
            exists = Path(abs_path).exists() if abs_path else False
            unpacked_items.append(
                {
                    "type": kind,
                    "name": item.name,
                    "filepath": raw_path,
                    "abspath": abs_path,
                    "exists": exists,
                }
            )

    _inspect_collection(bpy.data.images, "image", skip_generated_images=True)
    _inspect_collection(bpy.data.libraries, "library")
    _inspect_collection(bpy.data.sounds, "sound")
    _inspect_collection(bpy.data.movieclips, "movieclip")
    _inspect_collection(bpy.data.fonts, "font")

    missing_count = sum(1 for item in unpacked_items if not item["exists"])
    return {
        "packed_count": packed_count,
        "unpacked_count": len(unpacked_items),
        "has_unpacked_external_files": len(unpacked_items) > 0,
        "missing_files_count": missing_count,
        "unpacked_files": unpacked_items,
    }


def main() -> None:
    args = _parse_args()

    if args.scene:
        if args.scene not in bpy.data.scenes:
            raise ValueError(f"Scene not found: '{args.scene}'. Available scenes: {list(bpy.data.scenes.keys())}")
        scene = bpy.data.scenes[args.scene]
    else:
        scene = bpy.context.scene

    render = scene.render
    fps = int(render.fps)
    fps_base = float(render.fps_base) if render.fps_base else 1.0
    effective_fps = round(fps / fps_base, 4)

    frame_start = int(scene.frame_start)
    frame_end = int(scene.frame_end)
    frame_step = max(1, int(scene.frame_step))
    total_frames = len(range(frame_start, frame_end + 1, frame_step))

    cycles = getattr(scene, "cycles", None)
    eevee = getattr(scene, "eevee", None)

    result: dict[str, Any] = {
        "blender_version": ".".join(map(str, bpy.app.version)),
        "file_version": ".".join(map(str, bpy.data.version)),
        "active_scene": scene.name,
        "scenes": [s.name for s in bpy.data.scenes],
        "active_camera": scene.camera.name if scene.camera else None,
        "cameras": [obj.name for obj in scene.objects if obj.type == "CAMERA"],
        "render": {
            "engine": render.engine,
            "resolution_x": int(render.resolution_x),
            "resolution_y": int(render.resolution_y),
            "resolution_percentage": int(render.resolution_percentage),
            "file_format": render.image_settings.file_format,
            "fps": fps,
            "fps_base": fps_base,
            "effective_fps": effective_fps,
            "film_transparent": bool(render.film_transparent),
        },
        "frames": {
            "frame_start": frame_start,
            "frame_end": frame_end,
            "frame_step": frame_step,
            "frame_current": int(scene.frame_current),
            "total_frames": total_frames,
        },
        "cycles": {
            "samples": int(cycles.samples) if cycles is not None else None,
            "device": str(cycles.device) if cycles is not None else None,
            "use_denoising": bool(cycles.use_denoising) if cycles is not None else None,
            "denoiser": str(cycles.denoiser) if cycles is not None else None,
        },
        "eevee": {
            "taa_render_samples": getattr(eevee, "taa_render_samples", None) if eevee is not None else None,
        },
        "counts": {
            "objects": len(scene.objects),
            "meshes": len(bpy.data.meshes),
            "lights": len(bpy.data.lights),
            "materials": len(bpy.data.materials),
            "images": len(bpy.data.images),
        },
        "external_files": _collect_external_files(),
    }

    out_path = Path(args.result_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
