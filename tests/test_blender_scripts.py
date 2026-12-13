from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from blender_modal_mcp import modal_app
from blender_modal_mcp.config import Settings


def test_partition_frames() -> None:
    frames = list(range(1, 11))
    assert modal_app.partition_frames(frames, max_containers=4) == [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8],
        [9, 10],
    ]
    assert modal_app.partition_frames(frames, max_containers=20) == [[i] for i in frames]
    assert modal_app.partition_frames(frames, max_containers=4, frames_per_worker=3) == [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [10],
    ]
    assert modal_app.partition_frames(list(range(1, 25)), max_containers=4) == [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [10, 11, 12],
        [13, 14, 15],
        [16, 17, 18],
        [19, 20, 21],
        [22, 23, 24],
    ]
    assert modal_app.partition_frames([], max_containers=4) == []


def test_build_ffmpeg_command(tmp_path: Path) -> None:
    concat = tmp_path / "concat.txt"
    out = tmp_path / "out.mp4"
    cmd_h264 = modal_app.build_ffmpeg_command(concat, out, fps=24.0, video_codec="h264", video_crf=18)
    assert "libx264" in cmd_h264
    assert "scale=trunc(iw/2)*2:trunc(ih/2)*2" in cmd_h264
    assert "-movflags" in cmd_h264

    cmd_prores = modal_app.build_ffmpeg_command(concat, tmp_path / "out.mov", fps=30.0, video_codec="prores", video_crf=18)
    assert "prores_ks" in cmd_prores


def test_real_blender_inspect_and_render_worker(tmp_path: Path) -> None:
    settings = Settings.from_env()
    blender = settings.local_blender_path
    if blender is None or not blender.is_file():
        pytest.skip("Local Blender binary not found on this machine.")

    blend_path = tmp_path / "mini_scene.blend"
    create_expr = (
        "import bpy, sys; "
        "out = sys.argv[sys.argv.index('--') + 1]; "
        "s = bpy.context.scene; "
        "s.frame_start = 1; s.frame_end = 2; s.frame_current = 1; "
        "s.render.resolution_x = 64; s.render.resolution_y = 64; s.render.resolution_percentage = 100; "
        "s.render.engine = 'CYCLES'; s.cycles.samples = 4; s.cycles.use_denoising = True; "
        "s.cycles.denoiser = 'OPTIX'; "
        "img = s.render.image_settings; "
        "setattr(img, 'media_type', 'VIDEO') if hasattr(img, 'media_type') else None; "
        "img.file_format = 'FFMPEG'; "
        "bpy.ops.wm.save_as_mainfile(filepath=out)"
    )
    create_proc = subprocess.run(
        [str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "--python-expr", create_expr, "--", str(blend_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert create_proc.returncode == 0, f"{create_proc.stdout}\n{create_proc.stderr}"
    assert blend_path.is_file()

    scripts_dir = Path(__file__).resolve().parents[1] / "src" / "blender_modal_mcp" / "blender_scripts"
    inspect_json = tmp_path / "inspect.json"
    inspect_proc = subprocess.run(
        [
            str(blender),
            "-b",
            str(blend_path),
            "--python-exit-code",
            "1",
            "-P",
            str(scripts_dir / "inspect_scene.py"),
            "--",
            "--result-json",
            str(inspect_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert inspect_proc.returncode == 0, f"{inspect_proc.stdout}\n{inspect_proc.stderr}"
    inspect_data = json.loads(inspect_json.read_text(encoding="utf-8"))
    assert inspect_data["frames"]["frame_start"] == 1
    assert inspect_data["frames"]["frame_end"] == 2
    assert inspect_data["frames"]["total_frames"] == 2
    assert inspect_data["active_camera"] is not None
    assert inspect_data["render"]["engine"] == "CYCLES"
    assert inspect_data["external_files"]["has_unpacked_external_files"] is False

    frames_dir = tmp_path / "frames"
    progress_json = tmp_path / "progress.json"
    cfg_json = tmp_path / "worker_cfg.json"
    res_json = tmp_path / "worker_res.json"
    cfg_json.write_text(
        json.dumps(
            {
                "frames": [1],
                "output_dir": str(frames_dir),
                "progress_path": str(progress_json),
                "engine": "CYCLES",
                "compute_device": "CPU",
                "has_gpu": False,
                "samples": 4,
                "file_format": "PNG",
            }
        ),
        encoding="utf-8",
    )
    render_proc = subprocess.run(
        [
            str(blender),
            "-b",
            str(blend_path),
            "--python-exit-code",
            "1",
            "-P",
            str(scripts_dir / "render_worker.py"),
            "--",
            "--config-json",
            str(cfg_json),
            "--result-json",
            str(res_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert render_proc.returncode == 0, f"{render_proc.stdout}\n{render_proc.stderr}"
    res_data = json.loads(res_json.read_text(encoding="utf-8"))
    assert res_data["active_backend"] == "CPU"
    assert len(res_data["rendered_files"]) == 1
    out_png = Path(res_data["rendered_files"][0]["path"])
    assert out_png.is_file()
    assert out_png.stat().st_size > 100
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert progress_json.is_file()
    assert json.loads(progress_json.read_text(encoding="utf-8"))["completed_frames"] == 1
