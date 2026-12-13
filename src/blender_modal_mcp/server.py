from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from .client import BlenderModalClient
from .config import Settings

# Critical for stdio MCP transport: log strictly to stderr, never stdout.
logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

INSTRUCTIONS = """
FastMCP server for distributed Blender cloud rendering on Modal GPUs/CPUs with FFmpeg video assembly.

Recommended workflow:
1. check_environment — verify Modal authentication, deployed app, Volume, local Blender, and GPU catalog.
2. deploy_modal — build the Linux image (Blender 5.2 + FFmpeg) and deploy workers to your Modal account (if not already deployed).
3. inspect_blend — inspect scenes, cameras, frame range, render engine, samples, and detect unpacked external assets.
4. render_still (single frame) or render_animation (distributed parallel rendering + optional FFmpeg video assembly).
5. get_render_status — poll live frame-by-frame progress for background jobs.
6. download_result — stream rendered frames and/or MP4 video from Modal Volume to local disk.
7. assemble_video / cancel_render / list_jobs / cleanup_job for full lifecycle management.

Supported GPUs (overridable per call): L4 (default), T4, A10G, L40S, A100-40GB, A100-80GB, H100, H200, B200, RTX-PRO-6000, or CPU.
Supported engines: CYCLES (OptiX/CUDA/CPU), BLENDER_EEVEE (alias EEVEE), BLENDER_WORKBENCH.
""".strip()

mcp = FastMCP("blender-modal-mcp", instructions=INSTRUCTIONS)

_client: BlenderModalClient | None = None


def client() -> BlenderModalClient:
    """Lazy singleton for BlenderModalClient."""
    global _client
    if _client is None:
        _client = BlenderModalClient(Settings.from_env())
    return _client


@mcp.tool(
    title="Check Modal & Blender Environment",
    annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": True},
)
async def check_environment() -> dict[str, Any]:
    """Check Modal authentication, deployed app status, Volume, local Blender binary, and supported GPU catalog."""
    return await asyncio.to_thread(client().check_environment)


@mcp.tool(
    title="Deploy Blender App to Modal",
    annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
)
async def deploy_modal(
    blender_version: str | None = None,
    app_name: str | None = None,
) -> dict[str, Any]:
    """Run `modal deploy` to build the Blender + FFmpeg image and publish the cloud render workers on Modal."""
    return await asyncio.to_thread(
        client().deploy_modal_app,
        blender_version=blender_version,
        app_name=app_name,
    )


@mcp.tool(
    title="Inspect .blend Scene",
    annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False},
)
async def inspect_blend(
    blend_path: str,
    use_modal: bool = False,
    assets_dir: str | None = None,
    scene_name: str | None = None,
) -> dict[str, Any]:
    """Inspect resolution, render engine, frame range, cameras, and unpacked external files in a .blend scene."""
    return await asyncio.to_thread(
        client().inspect_blend,
        blend_path,
        use_modal=use_modal,
        assets_dir=assets_dir,
        scene_name=scene_name,
    )


@mcp.tool(
    title="Render Still Frame on Modal",
    annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
)
async def render_still(
    blend_path: str,
    frame: int | None = None,
    output_path: str | None = None,
    engine: str | None = None,
    gpu: str | None = None,
    compute_device: str = "AUTO",
    samples: int | None = None,
    resolution_x: int | None = None,
    resolution_y: int | None = None,
    resolution_percentage: int | None = None,
    file_format: str = "PNG",
    denoise: bool | None = None,
    scene_name: str | None = None,
    camera_name: str | None = None,
    transparent_bg: bool | None = None,
    assets_dir: str | None = None,
    auto_pack: bool = False,
    wait: bool = True,
    timeout_seconds: int = 1800,
) -> dict[str, Any]:
    """Render a single still frame on a Modal GPU/CPU and automatically download it when wait=True."""
    return await asyncio.to_thread(
        client().render_still,
        blend_path,
        frame=frame,
        output_path=output_path,
        engine=engine,
        gpu=gpu,
        compute_device=compute_device,
        samples=samples,
        resolution_x=resolution_x,
        resolution_y=resolution_y,
        resolution_percentage=resolution_percentage,
        file_format=file_format,
        denoise=denoise,
        scene_name=scene_name,
        camera_name=camera_name,
        transparent_bg=transparent_bg,
        assets_dir=assets_dir,
        auto_pack=auto_pack,
        wait=wait,
        timeout_seconds=timeout_seconds,
    )


@mcp.tool(
    title="Render Distributed Animation on Modal",
    annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
)
async def render_animation(
    blend_path: str,
    frames: list[int] | None = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
    frame_step: int = 1,
    output_dir: str | None = None,
    engine: str | None = None,
    gpu: str | None = None,
    compute_device: str = "AUTO",
    max_containers: int = 4,
    frames_per_worker: int | None = None,
    samples: int | None = None,
    resolution_x: int | None = None,
    resolution_y: int | None = None,
    resolution_percentage: int | None = None,
    file_format: str = "PNG",
    denoise: bool | None = None,
    assemble_video: bool = True,
    fps: float | None = None,
    video_codec: str = "h264",
    video_crf: int = 18,
    output_filename: str | None = None,
    scene_name: str | None = None,
    camera_name: str | None = None,
    transparent_bg: bool | None = None,
    assets_dir: str | None = None,
    auto_pack: bool = False,
    wait: bool = False,
    timeout_seconds: int = 3600,
) -> dict[str, Any]:
    """Distribute animation frames across parallel Modal containers and optionally assemble a video with FFmpeg."""
    return await asyncio.to_thread(
        client().render_animation,
        blend_path,
        frames=frames,
        frame_start=frame_start,
        frame_end=frame_end,
        frame_step=frame_step,
        output_dir=output_dir,
        engine=engine,
        gpu=gpu,
        compute_device=compute_device,
        max_containers=max_containers,
        frames_per_worker=frames_per_worker,
        samples=samples,
        resolution_x=resolution_x,
        resolution_y=resolution_y,
        resolution_percentage=resolution_percentage,
        file_format=file_format,
        denoise=denoise,
        assemble_video=assemble_video,
        fps=fps,
        video_codec=video_codec,
        video_crf=video_crf,
        output_filename=output_filename,
        scene_name=scene_name,
        camera_name=camera_name,
        transparent_bg=transparent_bg,
        assets_dir=assets_dir,
        auto_pack=auto_pack,
        wait=wait,
        timeout_seconds=timeout_seconds,
    )


@mcp.tool(
    title="Get Render Job Status",
    annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": True},
)
async def get_render_status(job_id: str) -> dict[str, Any]:
    """Check current job status, live frame completion progress, and Modal dashboard URL."""
    return await asyncio.to_thread(client().get_render_status, job_id)


@mcp.tool(
    title="Download Render Result",
    annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
)
async def download_result(
    job_id: str,
    output_dir: str | None = None,
    include_frames: bool = True,
    include_video: bool = True,
    only_video: bool = False,
) -> dict[str, Any]:
    """Download rendered frames and/or assembled video from the Modal Volume to local disk."""
    return await asyncio.to_thread(
        client().download_result,
        job_id,
        output_dir=output_dir,
        include_frames=include_frames,
        include_video=include_video,
        only_video=only_video,
    )


@mcp.tool(
    title="Assemble Video from Rendered Frames",
    annotations={"readOnlyHint": False, "destructiveHint": False, "openWorldHint": True},
)
async def assemble_video(
    job_id: str,
    fps: float = 24.0,
    video_codec: str = "h264",
    video_crf: int = 18,
    output_filename: str | None = None,
    download_to: str | None = None,
) -> dict[str, Any]:
    """Re-encode already rendered frames on Modal into an MP4/WebM/MOV video using FFmpeg."""
    return await asyncio.to_thread(
        client().assemble_video,
        job_id,
        fps=fps,
        video_codec=video_codec,
        video_crf=video_crf,
        output_filename=output_filename,
        download_to=download_to,
    )


@mcp.tool(
    title="Cancel Running Render Job",
    annotations={"readOnlyHint": False, "destructiveHint": True, "openWorldHint": True},
)
async def cancel_render(job_id: str, terminate_containers: bool = True) -> dict[str, Any]:
    """Cancel the root Modal call and all child worker calls to immediately stop running GPU containers."""
    return await asyncio.to_thread(
        client().cancel_render,
        job_id,
        terminate_containers=terminate_containers,
    )


@mcp.tool(
    title="List Render Jobs",
    annotations={"readOnlyHint": True, "destructiveHint": False, "openWorldHint": True},
)
async def list_jobs(limit: int = 20, include_remote_volume: bool = False) -> dict[str, Any]:
    """List recent render jobs from the local job registry and optionally list folders on the Modal Volume."""
    return await asyncio.to_thread(
        client().list_jobs,
        limit=limit,
        include_remote_volume=include_remote_volume,
    )


@mcp.tool(
    title="Clean Up Modal Job Files",
    annotations={"readOnlyHint": False, "destructiveHint": True, "openWorldHint": True},
)
async def cleanup_job(
    job_id: str,
    delete_remote: bool = True,
    delete_local_record: bool = False,
) -> dict[str, Any]:
    """Delete a job's remote files from the Modal Volume (never deletes locally downloaded renders)."""
    return await asyncio.to_thread(
        client().cleanup_job,
        job_id,
        delete_remote=delete_remote,
        delete_local_record=delete_local_record,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MCP server for distributed Blender cloud rendering on Modal")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for streamable-http transport")
    parser.add_argument("--port", type=int, default=8000, help="Port for streamable-http transport")
    args = parser.parse_args(argv)

    if args.transport == "streamable-http":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
