from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from .config import (
    SUPPORTED_GPUS,
    Settings,
    normalize_codec,
    normalize_engine,
    normalize_format,
    normalize_gpu,
)
from .jobs import JobStore, generate_job_id


class BlenderModalClient:
    """Orchestration client connecting FastMCP, local Blender, and Modal."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.jobs = JobStore(self.settings.state_dir)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _import_modal() -> tuple[Any, Any]:
        try:
            import modal
            import modal.exception as modal_exc
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize the Modal SDK. Verify that 'modal' is installed and "
                f"your Modal token/configuration is valid (`modal token new`). Details: {exc}"
            ) from exc
        return modal, modal_exc

    @staticmethod
    def _subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["TERM"] = "dumb"
        if extra:
            env.update(extra)
        return env

    def _get_volume(self, *, create_if_missing: bool = True) -> Any:
        modal, _ = self._import_modal()
        return modal.Volume.from_name(
            self.settings.volume_name,
            create_if_missing=create_if_missing,
        )

    def _get_function(self, fn_name: str) -> Any:
        modal, _ = self._import_modal()
        return modal.Function.from_name(self.settings.app_name, fn_name)

    @staticmethod
    def _validate_blend_path(blend_path: str) -> Path:
        path = Path(blend_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f".blend file not found: '{blend_path}'")
        if path.suffix.lower() != ".blend":
            raise ValueError(f"File must have a .blend extension: '{blend_path}'")
        return path.resolve()

    @staticmethod
    def _build_frame_list(
        frames: list[int] | None,
        frame_start: int | None,
        frame_end: int | None,
        frame_step: int = 1,
    ) -> list[int] | None:
        if frames is not None:
            parsed = [int(f) for f in frames]
            if not parsed:
                raise ValueError("'frames' list cannot be empty.")
            return parsed
        if frame_start is not None or frame_end is not None:
            if frame_start is None or frame_end is None:
                raise ValueError("Both 'frame_start' and 'frame_end' must be provided together.")
            step = max(1, int(frame_step))
            start, end = int(frame_start), int(frame_end)
            if end < start:
                raise ValueError(f"frame_end ({end}) cannot be less than frame_start ({start}).")
            return list(range(start, end + 1, step))
        return None

    def _read_volume_json(self, volume: Any, remote_path: str) -> dict[str, Any] | None:
        try:
            chunks = list(volume.read_file(remote_path))
            if not chunks:
                return None
            return json.loads(b"".join(chunks).decode("utf-8"))
        except Exception:
            return None

    def _pack_blend_temp(self, blend_path: Path, tmp_dir: Path) -> Path:
        local_blender = self.settings.local_blender_path
        if local_blender is None or not local_blender.is_file():
            return blend_path

        packed_path = tmp_dir / blend_path.name
        expr = (
            "import bpy, sys; "
            "out = sys.argv[sys.argv.index('--') + 1]; "
            "bpy.ops.file.pack_all(); "
            "bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)"
        )
        cmd = [
            str(local_blender),
            "-b",
            str(blend_path),
            "--python-exit-code",
            "1",
            "--python-expr",
            expr,
            "--",
            str(packed_path),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=self._subprocess_env(),
            check=False,
        )
        if proc.returncode != 0 or not packed_path.is_file():
            raise RuntimeError(
                f"auto_pack failed with local Blender (exit code {proc.returncode}):\n"
                f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
            )
        return packed_path

    def _prepare_and_upload_blend(
        self,
        job_id: str,
        blend_path: Path,
        *,
        assets_dir: str | None = None,
        auto_pack: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        volume = self._get_volume(create_if_missing=True)
        remote_input_root = f"jobs/{job_id}/input"

        with tempfile.TemporaryDirectory(prefix="blender_modal_upload_") as tmp:
            tmp_dir = Path(tmp)
            source_blend = self._pack_blend_temp(blend_path, tmp_dir) if auto_pack else blend_path
            upload_details: dict[str, Any] = {
                "local_blend_path": str(blend_path),
                "auto_packed": bool(auto_pack and source_blend != blend_path),
                "assets_dir": None,
                "volume_input_root": remote_input_root,
            }

            with volume.batch_upload(force=True) as batch:
                if assets_dir:
                    assets_path = Path(assets_dir).expanduser().resolve()
                    if not assets_path.is_dir():
                        raise FileNotFoundError(f"Assets directory does not exist: '{assets_dir}'")
                    upload_details["assets_dir"] = str(assets_path)

                    try:
                        rel_to_assets = blend_path.relative_to(assets_path)
                    except ValueError:
                        rel_to_assets = None

                    if rel_to_assets is not None:
                        batch.put_directory(assets_path, remote_input_root, recursive=True)
                        blend_relpath = PurePosixPath(*rel_to_assets.parts).as_posix()
                        if source_blend != blend_path:
                            batch.put_file(source_blend, f"{remote_input_root}/{blend_relpath}")
                    else:
                        batch.put_directory(
                            assets_path,
                            f"{remote_input_root}/{assets_path.name}",
                            recursive=True,
                        )
                        blend_relpath = blend_path.name
                        batch.put_file(source_blend, f"{remote_input_root}/{blend_relpath}")
                else:
                    blend_relpath = blend_path.name
                    batch.put_file(source_blend, f"{remote_input_root}/{blend_relpath}")

        return blend_relpath, upload_details

    @staticmethod
    def _safe_dashboard_url(fc: Any) -> str | None:
        try:
            return str(fc.get_dashboard_url())
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Public methods (called by MCP tools)
    # ------------------------------------------------------------------

    def check_environment(self) -> dict[str, Any]:
        modal_sdk_version: str | None = None
        try:
            modal_sdk_version = importlib.metadata.version("modal")
        except Exception:
            modal_sdk_version = None

        modal_profile: str | None = None
        authenticated = False
        auth_error: str | None = None
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "modal", "profile", "current"],
                capture_output=True,
                text=True,
                env=self._subprocess_env(),
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                modal_profile = proc.stdout.strip().splitlines()[-1].strip()
                authenticated = True
            else:
                auth_error = (proc.stderr or proc.stdout).strip() or f"Exit code {proc.returncode}"
        except Exception as exc:
            auth_error = str(exc)

        app_deployed = False
        volume_exists = False
        deploy_error: str | None = None
        if authenticated:
            try:
                fn = self._get_function("run_render_job")
                fn.hydrate()
                app_deployed = True
            except Exception as exc:
                deploy_error = str(exc)

            try:
                vol = self._get_volume(create_if_missing=False)
                vol.hydrate()
                volume_exists = True
            except Exception:
                volume_exists = False

        local_blender = self.settings.local_blender_path
        local_blender_version: str | None = None
        if local_blender and local_blender.is_file():
            try:
                proc = subprocess.run(
                    [str(local_blender), "--version"],
                    capture_output=True,
                    text=True,
                    env=self._subprocess_env(),
                    timeout=10,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    local_blender_version = proc.stdout.strip().splitlines()[0].strip()
            except Exception:
                local_blender_version = None

        return {
            "modal_sdk_version": modal_sdk_version,
            "modal_authenticated": authenticated,
            "modal_profile": modal_profile,
            "auth_error": auth_error,
            "app_name": self.settings.app_name,
            "app_deployed": app_deployed,
            "deploy_check_error": deploy_error,
            "volume_name": self.settings.volume_name,
            "volume_exists": volume_exists,
            "default_gpu": self.settings.default_gpu,
            "target_blender_version": self.settings.blender_version,
            "local_blender_path": str(local_blender) if local_blender else None,
            "local_blender_version": local_blender_version,
            "state_dir": str(self.settings.state_dir),
            "modal_app_path": str(self.settings.modal_app_path),
            "supported_gpus": SUPPORTED_GPUS,
        }

    def deploy_modal_app(
        self,
        *,
        blender_version: str | None = None,
        app_name: str | None = None,
    ) -> dict[str, Any]:
        target_version = (blender_version or self.settings.blender_version).strip()
        target_app = (app_name or self.settings.app_name).strip()
        env = self._subprocess_env(
            {
                "BLENDER_MODAL_VERSION": target_version,
                "BLENDER_MODAL_APP_NAME": target_app,
                "BLENDER_MODAL_VOLUME_NAME": self.settings.volume_name,
            }
        )
        cmd = [sys.executable, "-m", "modal", "deploy", str(self.settings.modal_app_path)]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        output = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
        return {
            "deployed": proc.returncode == 0,
            "returncode": proc.returncode,
            "app_name": target_app,
            "volume_name": self.settings.volume_name,
            "blender_version": target_version,
            "output": output[-4000:],
        }

    def inspect_blend(
        self,
        blend_path: str,
        *,
        use_modal: bool = False,
        assets_dir: str | None = None,
        scene_name: str | None = None,
    ) -> dict[str, Any]:
        resolved_blend = self._validate_blend_path(blend_path)
        local_blender = self.settings.local_blender_path

        if not use_modal and local_blender is not None and local_blender.is_file():
            script_path = Path(__file__).resolve().parent / "blender_scripts" / "inspect_scene.py"
            with tempfile.TemporaryDirectory(prefix="blender_inspect_") as tmp:
                result_json = Path(tmp) / "inspect.json"
                cmd = [
                    str(local_blender),
                    "-b",
                    str(resolved_blend),
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(script_path),
                    "--",
                    "--result-json",
                    str(result_json),
                ]
                if scene_name:
                    cmd.extend(["--scene", scene_name])
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    env=self._subprocess_env(),
                    check=False,
                )
                if proc.returncode != 0 or not result_json.is_file():
                    raise RuntimeError(
                        f"Failed to inspect '{resolved_blend}' locally (exit code {proc.returncode}):\n"
                        f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
                    )
                data = json.loads(result_json.read_text(encoding="utf-8"))
                data["inspected_on"] = "local"
                data["blend_path"] = str(resolved_blend)
                return data

        temp_job_id = generate_job_id("inspect")
        volume = self._get_volume(create_if_missing=True)
        blend_relpath, _ = self._prepare_and_upload_blend(
            temp_job_id,
            resolved_blend,
            assets_dir=assets_dir,
            auto_pack=False,
        )
        try:
            inspect_fn = self._get_function("inspect_blend_worker")
            data = inspect_fn.remote(temp_job_id, blend_relpath, scene_name=scene_name)
            data["inspected_on"] = "modal"
            data["blend_path"] = str(resolved_blend)
            return data
        finally:
            try:
                volume.remove_file(f"jobs/{temp_job_id}", recursive=True)
            except Exception:
                pass

    def render_still(
        self,
        blend_path: str,
        *,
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
        resolved_blend = self._validate_blend_path(blend_path)
        norm_engine = normalize_engine(engine)
        norm_gpu = normalize_gpu(gpu, self.settings.default_gpu)
        norm_format = normalize_format(file_format)

        target_frame = int(frame) if frame is not None else None
        if target_frame is None and self.settings.local_blender_path and self.settings.local_blender_path.is_file():
            try:
                info = self.inspect_blend(str(resolved_blend), use_modal=False, scene_name=scene_name)
                target_frame = int(info["frames"]["frame_current"])
            except Exception:
                target_frame = 1
        elif target_frame is None:
            target_frame = 1

        job_id = generate_job_id("still")
        blend_relpath, upload_details = self._prepare_and_upload_blend(
            job_id,
            resolved_blend,
            assets_dir=assets_dir,
            auto_pack=auto_pack,
        )

        job_config: dict[str, Any] = {
            "job_id": job_id,
            "blend_relpath": blend_relpath,
            "frames": [target_frame],
            "engine": norm_engine,
            "gpu": norm_gpu,
            "compute_device": compute_device.strip().upper(),
            "samples": samples,
            "resolution_x": resolution_x,
            "resolution_y": resolution_y,
            "resolution_percentage": resolution_percentage,
            "file_format": norm_format,
            "denoise": denoise,
            "scene_name": scene_name,
            "camera_name": camera_name,
            "transparent_bg": transparent_bg,
            "max_containers": 1,
            "worker_timeout": max(120, int(timeout_seconds)),
            "assemble_video": False,
        }

        run_fn = self._get_function("run_render_job")
        fc = run_fn.spawn(job_config)
        modal_call_id = str(fc.object_id)
        dashboard_url = self._safe_dashboard_url(fc)

        self.jobs.create_job(
            {
                "job_id": job_id,
                "kind": "still",
                "status": "running",
                "modal_call_id": modal_call_id,
                "dashboard_url": dashboard_url,
                "blend_path": str(resolved_blend),
                "blend_relpath": blend_relpath,
                "gpu": norm_gpu or "CPU",
                "engine": norm_engine,
                "frames": [target_frame],
                "total_frames": 1,
                "upload": upload_details,
            }
        )

        if not wait:
            return {
                "job_id": job_id,
                "status": "running",
                "modal_call_id": modal_call_id,
                "dashboard_url": dashboard_url,
                "frame": target_frame,
                "gpu": norm_gpu or "CPU",
                "message": "Render job submitted to Modal in the background. Use get_render_status and download_result.",
            }

        manifest = fc.get(timeout=timeout_seconds)
        rendered_frames = manifest.get("rendered_frames", [])
        if output_path:
            target_out = Path(output_path).expanduser().resolve()
            download_dir = target_out.parent
            dl = self.download_result(job_id, output_dir=str(download_dir), include_frames=True, include_video=False)
            downloaded_files = dl.get("files", [])
            final_file = str(target_out)
            if downloaded_files:
                src = Path(downloaded_files[0]["local_path"])
                if src != target_out:
                    target_out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(target_out))
        else:
            dl = self.download_result(
                job_id,
                output_dir=str(resolved_blend.parent),
                include_frames=True,
                include_video=False,
            )
            downloaded_files = dl.get("files", [])
            final_file = None
            if downloaded_files:
                src = Path(downloaded_files[0]["local_path"])
                nice_name = resolved_blend.parent / f"{resolved_blend.stem}_frame_{target_frame:06d}{src.suffix}"
                if src != nice_name:
                    shutil.move(str(src), str(nice_name))
                final_file = str(nice_name)

        self.jobs.update_job(
            job_id,
            status="completed",
            manifest=manifest,
            downloaded_file=final_file,
        )
        return {
            "job_id": job_id,
            "status": "completed",
            "modal_call_id": modal_call_id,
            "dashboard_url": dashboard_url,
            "frame": target_frame,
            "gpu": norm_gpu or "CPU",
            "active_backends": manifest.get("active_backends"),
            "active_devices": manifest.get("active_devices"),
            "total_duration_seconds": manifest.get("total_duration_seconds"),
            "downloaded_file": final_file,
            "rendered_frames": rendered_frames,
        }

    def render_animation(
        self,
        blend_path: str,
        *,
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
        resolved_blend = self._validate_blend_path(blend_path)
        norm_engine = normalize_engine(engine)
        norm_gpu = normalize_gpu(gpu, self.settings.default_gpu)
        norm_format = normalize_format(file_format)
        norm_codec = normalize_codec(video_codec)
        explicit_frames = self._build_frame_list(frames, frame_start, frame_end, frame_step)

        job_id = generate_job_id("anim")
        blend_relpath, upload_details = self._prepare_and_upload_blend(
            job_id,
            resolved_blend,
            assets_dir=assets_dir,
            auto_pack=auto_pack,
        )

        job_config: dict[str, Any] = {
            "job_id": job_id,
            "blend_relpath": blend_relpath,
            "frames": explicit_frames,
            "engine": norm_engine,
            "gpu": norm_gpu,
            "compute_device": compute_device.strip().upper(),
            "max_containers": max(1, int(max_containers)),
            "frames_per_worker": frames_per_worker,
            "worker_timeout": max(120, int(timeout_seconds)),
            "samples": samples,
            "resolution_x": resolution_x,
            "resolution_y": resolution_y,
            "resolution_percentage": resolution_percentage,
            "file_format": norm_format,
            "denoise": denoise,
            "assemble_video": bool(assemble_video),
            "fps": fps,
            "video_codec": norm_codec,
            "video_crf": int(video_crf),
            "output_filename": output_filename,
            "scene_name": scene_name,
            "camera_name": camera_name,
            "transparent_bg": transparent_bg,
        }

        run_fn = self._get_function("run_render_job")
        fc = run_fn.spawn(job_config)
        modal_call_id = str(fc.object_id)
        dashboard_url = self._safe_dashboard_url(fc)

        target_out_dir = str(Path(output_dir).expanduser().resolve()) if output_dir else str(
            resolved_blend.parent / f"{resolved_blend.stem}_{job_id}"
        )

        self.jobs.create_job(
            {
                "job_id": job_id,
                "kind": "animation",
                "status": "running",
                "modal_call_id": modal_call_id,
                "dashboard_url": dashboard_url,
                "blend_path": str(resolved_blend),
                "blend_relpath": blend_relpath,
                "gpu": norm_gpu or "CPU",
                "engine": norm_engine,
                "frames": explicit_frames,
                "total_frames": len(explicit_frames) if explicit_frames else None,
                "max_containers": max(1, int(max_containers)),
                "assemble_video": bool(assemble_video),
                "video_codec": norm_codec,
                "default_output_dir": target_out_dir,
                "upload": upload_details,
            }
        )

        if not wait:
            return {
                "job_id": job_id,
                "status": "running",
                "modal_call_id": modal_call_id,
                "dashboard_url": dashboard_url,
                "gpu": norm_gpu or "CPU",
                "max_containers": max(1, int(max_containers)),
                "total_frames": len(explicit_frames) if explicit_frames else "auto (from .blend)",
                "default_output_dir": target_out_dir,
                "next_steps": [
                    f"Check progress: get_render_status(job_id='{job_id}')",
                    f"Download results: download_result(job_id='{job_id}', output_dir='{target_out_dir}')",
                ],
            }

        manifest = fc.get(timeout=timeout_seconds)
        dl = self.download_result(job_id, output_dir=target_out_dir, include_frames=True, include_video=True)
        self.jobs.update_job(
            job_id,
            status="completed",
            manifest=manifest,
            local_output_dir=target_out_dir,
        )
        return {
            "job_id": job_id,
            "status": "completed",
            "modal_call_id": modal_call_id,
            "dashboard_url": dashboard_url,
            "gpu": norm_gpu or "CPU",
            "active_backends": manifest.get("active_backends"),
            "active_devices": manifest.get("active_devices"),
            "rendered_count": manifest.get("rendered_count"),
            "total_duration_seconds": manifest.get("total_duration_seconds"),
            "video": manifest.get("video"),
            "downloaded": dl,
        }

    def _collect_live_progress(self, volume: Any, job_id: str, total_frames: int | None) -> dict[str, Any]:
        completed = 0
        chunks: list[dict[str, Any]] = []
        try:
            entries = volume.listdir(f"jobs/{job_id}/progress")
            for entry in entries:
                if str(entry.path).endswith(".json"):
                    data = self._read_volume_json(volume, entry.path)
                    if data:
                        completed += int(data.get("completed_frames", 0))
                        chunks.append(data)
        except Exception:
            pass

        pct = None
        if total_frames and total_frames > 0:
            pct = round(min(100.0, (completed / total_frames) * 100.0), 1)
        return {
            "completed_frames": completed,
            "total_frames": total_frames,
            "progress_percent": pct,
            "active_chunks": len(chunks),
        }

    def get_render_status(self, job_id: str) -> dict[str, Any]:
        modal, modal_exc = self._import_modal()
        volume = self._get_volume(create_if_missing=False)
        record = self.jobs.get_job(job_id)
        remote_manifest = self._read_volume_json(volume, f"jobs/{job_id}/manifest.json")

        if record is None and remote_manifest is None:
            raise FileNotFoundError(f"Job '{job_id}' was not found locally or on the Modal Volume.")

        total_frames = (
            (remote_manifest or {}).get("total_frames")
            or (record or {}).get("total_frames")
        )
        current_status = (record or {}).get("status")
        modal_call_id = (record or {}).get("modal_call_id")

        if current_status in {"completed", "failed", "cancelled"}:
            return {
                "job_id": job_id,
                "status": current_status,
                "record": record,
                "manifest": remote_manifest or (record or {}).get("manifest"),
            }

        if modal_call_id:
            fc = modal.FunctionCall.from_id(modal_call_id)
            try:
                manifest = fc.get(timeout=0)
                if record is not None:
                    self.jobs.update_job(job_id, status="completed", manifest=manifest)
                return {
                    "job_id": job_id,
                    "status": "completed",
                    "modal_call_id": modal_call_id,
                    "dashboard_url": (record or {}).get("dashboard_url"),
                    "manifest": manifest,
                }
            except (TimeoutError, modal_exc.TimeoutError):
                progress = self._collect_live_progress(volume, job_id, total_frames)
                return {
                    "job_id": job_id,
                    "status": "running",
                    "modal_call_id": modal_call_id,
                    "dashboard_url": (record or {}).get("dashboard_url"),
                    "progress": progress,
                    "manifest": remote_manifest,
                }
            except modal_exc.OutputExpiredError:
                pass
            except (modal_exc.FunctionTimeoutError, modal_exc.RemoteError, modal_exc.ExecutionError, Exception) as exc:
                if record is not None:
                    self.jobs.update_job(job_id, status="failed", error=str(exc))
                return {
                    "job_id": job_id,
                    "status": "failed",
                    "modal_call_id": modal_call_id,
                    "error": str(exc),
                    "manifest": remote_manifest,
                }

        if remote_manifest is not None:
            status = str(remote_manifest.get("status", "unknown"))
            if record is not None and status in {"completed", "failed"}:
                self.jobs.update_job(job_id, status=status, manifest=remote_manifest)
            progress = self._collect_live_progress(volume, job_id, total_frames)
            return {
                "job_id": job_id,
                "status": status,
                "progress": progress,
                "manifest": remote_manifest,
            }

        return {
            "job_id": job_id,
            "status": str(current_status or "unknown"),
            "record": record,
        }

    def download_result(
        self,
        job_id: str,
        *,
        output_dir: str | None = None,
        include_frames: bool = True,
        include_video: bool = True,
        only_video: bool = False,
    ) -> dict[str, Any]:
        modal, _ = self._import_modal()
        volume = self._get_volume(create_if_missing=False)
        record = self.jobs.get_job(job_id)

        base_out = output_dir or (record or {}).get("default_output_dir") or str(Path.cwd() / f"render_{job_id}")
        dest_root = Path(base_out).expanduser().resolve()
        dest_root.mkdir(parents=True, exist_ok=True)

        file_type = modal.types.FileEntryType.FILE
        video_entries: list[Any] = []
        frame_entries: list[Any] = []

        if include_video:
            try:
                video_entries = [e for e in volume.listdir(f"jobs/{job_id}/output") if e.type == file_type]
            except Exception:
                video_entries = []

        if include_frames and not only_video:
            try:
                frame_entries = [e for e in volume.listdir(f"jobs/{job_id}/frames") if e.type == file_type]
            except Exception:
                frame_entries = []

        if not video_entries and not frame_entries:
            raise FileNotFoundError(f"No output files found on Modal Volume for job '{job_id}'.")

        downloaded: list[dict[str, Any]] = []
        for entry in video_entries:
            filename = PurePosixPath(entry.path).name
            local_path = dest_root / filename
            with local_path.open("wb") as fp:
                volume.read_file_into_fileobj(entry.path, fp)
            downloaded.append({"kind": "video", "remote_path": entry.path, "local_path": str(local_path), "size_bytes": local_path.stat().st_size})

        put_frames_in_subdir = bool(video_entries) or len(frame_entries) > 1
        frames_dest = (dest_root / "frames") if put_frames_in_subdir else dest_root
        if frame_entries:
            frames_dest.mkdir(parents=True, exist_ok=True)

        for entry in sorted(frame_entries, key=lambda e: str(e.path)):
            filename = PurePosixPath(entry.path).name
            local_path = frames_dest / filename
            with local_path.open("wb") as fp:
                volume.read_file_into_fileobj(entry.path, fp)
            downloaded.append({"kind": "frame", "remote_path": entry.path, "local_path": str(local_path), "size_bytes": local_path.stat().st_size})

        if record is not None:
            self.jobs.update_job(job_id, local_output_dir=str(dest_root))

        return {
            "job_id": job_id,
            "output_dir": str(dest_root),
            "files_count": len(downloaded),
            "files": downloaded,
        }

    def assemble_video(
        self,
        job_id: str,
        *,
        fps: float = 24.0,
        video_codec: str = "h264",
        video_crf: int = 18,
        output_filename: str | None = None,
        download_to: str | None = None,
    ) -> dict[str, Any]:
        norm_codec = normalize_codec(video_codec)
        assemble_fn = self._get_function("assemble_video_worker")
        video_info = assemble_fn.remote(
            job_id=job_id,
            fps=float(fps),
            video_codec=norm_codec,
            video_crf=int(video_crf),
            output_filename=output_filename,
        )

        downloaded = None
        if download_to:
            downloaded = self.download_result(
                job_id,
                output_dir=download_to,
                include_frames=False,
                include_video=True,
                only_video=True,
            )

        self.jobs.update_job(job_id, video=video_info)
        return {
            "job_id": job_id,
            "video": video_info,
            "downloaded": downloaded,
        }

    def cancel_render(self, job_id: str, *, terminate_containers: bool = True) -> dict[str, Any]:
        modal, _ = self._import_modal()
        record = self.jobs.get_job(job_id)
        if record is None or not record.get("modal_call_id"):
            raise FileNotFoundError(
                f"No local 'modal_call_id' found for job '{job_id}'."
            )

        root_call_id = str(record["modal_call_id"])
        fc = modal.FunctionCall.from_id(root_call_id)

        child_ids: list[str] = []
        try:
            graph = fc.get_call_graph()
            stack = list(graph)
            while stack:
                node = stack.pop()
                node_fc_id = getattr(node, "function_call_id", None)
                if node_fc_id and str(node_fc_id) != root_call_id:
                    child_ids.append(str(node_fc_id))
                children = getattr(node, "children", None) or []
                stack.extend(children)
        except Exception:
            pass

        cancelled_ids: list[str] = []
        for cid in [*dict.fromkeys(child_ids), root_call_id]:
            try:
                modal.FunctionCall.from_id(cid).cancel(terminate_containers=terminate_containers)
                cancelled_ids.append(cid)
            except Exception:
                pass

        self.jobs.update_job(
            job_id,
            status="cancelled",
            cancelled_at=datetime.now(timezone.utc).isoformat(),
            cancelled_call_ids=cancelled_ids,
        )
        return {
            "job_id": job_id,
            "status": "cancelled",
            "terminate_containers": terminate_containers,
            "cancelled_call_ids": cancelled_ids,
        }

    def list_jobs(self, *, limit: int = 20, include_remote_volume: bool = False) -> dict[str, Any]:
        local_jobs = self.jobs.list_jobs(limit=limit)
        remote_jobs: list[str] = []
        if include_remote_volume:
            modal, _ = self._import_modal()
            volume = self._get_volume(create_if_missing=False)
            try:
                dir_type = modal.types.FileEntryType.DIRECTORY
                entries = volume.listdir("jobs")
                remote_jobs = sorted(
                    (PurePosixPath(e.path).name for e in entries if e.type == dir_type),
                    reverse=True,
                )
            except Exception:
                remote_jobs = []
        return {
            "local_count": len(local_jobs),
            "local_jobs": local_jobs,
            "remote_volume_jobs": remote_jobs if include_remote_volume else None,
        }

    def cleanup_job(
        self,
        job_id: str,
        *,
        delete_remote: bool = True,
        delete_local_record: bool = False,
    ) -> dict[str, Any]:
        remote_deleted = False
        remote_error: str | None = None
        if delete_remote:
            try:
                volume = self._get_volume(create_if_missing=False)
                volume.remove_file(f"jobs/{job_id}", recursive=True)
                remote_deleted = True
            except Exception as exc:
                remote_error = str(exc)

        local_record_deleted = False
        if delete_local_record:
            local_record_deleted = self.jobs.delete_job(job_id)

        return {
            "job_id": job_id,
            "remote_deleted": remote_deleted,
            "remote_error": remote_error,
            "local_record_deleted": local_record_deleted,
        }
