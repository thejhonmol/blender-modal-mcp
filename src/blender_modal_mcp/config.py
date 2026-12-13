from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
from typing import Any

SUPPORTED_GPUS: dict[str, dict[str, Any]] = {
    "T4": {"vram_gb": 16, "approx_usd_per_hour": 0.54, "notes": "Budget GPU for lightweight scenes or EEVEE"},
    "L4": {"vram_gb": 24, "approx_usd_per_hour": 0.74, "notes": "Default: balanced performance with OptiX/RT support"},
    "A10G": {"vram_gb": 24, "approx_usd_per_hour": 0.99, "notes": "Fast Ampere option (also accepts A10)"},
    "L40S": {"vram_gb": 48, "approx_usd_per_hour": 1.99, "notes": "High-throughput Cycles OptiX & large VRAM scenes"},
    "A100-40GB": {"vram_gb": 40, "approx_usd_per_hour": 2.19, "notes": "High memory bandwidth compute"},
    "A100-80GB": {"vram_gb": 80, "approx_usd_per_hour": 2.69, "notes": "Heavy scenes exceeding 48 GB VRAM"},
    "RTX-PRO-6000": {"vram_gb": 96, "approx_usd_per_hour": 3.39, "notes": "High-capacity Blackwell workstation GPU"},
    "H100": {"vram_gb": 80, "approx_usd_per_hour": 4.29, "notes": "Maximum Hopper performance"},
    "H200": {"vram_gb": 141, "approx_usd_per_hour": 4.99, "notes": "Hopper with 141 GB HBM3e"},
    "B200": {"vram_gb": 192, "approx_usd_per_hour": 7.49, "notes": "Latest-generation Blackwell GPU"},
    "CPU": {"vram_gb": 0, "approx_usd_per_hour": None, "notes": "CPU-only container (no NVIDIA GPU)"},
}

ENGINE_ALIASES: dict[str, str] = {
    "CYCLES": "CYCLES",
    "EEVEE": "BLENDER_EEVEE",
    "BLENDER_EEVEE": "BLENDER_EEVEE",
    "BLENDER_EEVEE_NEXT": "BLENDER_EEVEE",
    "WORKBENCH": "BLENDER_WORKBENCH",
    "BLENDER_WORKBENCH": "BLENDER_WORKBENCH",
}

SUPPORTED_FORMATS: tuple[str, ...] = (
    "PNG",
    "JPEG",
    "OPEN_EXR",
    "OPEN_EXR_MULTILAYER",
    "WEBP",
    "TIFF",
)

SUPPORTED_CODECS: tuple[str, ...] = ("h264", "h265", "vp9", "prores")


def _version_tuple_from_name(name: str) -> tuple[int, ...]:
    nums = [int(n) for n in re.findall(r"\d+", name)]
    return tuple(nums) if nums else (0,)


def discover_local_blender(
    *,
    windows_root: Path | None = None,
    macos_applications_dir: Path | None = None,
    linux_fallbacks: tuple[Path, ...] | None = None,
) -> Path | None:
    """Locate a local Blender binary across Windows, macOS, and Linux."""
    env_path = os.environ.get("BLENDER_MODAL_LOCAL_BLENDER")
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.is_file():
            return candidate

    which_path = shutil.which("blender")
    if which_path:
        return Path(which_path)

    win_base = windows_root or Path("C:/Program Files/Blender Foundation")
    if win_base.is_dir():
        dirs = sorted(
            (p for p in win_base.iterdir() if p.is_dir()),
            key=lambda p: _version_tuple_from_name(p.name),
            reverse=True,
        )
        for folder in dirs:
            exe = folder / "blender.exe"
            if exe.is_file():
                return exe

    mac_apps = macos_applications_dir or Path("/Applications")
    if mac_apps.is_dir():
        bundles = sorted(
            (p for p in mac_apps.glob("Blender*.app") if p.is_dir()),
            key=lambda p: _version_tuple_from_name(p.name),
            reverse=True,
        )
        for bundle in bundles:
            mac_bin = bundle / "Contents" / "MacOS" / "Blender"
            if mac_bin.is_file():
                return mac_bin

    linux_candidates = linux_fallbacks or (
        Path("/snap/bin/blender"),
        Path("/usr/local/bin/blender"),
        Path("/usr/bin/blender"),
    )
    for candidate in linux_candidates:
        if candidate.is_file():
            return candidate

    return None


def normalize_gpu(gpu: str | None, default_gpu: str = "L4") -> str | None:
    """Normalize a Modal GPU specification (`None` means CPU-only)."""
    raw = default_gpu if gpu is None else gpu
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"CPU", "NONE", "NULL"}:
        return None

    base, sep, count = cleaned.partition(":")
    base_upper = base.strip().upper()
    normalized_base = "A100-40GB" if base_upper == "A100" else base_upper

    if sep:
        return f"{normalized_base}:{count.strip()}"
    return normalized_base


def normalize_engine(engine: str | None) -> str | None:
    """Normalize a render engine identifier for Blender 5.2."""
    if engine is None:
        return None
    cleaned = engine.strip().upper()
    if not cleaned:
        return None
    if cleaned not in ENGINE_ALIASES:
        valid = ", ".join(sorted(set(ENGINE_ALIASES.values())))
        raise ValueError(f"Unsupported render engine: '{engine}'. Valid options: {valid}")
    return ENGINE_ALIASES[cleaned]


def normalize_format(file_format: str) -> str:
    """Normalize and validate an image output file format."""
    cleaned = file_format.strip().upper()
    if cleaned == "JPG":
        cleaned = "JPEG"
    elif cleaned == "EXR":
        cleaned = "OPEN_EXR"
    elif cleaned == "TIF":
        cleaned = "TIFF"
    if cleaned not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format '{file_format}'. Valid options: {', '.join(SUPPORTED_FORMATS)}"
        )
    return cleaned


def normalize_codec(codec: str) -> str:
    """Normalize and validate an FFmpeg video assembly codec."""
    cleaned = codec.strip().lower()
    if cleaned in {"x264", "avc"}:
        cleaned = "h264"
    elif cleaned in {"x265", "hevc"}:
        cleaned = "h265"
    if cleaned not in SUPPORTED_CODECS:
        raise ValueError(
            f"Unsupported video codec '{codec}'. Valid options: {', '.join(SUPPORTED_CODECS)}"
        )
    return cleaned


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the blender-modal MCP client and server."""

    app_name: str
    volume_name: str
    default_gpu: str
    blender_version: str
    local_blender_path: Path | None
    state_dir: Path
    modal_app_path: Path

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> Settings:
        app_name = os.environ.get("BLENDER_MODAL_APP_NAME", "blender-modal-render").strip() or "blender-modal-render"
        volume_name = os.environ.get("BLENDER_MODAL_VOLUME_NAME", "blender-modal-renders").strip() or "blender-modal-renders"
        default_gpu = os.environ.get("BLENDER_MODAL_DEFAULT_GPU", "L4").strip() or "L4"
        blender_version = os.environ.get("BLENDER_MODAL_VERSION", "5.2.0").strip() or "5.2.0"

        state_env = os.environ.get("BLENDER_MODAL_STATE_DIR")
        if state_env:
            state_dir = Path(state_env).expanduser()
        elif project_root is not None:
            state_dir = project_root / ".state"
        else:
            state_dir = Path.home() / ".blender-modal-mcp"

        modal_app_path = Path(__file__).resolve().parent / "modal_app.py"
        return cls(
            app_name=app_name,
            volume_name=volume_name,
            default_gpu=default_gpu,
            blender_version=blender_version,
            local_blender_path=discover_local_blender(),
            state_dir=state_dir,
            modal_app_path=modal_app_path,
        )
