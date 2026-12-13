from __future__ import annotations

from pathlib import Path

import pytest

from blender_modal_mcp.config import (
    Settings,
    discover_local_blender,
    normalize_codec,
    normalize_engine,
    normalize_format,
    normalize_gpu,
)


def test_settings_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in (
        "BLENDER_MODAL_APP_NAME",
        "BLENDER_MODAL_VOLUME_NAME",
        "BLENDER_MODAL_DEFAULT_GPU",
        "BLENDER_MODAL_VERSION",
        "BLENDER_MODAL_STATE_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    uvx_default = Settings.from_env()
    assert uvx_default.state_dir == Path.home() / ".blender-modal-mcp"

    settings = Settings.from_env(project_root=tmp_path)
    assert settings.app_name == "blender-modal-render"
    assert settings.volume_name == "blender-modal-renders"
    assert settings.default_gpu == "L4"
    assert settings.blender_version == "5.2.0"
    assert settings.state_dir == tmp_path / ".state"
    assert settings.modal_app_path.name == "modal_app.py"

    monkeypatch.setenv("BLENDER_MODAL_APP_NAME", "custom-app")
    monkeypatch.setenv("BLENDER_MODAL_VOLUME_NAME", "custom-vol")
    monkeypatch.setenv("BLENDER_MODAL_DEFAULT_GPU", "L40S")
    monkeypatch.setenv("BLENDER_MODAL_VERSION", "5.2.1")
    monkeypatch.setenv("BLENDER_MODAL_STATE_DIR", str(tmp_path / "custom_state"))

    custom = Settings.from_env(project_root=tmp_path)
    assert custom.app_name == "custom-app"
    assert custom.volume_name == "custom-vol"
    assert custom.default_gpu == "L40S"
    assert custom.blender_version == "5.2.1"
    assert custom.state_dir == tmp_path / "custom_state"


def test_normalize_gpu() -> None:
    assert normalize_gpu(None, "L4") == "L4"
    assert normalize_gpu("l40s", "L4") == "L40S"
    assert normalize_gpu("l4:2", "L4") == "L4:2"
    assert normalize_gpu("a100", "L4") == "A100-40GB"
    assert normalize_gpu("A100-80GB", "L4") == "A100-80GB"
    assert normalize_gpu("CPU", "L4") is None
    assert normalize_gpu("none", "L4") is None
    assert normalize_gpu("   ", "L4") is None


def test_normalize_engine() -> None:
    assert normalize_engine(None) is None
    assert normalize_engine("cycles") == "CYCLES"
    assert normalize_engine("EEVEE") == "BLENDER_EEVEE"
    assert normalize_engine("BLENDER_EEVEE_NEXT") == "BLENDER_EEVEE"
    assert normalize_engine("workbench") == "BLENDER_WORKBENCH"
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_engine("OCTANE")


def test_normalize_format_and_codec() -> None:
    assert normalize_format("png") == "PNG"
    assert normalize_format("jpg") == "JPEG"
    assert normalize_format("exr") == "OPEN_EXR"
    assert normalize_format("tif") == "TIFF"
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_format("GIF")

    assert normalize_codec("H264") == "h264"
    assert normalize_codec("x265") == "h265"
    assert normalize_codec("vp9") == "vp9"
    assert normalize_codec("prores") == "prores"
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_codec("avi")


def test_local_blender_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "blender.exe"
    fake_bin.write_text("", encoding="utf-8")
    monkeypatch.setenv("BLENDER_MODAL_LOCAL_BLENDER", str(fake_bin))

    settings = Settings.from_env(project_root=tmp_path)
    assert settings.local_blender_path == fake_bin


def test_discover_local_blender_macos_and_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("BLENDER_MODAL_LOCAL_BLENDER", raising=False)
    monkeypatch.setattr("blender_modal_mcp.config.shutil.which", lambda _: None)

    empty_win = tmp_path / "empty_win"
    apps = tmp_path / "Applications"
    mac_v50 = apps / "Blender 5.0.app" / "Contents" / "MacOS" / "Blender"
    mac_v52 = apps / "Blender 5.2.app" / "Contents" / "MacOS" / "Blender"
    mac_v50.parent.mkdir(parents=True)
    mac_v52.parent.mkdir(parents=True)
    mac_v50.write_text("", encoding="utf-8")
    mac_v52.write_text("", encoding="utf-8")

    found_mac = discover_local_blender(
        windows_root=empty_win,
        macos_applications_dir=apps,
        linux_fallbacks=(),
    )
    assert found_mac == mac_v52

    linux_bin = tmp_path / "usr_bin_blender"
    linux_bin.write_text("", encoding="utf-8")
    found_linux = discover_local_blender(
        windows_root=empty_win,
        macos_applications_dir=tmp_path / "no_apps",
        linux_fallbacks=(tmp_path / "missing", linux_bin),
    )
    assert found_linux == linux_bin
