from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from blender_modal_mcp.server import mcp

EXPECTED_TOOLS = {
    "check_environment",
    "deploy_modal",
    "inspect_blend",
    "render_still",
    "render_animation",
    "get_render_status",
    "download_result",
    "assemble_video",
    "cancel_render",
    "list_jobs",
    "cleanup_job",
}

SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")


async def test_fastmcp_tools_registered_and_cross_client_compatible() -> None:
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    assert names == EXPECTED_TOOLS

    for tool in tools:
        assert SNAKE_CASE_RE.match(tool.name), f"Tool name must be ASCII snake_case: {tool.name}"
        assert tool.description and tool.description.strip(), f"Tool {tool.name} missing description"
        schema = tool.inputSchema
        assert schema.get("type") == "object", f"Tool {tool.name} schema must be object"
        assert isinstance(schema.get("properties", {}), dict)


async def test_stdio_handshake_module_and_console_script(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["BLENDER_MODAL_STATE_DIR"] = str(tmp_path / "state")
    env["PYTHONUTF8"] = "1"

    scripts_dir = Path(sys.executable).parent
    exe_name = "blender-modal-mcp.exe" if sys.platform == "win32" else "blender-modal-mcp"
    console_script = scripts_dir / exe_name

    invocations: list[tuple[str, list[str]]] = [
        (sys.executable, ["-m", "blender_modal_mcp.server", "--transport", "stdio"]),
    ]
    if console_script.is_file():
        invocations.append((str(console_script), ["--transport", "stdio"]))

    for command, args in invocations:
        params = StdioServerParameters(
            command=command,
            args=args,
            cwd=str(project_root),
            env=env,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init_res = await session.initialize()
                assert init_res.serverInfo.name == "blender-modal-mcp"

                tools_res = await session.list_tools()
                names = {t.name for t in tools_res.tools}
                assert names == EXPECTED_TOOLS


async def test_stdio_check_environment_completes_without_deadlock(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["BLENDER_MODAL_STATE_DIR"] = str(tmp_path / "state")
    env["MODAL_CONFIG_PATH"] = str(tmp_path / "nonexistent_modal.toml")
    env["PYTHONUTF8"] = "1"

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "blender_modal_mcp.server", "--transport", "stdio"],
        cwd=str(project_root),
        env=env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            res = await asyncio.wait_for(session.call_tool("check_environment", {}), timeout=15.0)
            payload = json.loads(res.content[0].text)
            assert payload["default_gpu"] == "L4"
            assert "L4" in payload["supported_gpus"]
