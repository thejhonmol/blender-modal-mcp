# blender-modal-mcp

[![CI](https://github.com/thejhonmol/blender-modal-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/thejhonmol/blender-modal-mcp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

A **Model Context Protocol (MCP)** server for inspecting and rendering **Blender 5.2 LTS** scenes and animations on **Modal** serverless cloud GPUs/CPUs in parallel, with automatic **FFmpeg** video assembly.

Works out of the box with **Claude Code**, **OpenAI Codex CLI**, **OpenCode**, and **Antigravity** via standard `stdio` MCP transport (or `streamable-http`).

---

## Features

- **Distributed Parallel Rendering**: Splits animation frame ranges into contiguous batches and runs them across multiple Modal containers concurrently (`worker.map(...)`).
- **Per-Call GPU & CPU Selection**: Defaults to `L4` (~$0.74/hr) and lets you switch per render call between `T4`, `L4`, `A10G`, `L40S`, `A100-40GB`, `A100-80GB`, `RTX-PRO-6000`, `H100`, `H200`, `B200`, multi-GPU (e.g. `L4:2`), or `CPU` without redeploying.
- **Engine Support**: `CYCLES` (`OPTIX` / `CUDA` / `CPU`, with automatic `OPENIMAGEDENOISE` fallback when OptiX is unavailable), `BLENDER_EEVEE` (alias `EEVEE`, with automatic `xvfb-run` fallback), and `BLENDER_WORKBENCH`.
- **Pre-Flight Scene Inspection**: Reads scenes, cameras, frame range, render engine, samples, and detects unpacked or missing external textures/libraries before uploading.
- **Smart Asset Handling**: Supports self-contained `.blend` files, non-destructive `auto_pack=True` (via local Blender), or uploading an entire `assets_dir` while preserving relative `//` paths.
- **Full Async Job Lifecycle**: Background dispatch (`wait=False`), live frame-by-frame progress polling, streaming downloads, FFmpeg re-encoding (`h264`, `h265`, `vp9`, `prores`), recursive child-container cancellation, and remote Volume cleanup.

---

## Prerequisites

1. **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (recommended for zero-clone `uvx` execution).
2. A **Modal account** authenticated locally:
   ```bash
   pip install modal
   modal token new
   ```
3. *(Optional)* **Local Blender 5.2+** installed on Windows, macOS, or Linux for instant free local `inspect_blend` checks and `auto_pack=True`. If Blender is not installed locally, pass `use_modal=True` to `inspect_blend`.

---

## Client Configuration

You can run `blender-modal-mcp` directly from GitHub using `uvx` without cloning the repository manually.

### 1. Claude Code

**CLI (user-wide):**
```bash
claude mcp add blender-modal -s user -- uvx --from git+https://github.com/thejhonmol/blender-modal-mcp blender-modal-mcp
```

**Or JSON (`.mcp.json` in your project or `~/.claude.json` globally):**
```json
{
  "mcpServers": {
    "blender-modal": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/thejhonmol/blender-modal-mcp",
        "blender-modal-mcp"
      ]
    }
  }
}
```

### 2. OpenAI Codex CLI

**CLI:**
```bash
codex mcp add blender-modal -- uvx --from git+https://github.com/thejhonmol/blender-modal-mcp blender-modal-mcp
```

**Or TOML (`~/.codex/config.toml` or `.codex/config.toml`):**
```toml
[mcp_servers.blender-modal]
command = "uvx"
args = [
  "--from",
  "git+https://github.com/thejhonmol/blender-modal-mcp",
  "blender-modal-mcp"
]
```

### 3. OpenCode

Add to `~/.config/opencode/opencode.json` (global) or `opencode.json` (project root):
```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "blender-modal": {
      "type": "local",
      "command": [
        "uvx",
        "--from",
        "git+https://github.com/thejhonmol/blender-modal-mcp",
        "blender-modal-mcp"
      ],
      "enabled": true
    }
  }
}
```

### 4. Antigravity

Add to `~/.gemini/config/mcp_config.json`:
```json
{
  "mcpServers": {
    "blender-modal": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/thejhonmol/blender-modal-mcp",
        "blender-modal-mcp"
      ]
    }
  }
}
```

<details>
<summary>Alternative: Local Clone / Virtual Environment Setup</summary>

```bash
git clone https://github.com/thejhonmol/blender-modal-mcp.git
cd blender-modal-mcp
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e .   # Windows
# uv pip install --python .venv/bin/python -e .        # macOS / Linux
```

Then point your MCP client's `command` to `/path/to/blender-modal-mcp/.venv/bin/python` (or `.venv\Scripts\python.exe` on Windows) with `args: ["-m", "blender_modal_mcp.server", "--transport", "stdio"]`.

</details>

---

## First-Time Modal Deployment

Before running your first cloud render, deploy the Modal worker app once to your Modal account (this builds the Linux image with Blender 5.2.0 LTS and FFmpeg):

- Ask your AI assistant to run **`deploy_modal`** (or **`check_environment`** first to confirm authentication), **or**
- Run manually from a cloned checkout:
  ```bash
  modal deploy src/blender_modal_mcp/modal_app.py
  ```

---

## MCP Tools Reference

| Tool | Purpose | Key Parameters |
| --- | --- | --- |
| `check_environment` | Verify Modal auth, deployed app, Volume, local Blender, and GPU catalog | — |
| `deploy_modal` | Build & deploy `modal_app.py` to your Modal workspace | `blender_version`, `app_name` |
| `inspect_blend` | Read scenes, cameras, frames, engine, samples, and unpacked assets | `blend_path`, `use_modal`, `assets_dir`, `scene_name` |
| `render_still` | Render a single frame on Modal and auto-download when `wait=True` | `blend_path`, `frame`, `gpu`, `engine`, `samples`, `output_path`, `wait` |
| `render_animation` | Render frame range in parallel across containers + FFmpeg video | `blend_path`, `frame_start`, `frame_end`, `max_containers`, `gpu`, `assemble_video`, `fps`, `wait` |
| `get_render_status` | Poll status and live frame completion progress for async jobs | `job_id` |
| `download_result` | Download rendered frames and/or video from Modal Volume | `job_id`, `output_dir`, `include_frames`, `only_video` |
| `assemble_video` | Re-encode rendered frames on Modal with FFmpeg | `job_id`, `fps`, `video_codec`, `video_crf`, `download_to` |
| `cancel_render` | Cancel root Modal call and all child workers to stop GPU billing | `job_id`, `terminate_containers` |
| `list_jobs` | List recent local jobs and optionally remote Volume folders | `limit`, `include_remote_volume` |
| `cleanup_job` | Delete a job's remote files on Modal Volume (keeps local downloads) | `job_id`, `delete_remote`, `delete_local_record` |

---

## Supported GPUs & Engines

- **GPUs**: `L4` (default), `T4`, `A10G`, `L40S`, `A100-40GB`, `A100-80GB`, `RTX-PRO-6000`, `H100`, `H200`, `B200`, multi-GPU strings like `L4:2`, or `CPU`.
- **Engines**: `CYCLES` (`OPTIX`, `CUDA`, `CPU`, or `AUTO`), `BLENDER_EEVEE` (also accepts `EEVEE`), `BLENDER_WORKBENCH`.
- **Image Formats**: `PNG`, `JPEG`, `OPEN_EXR`, `OPEN_EXR_MULTILAYER`, `WEBP`, `TIFF`.
- **Video Codecs**: `h264`, `h265`, `vp9`, `prores`.

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `BLENDER_MODAL_APP_NAME` | `blender-modal-render` | Modal App name |
| `BLENDER_MODAL_VOLUME_NAME` | `blender-modal-renders` | Modal Volume name for inputs & outputs |
| `BLENDER_MODAL_DEFAULT_GPU` | `L4` | Default GPU when omitted in render calls |
| `BLENDER_MODAL_VERSION` | `5.2.0` | Blender Linux version installed in the Modal container |
| `BLENDER_MODAL_LOCAL_BLENDER` | Auto-detected | Explicit path to local Blender executable |
| `BLENDER_MODAL_STATE_DIR` | `~/.blender-modal-mcp` | Directory for persistent local job registry (`jobs.json`) |

---

## Development & Testing

```bash
uv venv --python 3.11 .venv
uv pip install -e ".[dev]"
pytest -v
```

To run over Streamable HTTP instead of `stdio`:
```bash
blender-modal-mcp --transport streamable-http --host 127.0.0.1 --port 8000
```

## License

[MIT](./LICENSE)
