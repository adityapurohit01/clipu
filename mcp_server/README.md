# `clipu-mcp` — Model Context Protocol Server for Clipu

## Overview
`clipu-mcp` exposes Clipu's multi-agent editorial brain, 9 art-directed Look Presets, Words & Scenes approval table, Creator Style Cloner, and NLE export kits over `stdio` JSON-RPC (`mcp>=1.2.0`).

> **Note:** `clipu-mcp` logs strictly to `stderr` and never writes to `stdout` outside the MCP JSON-RPC protocol.

## Tools
1. `clipu_list_looks()` — Lists all 9 built-in Look Presets + your cloned styles.
2. `clipu_create_reel(source_path_or_url=None, script_topic=None, look_preset="aurora", accent_color=None, custom_prompt=None, enable_hook_swap=True, bake_upfront=False, wait_timeout_sec=90)` — Creates a job from a URL, local MP4 (uploading via presigned R2 or multipart when targeting remote servers), or `script_topic` (`explainer`, `retro`, `vox_collage`). Returns `{status: "processing", job_id}` cleanly if still running after `wait_timeout_sec`.
3. `clipu_get_job_status(job_id)` — Live progress, `approval_table`, Critic Pass B scores, and download URLs.
4. `clipu_update_words_and_bake(clip_id, approval_table_edits=None, accent_color=None, music_enabled=True)` — Updates behind-head words/cues (preserving dragged canvas positions), bakes HD MP4, and saves to `~/Videos/Clipu` (Windows/Linux) or `~/Movies/Clipu` (macOS).
5. `clipu_clone_creator_style(reference_urls, style_name)` — Extracts SSRF-safe Style DNA from 1–5 public reference clips.
6. `clipu_export_nle_kit(clip_id)` — Exports clean video, luma matte, OTIO, Premiere XML & FCPXML.

## Install
```bash
pip install -r requirements-mcp.txt
```

### Auto-Install Safely into MCP Configs
- **Windows (PowerShell):**
  `powershell -ExecutionPolicy Bypass -File scripts/install_clipu_mcp.ps1`
- **macOS / Linux:**
  `bash scripts/install_clipu_mcp.sh`

Both scripts create a `.bak` backup and **merge** only the `"clipu"` entry into existing `mcpServers` without removing other servers.
