"""Hardened Clipu MCP stdio server exposing 6 art-directed reel & editorial tools."""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
try:
    from mcp.server.mcpserver import MCPServer as _McpServer
except ModuleNotFoundError:
    from mcp.server.fastmcp import FastMCP as _McpServer  # type: ignore[no-redef]

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s %(levelname)s [clipu-mcp] %(message)s",
)
logger = logging.getLogger("clipu_mcp")

mcp = _McpServer("clipu-mcp")


def _api_base() -> str:
    return (os.environ.get("CLIPU_API_URL") or "http://127.0.0.1:8000").rstrip("/")


def _auth_headers() -> dict[str, str]:
    tok = (os.environ.get("CLIPU_API_TOKEN") or "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _is_local_api_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _default_output_dir() -> Path:
    custom = (os.environ.get("CLIPU_OUTPUT_DIR") or "").strip()
    if custom:
        p = Path(custom).expanduser()
    elif platform.system() == "Darwin":
        p = Path.home() / "Movies" / "Clipu"
    else:
        p = Path.home() / "Videos" / "Clipu"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _looks_like_url(raw: str | None) -> bool:
    s = (raw or "").strip().lower()
    return s.startswith("http://") or s.startswith("https://")


async def _request_json(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    timeout: float = 30.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Any:
    url = f"{_api_base()}{path}"
    kwargs: dict[str, Any] = {"timeout": timeout}
    if transport is not None:
        kwargs["transport"] = transport
    async with httpx.AsyncClient(**kwargs) as client:
        resp = await client.request(method, url, headers=_auth_headers(), json=json_body)
        resp.raise_for_status()
        return resp.json()


async def _upload_local_file_job(
    local_path: Path,
    *,
    look_preset: str,
    accent_color: str | None,
    custom_prompt: str | None,
    enable_hook_swap: bool,
    bake_upfront: bool,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    if not local_path.exists() or not local_path.is_file():
        raise FileNotFoundError(f"Local source video not found: {local_path}")

    api_url = _api_base()
    form_data = {
        "look_preset": look_preset,
        "enable_hook_swap": str(bool(enable_hook_swap)).lower(),
        "bake_upfront": str(bool(bake_upfront)).lower(),
    }
    if accent_color:
        form_data["look_accent_color"] = accent_color
    if custom_prompt:
        form_data["custom_prompt"] = custom_prompt

    # When API URL is remote, try presigned direct-to-storage upload first, else stream multipart /api/jobs
    kwargs: dict[str, Any] = {"timeout": 180.0}
    if transport is not None:
        kwargs["transport"] = transport

    async with httpx.AsyncClient(**kwargs) as client:
        if not _is_local_api_url(api_url):
            try:
                pres = await client.post(
                    f"{api_url}/api/uploads/presign",
                    headers=_auth_headers(),
                    json={
                        "filename": local_path.name,
                        "content_type": "video/mp4",
                        "file_size_bytes": local_path.stat().st_size,
                    },
                )
                if pres.status_code < 400:
                    p_data = pres.json()
                    put_resp = await client.put(
                        p_data["upload_url"],
                        headers=p_data.get("headers") or {"Content-Type": "video/mp4"},
                        content=local_path.read_bytes(),
                    )
                    put_resp.raise_for_status()
                    job_resp = await client.post(
                        f"{api_url}/api/jobs/url",
                        headers=_auth_headers(),
                        json={
                            "r2_object_key": p_data["object_key"],
                            "original_filename": local_path.name,
                            "look_preset": look_preset,
                            "look_accent_color": accent_color,
                            "custom_prompt": custom_prompt,
                            "enable_hook_swap": enable_hook_swap,
                            "bake_upfront": bake_upfront,
                        },
                    )
                    job_resp.raise_for_status()
                    return job_resp.json()
            except Exception as exc:
                logger.info("Presigned upload unavailable (%s); falling back to multipart upload", exc)

        with open(local_path, "rb") as fh:
            resp = await client.post(
                f"{api_url}/api/jobs",
                headers=_auth_headers(),
                data=form_data,
                files={"file": (local_path.name, fh, "video/mp4")},
            )
            resp.raise_for_status()
            return resp.json()


@mcp.tool()
async def clipu_list_looks() -> dict[str, Any]:
    """List all 9 art-directed Look Presets plus any cloned Custom Looks."""
    return await _request_json("GET", "/api/looks")


@mcp.tool()
async def clipu_create_reel(
    source_path_or_url: str | None = None,
    script_topic: str | None = None,
    look_preset: str = "aurora",
    accent_color: str | None = None,
    custom_prompt: str | None = None,
    enable_hook_swap: bool = True,
    bake_upfront: bool = False,
    wait_timeout_sec: int = 90,
) -> dict[str, Any]:
    """Create a Clipu reel from a video URL, local MP4, or script_topic, polling up to wait_timeout_sec cleanly."""
    if source_path_or_url and not _looks_like_url(source_path_or_url):
        created = await _upload_local_file_job(
            Path(source_path_or_url).expanduser(),
            look_preset=look_preset,
            accent_color=accent_color,
            custom_prompt=custom_prompt,
            enable_hook_swap=enable_hook_swap,
            bake_upfront=bake_upfront,
        )
    else:
        payload: dict[str, Any] = {
            "look_preset": look_preset,
            "look_accent_color": accent_color,
            "custom_prompt": custom_prompt,
            "enable_hook_swap": enable_hook_swap,
            "bake_upfront": bake_upfront,
        }
        if source_path_or_url:
            payload["url"] = source_path_or_url
        if script_topic:
            payload["script_topic"] = script_topic
        created = await _request_json("POST", "/api/jobs/url", json_body=payload, timeout=60.0)

    job_id = str(created.get("id") or created.get("job_id") or "")
    deadline = time.monotonic() + max(0, int(wait_timeout_sec))
    cur = created
    while time.monotonic() < deadline:
        st = str(cur.get("status") or "").lower()
        if st in ("completed", "failed"):
            return cur
        await asyncio.sleep(min(2.5, max(0.2, deadline - time.monotonic())))
        cur = await _request_json("GET", f"/api/jobs/{job_id}")

    st = str(cur.get("status") or "").lower()
    if st not in ("completed", "failed"):
        return {
            "status": "processing",
            "job_id": job_id,
            "stage": cur.get("stage", "processing"),
            "progress": cur.get("progress", 0),
            "message": "Job still processing; poll with clipu_get_job_status(job_id).",
        }
    return cur


@mcp.tool()
async def clipu_get_job_status(job_id: str) -> dict[str, Any]:
    """Return live progress, approval_table, Critic Pass B feedback, and preview/download URLs for a job."""
    data = await _request_json("GET", f"/api/jobs/{job_id}")
    clips_summary = []
    for c in data.get("clips") or []:
        clips_summary.append(
            {
                "clip_id": c.get("clip_id"),
                "hook_title": c.get("hook_title"),
                "look_preset": c.get("look_preset"),
                "render_state": c.get("render_state"),
                "approval_table": c.get("approval_table") or [],
                "critic_scorecard": c.get("critic_scorecard"),
                "video_url": c.get("video_url"),
                "rendered_16x9_url": c.get("rendered_16x9_url"),
                "download_url": c.get("download_url"),
            }
        )
    return {
        "job_id": data.get("id") or job_id,
        "status": data.get("status"),
        "stage": data.get("stage"),
        "progress": data.get("progress"),
        "message": data.get("message"),
        "clips": clips_summary,
    }


@mcp.tool()
async def clipu_update_words_and_bake(
    clip_id: str,
    approval_table_edits: list[dict[str, Any]] | None = None,
    accent_color: str | None = None,
    music_enabled: bool = True,
) -> dict[str, Any]:
    """Apply Words & Scenes approval-table edits (preserving dragged positions), bake HD MP4, and save locally."""
    patch_body: dict[str, Any] = {"music_enabled": bool(music_enabled)}
    if approval_table_edits is not None:
        patch_body["rows"] = approval_table_edits
    if accent_color is not None:
        patch_body["accent_color"] = accent_color

    patch_res = await _request_json("PATCH", f"/api/clips/{clip_id}/approval-table", json_body=patch_body)
    bake_res = await _request_json("POST", f"/api/clips/{clip_id}/bake", timeout=300.0)

    video_rel = str(bake_res.get("video_url") or "")
    saved_path: str | None = None
    if video_rel:
        dl_url = video_rel if video_rel.startswith("http") else f"{_api_base()}{video_rel}"
        out_file = _default_output_dir() / f"clipu_{clip_id.replace(':', '_')}.mp4"
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.get(dl_url, headers=_auth_headers())
            if resp.status_code == 200 and resp.content:
                out_file.write_bytes(resp.content)
                saved_path = str(out_file)

    return {
        "clip_id": clip_id,
        "render_state": bake_res.get("render_state"),
        "needs_incremental_matte": patch_res.get("needs_incremental_matte", False),
        "video_url": video_rel,
        "saved_local_path": saved_path,
    }


@mcp.tool()
async def clipu_clone_creator_style(reference_urls: list[str], style_name: str) -> dict[str, Any]:
    """Clone reusable Creator Style DNA from 1-5 public MP4 URLs into saved custom_looks."""
    return await _request_json(
        "POST",
        "/api/styles/clone",
        json_body={"reference_urls": reference_urls, "style_name": style_name},
        timeout=120.0,
    )


@mcp.tool()
async def clipu_export_nle_kit(clip_id: str) -> dict[str, Any]:
    """Build/fetch Premiere XML, FCPXML, OTIO, clean plate & luma matte NLE bundle for a clip."""
    return await _request_json("POST", f"/api/clips/{clip_id}/nle-kit", timeout=180.0)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
