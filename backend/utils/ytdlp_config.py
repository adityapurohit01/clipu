"""Shared yt-dlp configuration, JS runtime detection, and fail-fast bot-check guard."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings

BOT_CHECK_PATTERNS: tuple[str, ...] = (
    "sign in to confirm you're not a bot",
    "sign in to confirm you\u2019re not a bot",
    "no supported javascript runtime",
    "http error 403",
)
_VERSION_RE = re.compile(r"v?(\d+\.\d+\.\d+)")


class YtDlpBotCheckError(RuntimeError):
    """Raised immediately when YouTube bot-check, missing JS runtime, or HTTP 403 blocks yt-dlp."""


def _probe_binary_version(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if proc.returncode != 0:
            return None
        out = (proc.stdout or proc.stderr or "").strip()
        m = _VERSION_RE.search(out)
        return m.group(1) if m else (out.splitlines()[0] if out else "unknown")
    except Exception:
        return None


def detect_js_runtime(preferred: str = "auto") -> dict[str, str | None]:
    """Detect Deno first, falling back to Node (>= 20 preferred) on PATH."""
    pref = (preferred or "auto").strip().lower()
    deno_exe = shutil.which("deno")
    node_exe = shutil.which("node")

    if pref == "node":
        if node_exe:
            ver = _probe_binary_version([node_exe, "--version"]) or "unknown"
            return {"name": "node", "version": ver, "status": "ok"}
        return {"name": None, "version": None, "status": "missing"}

    if pref == "deno":
        if deno_exe:
            ver = _probe_binary_version([deno_exe, "--version"]) or "unknown"
            return {"name": "deno", "version": ver, "status": "ok"}
        return {"name": None, "version": None, "status": "missing"}

    # auto: prefer deno, fall back to node
    if deno_exe:
        ver = _probe_binary_version([deno_exe, "--version"]) or "unknown"
        return {"name": "deno", "version": ver, "status": "ok"}
    if node_exe:
        ver = _probe_binary_version([node_exe, "--version"]) or "unknown"
        return {"name": "node", "version": ver, "status": "ok"}
    return {"name": None, "version": None, "status": "missing"}


def build_ytdlp_opts(
    settings: Settings | None = None,
    base_opts: dict[str, Any] | None = None,
    runtime_override: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Build shared yt_dlp.YoutubeDL options with rate-limit sleep, JS runtime, and optional cookies.txt."""
    settings = settings or get_settings()
    opts: dict[str, Any] = dict(base_opts or {})
    opts["sleep_interval_requests"] = float(settings.ytdlp_sleep_requests)
    opts["retries"] = 2
    opts["remote_components"] = ["ejs:github"]

    rt = runtime_override if runtime_override is not None else detect_js_runtime(settings.ytdlp_js_runtime)
    rt_name = rt.get("name")
    if rt_name in ("deno", "node"):
        opts["js_runtimes"] = {rt_name: {}}
    elif settings.ytdlp_js_runtime == "node":
        opts["js_runtimes"] = {"node": {}}

    cookies_raw = (settings.ytdlp_cookies_path or "").strip()
    if cookies_raw:
        cookie_path = Path(cookies_raw)
        if cookie_path.is_file():
            opts["cookiefile"] = str(cookie_path)

    proxy_raw = (settings.ytdlp_proxy_url or "").strip()
    if proxy_raw:
        opts["proxy"] = proxy_raw

    return opts


def build_ytdlp_cli_args(
    settings: Settings | None = None,
    runtime_override: dict[str, str | None] | None = None,
) -> list[str]:
    """Build equivalent yt-dlp CLI flags when invoking yt-dlp via subprocess."""
    settings = settings or get_settings()
    args: list[str] = [
        "--sleep-requests",
        str(settings.ytdlp_sleep_requests),
        "--retries",
        "2",
        "--remote-components",
        "ejs:github",
    ]
    rt = runtime_override if runtime_override is not None else detect_js_runtime(settings.ytdlp_js_runtime)
    rt_name = rt.get("name")
    if rt_name in ("deno", "node"):
        args.extend(["--js-runtimes", rt_name])
    elif settings.ytdlp_js_runtime == "node":
        args.extend(["--js-runtimes", "node"])

    cookies_raw = (settings.ytdlp_cookies_path or "").strip()
    if cookies_raw and Path(cookies_raw).is_file():
        args.extend(["--cookies", cookies_raw])

    proxy_raw = (settings.ytdlp_proxy_url or "").strip()
    if proxy_raw:
        args.extend(["--proxy", proxy_raw])
    return args


def is_ytdlp_bot_or_runtime_error(message: str) -> bool:
    """Return True if stderr/exception text indicates YouTube bot-check, missing JS runtime, or HTTP 403."""
    low = (message or "").lower()
    return any(pat in low for pat in BOT_CHECK_PATTERNS)


def format_ytdlp_actionable_error(raw_error: str) -> str:
    """Format a clear, non-retrying actionable error message for YouTube bot/runtime blocks."""
    low = (raw_error or "").lower()
    if "no supported javascript runtime" in low:
        reason = "No supported JavaScript runtime was detected for yt-dlp challenge solving."
    elif "http error 403" in low:
        reason = "YouTube returned HTTP Error 403 (blocked/throttled download)."
    else:
        reason = "YouTube requested bot verification ('Sign in to confirm you're not a bot')."

    return (
        f"{reason} Fail-fast abort (no automatic retry loop). Next steps: "
        "(1) Run `pip install -U \"yt-dlp[default]\"` to update yt-dlp-ejs; "
        "(2) Ensure Deno (`winget install DenoLand.Deno`) or Node.js >= 20 is on PATH; "
        "(3) Export a fresh incognito spare-account `cookies.txt` and set `YTDLP_COOKIES_PATH` in `.env`. "
        f"Details: {raw_error}"
    )
