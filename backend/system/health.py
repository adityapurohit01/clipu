"""Cached binary/runtime health checks (5-minute TTL) + live cookie & storage diagnostics."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import time
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.utils.ytdlp_config import detect_js_runtime
from worker.cleanup import compute_storage_stats
from worker.compute_adapter import probe_ffmpeg_capabilities
from worker.hardware import clear_hardware_cache, detect_hardware_profile

HEALTH_CACHE_TTL_SEC = 300.0  # 5 minutes
_STATIC_HEALTH_CACHE: dict[str, Any] = {"ts": 0.0, "preferred_rt": "", "data": None}


def clear_health_cache() -> None:
    _STATIC_HEALTH_CACHE["ts"] = 0.0
    _STATIC_HEALTH_CACHE["preferred_rt"] = ""
    _STATIC_HEALTH_CACHE["data"] = None
    clear_hardware_cache()


def _probe_static_tools(preferred_js_runtime: str = "auto") -> dict[str, Any]:
    try:
        yt_dlp_version = importlib.metadata.version("yt-dlp")
    except Exception:
        try:
            import yt_dlp.version

            yt_dlp_version = str(yt_dlp.version.__version__)
        except Exception:
            yt_dlp_version = None

    yt_dlp_ejs_installed = importlib.util.find_spec("yt_dlp_ejs") is not None
    if not yt_dlp_ejs_installed:
        try:
            importlib.metadata.version("yt-dlp-ejs")
            yt_dlp_ejs_installed = True
        except Exception:
            yt_dlp_ejs_installed = False

    js_runtime = detect_js_runtime(preferred_js_runtime)
    ffmpeg_caps = probe_ffmpeg_capabilities()

    return {
        "yt_dlp_version": yt_dlp_version,
        "yt_dlp_ejs_installed": yt_dlp_ejs_installed,
        "js_runtime": js_runtime,
        "ffmpeg_ok": bool(ffmpeg_caps.get("ffmpeg_ok")),
        "h264_amf_available": bool(ffmpeg_caps.get("h264_amf")),
        "libass_available": bool(ffmpeg_caps.get("libass")),
    }


def get_cached_static_health(settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    now = time.monotonic()
    cached = _STATIC_HEALTH_CACHE.get("data")
    if (
        cached is not None
        and _STATIC_HEALTH_CACHE.get("preferred_rt") == settings.ytdlp_js_runtime
        and (now - float(_STATIC_HEALTH_CACHE.get("ts", 0.0))) < HEALTH_CACHE_TTL_SEC
    ):
        return dict(cached)

    fresh = _probe_static_tools(settings.ytdlp_js_runtime)
    _STATIC_HEALTH_CACHE["ts"] = now
    _STATIC_HEALTH_CACHE["preferred_rt"] = settings.ytdlp_js_runtime
    _STATIC_HEALTH_CACHE["data"] = fresh
    return dict(fresh)


def check_cookies_status(cookies_path_raw: str) -> str:
    raw = (cookies_path_raw or "").strip()
    if not raw:
        return "not_configured"
    p = Path(raw)
    if not p.is_file():
        return "missing_or_unreadable"
    try:
        with open(p, "rb") as f:
            f.read(16)
        return "ok"
    except OSError:
        return "missing_or_unreadable"


def get_system_health(settings: Settings | None = None) -> dict[str, Any]:
    """Return cached binary/tool checks + hardware parallelism + live cookies & SSD storage stats."""
    settings = settings or get_settings()
    static = get_cached_static_health(settings)
    hw = detect_hardware_profile(settings)
    cookies_status = check_cookies_status(settings.ytdlp_cookies_path)
    storage = compute_storage_stats(settings.storage_dir)
    return {
        **static,
        "cookies_file_status": cookies_status,
        "matting_backend": hw.matting_backend,
        "storage": storage,
        "hardware": hw.to_health_dict(),
    }
