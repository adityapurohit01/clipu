"""Checkpoint 5: 'Clone a Creator' Style DNA Extractor (SSRF-Safe PyAV 540p + 1-Call VLM Style Mapper)."""

from __future__ import annotations

import base64
import ipaddress
import json
import logging
import re
import socket
import tempfile
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

import av
import cv2
import httpx
import numpy as np

from backend.config import Settings, get_settings
from worker.highlights import _extract_json_payload
from worker.look_presets import (
    AudioPaceConfig,
    CameraPhysicsConfig,
    CaptionLookConfig,
    LookPresetConfig,
    MographRuleConfig,
    RoomGradeConfig,
)

logger = logging.getLogger(__name__)

MAX_STYLE_CLONE_SOURCES = 5
MAX_STYLE_CLONE_DURATION_SEC = 120.0
MAX_STYLE_CLONE_BYTES = 150 * 1024 * 1024


class SsrfBlockedError(ValueError):
    """Raised when a Clone-a-Creator URL points to private, loopback, or link-local infrastructure."""


def _is_global_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved or ip_obj.is_unspecified:
        return False
    return bool(ip_obj.is_global)


def validate_public_style_source(source: str) -> tuple[str, str]:
    """Validate local video path OR strictly public http(s) URL (blocking SSRF to RFC1918/loopback/link-local).

    Returns ("url"|"local", normalized_source).
    """
    raw = (source or "").strip()
    if not raw:
        raise ValueError("Empty reference source")

    parsed = urlparse(raw)
    if parsed.scheme and parsed.scheme.lower() not in ("http", "https"):
        # Allow Windows drive letter like D:\... or C:/... as local path when scheme is 1 alpha char
        if len(parsed.scheme) == 1 and parsed.scheme.isalpha():
            p = Path(raw)
            if p.exists() and p.is_file():
                return "local", str(p)
        raise SsrfBlockedError(f"SSRF_BLOCKED: disallowed URI scheme {parsed.scheme!r}")

    if parsed.scheme.lower() in ("http", "https"):
        host = (parsed.hostname or "").strip().lower()
        if not host or host in ("localhost", "localhost.localdomain", "metadata.google.internal"):
            raise SsrfBlockedError(f"SSRF_BLOCKED: forbidden host {host!r}")
        # Direct IP literal check
        try:
            ip_lit = ipaddress.ip_address(host.strip("[]"))
            if not _is_global_ip(str(ip_lit)):
                raise SsrfBlockedError(f"SSRF_BLOCKED: non-global IP {host!r}")
        except ValueError:
            # DNS resolution check
            try:
                infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
            except socket.gaierror as exc:
                raise SsrfBlockedError(f"SSRF_BLOCKED: hostname unresolvable ({host}): {exc}") from exc
            ips = {info[4][0] for info in infos if info[4]}
            if not ips or any(not _is_global_ip(ip) for ip in ips):
                raise SsrfBlockedError(f"SSRF_BLOCKED: resolved to non-global IP(s) {sorted(ips)}")
        return "url", raw

    p = Path(raw)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Reference video not found: {raw}")
    if p.stat().st_size > MAX_STYLE_CLONE_BYTES:
        raise ValueError(f"Reference video exceeds {MAX_STYLE_CLONE_BYTES // (1024*1024)} MB cap")
    return "local", str(p)


def _analyze_video_540p_metrics(video_path: Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Decode sampled frames at <=540p via PyAV (closed in try/finally) & measure cuts, palette, motion, aspect."""
    sampled_rgb: list[np.ndarray] = []
    hist_diffs: list[float] = []
    motion_scores: list[float] = []
    src_w, src_h = 1080, 1920
    dur = 0.0

    container = av.open(str(video_path))
    try:
        v_stream = container.streams.video[0]
        src_w = int(v_stream.width or 1080)
        src_h = int(v_stream.height or 1920)
        tb = float(v_stream.time_base or (1.0 / 30.0))
        if v_stream.duration is not None:
            dur = float(v_stream.duration * tb)
        elif container.duration is not None:
            dur = float(container.duration) / 1_000_000.0
        if dur > MAX_STYLE_CLONE_DURATION_SEC:
            raise ValueError(f"Reference clip duration {dur:.1f}s exceeds {MAX_STYLE_CLONE_DURATION_SEC:.0f}s cap")

        prev_gray: np.ndarray | None = None
        last_sample_t = -1.0
        for frame in container.decode(video=0):
            ts = float(frame.pts * tb) if frame.pts is not None else (len(motion_scores) * 0.25)
            if ts > MAX_STYLE_CLONE_DURATION_SEC:
                raise ValueError(f"Reference clip exceeds {MAX_STYLE_CLONE_DURATION_SEC:.0f}s cap")
            if last_sample_t >= 0.0 and ts - last_sample_t < 0.45:
                continue
            last_sample_t = ts
            rgb = frame.to_ndarray(format="rgb24")
            h0, w0 = rgb.shape[:2]
            scale = 540.0 / float(max(w0, h0, 1))
            if scale < 1.0:
                nw = max(2, int(round(w0 * scale)) - (int(round(w0 * scale)) % 2))
                nh = max(2, int(round(h0 * scale)) - (int(round(h0 * scale)) % 2))
                rgb_s = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            else:
                rgb_s = rgb
            sampled_rgb.append(rgb_s)
            gray = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2GRAY)
            if prev_gray is not None:
                diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                motion_scores.append(diff)
                if diff > 28.0:
                    hist_diffs.append(ts)
            prev_gray = gray
            if len(sampled_rgb) >= 36:
                break
    finally:
        container.close()

    # Dominant accent color from quantized non-neutral center pixels
    accent_hex = "#F5C451"
    if sampled_rgb:
        cat = np.concatenate([cv2.resize(im, (64, 64)).reshape(-1, 3) for im in sampled_rgb[:6]], axis=0)
        hsv = cv2.cvtColor(cat.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        sat_mask = hsv[:, 1] > 70
        if np.any(sat_mask):
            med_rgb = np.median(cat[sat_mask], axis=0).astype(int)
            accent_hex = f"#{int(med_rgb[0]):02X}{int(med_rgb[1]):02X}{int(med_rgb[2]):02X}"

    med_cut_sec = round(dur / max(1, len(hist_diffs) + 1), 2) if dur > 0 else 3.0
    motion_energy = round(float(np.mean(motion_scores)) if motion_scores else 4.0, 2)
    aspect_str = "9:16" if src_h > src_w else ("1:1" if abs(src_w - src_h) <= 64 else "16:9")

    # Select 6 frames evenly for contact sheet
    if len(sampled_rgb) > 6:
        idxs = np.linspace(0, len(sampled_rgb) - 1, 6, dtype=int)
        sheet_frames = [sampled_rgb[i] for i in idxs]
    else:
        sheet_frames = list(sampled_rgb)

    return (
        {
            "duration_sec": round(dur, 2),
            "median_cut_sec": med_cut_sec,
            "motion_energy": motion_energy,
            "dominant_hex": accent_hex,
            "aspect": aspect_str,
        },
        sheet_frames,
    )


def _build_contact_sheet_jpeg(frames: Sequence[np.ndarray]) -> bytes:
    """Create 3x2 aspect-preserving JPEG contact sheet in memory."""
    if not frames:
        blank = np.full((360, 640, 3), 24, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", blank)
        return buf.tobytes() if ok else b""

    fh, fw = frames[0].shape[:2]
    cell_h = 280
    cell_w = max(80, int(round(cell_h * (fw / float(max(1, fh))))))
    cells = [cv2.resize(f[:, :, ::-1], (cell_w, cell_h), interpolation=cv2.INTER_AREA) for f in frames[:6]]
    while len(cells) < 6:
        cells.append(np.zeros((cell_h, cell_w, 3), dtype=np.uint8))
    row1 = np.hstack(cells[:3])
    row2 = np.hstack(cells[3:6])
    sheet = np.vstack([row1, row2])
    ok, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


async def extract_creator_style_dna(
    *,
    video_paths_or_urls: Sequence[str],
    style_name: str,
    settings: Settings | None = None,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    download_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> tuple[LookPresetConfig, dict[str, Any]]:
    """Extract reusable LookPresetConfig from 1-5 videos/URLs via PyAV 540p + 1 VLM call (deletes ref files cleanly)."""
    settings = settings or get_settings()
    sources = list(video_paths_or_urls or [])
    if not (1 <= len(sources) <= MAX_STYLE_CLONE_SOURCES):
        raise ValueError(f"Expected 1..{MAX_STYLE_CLONE_SOURCES} reference videos/URLs, got {len(sources)}")

    clean_slug = re.sub(r"[^a-z0-9_]+", "_", (style_name or "cloned_style").strip().lower()).strip("_") or "cloned_style"
    validated = [validate_public_style_source(s) for s in sources]

    all_metrics: list[dict[str, Any]] = []
    sheet_frames: list[np.ndarray] = []

    with tempfile.TemporaryDirectory(prefix="clipu_clone_") as td:
        td_path = Path(td)
        for idx, (kind, ref_val) in enumerate(validated):
            if kind == "local":
                local_path = Path(ref_val)
            else:
                local_path = td_path / f"ref_{idx:02d}.mp4"
                async with httpx.AsyncClient(timeout=45.0, follow_redirects=False, transport=download_transport) as dl:
                    resp = await dl.get(ref_val, headers={"User-Agent": "Clipu/1.0"})
                    resp.raise_for_status()
                    if len(resp.content) > MAX_STYLE_CLONE_BYTES:
                        raise ValueError("Downloaded reference clip exceeds size cap")
                    local_path.write_bytes(resp.content)
            metrics, frames = _analyze_video_540p_metrics(local_path)
            all_metrics.append(metrics)
            sheet_frames.extend(frames[:2])

    sheet_jpg = _build_contact_sheet_jpeg(sheet_frames[:6])
    avg_cut = round(float(np.mean([m["median_cut_sec"] for m in all_metrics])), 2)
    avg_motion = round(float(np.mean([m["motion_energy"] for m in all_metrics])), 2)
    accent_hex = all_metrics[0]["dominant_hex"]
    aspect_mode = all_metrics[0]["aspect"]

    vlm_dna: dict[str, Any] = {
        "caption_style_family": "layercut_serif_accent" if avg_cut >= 3.0 else "eclipse_dark_plate_wipe",
        "words_per_burst": 3,
        "caption_y_pct": 0.62,
        "highlight_hex": accent_hex,
        "grade_mood": "moody_dark" if avg_motion > 6.5 else "clean_studio",
        "mograph_density": "high" if avg_cut <= 2.5 else "medium",
        "uses_behind_head": True,
        "pacing_target_sec": avg_cut,
    }

    if (settings.openrouter_api_key or "").strip() or vlm_transport is not None:
        model = settings.openrouter_vlm_model or settings.openrouter_vlm_layout_model
        url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
        b64 = base64.b64encode(sheet_jpg).decode("ascii")
        prompt = (
            f"Analyze this 6-frame creator style contact sheet (avg cut {avg_cut}s, motion {avg_motion}, accent {accent_hex}).\n"
            "Extract ONLY reusable editing DNA as JSON:\n"
            '{"caption_style_family": "aurora_gold_pill|layercut_serif_accent|billboard_thin_outlined|wine_peach_gold_karaoke|eclipse_dark_plate_wipe|retro_cream_outline", '
            '"words_per_burst": int (2-5), "caption_y_pct": float (0.45-0.78), "highlight_hex": "#RRGGBB", '
            '"grade_mood": "clean_studio|warm_film|moody_dark", "mograph_density": "low|medium|high", "uses_behind_head": bool}'
        )
        try:
            client_kwargs: dict[str, Any] = {}
            if vlm_transport is not None:
                client_kwargs["transport"] = vlm_transport
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                ],
                            }
                        ],
                        "temperature": 0.1,
                        "max_tokens": 350,
                        "response_format": {"type": "json_object"},
                        "reasoning": {"effort": "none"},
                    },
                    timeout=18.0,
                )
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage")
                if cost_accumulator is not None and isinstance(usage, dict) and usage.get("cost") is not None:
                    cost_accumulator.append(float(usage["cost"]))
                raw = _extract_json_payload(data["choices"][0]["message"]["content"])
                if isinstance(raw, dict):
                    vlm_dna.update(raw)
        except Exception as exc:
            logger.debug("Style cloner VLM step skipped (%s); using heuristic Style DNA", exc)

    fam = str(vlm_dna.get("caption_style_family") or "layercut_serif_accent")
    if fam not in (
        "classic",
        "aurora_gold_pill",
        "layercut_serif_accent",
        "billboard_thin_outlined",
        "wine_peach_gold_karaoke",
        "eclipse_dark_plate_wipe",
        "retro_cream_outline",
    ):
        fam = "layercut_serif_accent"

    hi_hex = str(vlm_dna.get("highlight_hex") or accent_hex)
    if not re.match(r"^#[0-9A-Fa-f]{6}$", hi_hex):
        hi_hex = accent_hex

    uses_bh = bool(vlm_dna.get("uses_behind_head", True))
    preset = LookPresetConfig(
        preset_id=f"custom_{clean_slug}",
        display_name=(style_name or "Cloned Style").strip()[:48],
        tagline=f"Cloned editing DNA ({avg_cut:.1f}s cuts, {vlm_dna.get('grade_mood', 'clean_studio')})",
        default_aspect=aspect_mode if aspect_mode in ("9:16", "1:1", "16:9") else "9:16",  # type: ignore[arg-type]
        supported_aspects=["9:16", "1:1", "16:9"],
        matting_requirement="hero_only" if uses_bh else "none",
        allows_cutaways=avg_cut <= 4.0,
        room_grade=RoomGradeConfig(
            mode="grade_tint" if vlm_dna.get("grade_mood") in ("warm_film", "moody_dark") else "original",
            tint_hex=hi_hex,
            tint_strength=0.18 if vlm_dna.get("grade_mood") == "moody_dark" else 0.10,
            grain_amount=0.04 if vlm_dna.get("grade_mood") == "warm_film" else 0.0,
        ),
        captions=CaptionLookConfig(
            style_family=fam,  # type: ignore[arg-type]
            accent_hex=hi_hex,
            words_per_burst=max(2, min(5, int(vlm_dna.get("words_per_burst", 3)))),
            y_anchor_pct=max(0.42, min(0.80, float(vlm_dna.get("caption_y_pct", 0.62)))),
        ),
        camera_physics=CameraPhysicsConfig(
            mode="gentle_sway" if avg_motion < 3.5 else "smooth_follow",
            punch_in_zoom=1.08 if vlm_dna.get("mograph_density") == "high" else 1.05,
            impact_shake_on_beats=avg_motion > 6.5,
        ),
        mograph=MographRuleConfig(
            density=vlm_dna.get("mograph_density") if vlm_dna.get("mograph_density") in ("low", "medium", "high") else "medium",  # type: ignore[arg-type]
            allowed_primitives=["behind_head_word", "frosted_glass_card", "typing_search_bar", "sticker_icon_chip"],
            max_behind_head_beats=3 if uses_bh else 0,
        ),
        audio_pace=AudioPaceConfig(mode="normal"),
    )
    summary = {
        "source_count": len(validated),
        "avg_cut_sec": avg_cut,
        "motion_energy": avg_motion,
        "extracted_dna": vlm_dna,
    }
    return preset, summary
