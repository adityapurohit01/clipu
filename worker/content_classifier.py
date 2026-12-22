"""Pre-Jumpcut Multimodal Content Domain & Cinema Letterbox Classifier."""

from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, Field

from backend.config import Settings, get_settings
from worker.content_policy import (
    ContentDomain,
    VALID_CONTENT_DOMAINS,
    normalize_content_domain,
)

logger = logging.getLogger(__name__)

VisualStyleLiteral = Literal[
    "live_action_cinema",
    "stage_standup",
    "2d_3d_animation",
    "music_performance",
    "studio_podcast",
    "slides_screen",
    "gameplay",
    "irl_vlog",
    "unknown",
]


class LetterboxBounds(BaseModel):
    src_w: int = 1280
    src_h: int = 720
    top_px: int = 0
    bottom_px: int = 720
    has_letterbox: bool = False
    active_height: int = 720
    active_aspect: float = 1.778


class ContentClassificationResult(BaseModel):
    content_domain: ContentDomain = "podcast_talk"
    visual_style: VisualStyleLiteral = "unknown"
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    reason: str = ""
    source: Literal["vlm", "heuristic"] = "heuristic"
    letterbox: LetterboxBounds = Field(default_factory=LetterboxBounds)


def detect_cinema_letterbox_bounds(frames: list[np.ndarray]) -> LetterboxBounds:
    """Detect static horizontal black cinema letterbox bars across sampled BGR/RGB frames."""
    if not frames:
        return LetterboxBounds()
    h, w = frames[0].shape[:2]
    if h < 64 or w < 64:
        return LetterboxBounds(src_w=w, src_h=h, top_px=0, bottom_px=h, has_letterbox=False, active_height=h, active_aspect=round(w / max(1, h), 3))

    # Average grayscale luma across sampled frames so animated scenes don't create false borders
    gray_stack = []
    for frm in frames:
        if frm.shape[:2] != (h, w):
            frm = cv2.resize(frm, (w, h), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY) if frm.ndim == 3 else frm
        gray_stack.append(g.astype(np.float32))
    mean_gray = np.mean(gray_stack, axis=0)
    # Ignore outermost 4% left/right in case subtle edge vignetting exists
    x_pad = max(1, int(w * 0.04))
    roi = mean_gray[:, x_pad : max(x_pad + 1, w - x_pad)]
    row_p90 = np.percentile(roi, 90, axis=1)
    row_mean = np.mean(roi, axis=1)

    max_bar = int(h * 0.28)
    top_bar = 0
    for y in range(max_bar):
        if row_mean[y] <= 12.0 and row_p90[y] <= 22.0:
            top_bar = y + 1
        else:
            break

    bot_bar = 0
    for offset in range(max_bar):
        y = h - 1 - offset
        if row_mean[y] <= 12.0 and row_p90[y] <= 22.0:
            bot_bar = offset + 1
        else:
            break

    min_sig = max(8, int(h * 0.04))
    if top_bar < min_sig:
        top_bar = 0
    if bot_bar < min_sig:
        bot_bar = 0

    top_px = top_bar
    bottom_px = h - bot_bar
    active_h = bottom_px - top_px
    has_lb = (top_bar >= min_sig or bot_bar >= min_sig) and active_h >= int(h * 0.42)
    if not has_lb:
        top_px = 0
        bottom_px = h
        active_h = h

    return LetterboxBounds(
        src_w=w,
        src_h=h,
        top_px=top_px,
        bottom_px=bottom_px,
        has_letterbox=has_lb,
        active_height=active_h,
        active_aspect=round(w / max(1, active_h), 3),
    )


def probe_video_letterbox_bounds(video_path: Path, sample_count: int = 5) -> LetterboxBounds:
    """Open video briefly to measure static cinema letterbox bounds."""
    if not video_path.exists():
        return LetterboxBounds()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return LetterboxBounds()
    frames: list[np.ndarray] = []
    try:
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        pcts = [0.15, 0.35, 0.50, 0.65, 0.85][: max(1, sample_count)]
        for p in pcts:
            idx = max(0, min(total - 1, int(total * p)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frm = cap.read()
            if ok and frm is not None:
                frames.append(frm)
    finally:
        cap.release()
    return detect_cinema_letterbox_bounds(frames)


def _sample_classifier_keyframes(
    video_path: Path,
    max_width: int = 512,
) -> tuple[list[tuple[float, bytes]], LetterboxBounds]:
    if not video_path.exists():
        return [], LetterboxBounds()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], LetterboxBounds()
    frames_raw: list[np.ndarray] = []
    out_jpegs: list[tuple[float, bytes]] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        for p in (0.15, 0.50, 0.85):
            idx = max(0, min(total - 1, int(total * p)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            frames_raw.append(frm)
            h, w = frm.shape[:2]
            if w > max_width:
                nh = max(2, int(round(h * max_width / float(w))))
                small = cv2.resize(frm, (max_width, nh), interpolation=cv2.INTER_AREA)
            else:
                small = frm
            ok_enc, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok_enc:
                out_jpegs.append((round(idx / max(1.0, fps), 2), bytes(buf)))
    finally:
        cap.release()
    lb = detect_cinema_letterbox_bounds(frames_raw)
    return out_jpegs, lb


def _extract_json(raw: str) -> dict[str, Any]:
    txt = str(raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def _heuristic_content_domain(
    *,
    candidate_genre: str = "",
    source_category: str = "",
    source_title: str = "",
    source_tags: list[str] | None = None,
    transcript_excerpt: str = "",
    is_music_dominant: bool = False,
    letterbox: LetterboxBounds | None = None,
) -> ContentClassificationResult:
    if is_music_dominant:
        return ContentClassificationResult(
            content_domain="music_video",
            visual_style="music_performance",
            confidence=0.92,
            reason="acoustic music detector flagged continuous song/vocal bed",
            source="heuristic",
            letterbox=letterbox or LetterboxBounds(),
        )
    tags_str = " ".join(source_tags or [])
    combined_meta = f"{source_category} {source_title} {tags_str} {transcript_excerpt[:240]}".lower()

    if any(k in combined_meta for k in ("cartoon", "animation", "animated", "anime", "hardtoonz", "2d ", "3d animation")):
        return ContentClassificationResult(
            content_domain="cartoon_animation",
            visual_style="2d_3d_animation",
            confidence=0.86,
            reason="metadata/title signals cartoon or animation",
            source="heuristic",
            letterbox=letterbox or LetterboxBounds(),
        )

    movie_cues = (
        "movie", "film", "cinema", "scene", "hera pheri", "akshay kumar", "paresh rawal",
        "suniel shetty", "comedy scene", "bollywood", "hollywood", "web series", "episode",
        "sitcom", "dialogue", "drama scene", "movie clip", "best scene",
    )
    if any(k in combined_meta for k in movie_cues):
        return ContentClassificationResult(
            content_domain="movie_drama_scene",
            visual_style="live_action_cinema",
            confidence=0.88,
            reason="metadata/title signals scripted movie or TV drama scene",
            source="heuristic",
            letterbox=letterbox or LetterboxBounds(),
        )

    if any(k in combined_meta for k in ("standup", "stand-up", "open mic", "comedy special", "zakir", "bassii", "samay")):
        return ContentClassificationResult(
            content_domain="standup_comedy",
            visual_style="stage_standup",
            confidence=0.84,
            reason="metadata/title signals live stage standup comedy",
            source="heuristic",
            letterbox=letterbox or LetterboxBounds(),
        )

    if any(k in combined_meta for k in ("official music", "lyrical", "music video", "song", "rap ", "coke studio")):
        return ContentClassificationResult(
            content_domain="music_video",
            visual_style="music_performance",
            confidence=0.84,
            reason="metadata signals song or music video",
            source="heuristic",
            letterbox=letterbox or LetterboxBounds(),
        )

    if any(k in combined_meta for k in ("tutorial", "how to", "explained", "explainer", "coding", "python", "architecture", "course", "lecture")):
        return ContentClassificationResult(
            content_domain="educational_explainer",
            visual_style="slides_screen",
            confidence=0.80,
            reason="metadata/transcript signals educational breakdown",
            source="heuristic",
            letterbox=letterbox or LetterboxBounds(),
        )

    if any(k in combined_meta for k in ("gameplay", "valorant", "minecraft", "fortnite", "gta", "esports", "twitch")):
        return ContentClassificationResult(
            content_domain="gaming",
            visual_style="gameplay",
            confidence=0.82,
            reason="metadata signals gameplay recording",
            source="heuristic",
            letterbox=letterbox or LetterboxBounds(),
        )

    domain = normalize_content_domain(
        candidate_genre,
        source_category=source_category,
        source_title=f"{source_title} {tags_str}",
        is_music=is_music_dominant,
    )
    if domain == "standup_comedy" and letterbox is not None and letterbox.has_letterbox:
        # Widescreen letterboxed comedy clips with unmentioned standup keywords are frequently movie scenes
        if "standup" not in combined_meta and "stand-up" not in combined_meta:
            return ContentClassificationResult(
                content_domain="movie_drama_scene",
                visual_style="live_action_cinema",
                confidence=0.72,
                reason="comedy genre + widescreen cinema letterbox bars",
                source="heuristic",
                letterbox=letterbox,
            )

    return ContentClassificationResult(
        content_domain=domain,
        visual_style="studio_podcast" if domain == "podcast_talk" else "unknown",
        confidence=0.72,
        reason=f"normalized from candidate genre '{candidate_genre or 'podcast'}' and metadata",
        source="heuristic",
        letterbox=letterbox or LetterboxBounds(),
    )


async def classify_clip_content_domain(
    *,
    video_path: Path | None = None,
    candidate_genre: str = "",
    source_category: str = "",
    source_title: str = "",
    source_tags: list[str] | None = None,
    transcript_excerpt: str = "",
    is_music_dominant: bool = False,
    settings: Settings | None = None,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> ContentClassificationResult:
    """Classify the clip into one of 8 ContentDomains BEFORE jumpcuts/teaser-swap/vision."""
    settings = settings or get_settings()
    keyframes, letterbox = (
        _sample_classifier_keyframes(video_path) if video_path is not None else ([], LetterboxBounds())
    )
    heuristic = _heuristic_content_domain(
        candidate_genre=candidate_genre,
        source_category=source_category,
        source_title=source_title,
        source_tags=source_tags,
        transcript_excerpt=transcript_excerpt,
        is_music_dominant=is_music_dominant,
        letterbox=letterbox,
    )

    if is_music_dominant:
        return heuristic
    if not keyframes or (not settings.openrouter_api_key and vlm_transport is None):
        return heuristic

    prompt = (
        "Classify this video clip visually AND contextually into EXACTLY ONE content_domain from:\n"
        "- podcast_talk: webcam/studio podcast, interview, talking-head creator, business/advice reel.\n"
        "- educational_explainer: screen recording, slides, whiteboard, product demo, science/coding breakdown.\n"
        "- standup_comedy: live comedian on a stage holding a mic in front of a crowd/curtain.\n"
        "- movie_drama_scene: scripted film, Bollywood/Hollywood movie scene, TV sitcom, multi-actor drama/comedy scene.\n"
        "- cartoon_animation: 2D/3D animated characters, cartoons, anime, stylized illustration.\n"
        "- music_video: song, singing performance, music video, rap/band.\n"
        "- gaming: video game footage with optional corner facecam.\n"
        "- vlog_story: IRL outdoor/handheld lifestyle vlog or personal story.\n\n"
        f"Context metadata: Title='{source_title[:120]}' | Category='{source_category}' | "
        f"CandidateGenre='{candidate_genre}' | HasCinemaLetterbox={letterbox.has_letterbox}\n"
        f"Transcript snippet: '{transcript_excerpt[:350]}'\n"
        "Respond strictly as JSON:\n"
        '{"content_domain": "...", "visual_style": "live_action_cinema|stage_standup|2d_3d_animation|music_performance|studio_podcast|slides_screen|gameplay|irl_vlog", '
        '"confidence": 0.9, "reason": "short 6-12 word reason"}'
    )
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for ts, jpeg in keyframes:
        b64 = base64.b64encode(jpeg).decode("ascii")
        parts.append({"type": "text", "text": f"Frame t={ts:.1f}s:"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    models = [settings.openrouter_layout_vlm_model]
    if settings.openrouter_layout_vlm_fallback_model and settings.openrouter_layout_vlm_fallback_model != models[0]:
        models.append(settings.openrouter_layout_vlm_fallback_model)

    client_kwargs: dict[str, Any] = {}
    if vlm_transport is not None:
        client_kwargs["transport"] = vlm_transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        for slug in models:
            body = {
                "model": slug,
                "messages": [{"role": "user", "content": parts}],
                "temperature": 0.05,
                "max_tokens": 200,
                "response_format": {"type": "json_object"},
                "reasoning": {"effort": "none"},
            }
            try:
                resp = await client.post(url, headers=headers, json=body, timeout=20.0)
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage")
                if cost_accumulator is not None and isinstance(usage, dict) and usage.get("cost") is not None:
                    try:
                        cost_accumulator.append(float(usage["cost"]))
                    except (TypeError, ValueError):
                        pass
                parsed = _extract_json(data["choices"][0]["message"]["content"])
                raw_dom = str(parsed.get("content_domain") or "").strip().lower()
                if raw_dom in VALID_CONTENT_DOMAINS:
                    vis = str(parsed.get("visual_style") or "unknown").strip()
                    valid_vis = {
                        "live_action_cinema", "stage_standup", "2d_3d_animation", "music_performance",
                        "studio_podcast", "slides_screen", "gameplay", "irl_vlog", "unknown",
                    }
                    try:
                        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.85))))
                    except (TypeError, ValueError):
                        conf = 0.85
                    return ContentClassificationResult(
                        content_domain=raw_dom,  # type: ignore[arg-type]
                        visual_style=vis if vis in valid_vis else "unknown",  # type: ignore[arg-type]
                        confidence=conf,
                        reason=str(parsed.get("reason") or "vlm classified")[:140],
                        source="vlm",
                        letterbox=letterbox,
                    )
            except Exception as exc:
                logger.warning("ContentClassifier VLM %s failed (%s); falling back", slug, exc)

    return heuristic
