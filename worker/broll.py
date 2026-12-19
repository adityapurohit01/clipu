"""Wave 3 Relevance-Gated Semantic Stock B-Roll Engine (Pixabay + Coverr + 24h DB cache + Qwen3.8 Flash >=7/10 gate)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx
from sqlalchemy import select

from backend.config import Settings, get_settings
from backend.database import get_session_factory
from backend.models.saas import StockMediaCacheRecord
from worker.manifest import BrollBeatSpec

logger = logging.getLogger(__name__)

CACHE_TTL_HOURS = 24
MIN_QWEN_RELEVANCE_SCORE = 7.0


@dataclass
class StretchSlot:
    id: str
    start_sec: float
    end_sec: float
    spoken_text: str


@dataclass
class StockVideoCandidate:
    provider: str
    external_id: str
    video_url: str
    thumbnail_url: str
    width: int = 1080
    height: int = 1920
    duration_sec: float = 5.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_span_text(transcript_segments: Sequence[Any], start_sec: float, end_sec: float) -> str:
    parts: list[str] = []
    for item in transcript_segments:
        if isinstance(item, dict):
            s = float(item.get("start", item.get("start_sec", 0.0)))
            e = float(item.get("end", item.get("end_sec", s)))
            txt = str(item.get("text", item.get("word", ""))).strip()
        else:
            s = float(getattr(item, "start", getattr(item, "start_sec", 0.0)))
            e = float(getattr(item, "end", getattr(item, "end_sec", s)))
            txt = str(getattr(item, "text", getattr(item, "word", ""))).strip()
        if txt and e >= start_sec and s <= end_sec:
            parts.append(txt)
    return " ".join(parts).strip()


def _overlaps_any(s: float, e: float, intervals: Sequence[tuple[float, float]], margin: float = 0.25) -> bool:
    for a, b in intervals:
        if not (e <= a - margin or s >= b + margin):
            return True
    return False


def detect_monotone_stretches(
    *,
    transcript_segments: Sequence[Any],
    depth_beats: Sequence[Any],
    clip_duration_sec: float,
    min_stretch_sec: float = 10.0,
    max_slots: int = 3,
) -> list[StretchSlot]:
    """Find 2-3 cutaway windows (3.0-4.0s each) inside >=10s talking stretches avoiding depth_beats."""
    dur = float(clip_duration_sec or 0.0)
    if dur < min_stretch_sec:
        return []

    depth_spans = sorted(
        (max(0.0, float(getattr(b, "start_sec", 0.0))), min(dur, float(getattr(b, "end_sec", 0.0))))
        for b in depth_beats
        if not getattr(b, "promote_to_front", False)
    )

    # Build continuous intervals outside depth_beats
    free_spans: list[tuple[float, float]] = []
    cursor = 0.0
    for ds, de in depth_spans:
        if ds - cursor >= min_stretch_sec:
            free_spans.append((cursor, ds))
        cursor = max(cursor, de)
    if dur - cursor >= min_stretch_sec:
        free_spans.append((cursor, dur))

    slots: list[StretchSlot] = []
    for fs, fe in free_spans:
        span_len = fe - fs
        if span_len < min_stretch_sec:
            continue
        # Place 1-2 cutaways inside long free stretches with clean lead-in
        sub_count = 2 if span_len >= 24.0 else 1
        for k in range(sub_count):
            if len(slots) >= max_slots:
                break
            center = fs + span_len * ((k + 1) / (sub_count + 1))
            cut_dur = 3.5
            s_t = round(max(fs + 0.5, min(fe - cut_dur - 0.3, center - cut_dur / 2.0)), 2)
            e_t = round(min(fe - 0.25, s_t + cut_dur), 2)
            if e_t - s_t < 2.8:
                continue
            if _overlaps_any(s_t, e_t, depth_spans, margin=0.2):
                continue
            if _overlaps_any(s_t, e_t, [(sl.start_sec, sl.end_sec) for sl in slots], margin=2.0):
                continue
            spoken = _extract_span_text(transcript_segments, max(0.0, s_t - 2.0), min(dur, e_t + 2.0))
            slots.append(
                StretchSlot(
                    id=f"br_{len(slots) + 1:02d}",
                    start_sec=s_t,
                    end_sec=e_t,
                    spoken_text=spoken or "person talking on camera",
                )
            )
    return slots[:max_slots]


def _fallback_visual_query(spoken_text: str) -> str:
    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9]+", (spoken_text or "").lower())
        if len(tok) >= 3 and tok not in {"the", "and", "that", "this", "with", "for", "are", "you", "hai", "aur", "mein"}
    ]
    if not tokens:
        return "office laptop dark"
    return " ".join(tokens[:3])


async def generate_broll_queries(
    slots: Sequence[StretchSlot],
    *,
    settings: Settings,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> dict[str, str]:
    """Generate short 2-3 word concrete English visual queries via DeepSeek."""
    if not slots:
        return {}
    fallback = {sl.id: _fallback_visual_query(sl.spoken_text) for sl in slots}
    if not settings.openrouter_api_key and llm_transport is None:
        return fallback

    items = [{"id": sl.id, "spoken": sl.spoken_text[:280]} for sl in slots]
    body = {
        "model": settings.openrouter_highlight_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Convert each spoken excerpt into a concrete 2-3 word English stock video search query "
                    "(e.g. 'stock market screen', 'mumbai traffic night', 'typing laptop dark'). "
                    'Return strictly JSON: {"queries": [{"id": str, "query": str}]}'
                ),
            },
            {"role": "user", "content": json.dumps(items, ensure_ascii=False)},
        ],
        "temperature": 0.2,
        "max_tokens": 300,
        "response_format": {"type": "json_object"},
        "extra_body": {"reasoning": {"effort": "none"}},
    }
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=25.0, transport=llm_transport) as client:
            resp = await client.post(
                f"{settings.openrouter_base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            if cost_accumulator is not None and usage.get("cost"):
                cost_accumulator.append(float(usage["cost"]))
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            out = dict(fallback)
            for row in parsed.get("queries") or []:
                rid = str(row.get("id", "")).strip()
                q = " ".join(str(row.get("query", "")).strip().split()[:4])
                if rid in out and q:
                    out[rid] = q
            return out
    except Exception as exc:
        logger.debug("DeepSeek B-roll query fallback (%s)", exc)
        return fallback


def _cache_key(provider: str, query: str) -> tuple[str, str]:
    norm = " ".join((query or "").lower().strip().split())
    digest = hashlib.sha256(f"{provider}:{norm}".encode("utf-8")).hexdigest()
    return digest, norm


def _parse_pixabay_payload(payload: dict[str, Any]) -> list[StockVideoCandidate]:
    hits = payload.get("hits") or []
    cands: list[StockVideoCandidate] = []
    for hit in hits:
        vids = hit.get("videos") or {}
        # Prefer large (>=1080p) or medium MP4 stream
        chosen = vids.get("large") or vids.get("medium") or vids.get("small") or {}
        v_url = str(chosen.get("url") or "").strip()
        if not v_url:
            continue
        w = int(chosen.get("width") or 1920)
        h = int(chosen.get("height") or 1080)
        thumb = str(chosen.get("thumbnail") or hit.get("userImageURL") or "").strip()
        if not thumb:
            pid = str(hit.get("picture_id") or "").strip()
            if pid:
                thumb = f"https://i.vimeocdn.com/video/{pid}_640x360.jpg"
        cands.append(
            StockVideoCandidate(
                provider="pixabay",
                external_id=str(hit.get("id", "")),
                video_url=v_url,
                thumbnail_url=thumb,
                width=w,
                height=h,
                duration_sec=float(hit.get("duration") or 5.0),
            )
        )
    # Prefer vertical or >=1080p HD clips first
    cands.sort(key=lambda c: (1 if c.height >= c.width else 0, max(c.width, c.height)), reverse=True)
    return cands[:4]


def _parse_coverr_payload(payload: dict[str, Any]) -> list[StockVideoCandidate]:
    hits = payload.get("hits") or payload.get("videos") or []
    cands: list[StockVideoCandidate] = []
    for hit in hits:
        urls = hit.get("urls") or {}
        v_url = str(urls.get("mp4") or urls.get("mp4_download") or hit.get("mp4_url") or "").strip()
        if not v_url:
            continue
        thumb = str(hit.get("thumbnail") or urls.get("poster") or "").strip()
        cands.append(
            StockVideoCandidate(
                provider="coverr",
                external_id=str(hit.get("id", "")),
                video_url=v_url,
                thumbnail_url=thumb,
                width=int(hit.get("width") or 1080),
                height=int(hit.get("height") or 1920),
                duration_sec=float(hit.get("duration") or 5.0),
            )
        )
    return cands[:4]


async def search_stock_videos_cached(
    query: str,
    *,
    settings: Settings | None = None,
    stock_transport: httpx.AsyncBaseTransport | None = None,
) -> list[StockVideoCandidate]:
    """Search Pixabay Video API (24h SQLite/Postgres cache) with Coverr secondary fallback."""
    settings = settings or get_settings()
    has_pixabay = bool((settings.pixabay_api_key or "").strip()) or stock_transport is not None
    has_coverr = bool((settings.coverr_api_key or "").strip()) or stock_transport is not None

    if not has_pixabay and not has_coverr:
        return []

    factory = get_session_factory()
    now = _utcnow()

    async def _read_cache(provider: str) -> dict[str, Any] | None:
        q_hash, _ = _cache_key(provider, query)
        try:
            async with factory() as session:
                row = (
                    await session.execute(
                        select(StockMediaCacheRecord).where(StockMediaCacheRecord.query_hash == q_hash)
                    )
                ).scalar_one_or_none()
                if row is not None and _as_utc(row.expires_at) > now:
                    return json.loads(row.response_json)
        except Exception as exc:
            logger.debug("stock_media_cache read skipped (%s)", exc)
        return None

    async def _write_cache(provider: str, payload: dict[str, Any]) -> None:
        q_hash, norm_q = _cache_key(provider, query)
        exp = now + timedelta(hours=CACHE_TTL_HOURS)
        raw_json = json.dumps(payload, ensure_ascii=False)
        try:
            async with factory() as session:
                row = (
                    await session.execute(
                        select(StockMediaCacheRecord).where(StockMediaCacheRecord.query_hash == q_hash)
                    )
                ).scalar_one_or_none()
                if row is None:
                    session.add(
                        StockMediaCacheRecord(
                            query_hash=q_hash,
                            provider=provider,
                            query_text=norm_q[:255],
                            response_json=raw_json,
                            created_at=now,
                            expires_at=exp,
                        )
                    )
                else:
                    row.response_json = raw_json
                    row.created_at = now
                    row.expires_at = exp
                await session.commit()
        except Exception as exc:
            logger.debug("stock_media_cache write skipped (%s)", exc)

    # 1. Pixabay Video API primary
    if has_pixabay:
        cached = await _read_cache("pixabay")
        if cached is not None:
            parsed = _parse_pixabay_payload(cached)
            if parsed:
                return parsed
        else:
            try:
                async with httpx.AsyncClient(timeout=15.0, transport=stock_transport) as client:
                    resp = await client.get(
                        "https://pixabay.com/api/videos/",
                        params={
                            "key": settings.pixabay_api_key or "test-pixabay-key",
                            "q": query,
                            "video_type": "film",
                            "per_page": 6,
                            "safesearch": "true",
                        },
                    )
                    resp.raise_for_status()
                    payload = resp.json()
                    await _write_cache("pixabay", payload)
                    parsed = _parse_pixabay_payload(payload)
                    if parsed:
                        return parsed
            except Exception as exc:
                logger.warning("Pixabay search failed for '%s' (%s)", query, exc)

    # 2. Coverr secondary fallback
    if has_coverr and (settings.coverr_api_key or stock_transport is not None):
        cached = await _read_cache("coverr")
        if cached is not None:
            return _parse_coverr_payload(cached)
        try:
            headers = {"Authorization": f"Bearer {settings.coverr_api_key or 'test-coverr-key'}"}
            async with httpx.AsyncClient(timeout=15.0, transport=stock_transport) as client:
                resp = await client.get(
                    "https://api.coverr.co/videos",
                    params={"query": query, "page_size": 6},
                    headers=headers,
                )
                resp.raise_for_status()
                payload = resp.json()
                await _write_cache("coverr", payload)
                return _parse_coverr_payload(payload)
        except Exception as exc:
            logger.warning("Coverr fallback search failed for '%s' (%s)", query, exc)

    return []


async def score_broll_relevance_qwen(
    *,
    spoken_text: str,
    query: str,
    candidate: StockVideoCandidate,
    settings: Settings,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> float:
    """Ask OpenRouter qwen/qwen3.8-flash for a 1-10 visual relevance score (<7 is strictly rejected)."""
    if not candidate.thumbnail_url:
        return 0.0
    if not settings.openrouter_api_key and vlm_transport is None:
        return 0.0

    content_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Spoken line: \"{spoken_text[:240]}\"\n"
                f"Stock clip query: \"{query}\"\n"
                "Rate how naturally this B-roll thumbnail fits the spoken line from 1 to 10 "
                "(10 = exact visual match, 1 = cheesy/irrelevant). "
                'Return strictly JSON: {"score": int, "reason": str}'
            ),
        },
        {"type": "image_url", "image_url": {"url": candidate.thumbnail_url}},
    ]
    body = {
        "model": settings.openrouter_layout_vlm_model,
        "messages": [{"role": "user", "content": content_parts}],
        "temperature": 0.1,
        "max_tokens": 120,
        "response_format": {"type": "json_object"},
        "extra_body": {"reasoning": {"effort": "none"}},
    }
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=20.0, transport=vlm_transport) as client:
            resp = await client.post(
                f"{settings.openrouter_base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=body,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usage") or {}
            if cost_accumulator is not None and usage.get("cost"):
                cost_accumulator.append(float(usage["cost"]))
            parsed = json.loads(data["choices"][0]["message"]["content"])
            score = float(parsed.get("score", 0))
            return max(0.0, min(10.0, score))
    except Exception as exc:
        logger.debug("Qwen B-roll gate failed (%s)", exc)
        return 0.0


async def download_broll_clip(
    *,
    video_url: str,
    dest_path: Path,
    stock_transport: httpx.AsyncBaseTransport | None = None,
) -> Path:
    """Download stock .mp4 locally (MANDATORY Pixabay compliance: never pass CDN URLs to FFmpeg)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=45.0, follow_redirects=True, transport=stock_transport) as client:
        resp = await client.get(video_url)
        resp.raise_for_status()
        dest_path.write_bytes(resp.content)
    return dest_path


async def plan_and_fetch_broll(
    *,
    transcript_segments: Sequence[Any],
    depth_beats: Sequence[Any],
    clip_duration_sec: float,
    clip_dir: Path,
    enable_broll: bool = True,
    user_id: str = "",
    job_id: str = "",
    clip_id: str = "",
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    stock_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> list[BrollBeatSpec]:
    """Detect >=10s talking stretches, query cached Pixabay/Coverr, gate via Qwen >=7/10, and download local MP4s."""
    settings = settings or get_settings()
    if not enable_broll:
        return []
    if (
        not (settings.pixabay_api_key or "").strip()
        and not (settings.coverr_api_key or "").strip()
        and stock_transport is None
    ):
        return []

    slots = detect_monotone_stretches(
        transcript_segments=transcript_segments,
        depth_beats=depth_beats,
        clip_duration_sec=clip_duration_sec,
    )
    if not slots:
        return []

    queries = await generate_broll_queries(
        slots,
        settings=settings,
        llm_transport=llm_transport,
        cost_accumulator=cost_accumulator,
    )

    from backend.storage.manager import get_storage_backend

    storage = get_storage_backend(settings)
    accepted: list[BrollBeatSpec] = []

    for slot in slots:
        q = queries.get(slot.id, "office laptop dark")
        candidates = await search_stock_videos_cached(
            q,
            settings=settings,
            stock_transport=stock_transport,
        )
        if not candidates:
            continue

        best_cand: StockVideoCandidate | None = None
        best_score = 0.0
        for cand in candidates[:4]:
            score = await score_broll_relevance_qwen(
                spoken_text=slot.spoken_text,
                query=q,
                candidate=cand,
                settings=settings,
                vlm_transport=vlm_transport,
                cost_accumulator=cost_accumulator,
            )
            if score >= MIN_QWEN_RELEVANCE_SCORE and score > best_score:
                best_score = score
                best_cand = cand

        if best_cand is None:
            continue

        local_file = clip_dir / "broll" / f"{slot.id}.mp4"
        try:
            await download_broll_clip(
                video_url=best_cand.video_url,
                dest_path=local_file,
                stock_transport=stock_transport,
            )
        except Exception as exc:
            logger.warning("B-roll download failed for %s (%s)", slot.id, exc)
            continue

        obj_key = str(local_file)
        if user_id and job_id and clip_id:
            try:
                obj_key = storage.upload_clip_file(
                    user_id,
                    job_id,
                    clip_id,
                    f"broll/{slot.id}.mp4",
                    local_file,
                    "video/mp4",
                )
            except Exception as exc:
                logger.debug("B-roll storage upload skipped (%s)", exc)

        accepted.append(
            BrollBeatSpec(
                id=slot.id,
                query=q,
                start_sec=slot.start_sec,
                end_sec=slot.end_sec,
                score=round(best_score, 1),
                object_key=obj_key,
                local_path=str(local_file),
                provider=best_cand.provider,
                enabled=True,
            )
        )

    return accepted
