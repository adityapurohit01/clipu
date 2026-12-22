"""Stage 5: Shot-by-Shot VLM Layout Routing (Qwen [x_min, y_min, x_max, y_max] + face-count fallback)."""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import httpx

from backend.config import Settings, get_settings
from worker.manifest import LayoutType
from worker.shots import ShotBoundary

logger = logging.getLogger(__name__)

VALID_LAYOUTS: set[str] = {"TRACK", "SPLIT", "SCREENCAST", "GAMING", "WIDE_BLUR"}


@dataclass
class ShotLayoutDecision:
    shot_id: str
    layout: LayoutType
    two_speakers_simultaneous_ratio: float = 0.0
    box_2d: list[int] | None = None  # Median [x_min, y_min, x_max, y_max] on 0-1000 scale
    reason: str = ""
    has_headroom_portrait: bool = True
    sampled_frame_boxes: list[list[int]] = field(default_factory=list)


def assess_clip_headroom_portrait(
    layout_decisions: dict[str, ShotLayoutDecision],
    tracks_by_shot: dict[str, Any] | None = None,
    src_h: int = 1080,
) -> bool:
    """Return True only when single-speaker portrait framing leaves headroom for behind-person depth hero text."""
    if not layout_decisions:
        return False
    # Depth hero behind speaker is built for portrait TRACK shots (not SPLIT/SCREENCAST/GAMING/WIDE_BLUR)
    track_shots = [d for d in layout_decisions.values() if d.layout == "TRACK"]
    if not track_shots:
        return False
    if any(not d.has_headroom_portrait for d in track_shots):
        return False

    # Verify tracked face geometry doesn't leave <16% top headroom or show tight non-portrait crop
    if tracks_by_shot and src_h > 0:
        for sid, tracks in tracks_by_shot.items():
            dec = layout_decisions.get(sid)
            if not dec or dec.layout != "TRACK" or not tracks:
                continue
            primary = tracks[0] if isinstance(tracks, list) else None
            boxes = getattr(primary, "boxes", None)
            if boxes:
                ys = [b[1] for b in boxes if len(b) == 4]
                heights = [b[3] - b[1] for b in boxes if len(b) == 4]
                if ys and heights:
                    med_y1 = median(ys)
                    med_fh = median(heights)
                    # Tight extreme close-up (>62% frame height) or head touching top edge (<8% headroom)
                    if med_fh > src_h * 0.62 or med_y1 < src_h * 0.06:
                        return False
    return True


def sample_shot_keyframes(
    video_path: Path,
    shots: list[ShotBoundary],
    max_total_frames: int = 12,
    target_width: int = 768,
) -> list[tuple[str, float, bytes]]:
    """Extract up to 6-12 evenly spaced 768px JPEG keyframes across all clip shots."""
    if not shots:
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))

    per_shot_budget = max(1, min(3, max_total_frames // max(1, len(shots))))
    sample_plan: list[tuple[str, int, float]] = []

    for shot in shots:
        s_f = max(0, min(total_frames - 1, shot.start_frame or int(shot.start * fps)))
        e_f = max(s_f + 1, min(total_frames, shot.end_frame or int(shot.end * fps)))
        count = per_shot_budget if (e_f - s_f) >= per_shot_budget else 1
        if count == 1:
            mid = (s_f + e_f) // 2
            sample_plan.append((shot.shot_id, mid, round(mid / fps, 2)))
        else:
            for k in range(count):
                frac = (k + 0.5) / count
                f_idx = min(total_frames - 1, int(s_f + frac * (e_f - s_f)))
                sample_plan.append((shot.shot_id, f_idx, round(f_idx / fps, 2)))

    if len(sample_plan) > max_total_frames:
        indices = [int(i * len(sample_plan) / max_total_frames) for i in range(max_total_frames)]
        sample_plan = [sample_plan[i] for i in indices]

    keyframes: list[tuple[str, float, bytes]] = []
    for shot_id, frame_idx, ts in sample_plan:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        if w > target_width:
            scale = target_width / float(w)
            frame = cv2.resize(frame, (target_width, max(2, int(h * scale))))
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok_enc:
            keyframes.append((shot_id, ts, buf.tobytes()))

    cap.release()
    return keyframes


def validate_qwen_box_2d(box: Any) -> list[int] | None:
    """Validate Qwen [x_min, y_min, x_max, y_max] (0..1000) and drop boxes < 40px wide/tall."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x_min, y_min, x_max, y_max = [int(round(float(v))) for v in box]
    except (TypeError, ValueError):
        return None
    if not (0 <= x_min < x_max <= 1000 and 0 <= y_min < y_max <= 1000):
        return None
    if (x_max - x_min) < 40 or (y_max - y_min) < 40:
        return None
    return [x_min, y_min, x_max, y_max]


def _median_box_2d(boxes: list[Any]) -> list[int] | None:
    """Stabilize static-shot bounding boxes using median across valid [x_min, y_min, x_max, y_max] frames."""
    valid = [vb for b in boxes if (vb := validate_qwen_box_2d(b)) is not None]
    if not valid:
        return None
    med = [int(round(median(b[i] for b in valid))) for i in range(4)]
    return validate_qwen_box_2d(med)


def box_2d_to_pixels(box_2d: list[int], width: int, height: int) -> list[int]:
    """Convert Qwen normalized [x_min, y_min, x_max, y_max] (0-1000) to [x1, y1, x2, y2] pixels."""
    x_min, y_min, x_max, y_max = box_2d
    x1 = max(0, min(width - 2, int(round(x_min / 1000.0 * width))))
    y1 = max(0, min(height - 2, int(round(y_min / 1000.0 * height))))
    x2 = max(x1 + 2, min(width, int(round(x_max / 1000.0 * width))))
    y2 = max(y1 + 2, min(height, int(round(y_max / 1000.0 * height))))
    return [x1, y1, x2, y2]


def _extract_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e != -1:
            text = text[s : e + 1]
    return json.loads(text)


def _face_count_heuristic_decisions(
    clip_path: Path,
    shots: list[ShotBoundary],
) -> dict[str, ShotLayoutDecision]:
    """Zero-API fallback: classify SPLIT if >=2 Haar faces appear simultaneously far apart in >=50% frames."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return {s.shot_id: ShotLayoutDecision(s.shot_id, "TRACK", reason="face_heuristic") for s in shots}

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    decisions: dict[str, ShotLayoutDecision] = {}

    for shot in shots:
        sf = max(0, min(total_frames - 1, shot.start_frame or int(shot.start * fps)))
        ef = max(sf + 1, min(total_frames, shot.end_frame or int(shot.end * fps)))
        sample_idxs = [min(total_frames - 1, int(sf + (k + 0.5) / 3 * (ef - sf))) for k in range(3)]
        two_face_hits = 0
        checked = 0
        for f_idx in sample_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            checked += 1
            w = frame.shape[1]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
            if len(faces) >= 2:
                xs = sorted(x + fw / 2.0 for (x, _y, fw, _fh) in faces)
                if (xs[-1] - xs[0]) > w * 0.35:
                    two_face_hits += 1

        ratio = (two_face_hits / checked) if checked > 0 else 0.0
        layout: LayoutType = "SPLIT" if ratio >= 0.5 else "TRACK"
        decisions[shot.shot_id] = ShotLayoutDecision(
            shot_id=shot.shot_id,
            layout=layout,
            two_speakers_simultaneous_ratio=round(ratio, 2),
            has_headroom_portrait=(layout == "TRACK"),
            reason="face_count_heuristic",
        )
    cap.release()
    return decisions


async def route_shot_layouts(
    clip_path: Path,
    shots: list[ShotBoundary],
    settings: Settings | None = None,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
    pre_sampled_keyframes: list[tuple[str, float, bytes]] | None = None,
    pre_sampled_heuristic_decisions: dict[str, ShotLayoutDecision] | None = None,
    content_domain: str | None = None,
) -> tuple[dict[str, ShotLayoutDecision], str]:
    """Classify each shot into TRACK | SPLIT | SCREENCAST | GAMING | WIDE_BLUR via Qwen VLM."""
    settings = settings or get_settings()
    if not shots:
        return {}, "face_count_heuristic"

    keyframes = (
        pre_sampled_keyframes
        if pre_sampled_keyframes is not None
        else sample_shot_keyframes(clip_path, shots, max_total_frames=12, target_width=768)
    )
    if not keyframes or (not settings.openrouter_api_key and vlm_transport is None):
        if pre_sampled_heuristic_decisions is not None:
            return pre_sampled_heuristic_decisions, "face_count_heuristic"
        return _face_count_heuristic_decisions(clip_path, shots), "face_count_heuristic"

    shot_summary = ", ".join(f"{s.shot_id} ({s.start:.1f}s-{s.end:.1f}s)" for s in shots)
    domain_note = ""
    if content_domain in ("movie_drama_scene", "cartoon_animation", "standup_comedy"):
        domain_note = (
            f"\nCONTENT DOMAIN ({content_domain}): Prefer tight TRACK crop on the speaking/reacting character for single-subject shots; "
            "use SPLIT when 2 faces dialogue side-by-side cleanly, and ONLY pick WIDE_BLUR when wide slapstick/multi-actor action cannot fit inside a single 9:16 frame.\n"
        )
    prompt_text = (
        "You are an elite viral short-form video layout director converting 16:9 video shots into engaging 9:16 vertical layouts.\n"
        f"Shots in this clip: {shot_summary}.{domain_note}\n"
        "For EACH shot_id, choose exactly ONE layout from:\n"
        "- TRACK: DEFAULT FOR PEOPLE TALKING — single speaker, shot-reverse-shot dialogue, OR comedy/podcast panel tables (tight vertical portrait crop tracking the active speaker beats blurry letterbox every time!).\n"
        "- SPLIT: ONLY when two distinct people are having back-and-forth dialogue or reacting visibly SIMULTANEOUSLY in >=50% of frames and far apart horizontally (left vs right).\n"
        "- SCREENCAST: presentation slide, code editor, chart, or phone demo with presenter.\n"
        "- GAMING: stationary floating webcam overlay on full-screen gameplay.\n"
        "- WIDE_BLUR: LAST RESORT ONLY for pure scenery, title cards, graphics/slides without a speaker, or fast sports rallies — NEVER pick WIDE_BLUR for podcast/comedy talk panels when someone is speaking.\n\n"
        "IMPORTANT BOUNDING BOX FORMAT: Return Qwen normalized [x_min, y_min, x_max, y_max] integers in 0..1000 "
        "(x first, y second, NOT [y_min, x_min, y_max, x_max]) for SCREENCAST/GAMING/WIDE_BLUR focal regions. "
        "Keep 'reason' under 8 words.\n"
        "Respond strictly as JSON:\n"
        '{"shots": [{"shot_id": "s1", "layout": "TRACK", "two_speakers_simultaneous_ratio": 0.0, '
        '"has_headroom_portrait": true, "frame_boxes": [[x_min, y_min, x_max, y_max]], "reason": "..."}]}'
    )

    content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for shot_id, ts, jpeg_bytes in keyframes:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        content_parts.append({"type": "text", "text": f"Frame for {shot_id} at t={ts:.2f}s:"})
        content_parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )

    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }

    models_to_try = [settings.openrouter_layout_vlm_model]
    if (
        settings.openrouter_layout_vlm_fallback_model
        and settings.openrouter_layout_vlm_fallback_model != settings.openrouter_layout_vlm_model
    ):
        models_to_try.append(settings.openrouter_layout_vlm_fallback_model)

    client_kwargs: dict[str, Any] = {}
    if vlm_transport is not None:
        client_kwargs["transport"] = vlm_transport

    parsed: dict[str, Any] | None = None
    used_model = "face_count_heuristic"
    token_budget = min(1800, max(600, len(shots) * 90))
    async with httpx.AsyncClient(**client_kwargs) as client:
        for model_slug in models_to_try:
            body = {
                "model": model_slug,
                "messages": [{"role": "user", "content": content_parts}],
                "temperature": 0.1,
                "max_tokens": token_budget,
                "response_format": {"type": "json_object"},
                "reasoning": {"effort": "none"},
            }
            try:
                resp = await client.post(url, headers=headers, json=body, timeout=60.0)
                resp.raise_for_status()
                payload_json = resp.json()
                usage = payload_json.get("usage")
                if cost_accumulator is not None and isinstance(usage, dict) and usage.get("cost") is not None:
                    try:
                        cost_accumulator.append(float(usage["cost"]))
                    except (TypeError, ValueError):
                        pass
                raw_content = payload_json["choices"][0]["message"]["content"]
                parsed = _extract_json(raw_content)
                used_model = f"vlm:{model_slug}"
                break
            except Exception as exc:
                logger.warning("Layout VLM %s failed (%s)", model_slug, exc)

    if parsed is None:
        if pre_sampled_heuristic_decisions is not None:
            return pre_sampled_heuristic_decisions, "face_count_heuristic"
        return _face_count_heuristic_decisions(clip_path, shots), "face_count_heuristic"

    decisions: dict[str, ShotLayoutDecision] = {}
    for item in parsed.get("shots", []):
        sid = str(item.get("shot_id", ""))
        layout = str(item.get("layout", "TRACK")).upper()
        if layout not in VALID_LAYOUTS:
            layout = "TRACK"
        ratio = float(item.get("two_speakers_simultaneous_ratio", 0.0))

        # Anti-shot-reverse-shot guard: SPLIT requires >=50% simultaneous two-speaker frames
        if layout == "SPLIT" and ratio < 0.5:
            layout = "TRACK"

        raw_boxes = item.get("frame_boxes") or []
        if not raw_boxes and isinstance(item.get("box_2d"), list):
            raw_boxes = [item["box_2d"]]
        med_box = _median_box_2d(raw_boxes)

        has_headroom = bool(item.get("has_headroom_portrait", layout == "TRACK"))
        if layout != "TRACK":
            has_headroom = False

        decisions[sid] = ShotLayoutDecision(
            shot_id=sid,
            layout=layout,  # type: ignore[arg-type]
            two_speakers_simultaneous_ratio=ratio,
            box_2d=med_box,
            reason=str(item.get("reason", "")),
            has_headroom_portrait=has_headroom,
            sampled_frame_boxes=[vb for b in raw_boxes if (vb := validate_qwen_box_2d(b)) is not None],
        )

    for shot in shots:
        if shot.shot_id not in decisions:
            decisions[shot.shot_id] = ShotLayoutDecision(
                shot_id=shot.shot_id,
                layout="TRACK",
                reason="default_fallback",
            )

    return decisions, used_model
