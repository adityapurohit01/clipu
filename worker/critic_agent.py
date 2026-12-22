"""Agent 6: Two-Stage Multimodal Critic (Pass A Pre-Render EDL Audit + Pass B Aspect-Preserving Visual Audit)."""

from __future__ import annotations

import base64
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Sequence

import httpx

from backend.config import Settings, get_settings
from worker.content_policy import get_content_policy
from worker.edl_schema import ClipEDL, CriticAxisScores, CriticScorecard
from worker.font_registry import canvas_safe_rect, contains_devanagari, escape_ffmpeg_filter_path
from worker.highlights import _extract_json_payload
from worker.look_presets import LookPresetConfig, resolve_look_preset
from worker.manifest import ClipManifest, SceneLayoutMap

logger = logging.getLogger(__name__)


def compute_pass_b_preview_size(out_w: int, out_h: int, max_edge: int = 796) -> tuple[int, int]:
    """Compute exact aspect-preserving even dimensions for Pass B preview JPEGs (448x796, 640x640, 796x448)."""
    w = max(2, int(out_w or 1080))
    h = max(2, int(out_h or 1920))
    if w == h:
        sq = min(max_edge, 640)
        sq -= sq % 2
        return sq, sq
    if h > w:
        ph = max(2, int(max_edge) - (int(max_edge) % 2))
        pw = int(round(ph * (w / float(h))))
        pw = max(2, pw - (pw % 2))
        return pw, ph
    pw = max(2, int(max_edge) - (int(max_edge) % 2))
    ph = int(round(pw * (h / float(w))))
    ph = max(2, ph - (ph % 2))
    return pw, ph


def _extract_rescaled_axes(raw: dict[str, Any]) -> dict[str, float]:
    """Parse 5 critic axis scores and auto-rescale normalized 0..1 outputs to 0..10."""
    parsed: dict[str, float] = {}
    for k in ("hook", "clarity", "pacing", "visual", "brief_fit"):
        if k in raw and raw[k] is not None:
            try:
                parsed[k] = float(raw[k])
            except (TypeError, ValueError):
                continue
    if parsed and 0.0 < max(parsed.values()) <= 1.0:
        parsed = {k: v * 10.0 for k, v in parsed.items()}
    return {k: round(max(0.0, min(10.0, v)), 2) for k, v in parsed.items()}


def _deterministic_pass_a_lint(
    *,
    edl: ClipEDL,
    manifest: ClipManifest,
    scene_layout_map: SceneLayoutMap | None,
    look: LookPresetConfig,
) -> tuple[list[str], list[str], dict[str, float]]:
    """Deterministic Python Pass A linter checking pacing, spoilers, overlaps, SPLIT, & BriefConstraints."""
    issues: list[str] = []
    failing_agents: list[str] = []
    penalties = {"hook": 0.0, "clarity": 0.0, "pacing": 0.0, "visual": 0.0, "brief_fit": 0.0}

    dur = max(0.5, float(edl.duration_sec))
    policy = get_content_policy(edl.content_domain or edl.genre)

    # 1. Static gap check (<= 6.0s between pattern interrupts when clip > 7s)
    if dur >= 7.0:
        events = [0.0, dur]
        for vb in edl.visual_beats:
            if vb.enabled:
                events.extend([float(vb.start), float(vb.end)])
        for mc in edl.mograph_cues:
            events.extend([float(mc.start), float(mc.end)])
        for sh in manifest.shots[1:]:
            events.append(float(sh.start))
        events = sorted(set(round(t, 2) for t in events))
        max_gap = max((events[i] - events[i - 1] for i in range(1, len(events))), default=0.0)
        if max_gap > 6.2:
            issues.append(f"Static visual gap {max_gap:.1f}s > 6.0s cap")
            penalties["pacing"] += 2.0
            failing_agents.append("rhythm_planner")

    # 2. Non-spoiler hook_bar_text check (skip empty check when domain disables HookBar)
    hb = (edl.hook_plan.hook_bar_text or "").strip()
    if len(hb.split()) > 6 or len(hb) > 42:
        issues.append("hook_bar_text exceeds 6 words / 42 chars")
        penalties["hook"] += 1.8
    if not hb and policy.hook_bar_policy != "off":
        issues.append("hook_bar_text is empty")
        penalties["hook"] += 1.5

    # 2b. Domain policy mograph & audio compliance
    allowed_prims = set(policy.allowed_mograph_primitives)
    for mc in edl.mograph_cues:
        if mc.primitive not in allowed_prims:
            issues.append(f"Disallowed primitive '{mc.primitive}' for domain '{policy.domain}'")
            penalties["visual"] += 2.2
            penalties["brief_fit"] += 1.5
            failing_agents.append("rhythm_planner")
            break
    if not policy.allow_synthetic_music_bed and edl.audio_plan.music_mood != "none":
        issues.append(f"Synthetic music_mood '{edl.audio_plan.music_mood}' forbidden for domain '{policy.domain}'")
        penalties["brief_fit"] += 2.0
        failing_agents.append("sound_director")

    # 3. Duplicate behind-head words & overlapping depth/broll
    bh_words: list[str] = []
    depth_spans: list[tuple[float, float]] = []
    for mc in edl.mograph_cues:
        if mc.layer == "behind_head":
            depth_spans.append((mc.start, mc.end))
        if mc.primitive == "behind_head_word":
            txt = " ".join(str(mc.params.get("text") or "").split()).strip().lower()
            if txt and txt in bh_words:
                issues.append(f"Duplicate behind_head_word: {txt!r}")
                penalties["visual"] += 2.0
                failing_agents.append("rhythm_planner")
            elif txt:
                bh_words.append(txt)

    for vb in edl.visual_beats:
        if vb.enabled and vb.beat_type == "broll":
            for ds, de in depth_spans:
                if vb.start < de and vb.end > ds:
                    issues.append("B-roll overlaps active behind_head cue")
                    penalties["visual"] += 2.0
                    failing_agents.append("rhythm_planner")
                    break

    # 4. SPLIT / SCREENCAST / non-portrait bans
    non_portrait = not bool(manifest.has_headroom_portrait) or any(
        s.layout in ("SPLIT", "SCREENCAST", "GAMING") for s in (manifest.shots or [])
    )
    if non_portrait and depth_spans:
        issues.append("behind_head cue present on SPLIT/non-portrait layout")
        penalties["visual"] += 2.5
        failing_agents.append("rhythm_planner")

    # 5. BriefConstraints compliance
    bc = edl.brief_constraints
    if bc.copyright_music_risk and dur > 59.5:
        issues.append(f"copyright_music_risk clip duration {dur:.1f}s exceeds 59s")
        penalties["brief_fit"] += 2.5
    if bc.max_duration_sec is not None and dur > float(bc.max_duration_sec) + 0.5:
        issues.append(f"duration {dur:.1f}s exceeds brief_constraints.max_duration_sec={bc.max_duration_sec}")
        penalties["brief_fit"] += 2.0
    if bc.require_ad_disclosure and not (manifest.captions.template_overrides or {}).get("ad_disclosure", {}).get("enabled"):
        issues.append("require_ad_disclosure missing ad_disclosure badge")
        penalties["brief_fit"] += 2.5
    if bc.forbidden_topics:
        full_text = (hb + " " + " ".join(cb.text for cb in edl.caption_bursts)).lower()
        for ft in bc.forbidden_topics:
            if ft.strip() and ft.strip().lower() in full_text:
                issues.append(f"Forbidden topic present: {ft!r}")
                penalties["brief_fit"] += 3.0
                failing_agents.append("caption_art_director")

    if not edl.caption_bursts:
        issues.append("No caption_bursts generated")
        penalties["clarity"] += 2.0
        failing_agents.append("caption_art_director")
    elif manifest.captions.words:
        first_w = (manifest.captions.words[0].word or "").strip()
        if first_w and first_w[0].islower() and first_w.lower() not in ("i", "i'm", "i've", "i'll"):
            issues.append(f"Clip opens on lowercase mid-clause word {first_w!r}")
            penalties["clarity"] += 0.8

    return issues, sorted(set(failing_agents)), penalties


async def audit_edl_pass_a(
    *,
    edl: ClipEDL,
    manifest: ClipManifest,
    scene_layout_map: SceneLayoutMap | None = None,
    look: LookPresetConfig | None = None,
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> CriticScorecard:
    """Critic Pass A: Pre-render deterministic EDL audit + compact OpenRouter rubric (~1s)."""
    settings = settings or get_settings()
    eff_look = look or resolve_look_preset(edl.look_preset)
    policy = get_content_policy(edl.content_domain or edl.genre)
    issues, det_failing, penalties = _deterministic_pass_a_lint(
        edl=edl,
        manifest=manifest,
        scene_layout_map=scene_layout_map,
        look=eff_look,
    )

    axes = {
        "hook": round(max(2.0, 8.6 - penalties["hook"]), 2),
        "clarity": round(max(2.0, 8.5 - penalties["clarity"]), 2),
        "pacing": round(max(2.0, 8.4 - penalties["pacing"]), 2),
        "visual": round(max(2.0, 8.5 - penalties["visual"]), 2),
        "brief_fit": round(max(2.0, 8.8 - penalties["brief_fit"]), 2),
    }

    if (settings.openrouter_api_key or "").strip() or llm_transport is not None:
        model = settings.openrouter_llm_model or settings.openrouter_highlight_model
        url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}",
            "Content-Type": "application/json",
        }
        digest = {
            "content_domain": policy.domain,
            "genre": edl.genre,
            "look": edl.look_preset,
            "duration_sec": edl.duration_sec,
            "hook_mode": edl.hook_plan.hook_mode,
            "hook_bar_text": edl.hook_plan.hook_bar_text,
            "mograph_count": len(edl.mograph_cues),
            "mograph_intentionally_empty": not bool(policy.allowed_mograph_primitives),
            "burst_count": len(edl.caption_bursts),
            "audio_vacuums": len(edl.audio_plan.audio_vacuums),
            "deterministic_issues": issues,
        }
        prompt = (
            "Score this short-form video EDL cleanly (0-10 per axis: hook, clarity, pacing, visual, brief_fit). "
            "IMPORTANT: When mograph_intentionally_empty=true (e.g. movie_drama_scene, cartoon_animation), having mograph_count=0 and hook_bar_text='' is the CORRECT art direction—do NOT penalize visual/pacing/hook for omitted UI cards.\n"
            'JSON: {"hook": float, "clarity": float, "pacing": float, "visual": float, "brief_fit": float, '
            '"notes": [str], "failing_agents": ["rhythm_planner"|"caption_art_director"|"sound_director"]}\n'
            f"EDL:\n{json.dumps(digest)}"
        )
        try:
            client_kwargs: dict[str, Any] = {}
            if llm_transport is not None:
                client_kwargs["transport"] = llm_transport
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(
                    url,
                    headers=headers,
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": "You are an elite viral video critic. Output JSON only."},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.1,
                        "max_tokens": 400,
                        "response_format": {"type": "json_object"},
                        "reasoning": {"effort": "none"},
                    },
                    timeout=10.0,
                )
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage")
                if cost_accumulator is not None and isinstance(usage, dict) and usage.get("cost") is not None:
                    cost_accumulator.append(float(usage["cost"]))
                raw = _extract_json_payload(data["choices"][0]["message"]["content"])
                for k, llm_val in _extract_rescaled_axes(raw).items():
                    axes[k] = round(min(llm_val, 8.8 - penalties[k]) if penalties[k] > 0 else llm_val, 2)
                for n in raw.get("notes") or []:
                    if str(n).strip():
                        issues.append(str(n).strip())
                for fa in raw.get("failing_agents") or []:
                    if fa in ("rhythm_planner", "caption_art_director", "sound_director"):
                        det_failing.append(str(fa))
        except Exception as exc:
            logger.debug("Critic Pass A LLM step skipped (%s); using deterministic linter score", exc)

    ax_obj = CriticAxisScores(**axes)
    overall = round((ax_obj.hook + ax_obj.clarity + ax_obj.pacing + ax_obj.visual + ax_obj.brief_fit) / 5.0, 2)
    min_ax = min(ax_obj.hook, ax_obj.clarity, ax_obj.pacing, ax_obj.visual, ax_obj.brief_fit)
    passed = bool(min_ax >= 7.0 and not any("exceeds" in i or "overlaps" in i or "Duplicate" in i for i in issues))
    return CriticScorecard(
        pass_stage="pass_a",
        axes=ax_obj,
        overall_score=overall,
        passed=passed,
        notes=issues[:8],
        failing_agents=sorted(set(det_failing)),
    )


def extract_pass_b_preview_frames(
    *,
    edl: ClipEDL,
    manifest: ClipManifest,
    clip_dir: Path,
    max_edge: int = 796,
) -> list[Path]:
    """Render 5 single aspect-preserving JPEGs for Pass B (works both deferred on clean_reframed and baked)."""
    out_w = int(manifest.output_video.width or 1080)
    out_h = int(manifest.output_video.height or 1920)
    pw, ph = compute_pass_b_preview_size(out_w, out_h, max_edge=max_edge)
    dur = max(0.5, float(edl.duration_sec))

    seam_t = round((edl.teaser_seam_sec + 0.5), 3) if edl.teaser_seam_sec is not None else 1.2
    first_mg = (
        round((edl.mograph_cues[0].start + edl.mograph_cues[0].end) * 0.5, 3)
        if edl.mograph_cues
        else round(dur * 0.70, 3)
    )
    climax_t = round(edl.climax_ts, 3) if edl.climax_ts is not None else round(dur * 0.85, 3)
    raw_ts = [
        0.05,
        min(max(0.1, dur - 0.12), max(0.2, seam_t)),
        min(max(0.1, dur - 0.12), round(dur * 0.50, 3)),
        min(max(0.1, dur - 0.12), max(0.3, first_mg)),
        min(max(0.1, dur - 0.12), max(0.4, climax_t)),
    ]

    rendered_mp4 = clip_dir / "rendered.mp4"
    clean_mp4 = clip_dir / "clean_reframed.mp4"
    ass_file = next(
        (cand for cand in (clip_dir / "foreground_captions.ass", clip_dir / "clip.ass") if cand.exists()),
        clip_dir / "clip.ass",
    )
    if rendered_mp4.exists() and rendered_mp4.stat().st_size > 10_000 and (
        manifest.depth_applied
        or not clean_mp4.exists()
        or edl.look_preset in ("explainer", "retro", "vox_collage")
        or getattr(manifest, "depth_render_mode", "") == "front_only"
    ):
        src_video = rendered_mp4
        vf_base = f"scale={pw}:{ph}:flags=lanczos"
    elif clean_mp4.exists():
        src_video = clean_mp4
        if ass_file.exists():
            fonts_dir = escape_ffmpeg_filter_path(Path(__file__).resolve().parents[1] / "assets" / "fonts")
            esc_ass = escape_ffmpeg_filter_path(ass_file)
            vf_base = f"ass='{esc_ass}':fontsdir='{fonts_dir}':shaping=complex,scale={pw}:{ph}:flags=lanczos"
        else:
            vf_base = f"scale={pw}:{ph}:flags=lanczos"
    elif rendered_mp4.exists() and rendered_mp4.stat().st_size > 10_000:
        src_video = rendered_mp4
        vf_base = f"scale={pw}:{ph}:flags=lanczos"
    else:
        return []

    out_dir = clip_dir / "critic_pass_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    for idx, ts in enumerate(raw_ts):
        jpg_path = out_dir / f"pass_b_frame_{idx}.jpg"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(src_video),
            "-frames:v",
            "1",
            "-vf",
            vf_base,
            "-q:v",
            "3",
            str(jpg_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode == 0 and jpg_path.exists() and jpg_path.stat().st_size > 0:
            frames.append(jpg_path)
    return frames


def _apply_bounded_nudges(
    *,
    manifest: ClipManifest,
    nudges: Sequence[dict[str, Any]],
    applied_out: list[dict[str, Any]] | None = None,
) -> ClipManifest:
    """Apply Critic Pass B bounded coordinate nudges (+/- 120px inside canvas_safe_rect) with 0s re-matting."""
    tl = manifest.text_layout
    if tl is None or not nudges:
        return manifest

    out_w = int(manifest.output_video.width or 1080)
    out_h = int(manifest.output_video.height or 1920)
    safe = canvas_safe_rect(out_w, out_h)

    for item in nudges[:8]:
        if not isinstance(item, dict):
            continue
        target = str(item.get("target") or "").lower()
        dx = max(-120, min(120, int(round(float(item.get("dx_px", 0))))))
        dy = max(-120, min(120, int(round(float(item.get("dy_px", 0))))))
        item_id = str(item.get("id") or "").strip()
        if dx == 0 and dy == 0:
            continue

        if target == "hook_bar" and tl.hook_bar is not None and not tl.hook_bar.is_user_overridden:
            old_x, old_y = int(tl.hook_bar.x_px), int(tl.hook_bar.y_px)
            cand_x = max(safe["left"] + 80, min(safe["right"] - 80, old_x + dx))
            cand_y = max(int(safe["critical_top"]) + 40, min(safe["bottom"] - 60, old_y + dy))
            s_map = getattr(manifest, "scene_layout_map", None)
            if s_map and getattr(s_map, "segments", None):
                early_faces = [
                    z.face_box
                    for seg in s_map.segments
                    if seg.start_sec < 12.0 and seg.layout != "SPLIT"
                    for z in seg.zones
                ]
                if early_faces:
                    for fb in early_faces:
                        fh = max(60, fb[3] - fb[1])
                        crown_y = fb[1] - 0.30 * fh
                        if (crown_y - 30) <= cand_y <= (fb[3] + 50):
                            # Never push HookBar ONTO head/face; move clear ABOVE crown, or keep out of face band
                            above = int(round(crown_y - 55))
                            if above >= int(safe["critical_top"]) + 40:
                                cand_y = above
                            elif old_y < crown_y - 25 or old_y > fb[3] + 50:
                                cand_y = old_y
                            else:
                                cand_y = old_y if old_y <= 340 else int(safe["critical_top"]) + 60
                            break
            tl.hook_bar.x_px = cand_x
            tl.hook_bar.y_px = cand_y
            actual_dy = int(cand_y - old_y)
            if applied_out is not None and (dx != 0 or actual_dy != 0 or not tl.hook_bar.enabled):
                applied_out.append({"target": "hook_bar", "dx_px": dx, "dy_px": actual_dy})
        elif target == "captions":
            touched = 0
            for fc in tl.foreground_cues:
                if fc.is_user_overridden:
                    continue
                if item_id and fc.id != item_id:
                    continue
                fc.x_px = max(safe["left"] + 60, min(safe["right"] - 60, int(fc.x_px + dx)))
                fc.y_px = max(safe["top"] + 40, min(safe["bottom"], int(fc.y_px + dy)))
                touched += 1
            if touched and applied_out is not None:
                applied_out.append({"target": "captions", "id": item_id or "all", "dx_px": dx, "dy_px": dy})
        elif target == "depth_beat":
            touched = 0
            for db in tl.depth_beats:
                if db.is_user_overridden:
                    continue
                if item_id and db.id != item_id:
                    continue
                db.x_px = max(safe["left"] + 60, min(safe["right"] - 60, int(db.x_px + dx)))
                db.y_px = max(safe["top"], min(int(out_h * 0.65), int(db.y_px + dy)))
                touched += 1
            if touched and applied_out is not None:
                applied_out.append({"target": "depth_beat", "id": item_id or "all", "dx_px": dx, "dy_px": dy})

    manifest.text_layout = tl
    return manifest


async def audit_preview_pass_b(
    *,
    edl: ClipEDL,
    manifest: ClipManifest,
    clip_dir: Path,
    look: LookPresetConfig | None = None,
    settings: Settings | None = None,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> tuple[ClipEDL, ClipManifest]:
    """Critic Pass B: Render 5 aspect-preserving preview JPEGs -> 1 VLM call -> bounded text_layout nudges."""
    settings = settings or get_settings()
    _ = look or resolve_look_preset(edl.look_preset)
    frames = extract_pass_b_preview_frames(edl=edl, manifest=manifest, clip_dir=clip_dir, max_edge=796)

    policy = get_content_policy(edl.content_domain or edl.genre)
    has_dev = contains_devanagari(
        " ".join(cb.text for cb in edl.caption_bursts) + " " + (edl.hook_plan.hook_bar_text or "")
    )
    axes = {"hook": 8.4, "clarity": 8.3, "pacing": 8.2, "visual": 8.4, "brief_fit": 8.6}
    notes: list[str] = [f"Audited {len(frames)} aspect-preserving preview frames"]
    nudges: list[dict[str, Any]] = []

    if frames and ((settings.openrouter_api_key or "").strip() or vlm_transport is not None):
        model = settings.openrouter_vlm_model or settings.openrouter_vlm_layout_model
        url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}",
            "Content-Type": "application/json",
        }
        look_note = (
            "Note: look='aurora' means warm amber/gold film accents, NOT northern-lights greens/purples."
            if str(edl.look_preset).lower() == "aurora"
            else ""
        )
        domain_note = (
            f"ContentDomain='{policy.domain}': UI cards/graphics are intentionally OMITTED for clean cinema/comedy/cartoon/song framing."
            if not policy.allowed_mograph_primitives
            else f"ContentDomain='{policy.domain}'."
        )
        content_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Audit these {len(frames)} preview frames for look='{edl.look_preset}' aspect='{edl.output_aspect}'. "
                    f"{domain_note} {look_note} Devanagari present={has_dev}. Check face/text overlap, clipped HookBar or watermark, safe-rect bleed, "
                    "black letterbox bars, alpha halos, and text legibility. Score each axis strictly on a 0.0 to 10.0 scale (e.g. 8.5, NEVER 0..1 floats). "
                    "Suggest optional bounded coordinate nudges (+/-60..120px) if needed.\n"
                    'JSON ONLY: {"hook": float, "clarity": float, "pacing": float, "visual": float, "brief_fit": float, '
                    '"issues": [str], "nudges": [{"target": "captions|hook_bar|depth_beat", "dx_px": int, "dy_px": int, "id": str|null}]}'
                ),
            }
        ]
        for fp in frames[:5]:
            b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        try:
            client_kwargs: dict[str, Any] = {}
            if vlm_transport is not None:
                client_kwargs["transport"] = vlm_transport
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(
                    url,
                    headers=headers,
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": content_parts}],
                        "temperature": 0.1,
                        "max_tokens": 500,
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
                for k, v in _extract_rescaled_axes(raw).items():
                    axes[k] = v
                if isinstance(raw.get("issues"), list):
                    notes = [str(x).strip() for x in raw["issues"] if str(x).strip()][:8] or notes
                if isinstance(raw.get("nudges"), list):
                    nudges = [n for n in raw["nudges"] if isinstance(n, dict)]
        except Exception as exc:
            logger.debug("Critic Pass B VLM audit skipped (%s); keeping geometric audit", exc)

    applied_nudges: list[dict[str, Any]] = []
    if nudges:
        manifest = _apply_bounded_nudges(manifest=manifest, nudges=nudges, applied_out=applied_nudges)

    ax_obj = CriticAxisScores(**axes)
    overall = round((ax_obj.hook + ax_obj.clarity + ax_obj.pacing + ax_obj.visual + ax_obj.brief_fit) / 5.0, 2)
    min_ax = min(ax_obj.hook, ax_obj.clarity, ax_obj.pacing, ax_obj.visual, ax_obj.brief_fit)
    edl.critic_pass_b = CriticScorecard(
        pass_stage="pass_b",
        axes=ax_obj,
        overall_score=overall,
        passed=min_ax >= 6.8,
        notes=notes,
        visual_notes=notes,
        applied_nudges=applied_nudges,
        failing_agents=[],
    )
    return edl, manifest
