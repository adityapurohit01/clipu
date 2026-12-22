"""Central Deterministic Showrunner Join Resolver & ClipEDL -> Manifest Compiler."""

from __future__ import annotations

import logging
from typing import Any, Callable, Sequence

from backend.config import Settings, get_settings
from worker.content_policy import (
    adapt_look_to_policy,
    get_content_policy,
    normalize_content_domain,
    summarize_effective_capabilities,
)
from worker.edl_schema import (
    ApprovalRow,
    AudioPlan,
    BriefConstraints,
    CaptionBurst,
    ClipEDL,
    CriticScorecard,
    HookPlan,
    MographCue,
    SfxCue,
    VisualBeat,
)
from worker.editorial_agents import (
    CaptionArtResult,
    RhythmPlanResult,
    _resolve_constrained_template_arc,
)
from worker.font_registry import canvas_safe_rect
from worker.hook_architect import _clamp_hook_bar_text
from worker.look_presets import LookPresetConfig, resolve_look_preset
from worker.manifest import (
    BrollBeatSpec,
    ClipManifest,
    DepthHeroBeat,
    SceneLayoutMap,
    TextLayoutConfig,
)
from worker.spatial_layout import compute_smart_text_layout

logger = logging.getLogger(__name__)


def compute_ad_disclosure_duration(clip_duration: float) -> float:
    """ASCI / FTC disclosure duration rule: >=3s (<=15s), >=dur/3 (15..120s), full clip (>=120s)."""
    dur = max(0.5, float(clip_duration))
    if dur <= 15.0:
        return min(dur, 3.0)
    if dur < 120.0:
        return round(dur / 3.0, 2)
    return dur


def _is_non_portrait_or_split(
    manifest: ClipManifest,
    scene_layout_map: SceneLayoutMap | None,
) -> bool:
    if not bool(manifest.has_headroom_portrait):
        return True
    shots = list(manifest.shots or [])
    tot_dur = sum(max(0.0, float(s.end) - float(s.start)) for s in shots)
    if tot_dur > 0.0:
        non_port_dur = sum(
            max(0.0, float(s.end) - float(s.start))
            for s in shots
            if s.layout in ("SPLIT", "SCREENCAST", "GAMING")
        )
        if (non_port_dur / tot_dur) > 0.5:
            return True
    elif any(sh.layout in ("SPLIT", "SCREENCAST", "GAMING") for sh in shots):
        return True
    if scene_layout_map is not None and scene_layout_map.segments:
        seg_tot = sum(max(0.0, float(seg.end_sec) - float(seg.start_sec)) for seg in scene_layout_map.segments)
        if seg_tot > 0.0:
            seg_np = sum(
                max(0.0, float(seg.end_sec) - float(seg.start_sec))
                for seg in scene_layout_map.segments
                if seg.layout in ("SPLIT", "SCREENCAST", "GAMING")
            )
            if (seg_np / seg_tot) > 0.5:
                return True
    return False


def _cue_overlaps_non_portrait_shot(
    start_sec: float,
    end_sec: float,
    manifest: ClipManifest,
    scene_layout_map: SceneLayoutMap | None,
) -> bool:
    for sh in manifest.shots or []:
        if sh.layout in ("SPLIT", "SCREENCAST", "GAMING"):
            if min(end_sec, float(sh.end)) - max(start_sec, float(sh.start)) > 0.15:
                return True
    if scene_layout_map is not None:
        for seg in scene_layout_map.segments or []:
            if seg.layout in ("SPLIT", "SCREENCAST", "GAMING"):
                if min(end_sec, float(seg.end_sec)) - max(start_sec, float(seg.start_sec)) > 0.15:
                    return True
    return False


def _enforce_edl_invariants(
    *,
    edl: ClipEDL,
    look: LookPresetConfig,
    manifest: ClipManifest,
    scene_layout_map: SceneLayoutMap | None,
) -> ClipEDL:
    """Deterministically resolve and clamp all editorial invariants against SceneLayoutMap & canvas_safe_rect."""
    dur = max(0.5, float(edl.duration_sec))
    out_w = int(manifest.output_video.width or 1080)
    out_h = int(manifest.output_video.height or 1920)
    _ = canvas_safe_rect(out_w, out_h)

    policy = get_content_policy(edl.content_domain or edl.genre)
    eff_look = adapt_look_to_policy(look, policy)
    allowed_prim_set = set(policy.allowed_mograph_primitives)
    non_portrait = _is_non_portrait_or_split(manifest, scene_layout_map) or (not policy.allow_portrait_matting)

    # 1. Hook bar text clamp (<= 6 words, <= 42 chars; off when policy disables hook bar)
    if policy.hook_bar_policy == "off":
        edl.hook_plan.hook_bar_text = ""
    else:
        edl.hook_plan.hook_bar_text = _clamp_hook_bar_text(edl.hook_plan.hook_bar_text)

    # 2. Deduplicate behind-head words & enforce SPLIT / non-portrait / ContentPolicy bans
    seen_words: set[str] = set()
    behind_count = 0
    if policy.max_behind_head_words <= 0:
        max_behind = 0
    elif eff_look.matting_requirement == "full_behind":
        max_behind = max(1, min(99, int(policy.max_behind_head_words) if policy.domain in ("standup_comedy", "music_video") else 99))
    else:
        max_behind = max(0, min(int(policy.max_behind_head_words), int(eff_look.mograph.max_behind_head_beats or 3)))
    cleaned_cues: list[MographCue] = []
    music_ui_ban = {"landing_page_card_dive", "frosted_glass_card", "typing_search_bar", "checklist_and_rolling_numbers", "cursor_button_click", "trend_line_cutaway"}
    for cue in sorted(edl.mograph_cues, key=lambda c: (c.start, c.end)):
        if cue.primitive not in allowed_prim_set:
            continue
        if (edl.genre == "music" or policy.domain == "music_video") and cue.primitive in music_ui_ban:
            continue
        if cue.primitive in ("blurred_pull_quote", "landing_page_card_dive", "trend_line_cutaway") or (
            cue.primitive == "frosted_glass_card" and str(cue.params.get("variant") or "") in ("flow_comparison", "spiral_cutaway")
        ):
            cue = cue.model_copy(update={"layer": "interstitial"})
        s = round(max(0.0, min(dur - 0.15, float(cue.start))), 3)
        e = round(min(dur, max(s + 0.25, float(cue.end))), 3)
        if e - s < 0.25:
            continue

        if cue.primitive == "behind_head_word":
            txt = " ".join(str(cue.params.get("text") or "").split()).strip()
            norm_tok = txt.lower()
            if not norm_tok or norm_tok in seen_words:
                continue
            seen_words.add(norm_tok)

        if cue.layer == "behind_head":
            if non_portrait or _cue_overlaps_non_portrait_shot(s, e, manifest, scene_layout_map):
                # Downgrade behind-head graphics on SPLIT/SCREENCAST/GAMING/low-headroom/banned domains
                continue
            if behind_count >= max_behind:
                continue
            behind_count += 1

        is_lyric_pull = (
            policy.domain == "music_video"
            and cue.primitive == "blurred_pull_quote"
            and str(cue.params.get("variant") or "") != "aurora_title_card"
        )
        if cue.layer == "interstitial" and not is_lyric_pull and (not eff_look.allows_cutaways or not policy.allow_cutaways):
            continue

        cleaned_cues.append(cue.model_copy(update={"start": s, "end": e}))
    edl.mograph_cues = cleaned_cues

    # 3. Enforce B-roll / cutaway rules against depth_hero, 0..3.5s, policy.allow_cutaways, & <=2 per 60s
    depth_spans = [(c.start, c.end) for c in cleaned_cues if c.layer == "behind_head"]
    allow_cut = bool(eff_look.allows_cutaways and policy.allow_cutaways)
    max_broll = max(1, int((dur / 60.0) * 2.0 + 0.999)) if allow_cut else 0
    broll_used = 0
    cleaned_beats: list[VisualBeat] = []
    for b in sorted(edl.visual_beats, key=lambda x: (x.start, x.end)):
        bs = round(max(0.0, min(dur - 0.2, float(b.start))), 3)
        be = round(min(dur, max(bs + 0.25, float(b.end))), 3)
        if b.beat_type == "depth_hero" and non_portrait:
            b = b.model_copy(update={"beat_type": "zoom_punch_in", "layer": "foreground"})
        if b.beat_type == "mograph" and not cleaned_cues:
            b = b.model_copy(update={"beat_type": "zoom_punch_in", "layer": "foreground"})
        if b.beat_type == "broll":
            if not allow_cut or bs < 3.5 or broll_used >= max_broll:
                continue
            if any(not (be <= ds - 0.1 or bs >= de + 0.1) for ds, de in depth_spans):
                continue
            broll_used += 1
        cleaned_beats.append(b.model_copy(update={"start": bs, "end": be}))
    edl.visual_beats = cleaned_beats

    # 4. Audio & SFX policy clamps
    if not policy.allow_synthetic_music_bed:
        edl.audio_plan.music_mood = "none"
        edl.audio_plan.audio_vacuums = []
    if not policy.allow_audio_vacuum:
        edl.audio_plan.audio_vacuums = []
    if policy.sfx_policy == "none":
        edl.audio_plan.sfx_cues = []
    elif policy.sfx_policy == "sparse_comedy":
        edl.audio_plan.sfx_cues = list(edl.audio_plan.sfx_cues)[:1]

    edl.effective_capabilities = summarize_effective_capabilities(policy, eff_look)

    # 4. Clamp power_words <= 20% of total words across caption bursts
    total_words = sum(max(1, len(cb.text.split())) for cb in edl.caption_bursts)
    max_pw = max(1, int(total_words * 0.20))
    pw_used = 0
    clamped_bursts: list[CaptionBurst] = []
    for cb in edl.caption_bursts:
        kept_pw: list[str] = []
        for pw in cb.power_words:
            if pw_used < max_pw:
                kept_pw.append(pw)
                pw_used += 1
        clamped_bursts.append(cb.model_copy(update={"power_words": kept_pw}))
    edl.caption_bursts = clamped_bursts

    # 5. Enforce SFX spacing >= 7.0s (except teaser_seam whoosh)
    sorted_sfx = sorted(edl.audio_plan.sfx_cues, key=lambda x: x.time_sec)
    kept_sfx: list[SfxCue] = []
    last_non_seam_t = -10.0
    for sc in sorted_sfx:
        if sc.reason == "teaser_seam":
            kept_sfx.append(sc)
            continue
        if sc.time_sec - last_non_seam_t >= 7.0:
            kept_sfx.append(sc)
            last_non_seam_t = sc.time_sec
    edl.audio_plan.sfx_cues = kept_sfx

    # 6. Build Pre-Bake Approval Table
    rows: list[ApprovalRow] = []
    for cue in edl.mograph_cues:
        kind = "behind_head_word" if cue.primitive == "behind_head_word" else (
            "pull_quote" if cue.primitive == "blurred_pull_quote" else (
                "cutaway" if cue.layer == "interstitial" else "scene"
            )
        )
        rows.append(
            ApprovalRow(
                id=cue.id,
                time_range=f"{cue.start:.1f}s-{cue.end:.1f}s",
                start=cue.start,
                end=cue.end,
                kind=kind,  # type: ignore[arg-type]
                text=str(cue.params.get("text") or cue.params.get("title") or cue.primitive),
                primitive=cue.primitive,
                enabled=True,
            )
        )
    edl.approval_table = rows
    return edl


def compile_edl_to_manifest(
    *,
    edl: ClipEDL,
    manifest: ClipManifest,
    look: LookPresetConfig,
    scene_layout_map: SceneLayoutMap | None,
) -> tuple[ClipManifest, TextLayoutConfig]:
    """Compile validated ClipEDL into ClipManifest + TextLayoutConfig cleanly."""
    policy = get_content_policy(edl.content_domain or edl.genre)
    eff_look = adapt_look_to_policy(look, policy)
    non_portrait = _is_non_portrait_or_split(manifest, scene_layout_map) or (not policy.allow_portrait_matting)

    if policy.hook_bar_policy == "off":
        manifest.on_screen_hook = ""
        manifest.show_hook_banner = False
    elif edl.hook_plan.hook_bar_text:
        manifest.on_screen_hook = edl.hook_plan.hook_bar_text

    # Lock explicit Single Style or Multi-Pick Auto template_id/template_arc cleanly when selected
    eff_tmode = (manifest.captions.template_mode or "auto").strip().lower()
    eff_tid = (manifest.captions.template_id or "auto").strip()
    if eff_tmode == "single" and eff_tid and eff_tid != "auto":
        edl.template_arc = {"hook": eff_tid, "body": eff_tid, "climax": eff_tid}
    elif eff_tmode == "auto_preferred" and manifest.captions.preferred_template_ids:
        edl.template_arc = _resolve_constrained_template_arc(
            edl.template_arc,
            look=eff_look,
            template_mode=eff_tmode,
            template_id=eff_tid,
            preferred_template_ids=manifest.captions.preferred_template_ids,
        )

    # Map behind_head_word cues into DepthHeroBeat for backward-compatible WebGL2 proxy & libass fallback
    bh_beats: list[DepthHeroBeat] = []
    allow_single_classic_depth = True
    if eff_tmode == "single" and eff_tid not in ("", "auto") and eff_look.preset_id == "classic":
        from worker.templates.registry import resolve_template_for_clip

        allow_single_classic_depth = bool(
            resolve_template_for_clip(
                eff_tid, manifest.captions.preset, manifest.captions.template_overrides
            ).style.has_depth_hero
        )
    if allow_single_classic_depth:
        for cue in edl.mograph_cues:
            if cue.primitive == "behind_head_word" and cue.layer == "behind_head" and not non_portrait:
                txt = str(cue.params.get("text") or "").strip()
                if txt:
                    bh_beats.append(
                        DepthHeroBeat(
                            text=txt,
                            start_sec=cue.start,
                            end_sec=cue.end,
                            emphasis="hook" if cue.start < 4.0 else "punchline",
                            template_id=eff_tid if (eff_tmode == "single" and eff_tid != "auto") else (manifest.captions.template_id or "eclipse_depth"),
                        )
                    )
    if bh_beats and policy.allow_portrait_matting:
        manifest.depth_hero_beats = bh_beats
    elif not policy.allow_portrait_matting:
        manifest.depth_hero_beats = []
        manifest.depth_applied = False
        manifest.depth_fallback_reason = "non_human_animation" if policy.domain == "cartoon_animation" else "domain_policy_disabled"
    elif non_portrait:
        manifest.depth_hero_beats = []
        manifest.depth_applied = False
        if not manifest.depth_fallback_reason:
            manifest.depth_fallback_reason = "non_portrait_layout"

    # Persist Look Preset + Studio/Mograph/Audio metadata inside template_overrides cleanly
    ov = dict(manifest.captions.template_overrides or {})
    ov["look_preset"] = eff_look.preset_id
    ov["content_domain"] = policy.domain
    ov["is_music_video"] = bool(ov.get("is_music_video") or edl.genre == "music" or policy.domain == "music_video")
    ov["look_accent_color"] = edl.look_accent_color or eff_look.captions.accent_hex
    ov["look_caption_family"] = eff_look.captions.style_family
    ov["look_config"] = eff_look.model_dump()
    ov["disable_virtual_room"] = bool(non_portrait or not policy.allow_virtual_studio)
    ov["mograph_cues"] = [c.model_dump() for c in edl.mograph_cues]
    ov["caption_bursts"] = [b.model_dump() for b in edl.caption_bursts]
    ov["audio_vacuums"] = [v.model_dump() for v in edl.audio_plan.audio_vacuums]
    ov["sfx_cues"] = [s.model_dump() for s in edl.audio_plan.sfx_cues]
    ov["teaser_seam_sec"] = edl.teaser_seam_sec
    ov["opening_photo_paths"] = list(edl.opening_photo_paths or [])

    if edl.brief_constraints.require_ad_disclosure:
        ad_dur = compute_ad_disclosure_duration(edl.duration_sec)
        ov["ad_disclosure"] = {
            "enabled": True,
            "text": edl.brief_constraints.ad_disclosure_text or "#Ad",
            "start_sec": 0.0,
            "end_sec": ad_dur,
        }
    if edl.brief_constraints.brand_logo_path:
        ov["brand_logo_path"] = edl.brief_constraints.brand_logo_path

    manifest.captions.template_overrides = ov

    # Sync power_words emphasis back into manifest.captions.words
    pw_set = {pw.lower() for cb in edl.caption_bursts for pw in cb.power_words}
    if pw_set and manifest.captions.words:
        for w in manifest.captions.words:
            clean_w = "".join(ch for ch in (w.word or "").lower() if ch.isalnum() or "\u0900" <= ch <= "\u097F")
            if clean_w and clean_w in pw_set:
                w.emphasis = True

    tl = compute_smart_text_layout(manifest=manifest, scene_layout_map=scene_layout_map)
    tl.fx.music_bed = edl.audio_plan.music_mood
    if not tl.broll_beats:
        for vb in edl.visual_beats:
            if vb.beat_type == "broll" and vb.enabled:
                tl.broll_beats.append(
                    BrollBeatSpec(
                        id=f"br_{len(tl.broll_beats)+1:03d}",
                        query=vb.query_or_text or vb.label,
                        start_sec=vb.start,
                        end_sec=vb.end,
                    )
                )
    manifest.text_layout = tl
    return manifest, tl


async def orchestrate_clip_edl(
    *,
    job_id: str,
    clip_id: str,
    manifest: ClipManifest,
    scene_layout_map: SceneLayoutMap | None,
    rhythm_res: RhythmPlanResult,
    caption_res: CaptionArtResult,
    audio_plan: AudioPlan,
    hook_plan: HookPlan,
    genre: str = "podcast",
    content_domain: str | None = None,
    content_domain_reason: str = "",
    climax_ts: float | None = None,
    ending_type: str = "takeaway",
    look_preset: str = "classic",
    look_accent_color: str | None = None,
    look_subformat: str | None = None,
    output_aspect: str = "9:16",
    opening_photo_paths: Sequence[str] = (),
    teaser_seam_sec: float | None = None,
    brief_constraints: BriefConstraints | None = None,
    brand_kit_override: dict[str, Any] | None = None,
    custom_look_dict: dict[str, Any] | None = None,
    template_mode: str | None = None,
    template_id: str | None = None,
    preferred_template_ids: Sequence[str] = (),
    critic_pass_a_fn: Callable[..., Any] | None = None,
    rerun_specialists_fn: Callable[..., Any] | None = None,
    settings: Settings | None = None,
) -> tuple[ClipEDL, ClipManifest, TextLayoutConfig]:
    """Central Deterministic Showrunner Join Resolver + Optional Critic Pass A Single-Retry Loop."""
    settings = settings or get_settings()
    resolved_domain = normalize_content_domain(content_domain or genre)
    policy = get_content_policy(resolved_domain)
    raw_look = resolve_look_preset(
        look_preset,
        custom_look_dict=custom_look_dict,
        brand_kit_override=brand_kit_override,
        accent_color_override=look_accent_color,
        fallback_domain=resolved_domain,
    )
    look = adapt_look_to_policy(raw_look, policy)
    dur = max(
        0.5,
        max((s.end for s in (manifest.shots or [])), default=0.0),
        max((w.end for w in (manifest.captions.words or [])), default=0.0),
    )

    valid_genres = {
        "comedy", "podcast", "educational", "debate", "gaming", "vlog", "explainer", "music",
        "podcast_talk", "educational_explainer", "standup_comedy", "movie_drama_scene",
        "cartoon_animation", "music_video", "vlog_story",
    }
    edl = ClipEDL(
        clip_id=clip_id,
        job_id=job_id,
        genre=genre if genre in valid_genres else resolved_domain,  # type: ignore[arg-type]
        content_domain=resolved_domain,
        content_domain_reason=content_domain_reason or policy.look_adaptation_note[:160],
        language=manifest.language,
        duration_sec=round(dur, 3),
        climax_ts=climax_ts,
        ending_type=ending_type if ending_type in ("punchline", "takeaway", "cliffhanger", "reaction") else "takeaway",  # type: ignore[arg-type]
        look_preset=look.preset_id,
        look_accent_color=look_accent_color or look.captions.accent_hex,
        look_subformat=look_subformat or look.default_subformat,
        output_aspect=output_aspect if output_aspect in ("9:16", "1:1", "16:9") else "9:16",  # type: ignore[arg-type]
        opening_photo_paths=list(opening_photo_paths or []),
        teaser_seam_sec=teaser_seam_sec,
        hook_plan=hook_plan,
        visual_beats=list(rhythm_res.visual_beats),
        mograph_cues=list(rhythm_res.mograph_cues),
        caption_bursts=list(caption_res.caption_bursts),
        template_arc=_resolve_constrained_template_arc(
            caption_res.template_arc,
            look=look,
            template_mode=template_mode or manifest.captions.template_mode,
            template_id=template_id or manifest.captions.template_id,
            preferred_template_ids=preferred_template_ids or manifest.captions.preferred_template_ids,
        ),
        audio_plan=audio_plan,
        brief_constraints=brief_constraints or BriefConstraints(),
    )

    edl = _enforce_edl_invariants(edl=edl, look=look, manifest=manifest, scene_layout_map=scene_layout_map)

    if critic_pass_a_fn is not None:
        scorecard: CriticScorecard = await critic_pass_a_fn(edl=edl, manifest=manifest, scene_layout_map=scene_layout_map, look=look)
        edl.critic_pass_a = scorecard
        if not scorecard.passed and edl.revision_count == 0 and rerun_specialists_fn is not None:
            edl = await rerun_specialists_fn(edl=edl, failing_agents=scorecard.failing_agents)
            edl.revision_count = 1
            edl = _enforce_edl_invariants(edl=edl, look=look, manifest=manifest, scene_layout_map=scene_layout_map)
            edl.critic_pass_a = await critic_pass_a_fn(edl=edl, manifest=manifest, scene_layout_map=scene_layout_map, look=look)

    compiled_manifest, tl = compile_edl_to_manifest(
        edl=edl,
        manifest=manifest,
        look=look,
        scene_layout_map=scene_layout_map,
    )
    return edl, compiled_manifest, tl
