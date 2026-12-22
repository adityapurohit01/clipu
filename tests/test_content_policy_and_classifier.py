"""Tests for Content-Aware Editorial Playbook, Multimodal Classifier & Letterbox Stripping."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from backend.config import Settings
from worker.camera_smoother import solve_camera_shots
from worker.content_classifier import (
    classify_clip_content_domain,
    detect_cinema_letterbox_bounds,
)
from worker.content_policy import (
    CONTENT_PLAYBOOK_MATRIX,
    VALID_CONTENT_DOMAINS,
    adapt_look_to_policy,
    build_agent_capability_brief,
    get_content_policy,
    normalize_content_domain,
)
from worker.critic_agent import audit_edl_pass_a
from worker.edl_schema import AudioPlan, ClipEDL, HookPlan, MographCue
from worker.editorial_agents import (
    CaptionArtResult,
    RhythmPlanResult,
    run_rhythm_planner,
    run_sound_director,
)
from worker.editorial_orchestrator import orchestrate_clip_edl
from worker.hook_architect import plan_hook
from worker.layout_router import ShotLayoutDecision
from worker.look_presets import resolve_look_preset
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    VideoDimensions,
)
from worker.shots import ShotBoundary
from worker.transcribe import TranscriptWord


def test_all_content_domains_and_playbook_invariants() -> None:
    assert set(CONTENT_PLAYBOOK_MATRIX.keys()) == set(VALID_CONTENT_DOMAINS)

    movie = get_content_policy("movie_drama_scene")
    assert movie.allow_jumpcuts is False
    assert movie.allow_teaser_swap is False
    assert movie.allow_synthetic_music_bed is False
    assert movie.allow_cutaways is False
    assert movie.hook_bar_policy == "off"
    assert movie.allowed_mograph_primitives == []

    cartoon = get_content_policy("cartoon_animation")
    assert cartoon.allow_portrait_matting is False
    assert cartoon.allow_teaser_swap is False
    assert cartoon.allow_synthetic_music_bed is False
    assert "landing_page_card_dive" in cartoon.banned_elements

    music = get_content_policy("music_video")
    assert music.allow_jumpcuts is False
    assert music.allow_vocal_denoise is False
    assert music.allow_dereverb is False
    assert music.allow_synthetic_music_bed is False
    assert music.allow_audio_vacuum is False

    standup = get_content_policy("standup_comedy")
    assert standup.allow_jumpcuts is True
    assert standup.min_jumpcut_silence_sec >= 1.2
    assert standup.allow_teaser_swap is False
    assert standup.allow_synthetic_music_bed is False
    assert "landing_page_card_dive" in standup.banned_elements

    podcast = get_content_policy("podcast_talk")
    assert podcast.allow_jumpcuts is True
    assert podcast.allow_teaser_swap is True
    assert "landing_page_card_dive" in podcast.allowed_mograph_primitives

    assert normalize_content_domain("comedy", source_title="Hera Pheri Comedy Movie Scene") == "movie_drama_scene"
    assert normalize_content_domain("comedy", source_title="HardToonz Cartoon Animation") == "cartoon_animation"
    assert normalize_content_domain("comedy", source_title="Zakir Khan Live Standup") == "standup_comedy"


def test_adapt_look_preserves_aurora_palette_while_enforcing_movie_bans() -> None:
    aurora = resolve_look_preset("aurora")
    movie_pol = get_content_policy("movie_drama_scene")
    adapted = adapt_look_to_policy(aurora, movie_pol)

    # Palette & caption styling preserved, but SaaS UI primitives & fake music are banned
    assert adapted.captions.style_family == "aurora_gold_pill"
    assert adapted.captions.accent_hex == aurora.captions.accent_hex
    assert adapted.mograph.allowed_primitives == []
    assert adapted.allows_cutaways is False
    assert adapted.matting_requirement == "none"
    assert adapted.audio_pace.default_music_mood == "none"

    brief = build_agent_capability_brief(movie_pol, adapted, agent_role="rhythm")
    assert "movie_drama_scene" in brief
    assert "landing_page_card_dive" in brief  # Explicitly listed as strictly banned


def test_letterbox_detection_and_camera_crop_stripping() -> None:
    # 1280x720 frame with 90px top and 90px bottom black cinema bars (540px active)
    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
    frame[:90, :] = 0
    frame[630:, :] = 0
    lb = detect_cinema_letterbox_bounds([frame, frame])
    assert lb.has_letterbox is True
    assert lb.top_px >= 85
    assert lb.bottom_px <= 635
    assert 520 <= lb.active_height <= 560

    shots = [ShotBoundary(shot_id="s1", start=0.0, end=4.0, start_frame=0, end_frame=120)]
    specs = solve_camera_shots(
        shots=shots,
        layout_decisions={"s1": ShotLayoutDecision(shot_id="s1", layout="WIDE_BLUR")},
        tracks_by_shot={"s1": []},
        src_w=1280,
        src_h=720,
        fps=30.0,
        letterbox_bounds=(lb.top_px, lb.bottom_px),
    )
    assert specs[0].layout == "WIDE_BLUR"
    fg = specs[0].panes["main"].crop_box
    assert fg[1] >= lb.top_px
    assert fg[3] <= lb.bottom_px

    # Also verify TRACK crop uses active height inside letterbox bounds
    track_specs = solve_camera_shots(
        shots=shots,
        layout_decisions={"s1": ShotLayoutDecision(shot_id="s1", layout="TRACK")},
        tracks_by_shot={"s1": []},
        src_w=1280,
        src_h=720,
        fps=30.0,
        letterbox_bounds=(lb.top_px, lb.bottom_px),
    )
    t_box = track_specs[0].panes["main"].crop_box
    assert t_box[1] >= lb.top_px
    assert t_box[3] <= lb.bottom_px


@pytest.mark.asyncio
async def test_classify_clip_content_domain_vlm_and_offline_fallback(tmp_path: Path) -> None:
    vid = tmp_path / "cinema_test.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    frm = np.full((360, 640, 3), 120, dtype=np.uint8)
    frm[:45, :] = 0
    frm[315:, :] = 0
    for _ in range(20):
        writer.write(frm)
    writer.release()

    async def _mock_vlm(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "content_domain": "movie_drama_scene",
                                    "visual_style": "live_action_cinema",
                                    "confidence": 0.96,
                                    "reason": "Three Bollywood movie actors arguing in widescreen office",
                                }
                            )
                        }
                    }
                ]
            },
        )

    res = await classify_clip_content_domain(
        video_path=vid,
        candidate_genre="comedy",
        source_title="Phir Hera Pheri Funniest Scene",
        transcript_excerpt="Are mera paisa kab dega",
        settings=Settings(openrouter_api_key="test"),
        vlm_transport=httpx.MockTransport(_mock_vlm),
    )
    assert res.content_domain == "movie_drama_scene"
    assert res.source == "vlm"
    assert res.letterbox.has_letterbox is True

    # Offline fallback on music video
    res_music = await classify_clip_content_domain(
        video_path=vid,
        candidate_genre="music",
        source_title="Official Song Music Video",
        is_music_dominant=True,
        settings=Settings(openrouter_api_key=""),
    )
    assert res_music.content_domain == "music_video"


@pytest.mark.asyncio
async def test_movie_scene_showrunner_and_agents_strip_ui_clutter() -> None:
    words = [TranscriptWord(word=f"word{i}", start=i * 0.45, end=i * 0.45 + 0.35) for i in range(45)]
    movie_pol = get_content_policy("movie_drama_scene")
    aurora = resolve_look_preset("aurora")

    hook = await plan_hook(
        words=words,
        clip_duration=22.0,
        on_screen_hook="Watch what happens next",
        climax_ts=16.0,
        genre="movie_drama_scene",
        look_preset=aurora,
        enable_hook_swap=True,
        content_policy=movie_pol,
        settings=Settings(openrouter_api_key=""),
    )
    assert hook.hook_mode == "straight_cold_open"
    assert hook.hook_bar_text == ""

    rhythm = await run_rhythm_planner(
        words=words,
        clip_duration=22.0,
        look=aurora,
        genre="movie_drama_scene",
        climax_ts=16.0,
        content_policy=movie_pol,
        settings=Settings(openrouter_api_key=""),
    )
    assert rhythm.mograph_cues == []
    assert any(b.beat_type == "zoom_punch_in" for b in rhythm.visual_beats)

    sound = await run_sound_director(
        words=words,
        clip_duration=22.0,
        look=aurora,
        genre="movie_drama_scene",
        climax_ts=16.0,
        music_bed_requested="lofi_podcast",
        content_policy=movie_pol,
        settings=Settings(openrouter_api_key=""),
    )
    assert sound.music_mood == "none"
    assert sound.audio_vacuums == []
    assert sound.sfx_cues == []

    # Showrunner must ALSO scrub SaaS cues if a rogue rhythm result passed them in
    rogue_rhythm = RhythmPlanResult(
        visual_beats=rhythm.visual_beats,
        mograph_cues=[
            MographCue(id="bad1", primitive="landing_page_card_dive", layer="interstitial", start=4.0, end=7.0, params={"title": "EXPLORER"}),
            MographCue(id="bad2", primitive="frosted_glass_card", layer="interstitial", start=9.0, end=12.0, params={"variant": "flow_comparison"}),
        ],
    )
    manifest = ClipManifest(
        clip_id="clp_movie",
        job_id="job_movie",
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=30.0),
        captions=CaptionsConfig(words=[CaptionWord(id=f"w_{i}", word=w.word, start=w.start, end=w.end) for i, w in enumerate(words)]),
    )
    edl, compiled_manifest, _ = await orchestrate_clip_edl(
        job_id="job_movie",
        clip_id="clp_movie",
        manifest=manifest,
        scene_layout_map=None,
        rhythm_res=rogue_rhythm,
        caption_res=CaptionArtResult(caption_bursts=[]),
        audio_plan=AudioPlan(music_mood="lofi_podcast"),
        hook_plan=hook,
        genre="movie_drama_scene",
        content_domain="movie_drama_scene",
        look_preset="auto",
        settings=Settings(openrouter_api_key=""),
        critic_pass_a_fn=audit_edl_pass_a,
    )
    assert edl.content_domain == "movie_drama_scene"
    assert edl.mograph_cues == []
    assert edl.audio_plan.music_mood == "none"
    assert compiled_manifest.depth_fallback_reason == "domain_policy_disabled"
    assert compiled_manifest.captions.template_overrides["disable_virtual_room"] is True
    assert edl.critic_pass_a is not None
