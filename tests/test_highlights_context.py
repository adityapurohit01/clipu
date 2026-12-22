"""Regression tests for full-context clipping, zero-orphan boundaries, and manual Look/Template Director parity."""

from __future__ import annotations

import asyncio
from pathlib import Path

from worker.critic_agent import _deterministic_pass_a_lint
from worker.edl_schema import AudioPlan, HookPlan, TimeRange
from worker.editorial_agents import run_parallel_specialists
from worker.editorial_orchestrator import orchestrate_clip_edl
from worker.highlights import PACING_BOUNDS, _snap_to_word_boundaries
from worker.look_presets import resolve_look_preset
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    ShotSpec,
    VideoDimensions,
)
from worker.shots import snap_boundaries_to_cuts
from worker.transcribe import TranscriptWord


def test_pacing_bounds_enforce_complete_context_floors() -> None:
    assert PACING_BOUNDS["auto_complete"][0] >= 20.0
    assert PACING_BOUNDS["punchy"][0] >= 15.0
    assert PACING_BOUNDS["deep_dive"][0] >= 35.0


def test_snap_walks_back_for_orphan_hindi_reply_and_strips_trailing_orphan() -> None:
    words = [
        TranscriptWord("Carry", 5.0, 5.4),
        TranscriptWord("famous", 5.4, 5.9),
        TranscriptWord("kaise", 5.9, 6.3),
        TranscriptWord("bane", 6.3, 6.7),
        TranscriptWord("bina", 6.7, 7.1),
        TranscriptWord("talent", 7.1, 7.6),
        TranscriptWord("ke?", 7.6, 8.1),
        TranscriptWord("एक", 8.6, 8.9),
        TranscriptWord("minute,", 8.9, 9.4),
        TranscriptWord("उस", 9.4, 9.7),
        TranscriptWord("चीज़", 9.7, 10.1),
        TranscriptWord("की", 10.1, 10.3),
        TranscriptWord("मैं", 10.3, 10.6),
        TranscriptWord("क्यों", 10.6, 10.9),
        TranscriptWord("tips", 10.9, 11.4),
        TranscriptWord("दूं?", 11.4, 11.9),
        TranscriptWord("YouTube.", 15.0, 15.8),
        TranscriptWord("अभी", 16.5, 17.0),
    ]
    # Target opens mid-exchange on "एक minute, उस चीज़..." and ends on orphan "अभी" after "YouTube."
    s, e = _snap_to_word_boundaries(words, 8.6, 17.0, 45.0, max_clip_duration=60.0)
    assert s <= 5.1, f"Expected opening lookback to include question before orphan reply, got s={s}"
    assert e <= 15.9, f"Expected trailing orphan 'अभी' stripped to 'YouTube.', got e={e}"


def test_scene_cut_snap_blocks_single_intervening_next_sentence_word() -> None:
    buf_words = [
        TranscriptWord("Punchline", 10.0, 10.6),
        TranscriptWord("ended.", 10.6, 11.2),
        TranscriptWord("अभी", 11.7, 12.1),
    ]
    _ss, se, _ds, _de = snap_boundaries_to_cuts(
        cuts=[12.6],
        rel_start=2.0,
        rel_end=11.2,
        buffer_duration=16.0,
        words_in_buffer=buf_words,
    )
    assert se == 11.2, f"Expected scene snap NOT to pull stray 'अभी' into clip, got se={se}"


def test_editorial_director_runs_identically_with_locked_single_or_preferred_templates() -> None:
    words = [
        TranscriptWord("Why", 0.2, 0.5),
        TranscriptWord("do", 0.5, 0.8),
        TranscriptWord("most", 0.8, 1.2),
        TranscriptWord("creators", 1.2, 1.9),
        TranscriptWord("quit", 1.9, 2.4),
        TranscriptWord("before", 2.4, 3.0),
        TranscriptWord("day", 3.0, 3.4),
        TranscriptWord("thirty?", 3.4, 4.1),
        TranscriptWord("Consistency", 4.6, 5.5),
        TranscriptWord("beats", 5.5, 6.0),
        TranscriptWord("hype.", 6.0, 6.6),
    ]
    cap_words = [
        CaptionWord(id=f"w{i}", word=w.word, start=w.start, end=w.end)
        for i, w in enumerate(words, start=1)
    ]

    look_classic = resolve_look_preset("classic")
    r_single, c_single, a_single = asyncio.run(
        run_parallel_specialists(
            words=words,
            clip_duration=24.0,
            look=look_classic,
            genre="podcast_talk",
            climax_ts=5.5,
            template_mode="single",
            template_id="ali_clean",
        )
    )
    assert c_single.template_arc == {"hook": "ali_clean", "body": "ali_clean", "climax": "ali_clean"}

    manifest_single = ClipManifest(
        clip_id="clp_single",
        job_id="job_single",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=30.0),
        has_headroom_portrait=True,
        shots=[ShotSpec(shot_id="s1", start=0.0, end=24.0, layout="TRACK", panes={})],
        captions=CaptionsConfig(
            enabled=True,
            template_mode="single",
            template_id="ali_clean",
            words=cap_words,
        ),
    )
    edl_single, compiled_single, _tl = asyncio.run(
        orchestrate_clip_edl(
            job_id="job_single",
            clip_id="clp_single",
            manifest=manifest_single,
            scene_layout_map=None,
            rhythm_res=r_single,
            caption_res=c_single,
            audio_plan=a_single,
            hook_plan=HookPlan(hook_mode="straight_cold_open", teaser_source_range=None, teaser_transition="hard_cut", hook_bar_text="Why creators quit", frame_zero_ts=0.0, hook_rationale="test"),
            genre="podcast_talk",
            content_domain="podcast_talk",
            look_preset="classic",
            template_mode="single",
            template_id="ali_clean",
        )
    )
    assert edl_single.template_arc == {"hook": "ali_clean", "body": "ali_clean", "climax": "ali_clean"}
    assert compiled_single.captions.template_id == "ali_clean"
    # Non-depth template on classic look preserves depth-free visual preference while full Director beats still plan
    assert compiled_single.depth_hero_beats == []
    assert edl_single.visual_beats

    # Multi-Pick Auto constrains arc strictly to preferred_template_ids while full Director plans for manual Look
    look_wine = resolve_look_preset("wine")
    r_pref, c_pref, a_pref = asyncio.run(
        run_parallel_specialists(
            words=words,
            clip_duration=24.0,
            look=look_wine,
            genre="podcast_talk",
            climax_ts=5.5,
            template_mode="auto_preferred",
            preferred_template_ids=["desi_podcast_pill", "shamani_serif"],
        )
    )
    assert set(c_pref.template_arc.values()).issubset({"desi_podcast_pill", "shamani_serif"})
    assert r_pref.mograph_cues and a_pref.sfx_cues is not None

    # Critic Pass A flags lowercase mid-clause clip openings cleanly
    issues, _fail, penalties = _deterministic_pass_a_lint(
        edl=edl_single,
        manifest=compiled_single.model_copy(
            update={
                "captions": compiled_single.captions.model_copy(
                    update={"words": [CaptionWord(id="w0", word="because", start=0.1, end=0.5), *cap_words]}
                )
            }
        ),
        scene_layout_map=None,
        look=look_classic,
    )
    assert any("lowercase mid-clause" in msg for msg in issues)
    assert penalties["clarity"] > 0.0
