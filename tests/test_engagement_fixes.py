"""Offline regression tests for Hinglish captions, sentence snapping, SPLIT framing, and collision-free layout."""

from __future__ import annotations

import pytest

from worker.camera_smoother import _solve_split_panes, solve_camera_shots
from worker.captions import (
    contains_devanagari,
    devanagari_word_to_hinglish_fallback,
    generate_ass_subtitles,
    transliterate_words_to_hinglish,
)
from worker.highlights import _snap_to_word_boundaries
from worker.layout_router import ShotLayoutDecision
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    DepthHeroBeat,
    ShotSpec,
    VideoDimensions,
)
from worker.shots import ShotBoundary
from worker.spatial_layout import (
    SceneLayoutMap,
    SceneLayoutSegment,
    ScenePersonZone,
    compute_smart_text_layout,
)
from worker.tracker import TrackedFace
from worker.transcribe import TranscriptWord


def test_sentence_aware_snap_eliminates_mid_sentence_open_and_trailing_prefix() -> None:
    words = [
        TranscriptWord("much.", 9.5, 9.9),
        TranscriptWord("You", 10.1, 10.3),
        TranscriptWord("are", 10.3, 10.5),
        TranscriptWord("the", 10.5, 10.7),
        TranscriptWord("first", 10.7, 11.0),
        TranscriptWord("person.", 11.0, 11.5),
        TranscriptWord("Actually", 12.1, 12.6),
        TranscriptWord("started", 12.6, 13.0),
        TranscriptWord("here.", 13.0, 13.5),
        TranscriptWord("This", 13.8, 14.0),
        TranscriptWord("is", 14.0, 14.2),
        TranscriptWord("crazy.", 14.2, 14.7),
    ]
    # Target starts on leftover "much." and bleeds 0.7s onto unfinished "This is"
    s, e = _snap_to_word_boundaries(words, 9.5, 14.2, 20.0)
    assert s >= 10.0  # skipped leftover "much."
    assert e <= 13.6  # cleanly snapped back to "here." instead of chopping "This is"


def test_split_panes_avoid_mid_frame_duplication_and_micro_split_whiplash() -> None:
    shot = ShotBoundary("s1", 0.0, 4.0, 0, 120)
    left_t = TrackedFace(track_id=1, boxes_by_frame={i: (260.0, 320.0, 420.0, 520.0) for i in range(0, 120, 3)})
    right_t = TrackedFace(track_id=2, boxes_by_frame={i: (1180.0, 320.0, 1340.0, 520.0) for i in range(0, 120, 3)})
    layout, panes = _solve_split_panes(shot, [left_t, right_t], 1920, 1080)
    assert layout == "SPLIT"
    # Left pane right edge must NOT encompass right speaker center (1260); right pane left edge must NOT include left speaker center (340)
    assert panes["top"].crop_box[2] < 1260
    assert panes["bottom"].crop_box[0] > 340

    # Micro-SPLIT < 1.6s between shots must collapse cleanly to TRACK
    micro = ShotBoundary("s2", 4.0, 4.95, 120, 149)
    specs = solve_camera_shots(
        shots=[shot, micro],
        layout_decisions={
            "s1": ShotLayoutDecision("s1", "SPLIT", 0.9, True, None, "dual"),
            "s2": ShotLayoutDecision("s2", "SPLIT", 0.9, True, None, "flash"),
        },
        tracks_by_shot={"s1": [left_t, right_t], "s2": [left_t, right_t]},
        src_w=1920,
        src_h=1080,
        fps=30.0,
    )
    assert specs[0].layout == "SPLIT"
    assert specs[1].layout == "TRACK"


def test_text_layers_never_stack_and_progress_bar_avoids_chest_band(tmp_path) -> None:
    seg = SceneLayoutSegment(
        shot_id="s1",
        start_sec=0.0,
        end_sec=6.0,
        layout="TRACK",
        person_count=1,
        zones=[ScenePersonZone(slot="primary", face_box=[340, 540, 720, 920], torso_box=[220, 925, 860, 1750])],
    )
    manifest = ClipManifest(
        clip_id="c_col",
        job_id="j_col",
        has_headroom_portrait=True,
        depth_applied=True,
        show_hook_banner=True,
        on_screen_hook="Viral Comedy Moment",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        depth_hero_beats=[DepthHeroBeat(text="SHAMSHAN", start_sec=0.2, end_sec=3.0, emphasis="hook")],
        scene_layout_map=SceneLayoutMap(segments=[seg]),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=6.0, layout="TRACK", caption_y=1150)],
        captions=CaptionsConfig(
            template_id="desi_podcast_pill",
            words=[CaptionWord(id="w1", word="Shamshan", start=0.3, end=1.0)],
        ),
    )
    tl = compute_smart_text_layout(manifest=manifest)
    fg_y = tl.foreground_cues[0].y_px
    db_y = tl.depth_beats[0].y_px
    hb_y = tl.hook_bar.y_px if tl.hook_bar else 310
    assert abs(fg_y - db_y) >= 180
    assert abs(fg_y - hb_y) >= 180
    manifest.text_layout = tl
    ass_txt = generate_ass_subtitles(manifest, tmp_path / "out.ass").read_text(encoding="utf-8")
    assert r"\pos(120,108)" in ass_txt
    assert r"\pos(120,1270)" not in ass_txt


@pytest.mark.asyncio
async def test_hinglish_phonetic_fallback_leaves_zero_devanagari() -> None:
    words = [
        CaptionWord(id=f"w{i}", word=tok, start=i * 0.4, end=(i + 1) * 0.4)
        for i, tok in enumerate(["शमशान", "से", "returning", "भाई", "Google", "tap", "करा।"])
    ]
    out = await transliterate_words_to_hinglish(words, transport=None)
    joined = " ".join(w.word for w in out)
    assert not contains_devanagari(joined)
    assert "Google" in joined
    assert devanagari_word_to_hinglish_fallback("नमस्ते") == "namaste"
