"""Tests for OpenRouter low-cost models, Qwen box_2d, Hindi/Hinglish, dynamic arcs, and heatmaps."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest

from backend.config import Settings
from worker.aligner import align_clip_words
from worker.captions import (
    contains_devanagari,
    generate_ass_subtitles,
    group_words_into_lines,
    transliterate_words_to_hinglish,
)
from worker.highlights import (
    apply_pre_roll_and_reaction_tail,
    curate_highlights,
)
from worker.ingest import extract_heatmap_peaks
from worker.layout_router import (
    box_2d_to_pixels,
    route_shot_layouts,
    validate_qwen_box_2d,
)
from worker.manifest import CaptionWord, CaptionsConfig, ClipManifest, VideoDimensions
from worker.shots import ShotBoundary, snap_boundaries_to_cuts
from worker.transcribe import TranscriptResult, TranscriptWord, format_transcript_with_peaks


def _make_test_mp4(path: Path, dur: float = 5.0) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=1280x720:rate=30:duration={dur}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={dur}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        timeout=60,
    )
    return path


def test_openrouter_model_stack_defaults_and_stt_modes():
    s = Settings(OPENROUTER_API_KEY="test-key")
    assert s.openrouter_highlight_model == "deepseek/deepseek-v4.1-flash"
    assert s.openrouter_layout_vlm_model == "qwen/qwen3.8-flash"
    assert s.openrouter_layout_vlm_fallback_model == "qwen/qwen3.5-flash-02-23"

    assert s.resolve_stt_spec("auto_cheap") == ("openai/whisper-large-v3-turbo", None)
    assert s.resolve_stt_spec("hindi_clean") == ("openai/whisper-large-v3-turbo", "hi")
    assert s.resolve_stt_spec("hinglish_pro") == ("deepgram/nova-3", None)
    assert s.resolve_stt_spec("chinese_mixed") == ("qwen/qwen3-asr-1.7b", None)


def test_qwen_box_2d_validation_and_pixel_mapping():
    assert validate_qwen_box_2d([100, 150, 600, 850]) == [100, 150, 600, 850]
    # Drop boxes with width or height < 40, or invalid coords
    assert validate_qwen_box_2d([100, 100, 130, 500]) is None
    assert validate_qwen_box_2d([100, 100, 500, 120]) is None
    assert validate_qwen_box_2d([600, 100, 400, 500]) is None
    assert validate_qwen_box_2d([-10, 100, 500, 500]) is None

    px = box_2d_to_pixels([100, 200, 600, 800], 1920, 1080)
    assert px == [192, 216, 1152, 864]


@pytest.mark.asyncio
async def test_qwen_vlm_reasoning_none_fallback_and_box_parsing(tmp_path):
    mp4 = _make_test_mp4(tmp_path / "vlm.mp4", dur=3.0)
    shots = [ShotBoundary("s1", 0.0, 3.0, 0, 90)]
    seen_models: list[str] = []
    seen_bodies: list[dict] = []

    async def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_models.append(body["model"])
        seen_bodies.append(body)
        if body["model"] == "qwen/qwen3.8-flash":
            return httpx.Response(503, text="upstream busy")
        payload = {
            "shots": [
                {
                    "shot_id": "s1",
                    "layout": "SCREENCAST",
                    "two_speakers_simultaneous_ratio": 0.0,
                    "frame_boxes": [[100, 50, 700, 850], [104, 52, 704, 854], [10, 10, 20, 20]],
                }
            ]
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        )

    s = Settings(STORAGE_DIR=tmp_path, OPENROUTER_API_KEY="test-key")
    decisions, engine = await route_shot_layouts(
        mp4, shots, settings=s, vlm_transport=httpx.MockTransport(handler)
    )
    assert seen_models == ["qwen/qwen3.8-flash", "qwen/qwen3.5-flash-02-23"]
    assert all(b.get("reasoning") == {"effort": "none"} and b.get("max_tokens") == 600 for b in seen_bodies)
    assert engine == "vlm:qwen/qwen3.5-flash-02-23"
    assert decisions["s1"].layout == "SCREENCAST"
    # Tiny [10,10,20,20] box dropped; median of remaining two
    assert decisions["s1"].box_2d == [102, 51, 702, 852]


@pytest.mark.asyncio
async def test_low_speech_visual_contact_sheet_fallback(tmp_path):
    mp4 = _make_test_mp4(tmp_path / "silent_action.mp4", dur=16.0)
    # < 40 wpm (2 words over 16s = 7.5 wpm)
    tr = TranscriptResult(
        words=[TranscriptWord("Look", 1.0, 1.4), TranscriptWord("there!", 8.0, 8.5)],
        segments=[],
        energy_timeline=[0.1] * 16,
        peak_seconds=[],
        duration=16.0,
    )

    called_models: list[str] = []

    async def vlm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        called_models.append(body["model"])
        assert body["reasoning"] == {"effort": "none"}
        payload = {
            "candidates": [
                {
                    "source_start": 1.0,
                    "source_end": 14.5,
                    "arc_type": "scene",
                    "setup_summary": "Action begins",
                    "payoff_summary": "Climax reveal",
                    "hook_title": "Insane Stunt",
                    "social_caption": "Watch closely",
                    "virality_reason": "Visual payoff",
                    "yt_shorts_score": 89,
                    "ig_reels_score": 84,
                    "best_platform": "youtube_shorts",
                }
            ]
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    s = Settings(STORAGE_DIR=tmp_path, OPENROUTER_API_KEY="test-key")
    cands = await curate_highlights(
        transcript=tr,
        total_duration=16.0,
        target_clips=2,
        settings=s,
        vlm_transport=httpx.MockTransport(vlm_handler),
        source_video=mp4,
    )
    assert called_models == ["qwen/qwen3.8-flash"]
    assert len(cands) == 1
    assert cands[0].arc_type == "scene"
    assert cands[0].best_platform == "youtube_shorts"


@pytest.mark.asyncio
async def test_dynamic_14s_joke_115s_story_and_incomplete_arc_rejection(tmp_path):
    words = [TranscriptWord(f"w{i}", i * 1.0, i * 1.0 + 0.7) for i in range(150)]
    tr = TranscriptResult(
        words=words,
        segments=[],
        energy_timeline=[0.1] * 150,
        energy_100ms=[0.01] * 1500,
        ambient_silence_floor=0.05,
        peak_seconds=[12, 120],
        duration=150.0,
    )

    payload = {
        "candidates": [
            {
                "source_start": 0.0,
                "source_end": 14.0,
                "is_complete_arc": True,
                "arc_type": "joke",
                "setup_summary": "Setup joke",
                "payoff_summary": "Punchline laugh",
                "hook_title": "14s Joke",
                "yt_shorts_score": 85,
                "ig_reels_score": 92,
                "best_platform": "instagram_reels",
                "axes": {"hook_strength": 88, "standalone_coherence": 86, "emotional_escalation": 84, "information_density_or_payoff": 88, "acoustic_energy": 80},
            },
            {
                "source_start": 25.0,
                "source_end": 140.0,
                "is_complete_arc": True,
                "arc_type": "story",
                "setup_summary": "Story hook",
                "payoff_summary": "Full resolution",
                "hook_title": "115s Story",
                "yt_shorts_score": 91,
                "ig_reels_score": 82,
                "best_platform": "youtube_shorts",
                "axes": {"hook_strength": 90, "standalone_coherence": 92, "emotional_escalation": 88, "information_density_or_payoff": 90, "acoustic_energy": 82},
            },
            {
                "source_start": 141.0,
                "source_end": 149.0,
                "is_complete_arc": False,
                "arc_type": "insight",
                "hook_title": "Cut Off Candidate",
            },
        ]
    }

    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    s = Settings(STORAGE_DIR=tmp_path, OPENROUTER_API_KEY="test-key")
    cands = await curate_highlights(
        transcript=tr,
        total_duration=150.0,
        target_clips=5,
        settings=s,
        llm_transport=httpx.MockTransport(handler),
        pacing_mode="auto_complete",
    )
    assert len(cands) == 2
    titles = {c.hook_title for c in cands}
    assert titles == {"14s Joke", "115s Story"}
    assert "Cut Off Candidate" not in titles
    joke = next(c for c in cands if c.hook_title == "14s Joke")
    assert joke.best_platform == "instagram_reels"
    assert joke.ig_reels_score == 92


def test_acoustic_reaction_tail_scene_snap_and_heatmap():
    # 100ms RMS bins: high reaction energy from 10.0s..11.8s (bins 100..118), then quiet
    energy_100ms = [0.02] * 150
    for b in range(100, 118):
        energy_100ms[b] = 0.25
    words = [TranscriptWord("punchline", 9.0, 10.0), TranscriptWord("next", 14.5, 15.0)]
    s_adj, e_adj, pre_roll, tail = apply_pre_roll_and_reaction_tail(
        start_sec=9.0,
        end_sec=10.0,
        words=words,
        energy_100ms=energy_100ms,
        ambient_silence_floor=0.05,
        total_duration=16.0,
    )
    assert pre_roll == pytest.approx(0.20, abs=0.05)
    assert tail >= 1.8  # extended across reaction + 300ms tail
    assert e_adj <= 14.4  # stopped before next spoken word

    # Scene cut snapping
    buf_words = [TranscriptWord("Hello", 5.1, 5.5), TranscriptWord("end", 14.4, 14.8)]
    ss, se, ds, de = snap_boundaries_to_cuts(
        cuts=[4.5, 15.6],
        rel_start=5.0,
        rel_end=15.0,
        buffer_duration=20.0,
        words_in_buffer=buf_words,
    )
    assert ss == 4.5 and se == 15.6
    assert ds == -0.5 and de == 0.6

    # YouTube heatmap extraction & prompt injection
    heatmap = [
        {"start_time": 10.0, "end_time": 20.0, "value": 0.2},
        {"start_time": 40.0, "end_time": 50.0, "value": 0.95},
    ]
    peaks = extract_heatmap_peaks(heatmap)
    assert peaks == [45]
    formatted = format_transcript_with_peaks(
        [TranscriptWord("बहुत", 44.0, 44.5), TranscriptWord("बढ़िया।", 44.5, 45.2)],
        peak_seconds=[],
        heatmap_peaks=peaks,
    )
    assert "YT_MOST_REPLAYED_PEAK" in formatted


@pytest.mark.asyncio
async def test_hindi_danda_devanagari_font_and_hinglish_transliteration(tmp_path):
    words = [
        CaptionWord(id="w1", word="नमस्ते", start=0.0, end=0.4),
        CaptionWord(id="w2", word="दोस्तों।", start=0.4, end=0.9),
        CaptionWord(id="w3", word="कैसे", start=1.0, end=1.4),
        CaptionWord(id="w4", word="हो?", start=1.4, end=1.8),
    ]
    lines = group_words_into_lines(words)
    # Hindi danda `।` splits line after 2 words
    assert len(lines) == 2

    manifest = ClipManifest(
        clip_id="clp_hi",
        job_id="job_hi",
        language="hi",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        captions=CaptionsConfig(preset="hormozi_yellow", script="original", words=words),
    )
    ass_path = generate_ass_subtitles(manifest, tmp_path / "hi.ass")
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "Noto Sans Devanagari" in ass_text
    assert contains_devanagari("नमस्ते")

    # Hinglish 1-to-1 transliteration preserves exact word count & timestamps
    async def mock_tx(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"words": ["Namaste", "dosto.", "kaise", "ho?"]})}}
                ]
            },
        )

    s = Settings(STORAGE_DIR=tmp_path, OPENROUTER_API_KEY="test-key")
    roman = await transliterate_words_to_hinglish(
        words, settings=s, transport=httpx.MockTransport(mock_tx)
    )
    assert [w.word for w in roman] == ["Namaste", "dosto.", "kaise", "ho?"]
    assert [w.start for w in roman] == [w.start for w in words]

    # Language-aware aligner skips English wav2vec2 for Hinglish
    _, eng = align_clip_words(tmp_path / "dummy.mp4", [TranscriptWord("भाई", 0.1, 0.4)], language="hinglish")
    assert eng == "openrouter_word_timestamps"
