"""Unit tests for Stage 2 STT stitching, acoustic energy, and Stage 3 highlight curation."""

from __future__ import annotations

import json
import subprocess

import httpx
import pytest

from backend.config import Settings
from worker.highlights import curate_highlights
from worker.transcribe import (
    TranscriptResult,
    TranscriptWord,
    compute_acoustic_energy,
    format_transcript_with_peaks,
    stitch_chunk_transcripts,
)


def test_stitch_chunk_transcripts_offsets_and_dedup():
    chunk_0 = (
        0.0,
        {
            "words": [
                {"word": "Hello", "start": 0.1, "end": 0.5},
                {"word": "world", "start": 0.5, "end": 1.0},
            ],
            "segments": [{"text": "Hello world", "start": 0.1, "end": 1.0}],
        },
    )
    chunk_1 = (
        60.0,
        {
            "words": [
                {"word": "next", "start": 0.2, "end": 0.6},
                {"word": "topic", "start": 0.6, "end": 1.1},
            ],
            "segments": [{"text": "next topic", "start": 0.2, "end": 1.1}],
        },
    )
    words, segments = stitch_chunk_transcripts([chunk_1, chunk_0])
    assert [w.word for w in words] == ["Hello", "world", "next", "topic"]
    assert words[2].start == pytest.approx(60.2, abs=0.01)
    assert words[3].end == pytest.approx(61.1, abs=0.01)
    assert len(segments) == 2


def test_compute_acoustic_energy_detects_peak(tmp_path):
    mp3_path = tmp_path / "test_energy.mp3"
    # 3s quiet tone + 1s loud 1000Hz tone + 2s quiet tone
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3,volume=0.02[a];"
        "sine=frequency=880:duration=1,volume=0.9[b];"
        "sine=frequency=440:duration=2,volume=0.02[c];"
        "[a][b][c]concat=n=3:v=0:a=1",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        str(mp3_path),
    ]
    # Use filter_complex for multiple lavfi inputs
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-filter_complex",
        "[0:a]volume=0.02[a];[1:a]volume=0.9[b];[2:a]volume=0.02[c];[a][b][c]concat=n=3:v=0:a=1[out]",
        "-map",
        "[out]",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        str(mp3_path),
    ]
    subprocess.run(cmd, check=True)
    timeline, peaks = compute_acoustic_energy(mp3_path)
    assert len(timeline) >= 5
    assert 3 in peaks


def test_format_transcript_with_peaks():
    words = [
        TranscriptWord("This", 0.0, 0.3),
        TranscriptWord("is", 0.3, 0.5),
        TranscriptWord("huge!", 0.5, 1.0),
    ]
    formatted = format_transcript_with_peaks(words, peak_seconds=[0])
    assert "00:00]" in formatted
    assert "AUDIO_PEAK" in formatted
    assert "This is huge!" in formatted


@pytest.mark.asyncio
async def test_curate_highlights_word_snapping_and_reordered_hook(tmp_path):
    words = [
        TranscriptWord(f"word{i}", i * 1.0, i * 1.0 + 0.8)
        for i in range(40)
    ]
    transcript = TranscriptResult(
        words=words,
        segments=[],
        energy_timeline=[0.1] * 40,
        peak_seconds=[32],
        duration=40.0,
    )

    mock_payload = {
        "candidates": [
            {
                "source_start": 4.3,
                "source_end": 34.6,
                "is_complete_arc": True,
                "arc_type": "story",
                "setup_summary": "Setup premise",
                "payoff_summary": "Payoff punchline",
                "segments": [
                    {"source_start": 31.2, "source_end": 34.6, "role": "reordered_hook"},
                    {"source_start": 4.3, "source_end": 31.2, "role": "body"},
                ],
                "hook_title": "The Real Secret",
                "social_caption": "Wait for the payoff",
                "virality_reason": "Punchy cold open",
                "yt_shorts_score": 90,
                "ig_reels_score": 88,
                "best_platform": "both",
                "axes": {
                    "hook_strength": 95,
                    "standalone_coherence": 88,
                    "emotional_escalation": 86,
                    "information_density_or_payoff": 90,
                    "acoustic_energy": 84,
                },
            }
        ]
    }

    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(mock_payload)}}]},
        )

    settings = Settings(STORAGE_DIR=tmp_path, OPENROUTER_API_KEY="test-key")
    cands = await curate_highlights(
        transcript=transcript,
        total_duration=40.0,
        target_clips=3,
        settings=settings,
        llm_transport=httpx.MockTransport(handler),
        enable_hook_reordering=True,
    )
    assert len(cands) == 1
    c = cands[0]
    assert c.clip_id == "clp_01"
    assert len(c.segments) == 2
    assert c.segments[0].role == "reordered_hook"
    assert c.virality_score >= 85
