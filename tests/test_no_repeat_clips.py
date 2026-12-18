"""Regression tests ensuring clips NEVER repeat, overlap, or restart footage."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.config import Settings
from worker.highlights import normalize_disjoint_segments
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    EDLSegment,
    PaneSpec,
    ShotSpec,
    VideoDimensions,
)
from worker.renderer import render_clip_from_manifest, validate_clip_relative_shots
from worker.transcribe import stitch_chunk_transcripts


def test_overlapping_segments_and_long_hooks_rejected_or_normalized():
    # Manifest validator rejects overlapping segments
    with pytest.raises(ValidationError):
        ClipManifest(
            clip_id="clp_bad",
            job_id="job_bad",
            source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
            segments=[
                EDLSegment(source_start=10.0, source_end=40.0, role="body"),
                EDLSegment(source_start=10.0, source_end=40.0, role="body"),
            ],
        )

    # EDLSegment rejects reordered_hook > 5.0s
    with pytest.raises(ValidationError):
        EDLSegment(source_start=20.0, source_end=28.5, role="reordered_hook")

    # normalize_disjoint_segments enforces default enable_hook_reordering=False -> single body
    default_segs = normalize_disjoint_segments(
        raw_segments=[
            EDLSegment(source_start=15.0, source_end=19.0, role="reordered_hook"),
            EDLSegment(source_start=10.0, source_end=35.0, role="body"),
        ],
        fallback_start=10.0,
        fallback_end=35.0,
        enable_hook_reordering=False,
    )
    assert len(default_segs) == 1
    assert default_segs[0].source_start == 10.0 and default_segs[0].source_end == 35.0

    # When hook reordering IS enabled, overlapping hook is carved out so segments are strictly disjoint
    reordered_segs = normalize_disjoint_segments(
        raw_segments=[
            EDLSegment(source_start=20.0, source_end=24.0, role="reordered_hook"),
            EDLSegment(source_start=10.0, source_end=35.0, role="body"),
        ],
        fallback_start=10.0,
        fallback_end=35.0,
        enable_hook_reordering=True,
    )
    assert reordered_segs[0].role == "reordered_hook"
    assert (reordered_segs[0].source_end - reordered_segs[0].source_start) <= 5.0
    # Verify zero overlap between any pair of segments
    ordered = sorted(reordered_segs, key=lambda s: s.source_start)
    for i in range(1, len(ordered)):
        assert ordered[i].source_start >= ordered[i - 1].source_end


def test_shots_cannot_overlap_or_reset_to_zero():
    with pytest.raises(ValidationError):
        ClipManifest(
            clip_id="clp_bad_shots",
            job_id="job_bad",
            source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
            shots=[
                ShotSpec(shot_id="s1", start=0.0, end=10.0),
                ShotSpec(shot_id="s2", start=0.0, end=8.0),  # restarts at 0!
            ],
        )

    with pytest.raises(ValueError):
        validate_clip_relative_shots(
            [
                ShotSpec(shot_id="s1", start=0.0, end=10.0),
                ShotSpec(shot_id="s2", start=5.0, end=12.0),  # overlaps s1
            ],
            clip_duration=12.0,
        )


def test_stt_stitching_strictly_monotonic_across_chunks():
    chunk_0 = (
        0.0,
        {
            "words": [
                {"word": "First", "start": 59.4, "end": 59.8},
                {"word": "chunk", "start": 59.8, "end": 60.1},
            ]
        },
    )
    chunk_1 = (
        60.0,
        {
            "words": [
                {"word": "chunk", "start": 0.02, "end": 0.15},  # overlapping duplicate
                {"word": "jitter", "start": -0.04, "end": 0.30},  # slight negative offset jitter
                {"word": "continues", "start": 0.35, "end": 0.80},
            ]
        },
    )
    words, _ = stitch_chunk_transcripts([chunk_0, chunk_1])
    for i in range(1, len(words)):
        assert words[i].start >= words[i - 1].start
        assert words[i].end >= words[i].start


def test_rendered_duration_matches_exact_nonduplicated_segments_sum(tmp_path):
    # Synthesize 8s source_clip.mp4 representing two disjoint segments (3s + 5s = 8.0s)
    src_clip = tmp_path / "source_clip.mp4"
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
            "testsrc2=size=1280x720:rate=30:duration=8",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=8",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            str(src_clip),
        ],
        check=True,
        timeout=60,
    )

    segs = [
        EDLSegment(source_start=20.0, source_end=23.0, role="reordered_hook"),
        EDLSegment(source_start=10.0, source_end=15.0, role="body"),
    ]
    expected_dur = sum(s.source_end - s.source_start for s in segs)  # 8.0s

    manifest = ClipManifest(
        clip_id="clp_norepeat",
        job_id="job_norepeat",
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
        segments=segs,
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=3.0,
                layout="TRACK",
                panes={"main": PaneSpec(mode="STATIONARY", crop_box=[400, 0, 804, 720])},
            ),
            ShotSpec(
                shot_id="s2",
                start=3.0,
                end=8.0,
                layout="WIDE_BLUR",
                panes={"main": PaneSpec(mode="STATIONARY", crop_box=[0, 0, 1280, 720])},
            ),
        ],
        captions=CaptionsConfig(
            enabled=True,
            words=[CaptionWord(id="w1", word="Exact", start=0.2, end=0.8)],
        ),
    )

    settings = Settings(STORAGE_DIR=tmp_path / "storage", ASSETS_FONTS_DIR=Path("./assets/fonts").resolve())
    out_mp4 = tmp_path / "rendered.mp4"
    render_clip_from_manifest(manifest, src_clip, out_mp4, settings=settings)

    info = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(out_mp4)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    actual_dur = float(info["format"]["duration"])
    assert abs(actual_dur - expected_dur) <= 0.3
