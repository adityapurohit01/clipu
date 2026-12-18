"""Phase 2 Verification: Offline 15s 1920x1080 two-speaker synthetic video render test."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from backend.config import Settings
from worker.manifest import (
    AudioConfig,
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    PaneSpec,
    ShotSpec,
    VideoDimensions,
)
from worker.renderer import render_clip_from_manifest


def _synthesize_15s_two_speaker_1080p(path: Path) -> Path:
    """Synthesize a 15-second 1920x1080 30fps MP4 with two animated speaker boxes + 48kHz audio."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=#18181b:s=1920x1080:r=30:d=15",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:sample_rate=48000:duration=15",
        "-filter_complex",
        # Animated left speaker box (teal) + animated right speaker box (amber)
        "[0:v]drawbox=x='280+25*sin(t*2)':y=220:w=360:h=460:color=#0ea5e9@0.9:t=fill,"
        "drawbox=x='1280+25*cos(t*2)':y=220:w=360:h=460:color=#f59e0b@0.9:t=fill[vout]",
        "-map",
        "[vout]",
        "-map",
        "1:a",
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
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)
    return path


def _ffprobe_json(path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_offline_15s_multishot_split_track_wideblur_render(tmp_path):
    src_mp4 = _synthesize_15s_two_speaker_1080p(tmp_path / "synthetic_15s_1080p.mp4")

    words = [
        CaptionWord(id=f"w{i + 1}", word=tok, start=round(i * 0.75, 2), end=round(i * 0.75 + 0.65, 2), emphasis=(i % 4 == 0))
        for i, tok in enumerate(
            [
                "Two", "speakers", "start", "in", "split", "screen",
                "then", "camera", "tracks", "one", "main", "speaker",
                "before", "wide", "blur", "closes", "the", "clip!",
            ]
        )
    ]

    manifest = ClipManifest(
        clip_id="clp_offline",
        job_id="job_offline",
        virality_score=89,
        hook_title="Multi-Shot Demo",
        hook_title_enabled=True,
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=5.0,
                layout="SPLIT",
                panes={
                    "top": PaneSpec(mode="STATIONARY", crop_box=[120, 40, 720, 640]),
                    "bottom": PaneSpec(mode="STATIONARY", crop_box=[1100, 40, 1700, 640]),
                },
                caption_y=960,
            ),
            ShotSpec(
                shot_id="s2",
                start=5.0,
                end=10.0,
                layout="TRACK",
                panes={
                    "main": PaneSpec(mode="STATIONARY", crop_box=[160, 0, 768, 1080]),
                },
                caption_y=1150,
            ),
            ShotSpec(
                shot_id="s3",
                start=10.0,
                end=15.0,
                layout="WIDE_BLUR",
                panes={
                    "main": PaneSpec(mode="STATIONARY", crop_box=[0, 0, 1920, 1080]),
                },
                caption_y=1150,
            ),
        ],
        captions=CaptionsConfig(preset="hormozi_yellow", enabled=True, words=words),
        audio=AudioConfig(target_lufs=-14.0, silence_trim_ms=0),
    )

    settings = Settings(
        STORAGE_DIR=tmp_path / "storage",
        ASSETS_FONTS_DIR=Path("./assets/fonts").resolve(),
    )
    out_mp4 = tmp_path / "rendered_1080x1920.mp4"
    render_clip_from_manifest(manifest, src_mp4, out_mp4, settings=settings)

    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 10_000
    assert (out_mp4.parent / "clip.ass").exists()

    info = _ffprobe_json(out_mp4)
    v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
    duration = float(info["format"]["duration"])

    assert int(v_stream["width"]) == 1080
    assert int(v_stream["height"]) == 1920
    assert int(a_stream["sample_rate"]) == 48000
    assert 14.5 <= duration <= 15.5
