"""Checkpoint 1 tests for 540x960 scaled DIS optical flow and strict VFR->CFR normalization."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from worker.highlights import (
    HighlightCandidate,
    inspect_video_vfr_and_cfr_target,
    slice_winning_clips,
)
from worker.manifest import EDLSegment, ViralityAxes
from worker.matte_stabilizer import (
    _warp_alpha_by_flow,
    compute_scaled_dis_flow,
)
from worker.transcribe import TranscriptResult, TranscriptSegment, TranscriptWord


def test_dis_optical_flow_540x960_shift_invariance():
    rng = np.random.default_rng(42)
    h, w = 1920, 1080
    # Smooth textured canvas at 1080x1920 so optical flow has rich gradients across scales
    low = rng.integers(30, 225, size=(120, 68, 3), dtype=np.uint8)
    frame0 = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
    # Add sharper circular subject texture in center
    cv2.circle(frame0, (540, 860), 220, (235, 190, 90), -1)
    cv2.circle(frame0, (510, 820), 60, (40, 40, 45), -1)

    shift_x = 20.0
    m = np.float32([[1, 0, shift_x], [0, 1, 0]])
    frame1 = cv2.warpAffine(frame0, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    flow = compute_scaled_dis_flow(frame0, frame1, dis, flow_size=(540, 960))
    assert flow.shape == (h, w, 2)

    interior_dx = flow[300:1600, 180:900, 0]
    med_dx = float(np.median(interior_dx))
    assert 17.5 <= med_dx <= 22.5, f"Expected ~20px scaled DIS flow, got {med_dx:.2f}px"

    # Also verify _warp_alpha_by_flow downscales 1080x1920 inputs cleanly to 540x960 and aligns shifted mask
    alpha0 = np.zeros((h, w), dtype=np.float32)
    cv2.circle(alpha0, (540, 860), 200, 1.0, -1)
    warped, blend_w = _warp_alpha_by_flow(
        alpha0,
        cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY),
        dis,
        flow_size=(540, 960),
    )
    assert warped.shape == (h, w)
    assert blend_w.shape == (h, w)
    # Center of mass of warped alpha should track the +20px shift closely
    ys, xs = np.where(warped > 0.5)
    assert abs(float(np.mean(xs)) - (540.0 + shift_x)) <= 3.0


def test_vfr_source_normalizes_to_strict_cfr(tmp_path: Path):
    # Create synthetic VFR source by concatenating a 15fps clip and a 45fps clip into one VFR MP4
    p1 = tmp_path / "part1_15fps.mp4"
    p2 = tmp_path / "part2_45fps.mp4"
    vfr_src = tmp_path / "vfr_input.mp4"

    for out_p, r_fps, color in [(p1, 15, "red"), (p2, 45, "blue")]:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=320x240:r={r_fps}:d=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr

    concat_list = tmp_path / "list.txt"
    concat_list.write_text(f"file '{p1.name}'\nfile '{p2.name}'\n", encoding="utf-8")
    res_cat = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(vfr_src),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_cat.returncode == 0, res_cat.stderr

    vfr_info = inspect_video_vfr_and_cfr_target(vfr_src)
    assert vfr_info.is_vfr is True
    assert vfr_info.target_cfr_fps in (30, 60)

    job_dir = tmp_path / "job"
    cand = HighlightCandidate(
        clip_id="clp_vfr",
        virality_score=85,
        virality_axes=ViralityAxes(),
        virality_reason="VFR test",
        hook_title="VFR Test",
        social_caption="Test",
        segments=[EDLSegment(source_start=0.5, source_end=3.5, role="body")],
        source_start=0.5,
        source_end=3.5,
    )
    words = [
        TranscriptWord(word="Testing", start=0.6, end=1.1),
        TranscriptWord(word="variable", start=1.2, end=1.8),
        TranscriptWord(word="frame", start=1.9, end=2.4),
        TranscriptWord(word="rate", start=2.5, end=3.1),
    ]
    transcript = TranscriptResult(
        words=words,
        segments=[
            TranscriptSegment(
                text="Testing variable frame rate normalization.",
                start=0.6,
                end=3.1,
            )
        ],
        energy_timeline=[0.1, 0.1, 0.1, 0.1],
        peak_seconds=[],
        duration=4.0,
        language="en",
    )

    sliced = slice_winning_clips(
        source_video=vfr_src,
        candidates=[cand],
        transcript=transcript,
        job_dir=job_dir,
        has_audio=True,
        total_duration=4.0,
    )
    assert len(sliced) == 1
    out_clip = sliced[0][1]
    assert out_clip.exists()

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            str(out_clip),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert probe.returncode == 0
    streams = json.loads(probe.stdout)["streams"]
    v_stream = next(s for s in streams if s["codec_type"] == "video")
    a_stream = next(s for s in streams if s["codec_type"] == "audio")
    assert v_stream["r_frame_rate"] == v_stream["avg_frame_rate"]
    assert v_stream["r_frame_rate"] in ("30/1", "60/1")
    v_dur = float(v_stream["duration"])
    a_dur = float(a_stream["duration"])
    assert abs(v_dur - a_dur) <= 0.12
