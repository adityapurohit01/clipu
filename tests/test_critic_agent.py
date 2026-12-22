"""Checkpoint 4 Tests: Two-Stage Multimodal Critic (Pass A single-retry + Pass B aspect-preserving JPEGs & nudges)."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import cv2
import httpx
import pytest

from backend.config import Settings
from worker.critic_agent import (
    audit_edl_pass_a,
    audit_preview_pass_b,
    compute_pass_b_preview_size,
)
from worker.edl_schema import (
    AudioPlan,
    BriefConstraints,
    CaptionBurst,
    ClipEDL,
    HookPlan,
    MographCue,
    VisualBeat,
)
from worker.editorial_agents import CaptionArtResult, RhythmPlanResult
from worker.editorial_orchestrator import orchestrate_clip_edl
from worker.manifest import (
    AudioConfig,
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    EDLSegment,
    EngineMetadata,
    HookBarLayout,
    PaneSpec,
    SceneLayoutMap,
    SceneLayoutSegment,
    ShotSpec,
    TextLayoutConfig,
    TextLayoutDepthBeat,
    TextLayoutForegroundCue,
    VideoDimensions,
)


def _synth_video(path: Path, w: int, h: int, dur: float = 4.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=#223344:s={w}x{h}:r=30:d={dur:.2f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=240:sample_rate=48000:duration={dur:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return path


def _make_manifest_and_edl(out_w: int, out_h: int, aspect: str) -> tuple[ClipManifest, ClipEDL]:
    dur = 10.0
    words = [CaptionWord(id=f"w{i}", word=f"word{i}", start=i * 0.9, end=i * 0.9 + 0.7) for i in range(10)]
    man = ClipManifest(
        clip_id="c_crit",
        job_id="j_crit",
        language="en",
        has_headroom_portrait=True,
        source_video=VideoDimensions(width=out_w, height=out_h, fps=30.0),
        output_video=VideoDimensions(width=out_w, height=out_h, fps=30.0),
        segments=[EDLSegment(source_start=0.0, source_end=dur, role="body")],
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=dur,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[0, 0, out_w, out_h])},
            )
        ],
        captions=CaptionsConfig(preset="hormozi_yellow", enabled=True, words=words),
        audio=AudioConfig(target_lufs=-14.0),
        metadata=EngineMetadata(),
        text_layout=TextLayoutConfig(
            canvas={"width": out_w, "height": out_h},
            foreground_cues=[
                TextLayoutForegroundCue(
                    id="fc1",
                    start_sec=0.5,
                    end_sec=4.0,
                    lines=["HELLO"],
                    x_px=out_w // 2,
                    y_px=int(out_h * 0.6),
                )
            ],
            depth_beats=[
                TextLayoutDepthBeat(
                    id="db1",
                    start_sec=1.0,
                    end_sec=3.0,
                    lines=["TRUTH"],
                    x_px=out_w // 2,
                    y_px=int(out_h * 0.3),
                )
            ],
            hook_bar=HookBarLayout(enabled=True, kicker="", title="Wait", x_px=out_w // 2, y_px=320),
        ),
    )
    edl = ClipEDL(
        clip_id="c_crit",
        job_id="j_crit",
        genre="podcast",
        duration_sec=dur,
        climax_ts=8.0,
        look_preset="aurora",
        output_aspect=aspect,  # type: ignore[arg-type]
        hook_plan=HookPlan(hook_mode="straight_cold_open", hook_bar_text="Watch this closely", frame_zero_ts=0.0),
        mograph_cues=[MographCue(id="m1", primitive="behind_head_word", layer="behind_head", start=1.0, end=3.0, params={"text": "TRUTH"})],
        visual_beats=[VisualBeat(start=4.0, end=7.0, beat_type="zoom_punch_in", label="zoom")],
        caption_bursts=[CaptionBurst(id="cb1", start=0.2, end=3.0, text="word0 word1", power_words=["word1"])],
        audio_plan=AudioPlan(music_mood="lofi_podcast"),
    )
    return man, edl


def test_pass_a_deterministic_lint_and_single_retry_cap():
    """Critic Pass A catches static gaps / brief_constraints and orchestrator stops at hard max_retries=1."""
    man, _ = _make_manifest_and_edl(1080, 1920, "9:16")
    # Empty visual beats & mograph & copyright_music_risk violation -> fails Pass A
    man2 = man.model_copy(update={"shots": [ShotSpec(shot_id="s1", start=0.0, end=65.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[0, 0, 1080, 1920])})], "segments": [EDLSegment(source_start=0.0, source_end=65.0, role="body")]})

    rerun_calls = 0

    async def always_fail_pass_a(**kwargs):
        return await audit_edl_pass_a(**kwargs, settings=Settings(openrouter_api_key=""))

    async def rerun_once(edl: ClipEDL, failing_agents: list[str]) -> ClipEDL:
        nonlocal rerun_calls
        rerun_calls += 1
        return edl

    edl_out, _, _ = asyncio.run(
        orchestrate_clip_edl(
            job_id="j_crit",
            clip_id="c_crit",
            manifest=man2,
            scene_layout_map=SceneLayoutMap(segments=[SceneLayoutSegment(shot_id="s1", start_sec=0.0, end_sec=65.0, layout="TRACK", person_count=1)]),
            rhythm_res=RhythmPlanResult(),
            caption_res=CaptionArtResult(caption_bursts=[]),
            audio_plan=AudioPlan(),
            hook_plan=HookPlan(hook_mode="straight_cold_open", hook_bar_text="Bad", frame_zero_ts=0.0),
            look_preset="aurora",
            brief_constraints=BriefConstraints(copyright_music_risk=True),
            critic_pass_a_fn=always_fail_pass_a,
            rerun_specialists_fn=rerun_once,
        )
    )
    assert rerun_calls == 1
    assert edl_out.revision_count == 1
    assert edl_out.critic_pass_a is not None
    assert edl_out.critic_pass_a.passed is False


@pytest.mark.parametrize(
    ("w", "h", "aspect", "exp_w", "exp_h"),
    [
        (1080, 1920, "9:16", 448, 796),
        (1080, 1080, "1:1", 640, 640),
        (1920, 1080, "16:9", 796, 448),
    ],
)
def test_pass_b_aspect_preserving_frames_and_bounded_nudges(
    tmp_path: Path,
    w: int,
    h: int,
    aspect: str,
    exp_w: int,
    exp_h: int,
):
    """Pass B renders 5 aspect-preserving preview JPEGs (448x796, 640x640, 796x448) and applies bounded safe nudges."""
    assert compute_pass_b_preview_size(w, h) == (exp_w, exp_h)

    clip_dir = tmp_path / f"clip_{aspect.replace(':', '_')}"
    _synth_video(clip_dir / "clean_reframed.mp4", w=w, h=h, dur=4.0)
    man, edl = _make_manifest_and_edl(w, h, aspect)
    edl.duration_sec = 4.0
    orig_y = man.text_layout.foreground_cues[0].y_px
    orig_hb_y = man.text_layout.hook_bar.y_px

    captured_requests: list[dict] = []

    class _MockVLMTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            captured_requests.append(json.loads(request.content.decode("utf-8")))
            payload = {
                "hook": 8.5,
                "clarity": 8.2,
                "pacing": 8.0,
                "visual": 7.9,
                "brief_fit": 9.0,
                "issues": ["Slightly shift captions up 75px and try extreme 999px clamped nudge on hook_bar"],
                "nudges": [
                    {"target": "captions", "dx_px": 40, "dy_px": -80, "id": "fc1"},
                    {"target": "hook_bar", "dx_px": 0, "dy_px": 999},  # must clamp <= +120px and stay in safe rect
                ],
            }
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps(payload)}}], "usage": {"cost": 0.002}},
            )

    costs: list[float] = []
    settings = Settings(openrouter_api_key="dummy-vlm-key")
    edl_b, man_b = asyncio.run(
        audit_preview_pass_b(
            edl=edl,
            manifest=man,
            clip_dir=clip_dir,
            settings=settings,
            vlm_transport=_MockVLMTransport(),
            cost_accumulator=costs,
        )
    )
    # 1. Verify exactly 5 JPEGs extracted matching exact aspect-preserving dimensions
    jpgs = sorted((clip_dir / "critic_pass_b").glob("pass_b_frame_*.jpg"))
    assert len(jpgs) == 5
    img = cv2.imread(str(jpgs[0]))
    assert img is not None
    assert img.shape[1] == exp_w and img.shape[0] == exp_h

    # 2. Verify single VLM call carried 5 base64 images
    assert len(captured_requests) == 1
    msg_content = captured_requests[0]["messages"][0]["content"]
    assert sum(1 for part in msg_content if part.get("type") == "image_url") == 5
    assert costs == [0.002]

    # 3. Verify bounded nudges persisted and clamped inside +/-120px
    assert edl_b.critic_pass_b is not None
    assert edl_b.critic_pass_b.passed is True
    assert edl_b.critic_pass_b.applied_nudges  # tracks applied nudges cleanly
    assert man_b.text_layout.foreground_cues[0].y_px == orig_y - 80
    assert abs(man_b.text_layout.hook_bar.y_px - orig_hb_y) <= 120


def test_pass_b_rescales_zero_to_one_normalized_vlm_scores(tmp_path: Path) -> None:
    """Verify VLM responses in 0..1 normalized floats auto-rescale cleanly onto 0..10 scale."""
    clip_dir = tmp_path / "clp_scale"
    clip_dir.mkdir(parents=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=#1E2430:s=1080x1920:r=15:d=2.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(clip_dir / "clean_reframed.mp4"),
        ],
        check=True,
        timeout=30,
    )
    man, edl = _make_manifest_and_edl(1080, 1920, "9:16")
    edl.duration_sec = 2.5

    class _ZeroOneMockVLM(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "hook": 0.85,
                                        "clarity": 0.72,
                                        "pacing": 0.90,
                                        "visual": 0.80,
                                        "brief_fit": 0.75,
                                        "issues": [],
                                        "nudges": [],
                                    }
                                )
                            }
                        }
                    ]
                },
            )

    edl_b, _ = asyncio.run(
        audit_preview_pass_b(
            edl=edl,
            manifest=man,
            clip_dir=clip_dir,
            settings=Settings(openrouter_api_key="dummy-vlm-key"),
            vlm_transport=_ZeroOneMockVLM(),
        )
    )
    assert edl_b.critic_pass_b is not None
    assert edl_b.critic_pass_b.axes.hook == 8.5
    assert edl_b.critic_pass_b.axes.clarity == 7.2
    assert edl_b.critic_pass_b.overall_score == pytest.approx(8.04, abs=0.05)
    assert edl_b.critic_pass_b.passed is True
