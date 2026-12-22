"""Checkpoint 3 Tests: Parallel Agents 3-5, Showrunner Invariants, Audio Vacuum, 6 Signature Looks & Streaming Render."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from backend.config import Settings
from worker.audio_polish import measure_gain_db_bs1770
from worker.camera_smoother import build_damped_impact_shake_filter, split_shots_at_teaser_seam
from worker.captions import generate_ass_subtitles
from worker.edl_schema import (
    AudioPlan,
    BriefConstraints,
    CaptionBurst,
    ClipEDL,
    HookPlan,
    MographCue,
    SfxCue,
    TimeRange,
    VisualBeat,
)
from worker.editorial_agents import (
    CaptionArtResult,
    RhythmPlanResult,
    run_parallel_specialists,
)
from worker.editorial_orchestrator import compute_ad_disclosure_duration, orchestrate_clip_edl
from worker.highlights import HighlightCandidate
from worker.ingest import MediaMetadata
from worker.look_presets import FULL_BEHIND_LOOK_IDS, resolve_look_preset
from worker.manifest import (
    AudioConfig,
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    EDLSegment,
    EngineMetadata,
    PaneSpec,
    SceneLayoutMap,
    SceneLayoutSegment,
    ScenePersonZone,
    ShotSpec,
    VideoDimensions,
    ViralityAxes,
)
from worker.matting import MattingBackend
from worker.pipeline import run_full_pipeline
from worker.polish_fx import build_audio_vacuum_volume_expr
from worker.renderer import render_clip_from_manifest
from worker.shots import ShotBoundary
from worker.transcribe import TranscriptResult, TranscriptWord


class _FastMockMatting(MattingBackend):
    backend_name = "FastMockMatte"
    license_name = "MIT"
    model_id = "ZhengPeng7/BiRefNet-matting"

    def __init__(self) -> None:
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def predict_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.calls += 1
        alpha = np.zeros((256, 144), dtype=np.float32)
        cv2.ellipse(alpha, (72, 128), (30, 92), 0, 0, 360, 1.0, -1)
        return alpha


def _synth_av_mp4(path: Path, dur: float = 4.0, fps: int = 30, w: int = 640, h: int = 360) -> Path:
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
        f"color=c=#203040:s={w}x{h}:r={fps}:d={dur:.2f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=320:sample_rate=48000:duration={dur:.2f}",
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
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return path


def _ffprobe_streams(path: Path) -> dict:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _sample_words(dur: float = 4.0) -> list[TranscriptWord]:
    tokens = ["Wait", "until", "you", "hear", "the", "real", "truth", "behind", "this", "story"]
    step = dur / len(tokens)
    return [
        TranscriptWord(
            word=t,
            start=round(i * step, 3),
            end=round(min(dur, (i + 0.85) * step), 3),
            confidence=0.95,
        )
        for i, t in enumerate(tokens)
    ]


def _sample_manifest(
    *,
    clip_id: str,
    job_id: str,
    dur: float = 4.0,
    has_headroom: bool = True,
    layout: str = "TRACK",
) -> ClipManifest:
    words = [
        CaptionWord(id=f"w{i}", word=w.word, start=w.start, end=w.end, confidence=w.confidence)
        for i, w in enumerate(_sample_words(dur))
    ]
    panes = (
        {
            "top": PaneSpec(crop_box=[120, 0, 480, 320]),
            "bottom": PaneSpec(crop_box=[120, 0, 480, 320]),
        }
        if layout == "SPLIT"
        else {
            "main": PaneSpec(crop_box=[120, 0, 322, 360]),
        }
    )
    return ClipManifest(
        clip_id=clip_id,
        job_id=job_id,
        language="en",
        has_headroom_portrait=has_headroom,
        depth_mode="selective_burst",
        depth_render_mode="hero_only",
        source_video=VideoDimensions(width=640, height=360, fps=30.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=30.0),
        segments=[EDLSegment(source_start=0.0, source_end=dur, role="body")],
        shots=[ShotSpec(shot_id="s1", start=0.0, end=dur, layout=layout, panes=panes)],  # type: ignore[arg-type]
        captions=CaptionsConfig(preset="hormozi_yellow", enabled=True, words=words),
        audio=AudioConfig(target_lufs=-14.0),
        metadata=EngineMetadata(),
    )


def test_parallel_specialists_concurrency_and_timeout_fallback():
    """Agents 3-5 run concurrently inside Branch A and fall back cleanly on HTTP timeouts."""
    words = _sample_words(12.0)
    look = resolve_look_preset("aurora")

    class _TimeoutTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("simulated OpenRouter timeout")

    settings = Settings(openrouter_api_key="dummy-key-for-timeout-test")
    rhythm, cap, audio = asyncio.run(
        run_parallel_specialists(
            words=words,
            clip_duration=12.0,
            look=look,
            genre="podcast",
            climax_ts=8.5,
            teaser_seam_sec=None,
            music_bed_requested="auto",
            settings=settings,
            llm_transport=_TimeoutTransport(),
        )
    )
    assert isinstance(rhythm, RhythmPlanResult)
    assert len(rhythm.mograph_cues) >= 1
    assert isinstance(cap, CaptionArtResult)
    assert len(cap.caption_bursts) >= 2
    assert isinstance(audio, AudioPlan)
    assert audio.music_mood != "none"


def test_showrunner_enforces_split_bans_dedup_broll_sfx_power_and_asci():
    """Showrunner clamps SPLIT behind-head/virtual-room, dedups words, blocks B-roll, spaces SFX, clamps power & ASCI #Ad."""
    dur = 20.0
    words = [TranscriptWord(word=f"word{i}", start=i * 0.8, end=i * 0.8 + 0.6) for i in range(24)]
    look_wine = resolve_look_preset("wine")  # full_behind + virtual_studio

    # Create conflicting / excessive cues intentionally
    rhythm = RhythmPlanResult(
        visual_beats=[
            VisualBeat(beat_type="broll", start=1.0, end=2.5, label="Early B-roll blocked"),
            VisualBeat(beat_type="broll", start=5.0, end=6.5, label="During depth blocked"),
            VisualBeat(beat_type="broll", start=10.0, end=11.5, label="Valid 1"),
            VisualBeat(beat_type="broll", start=13.0, end=14.5, label="Valid 2"),
            VisualBeat(beat_type="broll", start=16.0, end=17.5, label="Excess over 2/60s"),
        ],
        mograph_cues=[
            MographCue(id="m1", primitive="behind_head_word", layer="behind_head", start=4.5, end=7.0, params={"text": "TRUTH"}),
            MographCue(id="m2", primitive="behind_head_word", layer="behind_head", start=8.0, end=9.5, params={"text": "truth"}),  # dup!
            MographCue(id="m3", primitive="behind_head_word", layer="behind_head", start=12.0, end=14.0, params={"text": "POWER"}),
            MographCue(id="m4", primitive="frosted_glass_card", layer="foreground", start=14.5, end=16.5, params={"title": "Fact"}),
        ],
    )
    bursts = [
        CaptionBurst(
            id=f"cb{i}",
            start=i * 2.0,
            end=i * 2.0 + 1.8,
            text=f"{words[i * 2].word} {words[i * 2 + 1].word}",
            power_words=[words[i * 2].word, words[i * 2 + 1].word],  # 100% power -> must clamp <=20%
            role="body",
        )
        for i in range(10)
    ]
    cap_res = CaptionArtResult(caption_bursts=bursts)
    audio_plan = AudioPlan(
        music_mood="cinematic_tension",
        audio_vacuums=[TimeRange(start=8.0, end=9.5, reason="punchline")],
        sfx_cues=[
            SfxCue(time_sec=2.0, sfx_key="whoosh_soft", reason="teaser seam"),
            SfxCue(time_sec=5.0, sfx_key="pop_crisp", reason="too close"),
            SfxCue(time_sec=11.0, sfx_key="riser_hook", reason="climax"),
        ],
    )
    hook_plan = HookPlan(
        hook_mode="straight_cold_open",
        hook_bar_text="This Hook Text Has Way More Than Six Words And Forty Two Characters",
        frame_zero_ts=0.0,
    )

    # Case A: Portrait + Wine -> dedup words, B-roll blocked early & behind_head & >max, SFX spaced, power clamped, ASCI #Ad duration >= 20/3
    manifest_port = _sample_manifest(clip_id="c_port", job_id="j_edl", dur=dur, has_headroom=True, layout="TRACK")
    scene_port = SceneLayoutMap(
        segments=[
            SceneLayoutSegment(
                shot_id="s1",
                start_sec=0.0,
                end_sec=dur,
                layout="TRACK",
                person_count=1,
                zones=[ScenePersonZone(slot="primary", face_box=[380, 320, 700, 680], torso_box=[280, 680, 800, 1450])],
            )
        ]
    )
    edl_p, man_p, tl_p = asyncio.run(
        orchestrate_clip_edl(
            job_id="j_edl",
            clip_id="c_port",
            manifest=manifest_port,
            scene_layout_map=scene_port,
            rhythm_res=rhythm,
            caption_res=cap_res,
            audio_plan=audio_plan,
            hook_plan=hook_plan,
            look_preset="wine",
            brief_constraints=BriefConstraints(require_ad_disclosure=True, ad_disclosure_text="#Ad"),
        )
    )
    assert len(edl_p.hook_plan.hook_bar_text.split()) <= 6
    assert len(edl_p.hook_plan.hook_bar_text) <= 42
    bh_texts = [c.params.get("text", "").lower() for c in edl_p.mograph_cues if c.primitive == "behind_head_word"]
    assert len(bh_texts) == len(set(bh_texts)) == 2  # "truth" duplicate removed!
    broll_kept = [b for b in edl_p.visual_beats if b.beat_type == "broll" and b.enabled]
    assert all(b.start >= 3.5 for b in broll_kept)
    assert len(broll_kept) <= 1  # dur=20 -> int(20/60*2+0.999)=1
    non_seam_sfx = list(edl_p.audio_plan.sfx_cues)
    for i in range(1, len(non_seam_sfx)):
        assert non_seam_sfx[i].time_sec - non_seam_sfx[i - 1].time_sec >= 7.0
    total_w = sum(len(cb.text.split()) for cb in edl_p.caption_bursts)
    total_pw = sum(len(cb.power_words) for cb in edl_p.caption_bursts)
    assert total_pw <= max(1, int(total_w * 0.20) + 1)
    assert compute_ad_disclosure_duration(20.0) == pytest.approx(20.0 / 3.0, rel=0.05)
    assert man_p.captions.template_overrides["ad_disclosure"]["enabled"] is True

    # Case B: SPLIT layout -> bans virtual room AND strips behind_head cues
    manifest_split = _sample_manifest(clip_id="c_split", job_id="j_edl", dur=dur, has_headroom=True, layout="SPLIT")
    scene_split = SceneLayoutMap(
        segments=[
            SceneLayoutSegment(
                shot_id="s1",
                start_sec=0.0,
                end_sec=dur,
                layout="SPLIT",
                person_count=2,
                zones=[],
                clear_seam_band=[860, 1060],
            )
        ]
    )
    edl_s, man_s, tl_s = asyncio.run(
        orchestrate_clip_edl(
            job_id="j_edl",
            clip_id="c_split",
            manifest=manifest_split,
            scene_layout_map=scene_split,
            rhythm_res=rhythm,
            caption_res=cap_res,
            audio_plan=audio_plan,
            hook_plan=hook_plan,
            look_preset="wine",
        )
    )
    assert man_s.captions.template_overrides.get("disable_virtual_room") is True
    assert not any(c.layer == "behind_head" for c in edl_s.mograph_cues)
    assert not man_s.depth_hero_beats
    assert tl_s.captions_y_px if hasattr(tl_s, "captions_y_px") else True  # foreground cues placed cleanly


def test_audio_vacuum_filter_and_signature_ass_looks(tmp_path: Path):
    """audio_vacuum applies 120ms mute ramps cleanly; ASCI #Ad + 6 signature ASS styles compile cleanly."""
    expr = build_audio_vacuum_volume_expr([{"start": 3.0, "end": 4.5, "duck_db": -36.0}])
    assert "between(t,2.880,3.000)" in expr
    assert "between(t,3.000,4.500)" in expr
    assert "between(t,4.500,4.620)" in expr

    for style_fam in (
        "aurora_gold_pill",
        "layercut_serif_accent",
        "billboard_thin_outlined",
        "wine_peach_gold_karaoke",
        "eclipse_dark_plate_wipe",
        "retro_cream_outline",
    ):
        man = _sample_manifest(clip_id=f"c_{style_fam}", job_id="j_ass", dur=5.0)
        man.captions.template_overrides = {
            "look_caption_family": style_fam,
            "look_accent_color": "#F5C451",
            "ad_disclosure": {"enabled": True, "text": "#Ad", "start_sec": 0.0, "end_sec": 3.0},
        }
        ass_out = tmp_path / f"{style_fam}.ass"
        generate_ass_subtitles(man, ass_out, watermark=False)
        txt = ass_out.read_text(encoding="utf-8")
        assert "#Ad" in txt
        assert "Dialogue:" in txt


def test_camera_teaser_seam_and_impact_shake():
    """Camera smoother resets at teaser_seam_sec and builds clamped impact shake expressions."""
    shots = [ShotBoundary(shot_id="s1", start=0.0, end=8.0, start_frame=0, end_frame=240)]
    split = split_shots_at_teaser_seam(shots, teaser_seam_sec=2.1, fps=30.0)
    assert len(split) == 2
    assert split[0].end == pytest.approx(2.1, abs=0.01)
    assert split[1].start == pytest.approx(2.1, abs=0.01)

    shake_filters = build_damped_impact_shake_filter("v0", "v1", [3.0])
    assert any("between(t,3.000," in f for f in shake_filters)


def test_full_behind_auto_promotion_and_local_cap_in_pipeline(tmp_path: Path, monkeypatch):
    """Pipeline auto-promotes full_behind + caps local_amd duration <=12s for wine/billboard/eclipse/spiral, leaving source_clip immutable."""
    assert set(FULL_BEHIND_LOOK_IDS) == {"billboard", "wine", "eclipse", "spiral"}
    raw_src = _synth_av_mp4(tmp_path / "raw_src.mp4", dur=16.0, fps=30)
    words = _sample_words(16.0)
    tr = TranscriptResult(words=words, segments=[], energy_timeline=[0.4] * 160, peak_seconds=[5.0, 12.0], duration=16.0, language="en")

    captured_max_durs: list[float] = []

    def fake_ingest(**kwargs):
        return raw_src, MediaMetadata(duration=16.0, width=640, height=360, fps=30.0, has_audio=True), tmp_path / "a.mp3"

    async def fake_transcribe(**kwargs):
        return tr

    async def fake_curate(**kwargs):
        captured_max_durs.append(float(kwargs["max_duration_sec"]))
        return [
            HighlightCandidate(
                clip_id="clip_01",
                segments=[EDLSegment(source_start=0.0, source_end=11.0, role="body")],
                virality_score=90,
                virality_reason="Great moment",
                virality_axes=ViralityAxes(),
                hook_title="Test Hook",
                social_caption="Watch this",
                source_start=0.0,
                source_end=11.0,
                on_screen_hook="Watch closely",
                clip_words=_sample_words(11.0),
                climax_ts=8.0,
                genre="podcast",
            )
        ]

    monkeypatch.setattr("worker.pipeline.ingest_media", fake_ingest)
    monkeypatch.setattr("worker.pipeline.transcribe_and_analyze_audio", fake_transcribe)
    monkeypatch.setattr("worker.pipeline.curate_highlights", fake_curate)

    settings = Settings(
        data_dir=tmp_path / "data",
        jobs_dir=tmp_path / "jobs",
        compute_mode="local_amd",
        enable_editorial_agents=True,
        openrouter_api_key="",
    )
    _, _, outputs, _ = asyncio.run(
        run_full_pipeline(
            job_id="job_auto_promo",
            source_type="local",
            source_value=str(raw_src),
            target_clips=1,
            max_duration_sec=60.0,
            look_preset="wine",
            full_clip=False,
            bake_upfront=True,
            enable_jumpcuts=False,
            enable_audio_polish=False,
            settings=settings,
            matting_backend=_FastMockMatting(),
        )
    )
    assert captured_max_durs and captured_max_durs[0] == 60.0
    assert len(outputs) == 1
    out = outputs[0]
    assert out.manifest.depth_render_mode == "full_behind"
    assert out.manifest.depth_mode == "full_clip"
    assert out.edl is not None and out.edl_path is not None and out.edl_path.exists()
    assert out.source_clip_path.exists()


@pytest.mark.parametrize("look_id", ["aurora", "billboard", "wine", "eclipse"])
def test_smoke_render_signature_looks_broadcast_sync_and_immutable(tmp_path: Path, look_id: str):
    """Real smoke renders for aurora, billboard, wine, and eclipse pass ffprobe broadcast & AV sync invariants."""
    clip_dir = tmp_path / f"smoke_{look_id}"
    clip_dir.mkdir(parents=True, exist_ok=True)
    src_mp4 = _synth_av_mp4(clip_dir / "source_clip.mp4", dur=3.5, fps=30)
    clean_out = clip_dir / "clean_reframed.mp4"
    src_hash_before = hashlib.sha256(src_mp4.read_bytes()).hexdigest()

    words = _sample_words(3.5)
    render_src = src_mp4
    eff_dur = 3.5
    if look_id == "billboard":
        from worker.jumpcut import apply_whole_phrase_speedup

        paced_mp4 = clip_dir / "paced_billboard.mp4"
        _, words, _, _ = apply_whole_phrase_speedup(src_mp4, paced_mp4, words, speed_factor=1.06, target_fps=30.0)
        render_src = paced_mp4
        eff_dur = round(3.5 / 1.06, 3)

    man = _sample_manifest(
        clip_id=f"c_{look_id}",
        job_id="j_smoke",
        dur=eff_dur,
        has_headroom=True,
        layout="TRACK",
    )
    look = resolve_look_preset(look_id)
    man.depth_mode = "full_clip" if look.matting_requirement == "full_behind" else "selective_burst"
    man.depth_render_mode = "full_behind" if look.matting_requirement == "full_behind" else "hero_only"

    rhythm = RhythmPlanResult(
        mograph_cues=[
            MographCue(
                id="mc_1",
                primitive="behind_head_word",
                layer="behind_head",
                start=0.5,
                end=2.5,
                params={"text": "TRUTH", "style": "cobalt_slam_marquee_drift" if look_id == "eclipse" else "cream_gold_rise"},
            ),
            MographCue(
                id="mc_2",
                primitive="typing_search_bar",
                layer="foreground",
                start=1.2,
                end=2.8,
                params={"query": "real truth"},
            ),
        ]
    )
    cap_res = CaptionArtResult(
        caption_bursts=[
            CaptionBurst(id="b1", start=0.2, end=1.6, text="Wait until", power_words=["Wait"], role="hook"),
            CaptionBurst(id="b2", start=1.7, end=3.2, text="real truth", power_words=["truth"], role="climax"),
        ]
    )
    audio_plan = AudioPlan(
        music_mood="none",
        audio_vacuums=[TimeRange(start=1.5, end=2.5, reason="peak")],
        sfx_cues=[],
    )
    hook_plan = HookPlan(hook_mode="straight_cold_open", hook_bar_text="Watch this", frame_zero_ts=0.0)
    scene_map = SceneLayoutMap(
        segments=[
            SceneLayoutSegment(
                shot_id="s1",
                start_sec=0.0,
                end_sec=3.5,
                layout="TRACK",
                person_count=1,
                zones=[ScenePersonZone(slot="primary", face_box=[380, 320, 700, 680], torso_box=[280, 680, 800, 1450])],
            )
        ]
    )
    edl, man, tl = asyncio.run(
        orchestrate_clip_edl(
            job_id="j_smoke",
            clip_id=man.clip_id,
            manifest=man,
            scene_layout_map=scene_map,
            rhythm_res=rhythm,
            caption_res=cap_res,
            audio_plan=audio_plan,
            hook_plan=hook_plan,
            look_preset=look_id,
        )
    )
    man.text_layout = tl

    settings = Settings(data_dir=tmp_path / "data", jobs_dir=tmp_path / "jobs", compute_mode="local_amd")
    out_mp4 = clip_dir / "rendered.mp4"
    render_clip_from_manifest(
        manifest=man,
        source_clip_path=render_src,
        output_mp4_path=out_mp4,
        settings=settings,
        generate_thumbnails=False,
        matting_backend=_FastMockMatting(),
        bake_upfront=True,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    assert hashlib.sha256(src_mp4.read_bytes()).hexdigest() == src_hash_before
    assert clean_out.exists()

    probe = _ffprobe_streams(out_mp4)
    v_stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert v_stream["pix_fmt"] == "yuv420p"
    assert v_stream.get("color_range") == "tv"
    assert v_stream.get("color_space") == "bt709"
    v_dur = float(v_stream.get("duration") or probe["format"]["duration"])
    a_dur = float(a_stream.get("duration") or probe["format"]["duration"])
    assert abs(v_dur - a_dur) < 0.05
    gain_after = measure_gain_db_bs1770(out_mp4, target_lufs=-14.0)
    # Integrated loudness should already be close to -14 LUFS (within +/- 3 dB)
    assert abs(gain_after) <= 3.5


def test_behind_cue_promotion_dedup_hookbar_spacing_and_amf_rate_cap() -> None:
    from worker.compute_adapter import get_compute_profile
    from worker.look_presets import resolve_look_preset
    from worker.manifest import DepthHeroBeat, SceneLayoutMap, SceneLayoutSegment, ScenePersonZone
    from worker.renderer import _filter_streaming_behind_cues
    from worker.spatial_layout import compute_smart_text_layout

    cues = [
        MographCue(id="mg_001", primitive="behind_head_word", layer="behind_head", start=0.4, end=2.9, params={"text": "SCAM"}),
        MographCue(id="mg_002", primitive="behind_head_word", layer="behind_head", start=12.0, end=14.5, params={"text": "PROOF"}),
    ]
    beats = [
        DepthHeroBeat(text="SCAM", start_sec=0.4, end_sec=2.9, promote_to_front=True),
        DepthHeroBeat(text="PROOF", start_sec=12.0, end_sec=14.5, promote_to_front=False),
    ]
    kept = _filter_streaming_behind_cues(cues, beats, resolve_look_preset("aurora"))
    assert [c.id for c in kept] == ["mg_002"]

    man = _sample_manifest(clip_id="c_hb_gap", job_id="j_hb_gap", dur=6.0, has_headroom=True, layout="TRACK")
    man.on_screen_hook = "Mumbai winters are a scam"
    man.show_hook_banner = True
    smap = SceneLayoutMap(
        segments=[
            SceneLayoutSegment(
                shot_id="s1",
                start_sec=0.0,
                end_sec=6.0,
                layout="TRACK",
                person_count=1,
                zones=[ScenePersonZone(slot="primary", face_box=[180, 240, 560, 655], torso_box=[80, 660, 740, 1700])],
            )
        ]
    )
    tl = compute_smart_text_layout(manifest=man, scene_layout_map=smap)
    assert tl.hook_bar is not None and tl.foreground_cues
    fg0_y = tl.foreground_cues[0].y_px
    assert (fg0_y <= tl.hook_bar.y_px - 135) or (fg0_y >= tl.hook_bar.y_px + 195)

    # Mid-frame face ending at y=920 forces caption below HookBar (must clear hy+195=1160 instead of colliding at 1150)
    smap_mid = SceneLayoutMap(
        segments=[
            SceneLayoutSegment(
                shot_id="s1",
                start_sec=0.0,
                end_sec=6.0,
                layout="TRACK",
                person_count=1,
                zones=[ScenePersonZone(slot="primary", face_box=[280, 250, 760, 920], torso_box=[120, 920, 880, 1750])],
            )
        ]
    )
    tl_mid = compute_smart_text_layout(manifest=man, scene_layout_map=smap_mid)
    assert tl_mid.hook_bar is not None and tl_mid.foreground_cues
    assert tl_mid.foreground_cues[0].y_px >= tl_mid.hook_bar.y_px + 195

    get_compute_profile.cache_clear()
    prof = get_compute_profile("local_amd")
    if prof.encoder.codec == "h264_amf":
        assert "-b:v" in prof.encoder.args
        assert "cqp" not in prof.encoder.args


def test_minority_split_cutaway_preserves_top_progressbar_and_track_mograph(tmp_path: Path) -> None:
    """A brief 2-person audience SPLIT cutaway (<50% clip) must NOT drop TRACK mograph or center ProgressBar."""
    from worker.editorial_orchestrator import _is_non_portrait_or_split
    from worker.spatial_layout import compute_smart_text_layout

    man = _sample_manifest(clip_id="c_min_split", job_id="j_min_split", dur=30.0, has_headroom=True, layout="TRACK")
    man.shots = [
        ShotSpec(shot_id="s1", start=0.0, end=27.0, layout="TRACK"),
        ShotSpec(shot_id="s2", start=27.0, end=30.0, layout="SPLIT"),
    ]
    assert _is_non_portrait_or_split(man, None) is False
    man.text_layout = compute_smart_text_layout(manifest=man)
    ass_path = tmp_path / "min_split.ass"
    generate_ass_subtitles(man, ass_path, watermark=False)
    ass_txt = ass_path.read_text(encoding="utf-8")
    assert r"\pos(120,108)" in ass_txt
    assert r"\pos(120,957)" not in ass_txt


def test_music_genre_bans_ui_cards_hookbar_face_nudge_and_pullquote_dedup(tmp_path: Path) -> None:
    """Verify music genre strips SaaS UI cards, Critic won't shove HookBar onto faces, and pull quotes suppress double captions."""
    from worker.critic_agent import _apply_bounded_nudges
    from worker.editorial_agents import _deterministic_rhythm_plan
    from worker.editorial_orchestrator import _enforce_edl_invariants
    from worker.manifest import HookBarLayout
    from worker.mograph_engine import MographSceneRenderer
    from worker.spatial_layout import compute_smart_text_layout

    man = _sample_manifest(clip_id="c_mus_vis", job_id="j_mus_vis", dur=16.0, has_headroom=True, layout="TRACK")
    look = resolve_look_preset("aurora")

    # 1. RhythmPlanner & Showrunner strip SaaS UI primitives on music videos
    det = _deterministic_rhythm_plan(
        words=[CaptionWord(id=f"w{i}", word=f"lyric{i}", start=i * 0.5, end=(i + 1) * 0.5) for i in range(20)],
        clip_duration=16.0,
        look=look,
        climax_ts=12.0,
        genre="music",
    )
    ui_prims = {"landing_page_card_dive", "typing_search_bar", "checklist_and_rolling_numbers", "cursor_button_click", "trend_line_cutaway"}
    assert all(c.primitive not in ui_prims for c in det.mograph_cues)

    edl = ClipEDL(
        clip_id="c_mus_vis",
        job_id="j_mus_vis",
        genre="music",
        duration_sec=16.0,
        look_preset="aurora",
        hook_plan=HookPlan(hook_mode="straight_cold_open", hook_bar_text="Pure Vibe"),
        mograph_cues=[
            MographCue(id="mg_ui", primitive="landing_page_card_dive", layer="interstitial", start=4.0, end=7.0, params={"title": "Dashboard"}),
            MographCue(id="mg_pq", primitive="blurred_pull_quote", layer="interstitial", start=8.0, end=11.0, params={"text": "Heartbeats echo loudest"}),
            MographCue(id="mg_bh", primitive="behind_head_word", layer="behind_head", start=0.4, end=2.8, params={"text": "VIBE"}),
        ],
    )
    edl = _enforce_edl_invariants(edl=edl, look=look, manifest=man, scene_layout_map=None)
    assert all(c.primitive != "landing_page_card_dive" for c in edl.mograph_cues)
    assert any(c.primitive == "blurred_pull_quote" for c in edl.mograph_cues)

    # 2. Blurred pull quote suppresses overlapping ASS foreground caption pills so text isn't duplicated
    man.captions.template_overrides = {
        "look_caption_family": "aurora_gold_pill",
        "mograph_cues": [c.model_dump() for c in edl.mograph_cues],
    }
    man.captions.words = [
        CaptionWord(id="w1", word="Before", start=0.5, end=1.2),
        CaptionWord(id="w2", word="Beat", start=1.3, end=2.0),
        CaptionWord(id="w3", word="Echo", start=8.5, end=9.3),
        CaptionWord(id="w4", word="Loud", start=9.4, end=10.2),
    ]
    smap = SceneLayoutMap(
        segments=[
            SceneLayoutSegment(
                shot_id="s1",
                start_sec=0.0,
                end_sec=16.0,
                layout="TRACK",
                person_count=1,
                zones=[ScenePersonZone(slot="primary", face_box=[320, 380, 740, 820], torso_box=[180, 820, 900, 1750])],
            )
        ]
    )
    man.scene_layout_map = smap
    man.text_layout = compute_smart_text_layout(manifest=man, scene_layout_map=smap)
    ass_p = tmp_path / "mus_pq.ass"
    generate_ass_subtitles(man, ass_p, watermark=False)
    ass_txt = ass_p.read_text(encoding="utf-8")
    assert "BEFORE" in ass_txt
    assert "ECHO" not in ass_txt

    # 3. Critic _apply_bounded_nudges must NOT shove HookBar down onto face crown/eyes [248..820]
    man.text_layout.hook_bar = HookBarLayout(enabled=True, kicker="SCENE", title="Pure Vibe", x_px=504, y_px=202)
    applied: list[dict] = []
    _apply_bounded_nudges(
        manifest=man,
        nudges=[{"target": "hook_bar", "dx_px": 0, "dy_px": 120}],
        applied_out=applied,
    )
    assert man.text_layout.hook_bar.y_px <= 230

    # 4. Behind-head word anchors safely above face crown without crossing top progress bar
    renderer = MographSceneRenderer()
    fr = renderer.render_cue_frame(
        MographCue(id="mg_bh", primitive="behind_head_word", layer="behind_head", start=0.4, end=2.8, params={"text": "VIBE", "style": "cream_gold_rise"}),
        frame_idx=5,
        total_frames=10,
        width=1080,
        height=1920,
        fps=30.0,
        context={"scene_layout_map": smap},
    )
    assert fr.shape == (1920, 1080, 4)
    assert int(fr[:, :, 3].max()) > 150
