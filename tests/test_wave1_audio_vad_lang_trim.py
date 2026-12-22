"""Wave 1 Verification Tests: Audio Polish, Silero VAD Jump-Cuts, 3-Point Lang, Confidence & Trim-by-Text."""

from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path

import httpx
import numpy as np
import pytest

from worker import audio_polish as polish_mod
from worker import jumpcut as jumpcut_mod
from worker import pipeline as pipe_mod
from worker.audio_polish import detect_music_dominant, polish_clip_audio
from worker.ingest import probe_media
from worker.jumpcut import apply_jump_cuts, remap_time_through_keep_intervals
from worker.manifest import (
    AudioConfig,
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    PaneSpec,
    ShotSpec,
    VideoDimensions,
)
from worker.pipeline import run_full_pipeline
from worker.renderer import render_clip_from_manifest
from worker.spatial_layout import compute_smart_text_layout
from worker.transcribe import (
    TranscriptWord,
    _collect_faster_whisper_results,
    detect_language_3point,
    stitch_chunk_transcripts,
)


def _synth_tone_video(path: Path, duration: float = 3.0, freq: int = 440) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=640x360:rate=30:duration={duration:.2f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq}:sample_rate=48000:duration={duration:.2f}",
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


def _synth_audio_file(path: Path, duration: float) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=220:sample_rate=16000:duration={duration:.2f}",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "32k",
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)
    return path


def _synth_speech_paused_video(path: Path) -> Path:
    """5.0s video: burst 0.2..1.3s, silence 1.3..3.3s, burst 3.3..4.4s, silence 4.4..5.0s."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=30:duration=5.0",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=320:sample_rate=48000:duration=5.0",
        "-af",
        "volume='if(between(t,0.2,1.3)+between(t,3.3,4.4),0.6,0.0)':eval=frame",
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


def test_1_dependency_isolation_windows_vs_gpu():
    req_cpu = Path("requirements.txt").read_text(encoding="utf-8").lower()
    assert "silero-vad" in req_cpu
    assert "deepfilter-stream" in req_cpu
    for forbidden in ("resemble-enhance", "clearvoice", "torchaudio", "onnxruntime-gpu"):
        assert forbidden not in req_cpu, f"Forbidden GPU/torchaudio dep in requirements.txt: {forbidden}"

    req_gpu = Path("requirements-gpu.txt").read_text(encoding="utf-8").lower()
    for needed in ("clearvoice", "resemble-enhance", "silero-vad[onnx-gpu]", "onnxruntime-gpu"):
        assert needed in req_gpu


def test_2_three_point_language_detection_majority_and_tiebreak(tmp_path):
    long_mp3 = _synth_audio_file(tmp_path / "long_110s.mp3", duration=110.0)
    short_mp3 = _synth_audio_file(tmp_path / "short_30s.mp3", duration=30.0)

    # <= 90s skips 3-point extraction cleanly
    assert detect_language_3point(short_mp3, duration=30.0, detector_fn=lambda _p: ("en", 0.9)) is None

    # English intro (10%) overruled by Hindi body (50%, 85%)
    seq_votes = iter([("english", 0.95), ("hi", 0.88), ("hindi", 0.92)])
    assert detect_language_3point(long_mp3, duration=110.0, detector_fn=lambda _p: next(seq_votes)) == "hi"

    # 3-way tie breaks by highest probability
    tie_votes = iter([("en", 0.61), ("hi", 0.93), ("es", 0.72)])
    assert detect_language_3point(long_mp3, duration=110.0, detector_fn=lambda _p: next(tie_votes)) == "hi"


def test_3_word_confidence_persisted_into_text_layout(tmp_path):
    words, _ = stitch_chunk_transcripts(
        [
            (
                0.0,
                {
                    "words": [
                        {"word": "Hello", "start": 0.1, "end": 0.5, "probability": 0.964},
                        {"word": "mumble", "start": 0.6, "end": 1.0, "confidence": 0.423},
                    ]
                },
            )
        ]
    )
    assert words[0].confidence == pytest.approx(0.96, abs=1e-4)
    assert words[1].confidence == pytest.approx(0.42, abs=1e-4)

    fw_words, _, _ = _collect_faster_whisper_results(
        [
            types.SimpleNamespace(
                text="Test word",
                start=0.0,
                end=1.0,
                words=[types.SimpleNamespace(word="Test", start=0.1, end=0.5, probability=0.618)],
            )
        ],
        types.SimpleNamespace(language="en"),
    )
    assert fw_words[0].confidence == pytest.approx(0.62, abs=1e-4)

    manifest = ClipManifest(
        clip_id="clp_conf",
        job_id="job_conf",
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=2.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[0, 0, 405, 720])},
            )
        ],
        captions=CaptionsConfig(
            template_id="hormozi_punch",
            words=[
                CaptionWord(id="w1", word="Hello", start=0.1, end=0.5, confidence=0.96),
                CaptionWord(id="w2", word="mumble", start=0.6, end=1.0, confidence=0.42),
            ],
        ),
    )
    tl = compute_smart_text_layout(manifest=manifest)
    assert tl.foreground_cues
    confs = [w.confidence for cue in tl.foreground_cues for w in cue.words]
    assert confs == [0.96, 0.42]


def test_4_studio_audio_polish_music_bypass_and_afftdn_fallback(tmp_path, monkeypatch):
    # Continuous broadband / harmonic chord with 0 speech -> music auto-bypass skips neural denoise
    music_mp4 = _synth_tone_video(tmp_path / "music.mp4", duration=2.0, freq=440)
    out_music = tmp_path / "music_polished.mp4"

    denoise_calls: list[str] = []

    def _spy_denoise(samples):
        denoise_calls.append("called")
        return samples

    monkeypatch.setattr(polish_mod, "_denoise_deepfilter_48k", _spy_denoise)
    polish_clip_audio(music_mp4, out_music, enable_audio_polish=True, enable_dereverb=False)
    assert out_music.exists() and out_music.stat().st_size > 0
    assert denoise_calls == []
    m_meta = probe_media(out_music)
    assert m_meta.has_audio and m_meta.width == 640 and m_meta.height == 360

    # Verify speech-dominant path falls back cleanly to afftdn if DeepFilter raises
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    env = (np.sin(2 * np.pi * 3.0 * t) > 0.0).astype(np.float32)
    speech_sig = env * 0.4 * np.sin(2 * np.pi * 240.0 * t)
    monkeypatch.setattr(polish_mod, "_estimate_vad_speech_ratio", lambda _s: 0.78)
    is_music, _ = detect_music_dominant(speech_sig, sample_rate=sr)
    assert is_music is False

    monkeypatch.setattr(polish_mod, "detect_music_dominant", lambda *_a, **_kw: (False, {"speech_ratio": 0.8}))

    def _fail_df(_samples):
        raise RuntimeError("offline df")

    monkeypatch.setattr(polish_mod, "_denoise_deepfilter_48k", _fail_df)
    out_fallback = tmp_path / "speech_afftdn.mp4"
    polish_clip_audio(music_mp4, out_fallback, enable_audio_polish=True)
    assert out_fallback.exists() and out_fallback.stat().st_size > 0

    # Vocal music MV (even with 55% VAD singing ratio) must auto-bypass denoising via metadata OR sub-bass sustained floor
    vocal_mv_speech, metrics_meta = detect_music_dominant(
        speech_sig,
        sample_rate=sr,
        source_category="Music",
        source_title="Artist - Track ( Official Video )",
    )
    assert vocal_mv_speech is True and metrics_meta.get("metadata_music") == 1.0

    # Pure acoustic vocal song without metadata (sustained 80Hz bass + 240Hz vocals, continuous energy floor)
    mv_song = 0.25 * np.sin(2 * np.pi * 80.0 * t) + 0.15 * env * np.sin(2 * np.pi * 320.0 * t)
    monkeypatch.setattr(polish_mod, "_estimate_vad_speech_ratio", lambda _s: 0.58)
    vocal_mv_acoustic, metrics_ac = detect_music_dominant(mv_song.astype(np.float32), sample_rate=sr)
    assert vocal_mv_acoustic is True, f"Expected acoustic vocal music detection, got {metrics_ac}"


def test_5_silero_vad_jumpcuts_cuts_silence_and_isolated_filler(tmp_path, monkeypatch):
    src = _synth_speech_paused_video(tmp_path / "paused.mp4")
    out = tmp_path / "jumpcut.mp4"

    class _FakeVad:
        pass

    monkeypatch.setattr(jumpcut_mod, "get_silero_vad_model", lambda: _FakeVad())
    import silero_vad

    monkeypatch.setattr(
        silero_vad,
        "get_speech_timestamps",
        lambda *_a, **_kw: [{"start": 0.2, "end": 1.3}, {"start": 3.3, "end": 4.4}],
    )

    words = [
        TranscriptWord(word="First", start=0.25, end=0.65, confidence=0.95),
        TranscriptWord(word="point.", start=0.70, end=1.20, confidence=0.91),
        TranscriptWord(word="um", start=2.20, end=2.45, confidence=0.55),
        TranscriptWord(word="Second", start=3.35, end=3.85, confidence=0.88),
        TranscriptWord(word="point.", start=3.90, end=4.35, confidence=0.64),
    ]

    res_path, remapped, keep_ivs = apply_jump_cuts(src, out, words, enable_jumpcuts=True)
    assert res_path == out and out.exists()
    out_meta = probe_media(out)
    assert out_meta.duration < 3.6
    assert out_meta.has_audio

    texts = [w.word for w in remapped]
    assert "um" not in texts
    assert texts == ["First", "point.", "Second", "point."]
    assert remapped[-1].confidence == pytest.approx(0.64, abs=1e-4)
    assert remapped[2].start < 2.2  # shifted backward after middle silence cut
    assert remap_time_through_keep_intervals(3.4, keep_ivs) < 2.2


@pytest.mark.asyncio
async def test_6_pipeline_strict_execution_order_polish_and_jumpcut_first(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'order.db').as_posix()}")
    monkeypatch.setenv("ASSETS_FONTS_DIR", str(Path("./assets/fonts").resolve()))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("COMPUTE_MODE", "local_amd")

    from backend.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()

    src = _synth_tone_video(tmp_path / "order_src.mp4", duration=5.5)
    call_order: list[str] = []

    def _rec_polish(in_p, out_p, **_kw):
        call_order.append("audio_polish")
        return out_p

    def _rec_jump(in_p, out_p, cw, **_kw):
        call_order.append("jumpcut")
        return out_p, list(cw), [(0.0, 5.5)]

    orig_detect_shots = pipe_mod.detect_shots
    orig_route = pipe_mod.route_shot_layouts
    orig_track = pipe_mod.track_shot_speakers
    orig_plan = pipe_mod.plan_clip_templates
    orig_map = pipe_mod.build_scene_layout_map
    orig_render = pipe_mod.render_clip_from_manifest

    monkeypatch.setattr(pipe_mod, "polish_clip_audio", _rec_polish)
    monkeypatch.setattr(pipe_mod, "apply_jump_cuts", _rec_jump)
    monkeypatch.setattr(
        pipe_mod,
        "detect_shots",
        lambda **kw: (call_order.append("detect_shots"), orig_detect_shots(**kw))[1],
    )

    async def _wrap_route(**kw):
        call_order.append("layout_router")
        return await orig_route(**kw)

    async def _wrap_plan(**kw):
        call_order.append("director")
        return await orig_plan(**kw)

    monkeypatch.setattr(pipe_mod, "route_shot_layouts", _wrap_route)
    monkeypatch.setattr(
        pipe_mod,
        "track_shot_speakers",
        lambda **kw: (call_order.append("tracker"), orig_track(**kw))[1],
    )
    monkeypatch.setattr(pipe_mod, "plan_clip_templates", _wrap_plan)
    monkeypatch.setattr(
        pipe_mod,
        "build_scene_layout_map",
        lambda **kw: (call_order.append("spatial_mapper"), orig_map(**kw))[1],
    )
    monkeypatch.setattr(
        pipe_mod,
        "render_clip_from_manifest",
        lambda **kw: (call_order.append("render"), orig_render(**kw))[1],
    )

    async def stt_h(_r):
        return httpx.Response(
            200,
            json={
                "words": [
                    {"word": "One", "start": 0.2, "end": 0.7, "probability": 0.91},
                    {"word": "two", "start": 0.8, "end": 1.3, "probability": 0.58},
                ]
            },
        )

    async def llm_h(_r):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "candidates": [
                                        {
                                            "source_start": 0.0,
                                            "source_end": 5.0,
                                            "segments": [{"source_start": 0.0, "source_end": 5.0, "role": "body"}],
                                            "hook_title": "Test",
                                            "virality_reason": "Test",
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    async def vlm_h(_r):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"shots": [{"shot_id": "s1", "layout": "TRACK", "two_speakers_simultaneous_ratio": 0.0}]}
                            )
                        }
                    }
                ]
            },
        )

    await run_full_pipeline(
        job_id="job_order",
        source_type="upload",
        source_value=str(src),
        target_clips=1,
        template_mode="auto",
        enable_audio_polish=True,
        enable_jumpcuts=True,
        settings=settings,
        stt_transport=httpx.MockTransport(stt_h),
        llm_transport=httpx.MockTransport(llm_h),
        vlm_transport=httpx.MockTransport(vlm_h),
    )

    assert call_order[:2] == ["audio_polish", "jumpcut"]
    for downstream in ("detect_shots", "layout_router", "tracker", "director", "spatial_mapper", "render"):
        assert call_order.index("jumpcut") < call_order.index(downstream)


def test_7_trim_by_text_renderer_trims_video_and_captions(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSETS_FONTS_DIR", str(Path("./assets/fonts").resolve()))
    from backend.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()

    src = _synth_tone_video(tmp_path / "trim_src.mp4", duration=5.0)
    out = tmp_path / "trimmed_rendered.mp4"

    manifest = ClipManifest(
        clip_id="clp_trim",
        job_id="job_trim",
        source_video=VideoDimensions(width=640, height=360, fps=30.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=5.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[0, 0, 202, 360])},
            )
        ],
        captions=CaptionsConfig(
            template_id="hormozi_punch",
            words=[
                CaptionWord(id="w1", word="INTRO_CUT", start=0.2, end=0.8, confidence=0.9),
                CaptionWord(id="w2", word="KEEP_A", start=1.2, end=1.8, confidence=0.95),
                CaptionWord(id="w3", word="MIDDLE_CUT", start=2.1, end=2.4, confidence=0.44),
                CaptionWord(id="w4", word="KEEP_B", start=2.7, end=3.6, confidence=0.92),
                CaptionWord(id="w5", word="OUTRO_CUT", start=4.2, end=4.8, confidence=0.88),
            ],
        ),
        audio=AudioConfig(
            target_lufs=-14.0,
            trim_start_sec=1.0,
            trim_end_sec=4.0,
            cut_intervals=[[2.0, 2.5]],
        ),
    )
    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src,
        output_mp4_path=out,
        settings=settings,
        generate_thumbnails=False,
    )
    meta = probe_media(out)
    assert meta.width == 1080 and meta.height == 1920
    assert 2.2 <= meta.duration <= 2.8  # (4.0 - 1.0) - (2.5 - 2.0) = 2.5s
    ass_txt = (out.parent / "clip.ass").read_text(encoding="utf-8")
    assert "KEEP_A" in ass_txt and "KEEP_B" in ass_txt
    assert "INTRO_CUT" not in ass_txt
    assert "MIDDLE_CUT" not in ass_txt
    assert "OUTRO_CUT" not in ass_txt
