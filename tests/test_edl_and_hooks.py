"""Checkpoint 1 Tests: Dynamic Safe Zones, Font Registry, Look Presets, ClipEDL, VAD/atempo & Hook Architect."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from worker.edl_schema import (
    ApprovalRow,
    AudioPlan,
    BriefConstraints,
    CaptionBurst,
    ClipEDL,
    CriticAxisScores,
    CriticScorecard,
    HookPlan,
    MographCue,
    SfxCue,
    TimeRange,
    VisualBeat,
)
from worker.font_registry import (
    canvas_safe_rect,
    contains_devanagari,
    escape_ffmpeg_filter_path,
    load_pil_font,
    resolve_font_path,
)
from worker.highlights import HighlightCandidate, curate_highlights
from worker.hook_architect import (
    assemble_teaser_timeline,
    enforce_teaser_integrity_guard,
    plan_hook,
)
from worker.ingest import probe_media
from worker.jumpcut import apply_jump_cuts, apply_whole_phrase_speedup
from worker.look_presets import FULL_BEHIND_LOOK_IDS, LOOK_PRESETS, resolve_look_preset
from worker.transcribe import TranscriptResult, TranscriptWord
from worker.watermark import compute_watermark_rect


def _synth_av_mp4(path: Path, dur: float = 20.0, fps: int = 30) -> Path:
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
        f"color=c=#1E293B:s=640x360:r={fps}:d={dur:.2f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={dur:.2f}",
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
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return path


def test_canvas_safe_rect_all_aspects_and_watermark() -> None:
    s_916 = canvas_safe_rect(1080, 1920)
    assert s_916["left"] >= 110 and s_916["right"] <= 940
    assert s_916["top"] >= 120 and s_916["bottom"] <= 1500
    assert s_916["seam_y"] == 960

    s_1x1 = canvas_safe_rect(1080, 1080)
    assert s_1x1["seam_y"] == 540
    assert s_1x1["left"] < s_1x1["right"] and s_1x1["top"] < s_1x1["bottom"]

    s_169 = canvas_safe_rect(1920, 1080)
    assert s_169["seam_y"] == 540
    assert s_169["max_text_width"] > 1400

    wm = compute_watermark_rect({"enabled": True, "y_px": 140, "scale": 1.0}, width=1080, height=1920)
    assert wm["anchor"] == "bottom_left"
    assert wm["y"] <= 1500


def test_font_registry_windows_path_escaping_and_devanagari(tmp_path: Path) -> None:
    p = Path("D:/Desktop/clipu/assets/fonts/NotoSansDevanagari-Bold.ttf")
    esc = escape_ffmpeg_filter_path(p)
    assert "\\" not in esc or "\\:" in esc
    assert "D\\:/" in esc or esc.startswith("/")
    assert contains_devanagari("प्यार या धोखा")
    f_dev = resolve_font_path("sans_bold", text="प्यार या धोखा")
    assert f_dev is not None and f_dev.exists()
    pil_f = load_pil_font("sans_bold", 42, text="प्यार या धोखा")
    assert pil_f is not None


def test_look_presets_and_full_behind_auto_promotion() -> None:
    assert len(LOOK_PRESETS) == 10
    for dense_id in ("wine", "spiral", "billboard", "eclipse"):
        assert dense_id in FULL_BEHIND_LOOK_IDS
        cfg = resolve_look_preset(dense_id)
        assert cfg.matting_requirement == "full_behind"
        assert cfg.default_local_clip_cap_sec is not None
        assert 9.0 <= cfg.default_local_clip_cap_sec <= 15.0

    # Brand Kit override merges cleanly
    overridden = resolve_look_preset(
        "aurora",
        brand_kit_override={"font_name": "Oswald", "active_hex": "#10B981"},
    )
    assert overridden.captions.primary_font == "Oswald"
    assert overridden.captions.active_hex == "#10B981"


def test_clip_edl_round_trip_serialization() -> None:
    edl = ClipEDL(
        clip_id="clp_01",
        job_id="job_abc",
        genre="comedy",
        duration_sec=24.5,
        climax_ts=19.2,
        ending_type="punchline",
        protected_pauses=[TimeRange(start=18.2, end=18.9, reason="comedic_beat")],
        look_preset="wine",
        look_accent_color="#F5C451",
        output_aspect="9:16",
        hook_plan=HookPlan(hook_mode="straight_cold_open", hook_bar_text="Wait for it", frame_zero_ts=0.0),
        visual_beats=[VisualBeat(start=2.0, end=5.0, beat_type="mograph", label="trend")],
        mograph_cues=[
            MographCue(id="mg_1", primitive="trend_line_cutaway", layer="interstitial", start=4.0, end=7.0, params={"direction": "up"})
        ],
        approval_table=[
            ApprovalRow(id="row_1", time_range="0.5s-3.0s", start=0.5, end=3.0, kind="behind_head_word", text="BOOM")
        ],
        caption_bursts=[CaptionBurst(id="cb_1", start=0.2, end=1.4, text="Wait for it", power_words=["twist"])],
        audio_plan=AudioPlan(music_mood="cinematic_tension", audio_vacuums=[TimeRange(start=18.8, end=20.2)], sfx_cues=[SfxCue(time_sec=4.0, sfx_key="whoosh_soft")]),
        brief_constraints=BriefConstraints(copyright_music_risk=True, require_ad_disclosure=True),
        critic_pass_a=CriticScorecard(pass_stage="pass_a", axes=CriticAxisScores(hook=9.0), overall_score=8.6, passed=True),
    )
    raw = edl.model_dump_json()
    restored = ClipEDL.model_validate_json(raw)
    assert restored.clip_id == "clp_01"
    assert restored.mograph_cues[0].primitive == "trend_line_cutaway"
    assert restored.brief_constraints.copyright_music_risk is True


@pytest.mark.asyncio
async def test_copyright_music_risk_59s_clamp_in_curate_highlights(tmp_path: Path) -> None:
    words = [
        TranscriptWord(word=f"word{i}", start=i * 0.5, end=i * 0.5 + 0.4)
        for i in range(200)
    ]
    tr = TranscriptResult(
        language="en",
        duration=100.0,
        words=words,
        segments=[],
        energy_timeline=[0.1] * 100,
        peak_seconds=[20, 75],
    )

    import httpx

    async def _mock_llm(request: httpx.Request) -> httpx.Response:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "candidates": [
                                    {
                                        "source_start": 0.0,
                                        "source_end": 88.0,
                                        "is_complete_arc": True,
                                        "arc_type": "story",
                                        "genre": "podcast",
                                        "climax_ts": 72.0,
                                        "ending_type": "takeaway",
                                        "hook_title": "Long story",
                                        "on_screen_hook": "Long story",
                                        "thumbnail_text": "BIG STORY",
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=payload)

    # Place a period near 50s so sentence clamp finds a clean boundary <= 59s
    words[96] = TranscriptWord(word="end.", start=48.0, end=48.4)
    cands = await curate_highlights(
        transcript=tr,
        total_duration=100.0,
        target_clips=1,
        llm_transport=httpx.MockTransport(_mock_llm),
        brief_constraints=BriefConstraints(copyright_music_risk=True),
    )
    assert len(cands) == 1
    assert (cands[0].source_end - cands[0].source_start) <= 59.0


def test_cfr_atempo_106_sync_and_protected_pauses(tmp_path: Path) -> None:
    src = _synth_av_mp4(tmp_path / "src_10s.mp4", dur=10.0, fps=30)
    words = [
        TranscriptWord(word="Hello", start=0.5, end=1.0),
        TranscriptWord(word="punchline!", start=6.0, end=6.8),
    ]
    pauses = [TimeRange(start=4.8, end=5.7, reason="comedic_beat")]
    out_spd, scaled_w, scaled_p, scaled_c = apply_whole_phrase_speedup(
        src,
        tmp_path / "spd.mp4",
        words,
        speed_factor=1.06,
        target_fps=30,
        protected_pauses=pauses,
        climax_ts=6.0,
    )
    meta = probe_media(out_spd)
    assert abs(meta.fps - 30.0) < 0.2
    assert abs(scaled_w[0].start - round(0.5 / 1.06, 3)) <= 0.01
    assert len(scaled_p) == 1
    assert scaled_c is not None and scaled_c < 6.0

    # Verify video & audio durations match closely (< 0.08s)
    ffp = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out_spd)],
            text=True,
        )
    )
    v_s = next(s for s in ffp["streams"] if s["codec_type"] == "video")
    a_s = next(s for s in ffp["streams"] if s["codec_type"] == "audio")
    assert abs(float(v_s["duration"]) - float(a_s["duration"])) < 0.08


def test_vad_protected_pauses_preserved_during_jumpcut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import worker.jumpcut as jc

    src = _synth_av_mp4(tmp_path / "vad_src.mp4", dur=6.0, fps=30)
    words = [
        TranscriptWord(word="Setup", start=0.2, end=0.9),
        TranscriptWord(word="wait...", start=1.0, end=1.4),
        # 0.8s dramatic pause at 1.4..2.2 -> protected!
        TranscriptWord(word="Punchline", start=2.2, end=2.8),
        # 1.6s dead silence at 2.8..4.4 -> NOT protected, should be trimmed!
        TranscriptWord(word="Outro", start=4.4, end=5.4),
    ]
    # Mock Silero VAD to return speech only on spoken segments
    monkeypatch.setattr(jc, "get_silero_vad_model", lambda: object())
    import silero_vad

    monkeypatch.setattr(
        silero_vad,
        "get_speech_timestamps",
        lambda *a, **kw: [
            {"start": 0.2, "end": 1.4},
            {"start": 2.2, "end": 2.8},
            {"start": 4.4, "end": 5.4},
        ],
    )
    out_p, remapped, keep_ivs = apply_jump_cuts(
        src,
        tmp_path / "vad_out.mp4",
        words,
        enable_jumpcuts=True,
        min_silence_cut_sec=0.45,
        protected_pauses=[TimeRange(start=1.4, end=2.2, reason="comedic_beat")],
    )
    assert out_p.exists()
    # Protected pause between 1.4 and 2.2 must remain merged inside first keep span (not cut!)
    assert any(iv[0] <= 1.4 and iv[1] >= 2.2 for iv in keep_ivs)
    # Unprotected 1.6s gap (2.8..4.4) was cut
    assert len(keep_ivs) >= 2
    assert len(remapped) == 4


def test_teaser_guard_and_immutable_source_clip(tmp_path: Path) -> None:
    src = _synth_av_mp4(tmp_path / "source_clip.mp4", dur=22.0, fps=30)
    src_hash_before = hashlib.sha256(src.read_bytes()).hexdigest()

    words = [TranscriptWord(word=f"w{i}", start=i * 0.8, end=i * 0.8 + 0.5) for i in range(26)]

    # Reject teaser_hook_swap when billboard (allows_cutaways=False) or forbid_reordering=True
    bad_plan = HookPlan(
        hook_mode="teaser_hook_swap",
        teaser_source_range=TimeRange(start=12.0, end=14.1),
        hook_bar_text="This crazy thing happened at the end of the show tonight",
    )
    guarded_billboard = enforce_teaser_integrity_guard(
        bad_plan,
        words=words,
        clip_duration=22.0,
        enable_hook_swap=True,
        brief_constraints=None,
        look=resolve_look_preset("billboard"),
    )
    assert guarded_billboard.hook_mode == "straight_cold_open"
    assert len(guarded_billboard.hook_bar_text.split()) <= 6
    assert len(guarded_billboard.hook_bar_text) <= 42

    # Allow teaser_hook_swap on aurora when >= 18s and >= 8.0s start
    good_guarded = enforce_teaser_integrity_guard(
        bad_plan,
        words=words,
        clip_duration=22.0,
        enable_hook_swap=True,
        brief_constraints=BriefConstraints(forbid_reordering=False),
        look=resolve_look_preset("aurora"),
    )
    assert good_guarded.hook_mode == "teaser_hook_swap"
    assert good_guarded.teaser_source_range is not None
    assert 1.5 <= (good_guarded.teaser_source_range.end - good_guarded.teaser_source_range.start) <= 2.5

    assembled = assemble_teaser_timeline(
        source_clip_path=src,
        output_assembled_path=tmp_path / "assembled_clip.mp4",
        hook_plan=good_guarded,
        words=words,
        climax_ts=13.0,
        target_fps=30,
    )
    src_hash_after = hashlib.sha256(src.read_bytes()).hexdigest()
    assert src_hash_before == src_hash_after  # source_clip.mp4 100% immutable!
    assert assembled.assembled_clip_path.exists()
    assert assembled.teaser_seam_sec is not None and 1.5 <= assembled.teaser_seam_sec <= 2.5
    assert len(assembled.teaser_word_indices) > 0
