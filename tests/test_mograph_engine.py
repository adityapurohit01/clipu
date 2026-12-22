"""Checkpoint 2 Tests: 14 Procedural Motion-Graphics Primitives, Devanagari Guard, Burst Filters & Memory Budget."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from worker.edl_schema import MographCue, MographPrimitiveName
from worker.mograph_engine import (
    MographSceneRenderer,
    build_ffmpeg_burst_overlay_expr,
    render_text_plate_rgba,
)

ALL_14_PRIMITIVES: tuple[MographPrimitiveName, ...] = (
    "behind_head_word",
    "frosted_glass_card",
    "blurred_pull_quote",
    "landing_page_card_dive",
    "behind_head_ambient_gfx",
    "typing_search_bar",
    "trend_line_cutaway",
    "gold_orb_card_fan",
    "cursor_button_click",
    "checklist_and_rolling_numbers",
    "chat_phone_avatar_card",
    "sticker_icon_chip",
    "hand_drawn_marks",
    "retro_poster_elements",
)


def test_all_14_primitives_animate_and_return_valid_rgba() -> None:
    renderer = MographSceneRenderer()
    w, h, fps = 540, 960, 30.0
    for prim in ALL_14_PRIMITIVES:
        cue = MographCue(
            id=f"cue_{prim}",
            primitive=prim,
            layer="behind_head",
            start=1.0,
            end=3.0,
            params={
                "text": "BOOM 10X",
                "title": "Insight",
                "target_number": 500,
                "accent_hex": "#F5C451",
            },
        )
        f0 = renderer.render_cue_frame(cue, 0, 60, w, h, fps)
        f_mid = renderer.render_cue_frame(cue, 30, 60, w, h, fps)
        assert f0.shape == (h, w, 4) and f0.dtype == np.uint8
        assert f_mid.shape == (h, w, 4) and f_mid.dtype == np.uint8
        assert int(f_mid[:, :, 3].max()) > 0
        # Confirm animation advances across frames
        assert not np.array_equal(f0, f_mid), f"Primitive {prim} did not animate between frame 0 and mid"


def test_devanagari_guard_renders_hindi_cleanly() -> None:
    plate = render_text_plate_rgba(
        "प्यार या धोखा",
        font_size=64,
        color_hex="#F5C451",
        outline_hex="#000000",
        outline_px=3,
        max_width=700,
    )
    arr = np.asarray(plate)
    assert arr.ndim == 3 and arr.shape[2] == 4
    assert arr.shape[0] >= 30 and arr.shape[1] >= 80
    assert int(arr[:, :, 3].max()) >= 200


def test_burst_filter_expr_and_qtrle_overlay_encode(tmp_path: Path) -> None:
    lines, out_lbl = build_ffmpeg_burst_overlay_expr(2, 4.25, 6.75, in_label="v0", out_label="v1")
    joined = ";".join(lines)
    assert "setpts=PTS-STARTPTS+4.250/TB,format=rgba" in joined
    assert "overlay=eof_action=pass:enable='between(t,4.250,6.750)'" in joined or "enable='between(t,4.250,6.750)'" in joined
    assert out_lbl == "v1"

    renderer = MographSceneRenderer()
    cue = MographCue(
        id="mg_burst",
        primitive="typing_search_bar",
        layer="foreground",
        start=1.0,
        end=1.5,
        params={"text": "how it works"},
    )
    mov_out = renderer.render_burst_clip(cue, tmp_path / "burst.mov", width=360, height=640, fps=15.0)
    assert mov_out.exists() and mov_out.stat().st_size > 512


def test_mograph_text_layout_drag_override_and_rss_memory() -> None:
    import os
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        rss_before = proc.memory_info().rss / (1024 * 1024)
    except ImportError:
        proc = None
        rss_before = 0.0

    renderer = MographSceneRenderer()
    cue = MographCue(
        id="db_001",
        primitive="behind_head_word",
        layer="behind_head",
        start=0.5,
        end=1.5,
        params={"text": "REVENUE"},
    )
    ctx_a = {"text_layout": {"depth_beats": [{"id": "db_001", "start_sec": 0.5, "x_px": 250, "y_px": 300, "scale": 1.0}]}}
    ctx_b = {"text_layout": {"depth_beats": [{"id": "db_001", "start_sec": 0.5, "x_px": 750, "y_px": 600, "scale": 1.2}]}}
    fa = renderer.render_cue_frame(cue, 15, 30, 540, 960, 30.0, context=ctx_a)
    fb = renderer.render_cue_frame(cue, 15, 30, 540, 960, 30.0, context=ctx_b)
    assert not np.array_equal(fa, fb)

    if proc is not None:
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        assert (rss_mb - rss_before) < 200.0
        assert rss_mb < 600.0


def test_stopword_filtering_and_nonempty_dive_and_ambient_contrast() -> None:
    from worker.editorial_agents import _pick_card_rows, _pick_impact_words, _pick_quote_phrase
    from worker.transcribe import TranscriptWord

    words = [
        TranscriptWord(word="हां", start=0.1, end=0.3),
        TranscriptWord(word="तो", start=0.3, end=0.5),
        TranscriptWord(word="सिर्फ़", start=0.5, end=0.7),
        TranscriptWord(word="December", start=0.7, end=1.1),
        TranscriptWord(word="में", start=1.1, end=1.2),
        TranscriptWord(word="Mumbai", start=1.2, end=1.6),
        TranscriptWord(word="winters", start=1.6, end=2.0),
    ]
    picked = _pick_impact_words(words, 0.0, 2.5, count=2)
    assert "हां" not in picked and "सिर्फ़" not in picked
    assert "DECEMBER" in picked or "MUMBAI" in picked or "WINTERS" in picked
    quote = _pick_quote_phrase(words, 0.5, 2.0)
    assert len(quote.split()) >= 4
    rows = _pick_card_rows(words, 0.0, 2.0, "DECEMBER")
    assert len(rows) == 3 and all(r.strip() for r in rows)

    renderer = MographSceneRenderer()
    amb = renderer.render_cue_frame(
        MographCue(id="amb", primitive="behind_head_ambient_gfx", layer="behind_head", start=0.0, end=2.0, params={"accent_hex": "#F5C451"}),
        frame_idx=15,
        total_frames=30,
        width=540,
        height=960,
        fps=15.0,
    )
    assert int(amb[:, :, 3].max()) >= 200

    dive = renderer.render_cue_frame(
        MographCue(
            id="dive",
            primitive="landing_page_card_dive",
            layer="interstitial",
            start=0.0,
            end=2.0,
            params={"title": "MUMBAI", "rows": rows, "accent_hex": "#F5C451"},
        ),
        frame_idx=15,
        total_frames=30,
        width=540,
        height=960,
        fps=15.0,
    )
    assert int(dive[:, :, 3].max()) >= 200


def test_orionedits_aurora_flow_mixed_fonts_title_card_and_live_dive() -> None:
    """Verify inline Sans+Gold-Italic plates, 2-node flow_comparison, dotted orb title card & embedded live video dive."""
    from worker.mograph_engine import render_mixed_accent_plate_rgba

    mixed = render_mixed_accent_plate_rgba(
        "Real-life *Tony Stark* insight",
        38,
        base_hex="#FFF8E7",
        accent_hex="#F5C451",
        max_width=640,
    )
    assert mixed.width > 80 and mixed.height > 30 and int(np.asarray(mixed)[:, :, 3].max()) > 200

    dev_mixed = render_mixed_accent_plate_rgba("प्यार या धोखा", 40, max_width=640)
    assert int(np.asarray(dev_mixed)[:, :, 3].max()) > 200

    renderer = MographSceneRenderer()
    flow_cue = MographCue(
        id="fc_1",
        primitive="frosted_glass_card",
        layer="interstitial",
        start=0.0,
        end=2.5,
        params={
            "variant": "flow_comparison",
            "label_a": "EACH ONE",
            "text_a": "Very *hard*",
            "label_b": "MAKES ME FEEL",
            "text_b": "Incredibly *optimistic*",
            "accent_hex": "#F5C451",
        },
    )
    f0 = renderer.render_cue_frame(flow_cue, 1, 30, 540, 960, 15.0)
    f1 = renderer.render_cue_frame(flow_cue, 18, 30, 540, 960, 15.0)
    assert not np.array_equal(f0, f1)

    orb_cue = MographCue(
        id="orb_1",
        primitive="blurred_pull_quote",
        layer="interstitial",
        start=0.0,
        end=2.0,
        params={"variant": "aurora_title_card", "text": "IT'S NOT ABOUT *CONNECTING*", "accent_hex": "#F5C451"},
    )
    orb_f = renderer.render_cue_frame(orb_cue, 3, 30, 540, 960, 15.0)
    assert int(orb_f[:, :, 3].max()) >= 230

    sample_bgr = np.full((180, 320, 3), (40, 120, 210), dtype=np.uint8)
    dive_cue = MographCue(
        id="dive_live",
        primitive="landing_page_card_dive",
        layer="interstitial",
        start=0.0,
        end=2.0,
        params={"title": "EXPLORER *PAGE*", "badge": "FEATURED", "rows": ["New people", "Climax", "Payoff"], "accent_hex": "#F5C451"},
    )
    dive_f = renderer.render_cue_frame(dive_cue, 14, 30, 540, 960, 15.0, context={"sample_frames": [sample_bgr]})
    assert int(dive_f[:, :, 3].max()) >= 200
