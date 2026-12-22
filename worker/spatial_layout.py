"""Spatial Person Mapping (1-Person & 2-Frame Split) + AI Smart Text Coordinate Placement."""

from __future__ import annotations

from pathlib import Path
from statistics import median
from typing import Any, Sequence

from backend.config import get_settings
from worker.captions import (
    contains_devanagari,
    group_words_into_lines,
    normalize_nfc,
)
from worker.font_registry import canvas_safe_rect
from worker.manifest import (
    CaptionWord,
    ClipManifest,
    DepthHeroBeat,
    EmojiOverlaySpec,
    HookBarLayout,
    SceneLayoutMap,
    SceneLayoutSegment,
    ScenePersonZone,
    ShotSpec,
    TextLayoutConfig,
    TextLayoutDepthBeat,
    TextLayoutForegroundCue,
    TextLayoutWord,
)
from worker.templates.registry import resolve_template_for_clip
from worker.watermark import compute_watermark_rect


def _project_box_to_canvas(
    src_box: Sequence[float],
    crop_box: Sequence[int],
    dst_x: int,
    dst_y: int,
    dst_w: int,
    dst_h: int,
) -> list[int]:
    """Map a source [x1, y1, x2, y2] box through a pane crop_box into canvas [x1, y1, x2, y2]."""
    cx1, cy1, cx2, cy2 = [float(v) for v in crop_box]
    cw = max(1.0, cx2 - cx1)
    ch = max(1.0, cy2 - cy1)
    sx1, sy1, sx2, sy2 = [float(v) for v in src_box]

    ox1 = dst_x + ((sx1 - cx1) / cw) * dst_w
    oy1 = dst_y + ((sy1 - cy1) / ch) * dst_h
    ox2 = dst_x + ((sx2 - cx1) / cw) * dst_w
    oy2 = dst_y + ((sy2 - cy1) / ch) * dst_h

    x1 = max(dst_x, min(dst_x + dst_w - 8, int(round(ox1))))
    y1 = max(dst_y, min(dst_y + dst_h - 8, int(round(oy1))))
    x2 = max(x1 + 8, min(dst_x + dst_w, int(round(ox2))))
    y2 = max(y1 + 8, min(dst_y + dst_h, int(round(oy2))))
    return [x1, y1, x2, y2]


def _estimate_torso_box(
    face_box: Sequence[int],
    bounds: tuple[int, int, int, int],
) -> list[int]:
    bx1, by1, bx2, by2 = bounds
    fx1, fy1, fx2, fy2 = face_box
    fw = max(20, fx2 - fx1)
    fh = max(20, fy2 - fy1)
    fcx = (fx1 + fx2) / 2.0
    tx1 = max(bx1, int(round(fcx - fw * 1.45)))
    tx2 = min(bx2, int(round(fcx + fw * 1.45)))
    ty1 = max(by1, fy2 + 4)
    ty2 = min(by2, fy2 + int(round(fh * 2.8)))
    if ty2 <= ty1:
        ty2 = min(by2, ty1 + 24)
    return [tx1, ty1, max(tx1 + 16, tx2), ty2]


def _median_track_box(track: Any) -> tuple[float, float, float, float] | None:
    boxes_map = getattr(track, "boxes_by_frame", None)
    if isinstance(boxes_map, dict) and boxes_map:
        vals = list(boxes_map.values())
    else:
        vals = list(getattr(track, "boxes", None) or [])
    valid = [b for b in vals if len(b) == 4]
    if not valid:
        return None
    return (
        float(median(b[0] for b in valid)),
        float(median(b[1] for b in valid)),
        float(median(b[2] for b in valid)),
        float(median(b[3] for b in valid)),
    )


def build_scene_layout_map(
    *,
    shots: Sequence[ShotSpec],
    tracks_by_shot: dict[str, list[Any]] | None = None,
    src_w: int = 1920,
    src_h: int = 1080,
    out_w: int = 1080,
    out_h: int = 1920,
) -> SceneLayoutMap:
    """Build per-shot person spatial zones in canonical 1080x1920 coordinates."""
    segments: list[SceneLayoutSegment] = []
    half_h = out_h // 2

    for shot in shots:
        tracks = list((tracks_by_shot or {}).get(shot.shot_id) or [])
        med_boxes = []
        for idx, tr in enumerate(tracks):
            mb = _median_track_box(tr)
            if mb is not None:
                med_boxes.append((idx, getattr(tr, "track_id", idx), mb))

        zones: list[ScenePersonZone] = []
        clear_seam_band: list[int] | None = None

        if shot.layout == "SPLIT":
            top_pane = shot.panes.get("top")
            bot_pane = shot.panes.get("bottom")
            top_crop = top_pane.crop_box if top_pane else [0, 0, src_w // 2, src_h]
            bot_crop = bot_pane.crop_box if bot_pane else [src_w // 2, 0, src_w, src_h]

            # Match tracks to left (top pane) vs right (bottom pane) by horizontal center
            sorted_x = sorted(med_boxes, key=lambda it: (it[2][0] + it[2][2]) / 2.0)
            if len(sorted_x) >= 2:
                _, tid_l, box_l = sorted_x[0]
                _, tid_r, box_r = sorted_x[-1]
                f_top = _project_box_to_canvas(box_l, top_crop, 0, 0, out_w, half_h)
                f_bot = _project_box_to_canvas(box_r, bot_crop, 0, half_h, out_w, half_h)
                zones.append(
                    ScenePersonZone(
                        slot="top",
                        face_box=f_top,
                        torso_box=_estimate_torso_box(f_top, (0, 0, out_w, half_h)),
                        track_id=int(tid_l) if tid_l is not None else None,
                    )
                )
                zones.append(
                    ScenePersonZone(
                        slot="bottom",
                        face_box=f_bot,
                        torso_box=_estimate_torso_box(f_bot, (0, half_h, out_w, out_h)),
                        track_id=int(tid_r) if tid_r is not None else None,
                    )
                )
            else:
                # Geometric defaults inside 50/50 split frames
                f_top = [360, 260, 720, 620]
                f_bot = [360, 1240, 720, 1600]
                zones.append(ScenePersonZone(slot="top", face_box=f_top, torso_box=[220, 624, 860, 955]))
                zones.append(ScenePersonZone(slot="bottom", face_box=f_bot, torso_box=[220, 1604, 860, 1915]))

            top_face_bottom = zones[0].face_box[3]
            bot_face_top = zones[1].face_box[1]
            seam_lo = max(half_h - 110, min(half_h - 20, top_face_bottom + 24))
            seam_hi = min(half_h + 110, max(half_h + 20, bot_face_top - 24))
            if seam_hi <= seam_lo:
                seam_lo, seam_hi = half_h - 60, half_h + 60
            clear_seam_band = [int(seam_lo), int(seam_hi)]

        elif shot.layout in ("SCREENCAST", "GAMING"):
            bot_pane = shot.panes.get("bottom")
            top_pane = shot.panes.get("top")
            active_pane = top_pane if shot.layout == "GAMING" else bot_pane
            dst_y = 0 if shot.layout == "GAMING" else half_h
            crop_b = active_pane.crop_box if active_pane else [0, 0, src_w, src_h]
            if med_boxes:
                _, tid, mbox = med_boxes[0]
                f_box = _project_box_to_canvas(mbox, crop_b, 0, dst_y, out_w, half_h)
                zones.append(
                    ScenePersonZone(
                        slot="top" if shot.layout == "GAMING" else "bottom",
                        face_box=f_box,
                        torso_box=_estimate_torso_box(f_box, (0, dst_y, out_w, dst_y + half_h)),
                        track_id=int(tid) if tid is not None else None,
                    )
                )
            clear_seam_band = [half_h - 70, half_h + 70]

        else:
            # TRACK or WIDE_BLUR
            main_pane = shot.panes.get("main")
            crop_b = main_pane.crop_box if main_pane else [0, 0, src_w, src_h]
            if len(med_boxes) >= 2 and shot.layout == "WIDE_BLUR":
                sorted_x = sorted(med_boxes, key=lambda it: (it[2][0] + it[2][2]) / 2.0)
                for slot_lbl, (_, tid, mbox) in zip(("left", "right"), (sorted_x[0], sorted_x[-1])):
                    f_box = _project_box_to_canvas(mbox, crop_b, 0, 0, out_w, out_h)
                    zones.append(
                        ScenePersonZone(
                            slot=slot_lbl,  # type: ignore[arg-type]
                            face_box=f_box,
                            torso_box=_estimate_torso_box(f_box, (0, 0, out_w, out_h)),
                            track_id=int(tid) if tid is not None else None,
                        )
                    )
            elif med_boxes:
                _, tid, mbox = med_boxes[0]
                f_box = _project_box_to_canvas(mbox, crop_b, 0, 0, out_w, out_h)
                zones.append(
                    ScenePersonZone(
                        slot="primary",
                        face_box=f_box,
                        torso_box=_estimate_torso_box(f_box, (0, 0, out_w, out_h)),
                        track_id=int(tid) if tid is not None else None,
                    )
                )

        segments.append(
            SceneLayoutSegment(
                shot_id=shot.shot_id,
                start_sec=shot.start,
                end_sec=shot.end,
                layout=shot.layout,
                person_count=len(zones),
                zones=zones,
                clear_seam_band=clear_seam_band,
            )
        )

    return SceneLayoutMap(schema_version="1.0", canvas={"width": out_w, "height": out_h}, segments=segments)


def _find_scene_segment(scene_map: SceneLayoutMap | None, t: float) -> SceneLayoutSegment | None:
    if scene_map is None or not scene_map.segments:
        return None
    for seg in scene_map.segments:
        if seg.start_sec <= t <= seg.end_sec:
            return seg
    return min(scene_map.segments, key=lambda s: abs(((s.start_sec + s.end_sec) / 2.0) - t))


def _choose_smart_fg_coords(
    *,
    seg: SceneLayoutSegment | None,
    shot: ShotSpec | None,
    default_y: int = 1145,
    split_y: int = 960,
    blocked_bands: Sequence[tuple[int, int]] = (),
    canvas_w: int = 1080,
    canvas_h: int = 1920,
) -> tuple[int, int]:
    """Choose non-overlapping (x_px, y_px) inside dynamic canvas_safe_rect, avoiding text layers & faces."""
    safe = canvas_safe_rect(canvas_w, canvas_h)
    center_x = int(safe["center_x"])
    safe_top = int(safe["top"])
    safe_bot = int(safe["bottom"])
    seam_y = int(safe["seam_y"])
    def_y = max(safe_top, min(safe_bot, int(round(default_y * (canvas_h / 1920.0))) if canvas_h != 1920 else default_y))
    spl_y = seam_y if canvas_h != 1920 else split_y

    def _hits_blocked(y_val: int) -> bool:
        return any(lo <= y_val <= hi for lo, hi in blocked_bands)

    if seg is not None:
        if seg.layout == "SPLIT":
            if seg.clear_seam_band and len(seg.clear_seam_band) == 2:
                seam_mid = int(round((seg.clear_seam_band[0] + seg.clear_seam_band[1]) / 2.0))
                return center_x, max(seam_y - 100, min(seam_y + 100, seam_mid))
            return center_x, spl_y

        if seg.layout in ("SCREENCAST", "GAMING"):
            y_cand = max(safe_top, min(safe_bot, def_y))
            for z in seg.zones:
                fy1, fy2 = z.face_box[1], z.face_box[3]
                if fy1 - 65 <= y_cand <= fy2 + 65:
                    return center_x, seam_y
            return center_x, y_cand

        # Single or multiple speakers
        faces = [z.face_box for z in seg.zones]
        y_cand = max(safe_top, min(safe_bot, def_y))
        if not faces:
            if not _hits_blocked(y_cand):
                return center_x, y_cand
            for alt in (1185, 1100, 1020, 1235, 920):
                if not _hits_blocked(alt):
                    return center_x, alt
            return center_x, y_cand

        def _hits_faces(y_val: int, pad: int = 78) -> bool:
            return any((fb[1] - pad) <= y_val <= (fb[3] + pad) for fb in faces)

        if not _hits_faces(y_cand) and not _hits_blocked(y_cand):
            return center_x, y_cand

        # Prefer clean lower safe-zone slots before placing directly below chin/beard
        lowest_face_y2 = max(fb[3] for fb in faces)
        max_lower_y = max(safe_bot, min(int(safe.get("critical_bottom", 1500)) - 50, lowest_face_y2 + 115))
        lower_candidates = [
            1225,
            1240,
            1195,
            lowest_face_y2 + 95,
            lowest_face_y2 + 125,
            1360,
            1420,
            1150,
            1085,
        ]
        for cand in lower_candidates:
            c_clamped = max(safe_top, min(max_lower_y, int(cand)))
            if not _hits_faces(c_clamped, pad=72) and not _hits_blocked(c_clamped):
                return center_x, c_clamped

        # Side-shift around a single off-center face if possible inside lower zone
        if len(faces) == 1 and not _hits_blocked(y_cand):
            fcx = (faces[0][0] + faces[0][2]) / 2.0
            if fcx < 420:
                return 640, y_cand
            if fcx > 640:
                return 380, y_cand

        # Only move above highest face if completely clear of both faces AND HookBar/DepthBeat blocked_bands
        highest_face_y1 = min(fb[1] for fb in faces)
        above_y = highest_face_y1 - 95
        if above_y >= 310 and not _hits_faces(above_y, pad=40) and not _hits_blocked(above_y):
            return center_x, min(safe_bot, above_y)

        # Fallback: pick clean lower dialogue band clear of chin & HookBar/DepthBeat
        if lowest_face_y2 >= 1120 and not _hits_blocked(max_lower_y):
            return center_x, max_lower_y
        for fallback_low in (1220, 1185, 1145, 1080):
            if not _hits_blocked(fallback_low):
                return center_x, fallback_low
        return center_x, 1210

    if shot is not None:
        if shot.layout == "SPLIT":
            return center_x, split_y
        y_shot = max(288, min(1248, shot.caption_y if shot.caption_y != 1150 else default_y))
        if not _hits_blocked(y_shot):
            return center_x, y_shot
        return center_x, 1210

    return center_x, max(288, min(1248, default_y))


def _choose_smart_depth_coords(
    *,
    seg: SceneLayoutSegment | None,
    fallback_y: int = 510,
    glyph_height_px: int = 240,
) -> tuple[int, int]:
    """Place behind-speaker depth hero headline so 65%-80% sits above the head crown (15%-30% behind head)."""
    cx = 540
    if seg and seg.zones:
        z = seg.zones[0]
        fy1 = z.face_box[1]
        # Target 20%-30% of glyph height behind head crown:
        # keep center at fy1 - 0.20*gh so crown hairs cleanly cross lower glyph stem without drifting above scalp (<5% overlap)
        gh = max(120, int(glyph_height_px))
        target_y = int(round(fy1 - gh * 0.20))
        min_cy = max(255, int(round(fy1 - gh * 0.25)))  # >= 5% overlap, clear of y=108 progress bar
        max_cy = min(780, int(round(fy1 - gh * 0.12)))  # <= 35% overlap
        if min_cy > max_cy:
            min_cy, max_cy = 255, 780
        return cx, max(min_cy, min(max_cy, target_y))
    return cx, max(200, min(780, fallback_y))


_EMOJI_KEYWORD_RULES: list[tuple[tuple[str, ...], str]] = [
    (("fire", "viral", "insane", "crazy", "banger", "aag", "tabahi", "zabardast"), "fire"),
    (("money", "paisa", "paise", "crore", "lakh", "dollar", "profit", "revenue", "funding", "valuation", "rich", "salary"), "money"),
    (("rocket", "launch", "growth", "scale", "skyrocket", "boom", "10x", "100x"), "rocket"),
    (("mind", "shocked", "unbelievable", "wtf", "plot", "twist", "secret", "truth", "sach"), "mind_blown"),
    (("100", "exact", "facts", "fact", "agreed", "guarantee"), "100"),
    (("laugh", "haha", "funny", "joke", "comedy", "hasna", "lol"), "laugh"),
    (("warning", "mistake", "scam", "danger", "fraud", "never", "stop", "galat"), "warning"),
    (("idea", "hack", "tip", "trick", "smart", "genius", "soch"), "idea"),
    (("win", "winner", "trophy", "champion", "first", "jeeta", "rank"), "trophy"),
    (("chart", "market", "stock", "stocks", "nifty", "crypto"), "chart_up"),
    (("clock", "time", "month", "months", "year", "years", "deadline", "hours"), "clock"),
    (("love", "heart", "pyar", "dil", "favorite"), "heart"),
    (("clap", "bravo", "respect", "salute"), "clap"),
    (("brain", "learn", "study", "iq", "focus"), "brain"),
    (("lock", "private", "secure"), "lock"),
    (("key", "unlock"), "key"),
]


def suggest_emoji_overlays(
    *,
    words: Sequence[CaptionWord],
    cues: Sequence[TextLayoutForegroundCue],
    scene_layout_map: SceneLayoutMap | None = None,
    emojis_dir: Path | None = None,
    max_emojis: int = 4,
    min_spacing_sec: float = 3.2,
) -> list[EmojiOverlaySpec]:
    """AI keyword-synced Noto Color Emoji overlay planner placing PNGs safely away from faces."""
    if not words:
        return []
    e_dir = emojis_dir or get_settings().assets_emojis_dir
    overlays: list[EmojiOverlaySpec] = []
    last_t = -min_spacing_sec
    used_codes: set[str] = set()

    for w in words:
        token = "".join(ch for ch in (w.word or "").lower() if ch.isalnum() or "\u0900" <= ch <= "\u097f")
        if not token:
            continue
        if w.start - last_t < min_spacing_sec:
            continue

        matched_code = None
        for kws, code in _EMOJI_KEYWORD_RULES:
            if token in kws:
                matched_code = code
                break
        if not matched_code:
            continue
        if matched_code in used_codes and len(overlays) < 2:
            continue
        if e_dir.exists() and not (e_dir / f"{matched_code}.png").exists():
            continue

        s_t = round(max(0.0, float(w.start)), 3)
        e_t = round(max(s_t + 1.4, float(w.end) + 1.1), 3)
        cue = next((c for c in cues if c.start_sec <= s_t <= c.end_sec), None)
        seg = _find_scene_segment(scene_layout_map, (s_t + e_t) / 2.0)

        ex = 810 if (cue is None or cue.x_px <= 540) else 200
        ey = max(320, min(1180, (cue.y_px - 95) if cue is not None else 980))
        if seg and seg.zones:
            for z in seg.zones:
                fx1, fy1, fx2, fy2 = z.face_box
                if (fx1 - 50) <= ex <= (fx2 + 50) and (fy1 - 50) <= ey <= (fy2 + 50):
                    # Shift to opposite horizontal corner inside safe zone
                    ex = 200 if (fx1 + fx2) / 2.0 > 500 else 810
                    if (fy1 - 50) <= ey <= (fy2 + 50):
                        ey = max(320, min(1180, fy2 + 90 if fy2 + 90 <= 1180 else fy1 - 80))

        overlays.append(
            EmojiOverlaySpec(
                id=f"em_{len(overlays) + 1:03d}",
                shortcode=matched_code,
                start_sec=s_t,
                end_sec=e_t,
                x_px=int(max(120, min(860, ex))),
                y_px=int(max(290, min(1220, ey))),
                size_px=72,
                is_user_overridden=False,
            )
        )
        used_codes.add(matched_code)
        last_t = s_t
        if len(overlays) >= max_emojis:
            break

    return overlays


def _choose_smart_hook_bar(
    *,
    manifest: ClipManifest,
    scene_layout_map: SceneLayoutMap | None = None,
    depth_cues: Sequence[TextLayoutDepthBeat] = (),
) -> HookBarLayout | None:
    existing = getattr(getattr(manifest, "text_layout", None), "hook_bar", None)
    if existing is not None and existing.is_user_overridden:
        return existing

    title_txt = normalize_nfc((manifest.on_screen_hook or manifest.hook_title or "").strip())
    enabled = bool(manifest.show_hook_banner and title_txt)
    if not enabled:
        return HookBarLayout(enabled=False, kicker="", title="", x_px=540, y_px=330)

    first_seg = scene_layout_map.segments[0] if (scene_layout_map and scene_layout_map.segments) else None
    first_layout = first_seg.layout if first_seg else (manifest.shots[0].layout if manifest.shots else "TRACK")
    y_px = 820 if first_layout == "SPLIT" else 310
    opening_depth_y = next((int(db.y_px) for db in depth_cues if db.start_sec < 3.5), None)
    is_music_mv = bool((manifest.captions.template_overrides or {}).get("is_music_video")) or (manifest.arc_type == "music")
    if scene_layout_map and scene_layout_map.segments and first_layout != "SPLIT":
        early_faces = [
            z.face_box
            for seg in scene_layout_map.segments
            if seg.start_sec < 8.0 and seg.layout != "SPLIT"
            for z in seg.zones
        ]
        if early_faces:
            # Reserve ~30% above eyebrow box for hair/crown; NEVER drop HookBar over chin/mic when top headroom exists
            min_crown_y = min(fb[1] - 0.30 * max(40, fb[3] - fb[1]) for fb in early_faces)
            top_candidate = max(175, int(round(min_crown_y - 60)))
            top_clear = (min_crown_y - 60) >= 175
            if top_clear:
                y_px = min(310, top_candidate)
            elif is_music_mv:
                return HookBarLayout(enabled=False, kicker="", title="", x_px=540, y_px=330)
            else:
                # Tight close-up with no top headroom: anchor cleanly in pre-caption lower safe band (above y=1215 captions)
                y_px = 965
        elif opening_depth_y is not None and abs(y_px - opening_depth_y) < 120:
            y_px = 965

    kicker = (manifest.arc_type or "HIGHLIGHT").upper()
    return HookBarLayout(
        enabled=True,
        kicker=kicker,
        title=title_txt[:65],
        x_px=504,
        y_px=int(y_px),
        scale=1.0,
        rotation_deg=0.0,
        style="shamani_dark",
        is_user_overridden=False,
    )


def _split_words_into_lines(
    words: Sequence[CaptionWord],
    max_words_per_line: int,
    max_lines_per_cue: int = 2,
) -> list[list[CaptionWord]]:
    """Split words into visual lines (max 2 lines per cue so interactive boxes stay compact)."""
    raw_lines = group_words_into_lines(list(words), max_words_per_line=max(1, max_words_per_line))
    return raw_lines


def compute_smart_text_layout(
    *,
    manifest: ClipManifest,
    scene_layout_map: SceneLayoutMap | None = None,
) -> TextLayoutConfig:
    """Generate canonical 1080x1920 TextLayoutConfig with AI face-avoiding placement."""
    s_map = scene_layout_map or manifest.scene_layout_map
    words = list(manifest.captions.words or [])
    plan = getattr(manifest.captions, "template_plan", None)
    overrides = dict(manifest.captions.template_overrides or {})
    fg_segments = list(plan.foreground_segments) if (plan is not None and plan.foreground_segments) else []
    existing_tl = getattr(manifest, "text_layout", None)

    # Map depth beats FIRST (hard-suppress on SPLIT / non_portrait_layout so 240px text never burns across split speakers)
    is_split = any(s.layout == "SPLIT" for s in (manifest.shots or [])) or (
        s_map is not None and any(seg.layout == "SPLIT" for seg in (s_map.segments or []))
    )
    is_non_portrait = is_split or (not bool(manifest.has_headroom_portrait))

    src_beats: list[DepthHeroBeat] = list(manifest.depth_hero_beats or [])
    if not src_beats and plan is not None and plan.depth_beats:
        src_beats = [
            DepthHeroBeat(
                text=b.text,
                start_sec=b.start_sec,
                end_sec=b.end_sec,
                emphasis=b.emphasis,
                template_id=b.template_id,
                variant=b.variant,
            )
            for b in plan.depth_beats
        ]
    if is_non_portrait:
        if src_beats and not manifest.depth_fallback_reason:
            manifest.depth_fallback_reason = "non_portrait_layout"
        manifest.depth_applied = False
        manifest.depth_hero_beats = []
        src_beats = []

    depth_cues: list[TextLayoutDepthBeat] = []
    default_depth_tpl = manifest.captions.template_id or "eclipse_depth"
    if default_depth_tpl not in ("eclipse_depth", "monument_kumar_depth"):
        default_depth_tpl = "eclipse_depth"

    for idx, beat in enumerate(src_beats, start=1):
        t_mid = (beat.start_sec + beat.end_sec) / 2.0
        scene_seg = _find_scene_segment(s_map, t_mid)
        fallback_y = int(beat.y_pos) if beat.y_pos is not None else 510
        ai_x, ai_y = _choose_smart_depth_coords(seg=scene_seg, fallback_y=fallback_y)
        if beat.y_pos is not None:
            ai_y = max(255, min(900, int(beat.y_pos)))
        hero_line = normalize_nfc((beat.text or "").strip())
        if not hero_line:
            continue
        b_tpl = beat.template_id or default_depth_tpl
        b_var = beat.variant or (str(overrides.get("variant")) if b_tpl == "monument_kumar_depth" and overrides.get("variant") else None)
        depth_cues.append(
            TextLayoutDepthBeat(
                id=f"db_{idx:03d}",
                template_id=b_tpl,
                variant=b_var,
                start_sec=round(max(0.0, beat.start_sec), 3),
                end_sec=round(max(beat.start_sec + 0.15, beat.end_sec), 3),
                emphasis=beat.emphasis,
                lines=[hero_line],
                x_px=ai_x,
                y_px=ai_y,
                ai_x_px=ai_x,
                ai_y_px=ai_y,
                scale=float(getattr(manifest, "hero_scale", 1.0) or 1.0),
                rotation_deg=0.0,
                anchor="center",
                layer="front" if beat.promote_to_front else "behind",
                promote_to_front=bool(beat.promote_to_front),
                is_user_overridden=False,
            )
        )

    hook_bar = _choose_smart_hook_bar(manifest=manifest, scene_layout_map=s_map, depth_cues=depth_cues)
    clip_end_est = max(
        [s.end for s in (manifest.shots or [])] + ([words[-1].end] if words else []),
        default=0.0,
    )
    if hook_bar is not None and hook_bar.enabled:
        opening_depth = next((b for b in depth_cues if b.start_sec < 1.5), None)
        if opening_depth is not None and abs(int(hook_bar.y_px) - int(opening_depth.y_px)) < 260:
            eff_start = round(float(opening_depth.end_sec), 3)
            if clip_end_est > 0.2:
                eff_start = min(eff_start, round(max(0.0, clip_end_est - 0.15), 3))
            hook_bar.effective_start_sec = max(0.0, eff_start)
        else:
            hook_bar.effective_start_sec = 0.0

    cues: list[TextLayoutForegroundCue] = []
    cue_counter = 1

    if words:
        if len(fg_segments) > 1:
            buckets: list[tuple[int, str, str | None, list[CaptionWord]]] = [
                (idx, seg.template_id, seg.variant, []) for idx, seg in enumerate(fg_segments)
            ]
            for w in words:
                w_mid = (w.start + w.end) / 2.0
                matched = len(buckets) - 1
                for idx, seg in enumerate(fg_segments):
                    if seg.start_sec <= w_mid <= seg.end_sec or w_mid < seg.start_sec:
                        matched = idx
                        break
                buckets[matched][3].append(w)
        else:
            tid = (
                fg_segments[0].template_id
                if len(fg_segments) == 1
                else (manifest.captions.template_id or manifest.captions.preset)
            )
            if tid == "auto":
                tid = plan.body_template_id if plan else "hormozi_punch"
            var = fg_segments[0].variant if len(fg_segments) == 1 else overrides.get("variant")
            buckets = [(0, tid, str(var) if var else None, words)]

        for seg_idx, tpl_id, variant, seg_words in buckets:
            if not seg_words:
                continue
            seg_ov = dict(overrides)
            if variant:
                seg_ov["variant"] = variant
            tpl = resolve_template_for_clip(tpl_id, manifest.captions.preset, seg_ov)
            look_fam = str(overrides.get("look_caption_family") or "").strip().lower()
            is_sleek_pill_look = look_fam in ("aurora_gold_pill", "wine_peach_gold_karaoke", "eclipse_dark_plate_wipe")
            eff_max_w = 3 if is_sleek_pill_look else tpl.max_words_per_line
            raw_lines = _split_words_into_lines(seg_words, max_words_per_line=eff_max_w)

            # Group 1 sleek line for pill signature looks, else 1-2 visual lines per interactive cue
            step = 1 if is_sleek_pill_look else max(1, min(2, int(tpl.max_lines or 2)))
            idx = 0
            while idx < len(raw_lines):
                chunk_lines = raw_lines[idx : idx + step]
                idx += step
                flat_words = [w for ln in chunk_lines for w in ln]
                if not flat_words:
                    continue
                c_start = round(max(0.0, flat_words[0].start), 3)
                c_end = round(max(c_start + 0.15, flat_words[-1].end), 3)
                t_mid = (c_start + c_end) / 2.0
                scene_seg = _find_scene_segment(s_map, t_mid)
                shot_match = next(
                    (sh for sh in manifest.shots if sh.start <= t_mid <= sh.end),
                    manifest.shots[0] if manifest.shots else None,
                )
                blocked_bands: list[tuple[int, int]] = []
                if hook_bar is not None and hook_bar.enabled and c_end >= float(hook_bar.effective_start_sec or 0.0):
                    hy = int(hook_bar.y_px)
                    # Reserve half HookBar height + half 2-line caption pill + clearance gap so pills never touch HookBar
                    blocked_bands.append((hy - 135, hy + 195))
                for db in depth_cues:
                    if not (c_end <= db.start_sec or c_start >= db.end_sec):
                        dy = int(db.y_px)
                        blocked_bands.append((dy - 145, dy + 145))

                out_w_curr = int(getattr(manifest.output_video, "width", 1080) or 1080)
                out_h_curr = int(getattr(manifest.output_video, "height", 1920) or 1920)
                ai_x, ai_y = _choose_smart_fg_coords(
                    seg=scene_seg,
                    shot=shot_match,
                    default_y=tpl.style.default_y,
                    split_y=tpl.style.split_y,
                    blocked_bands=blocked_bands,
                    canvas_w=out_w_curr,
                    canvas_h=out_h_curr,
                )

                line_strings: list[str] = []
                for ln in chunk_lines:
                    txt = " ".join(normalize_nfc(w.word) for w in ln).strip()
                    if txt:
                        line_strings.append(txt)

                cues.append(
                    TextLayoutForegroundCue(
                        id=f"fg_{cue_counter:03d}",
                        segment_index=seg_idx,
                        template_id=tpl.template_id,
                        variant=variant,
                        start_sec=c_start,
                        end_sec=c_end,
                        lines=line_strings,
                        words=[
                            TextLayoutWord(
                                text=normalize_nfc(w.word),
                                start_sec=round(max(0.0, w.start), 3),
                                end_sec=round(max(w.start + 0.02, w.end), 3),
                                emphasis=bool(w.emphasis),
                                confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
                            )
                            for w in flat_words
                        ],
                        x_px=ai_x,
                        y_px=ai_y,
                        ai_x_px=ai_x,
                        ai_y_px=ai_y,
                        scale=1.0,
                        rotation_deg=0.0,
                        anchor="center",
                        layer="front",
                        is_user_overridden=False,
                    )
                )
                cue_counter += 1

        # Smooth caption continuity across brief laugh/applause gaps (>= 1.8s pause -> linger up to +0.55s)
        for ci in range(len(cues) - 1):
            gap = cues[ci + 1].start_sec - cues[ci].end_sec
            if gap >= 1.8:
                cues[ci].end_sec = round(min(cues[ci + 1].start_sec - 0.10, cues[ci].end_sec + 0.55), 3)

    if existing_tl is not None and existing_tl.emoji_overlays and any(e.is_user_overridden for e in existing_tl.emoji_overlays):
        emoji_overlays = list(existing_tl.emoji_overlays)
    else:
        emoji_overlays = suggest_emoji_overlays(
            words=words,
            cues=cues,
            scene_layout_map=s_map,
        )
    if clip_end_est > 0.1:
        clamped_emojis: list[EmojiOverlaySpec] = []
        for em in emoji_overlays:
            if em.start_sec >= clip_end_est - 0.05:
                continue
            new_end = min(float(em.end_sec), round(clip_end_est, 3))
            if new_end <= em.start_sec + 0.05:
                continue
            clamped_emojis.append(em.model_copy(update={"end_sec": new_end}))
        emoji_overlays = clamped_emojis

    prog_enabled = True if existing_tl is None else bool(existing_tl.progress_bar_enabled)
    existing_broll = list(existing_tl.broll_beats) if existing_tl is not None else []
    from worker.manifest import PolishFxConfig

    existing_fx = existing_tl.fx if existing_tl is not None else PolishFxConfig()
    out_w = int(getattr(manifest.output_video, "width", 1080) or 1080)
    out_h = int(getattr(manifest.output_video, "height", 1920) or 1920)
    wm_rect = compute_watermark_rect(
        hook_bar,
        width=out_w,
        height=out_h,
    )

    return TextLayoutConfig(
        schema_version="1.0",
        canvas={"width": out_w, "height": out_h},
        foreground_cues=cues,
        depth_beats=depth_cues,
        hook_bar=hook_bar,
        progress_bar_enabled=prog_enabled,
        emoji_overlays=emoji_overlays,
        broll_beats=existing_broll,
        fx=existing_fx,
        watermark_rect=wm_rect,
    )


def sync_manifest_from_text_layout(manifest: ClipManifest) -> None:
    """Propagate interactive text_layout depth beat & hook_bar coordinates/text back to manifest."""
    tl = manifest.text_layout
    if tl is None:
        return
    is_split = any(s.layout == "SPLIT" for s in (manifest.shots or [])) or (
        manifest.scene_layout_map is not None
        and any(seg.layout == "SPLIT" for seg in (manifest.scene_layout_map.segments or []))
    )
    if is_split or not bool(manifest.has_headroom_portrait):
        tl.depth_beats = []
        manifest.depth_hero_beats = []
        manifest.depth_applied = False
        if not manifest.depth_fallback_reason:
            manifest.depth_fallback_reason = "non_portrait_layout"
    if tl.hook_bar is not None:
        manifest.show_hook_banner = bool(tl.hook_bar.enabled and tl.hook_bar.title.strip())
        if tl.hook_bar.title.strip():
            manifest.on_screen_hook = tl.hook_bar.title.strip()
        if tl.hook_bar.enabled:
            if tl.hook_bar.is_user_overridden:
                tl.hook_bar.effective_start_sec = 0.0
            else:
                opening_depth = next((b for b in (tl.depth_beats or []) if b.start_sec < 1.5), None)
                if opening_depth is not None and abs(int(tl.hook_bar.y_px) - int(opening_depth.y_px)) < 260:
                    tl.hook_bar.effective_start_sec = round(float(opening_depth.end_sec), 3)
                else:
                    tl.hook_bar.effective_start_sec = 0.0
    tl.watermark_rect = compute_watermark_rect(
        tl.hook_bar,
        width=int(manifest.output_video.width or 1080),
        height=int(manifest.output_video.height or 1920),
    )
    if tl.depth_beats:
        manifest.depth_hero_beats = [
            DepthHeroBeat(
                text=" ".join(ln.strip() for ln in b.lines if ln.strip()).strip(),
                start_sec=b.start_sec,
                end_sec=b.end_sec,
                emphasis=b.emphasis,
                template_id=b.template_id,
                variant=b.variant,
                y_pos=b.y_px,
                promote_to_front=(b.promote_to_front or b.layer == "front"),
            )
            for b in tl.depth_beats
            if any(ln.strip() for ln in b.lines)
        ]
