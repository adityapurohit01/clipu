"""Declarative Art-Direction Look Presets Registry (Classic + 9 Signature Looks + Cloned Styles)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

AspectRatioLiteral = Literal["9:16", "1:1", "16:9"]
MattingReqLiteral = Literal["none", "hero_only", "full_behind"]


class RoomGradeConfig(BaseModel):
    mode: Literal["original", "grade_tint", "virtual_studio"] = "original"
    tint_hex: str = "#111111"
    tint_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    studio_bg_hex: str = "#4A0E1B"
    studio_vignette: float = Field(default=0.25, ge=0.0, le=1.0)
    edge_light_wrap: float = Field(default=0.0, ge=0.0, le=0.6)
    rim_light_hex: str = "#F5C451"
    rim_light_px: int = Field(default=0, ge=0, le=6)
    ambient_halo_strength: float = Field(default=0.0, ge=0.0, le=0.8)
    ambient_halo_hex: str = "#F5C451"
    film_grain: float = Field(default=0.0, ge=0.0, le=0.25)
    warm_grade: float = Field(default=0.0, ge=-0.5, le=0.5)


class CaptionLookConfig(BaseModel):
    style_family: Literal[
        "classic",
        "aurora_gold_pill",
        "layercut_serif_accent",
        "billboard_thin_outlined",
        "wine_peach_gold_karaoke",
        "eclipse_dark_plate_wipe",
        "retro_cream_outline",
    ] = "classic"
    template_id_fallback: str = "hormozi_punch"
    primary_font: str = "Inter"
    accent_font: str = "Playfair Display"
    primary_hex: str = "#FFFFFF"
    active_hex: str = "#FFD700"
    accent_hex: str = "#E54826"
    outline_hex: str = "#000000"
    pill_bg_hex: str = "#171614"
    pill_bg_opacity: float = Field(default=0.82, ge=0.0, le=1.0)
    words_per_burst: int = Field(default=3, ge=1, le=5)
    case_transform: Literal["upper", "lower", "sentence", "none"] = "none"


class CameraPhysicsConfig(BaseModel):
    mode: Literal["standard", "head_lock", "gentle_sway", "glide_board", "poster_cadence"] = "standard"
    head_lock_eye_x: float = Field(default=0.50, ge=0.2, le=0.8)
    head_lock_eye_y: float = Field(default=0.34, ge=0.15, le=0.6)
    overscan_zoom: float = Field(default=1.0, ge=1.0, le=1.35)
    enable_impact_shakes: bool = False
    enable_whip_cuts: bool = False
    enable_gold_wipe: bool = False
    enable_rack_focus: bool = False
    stepped_fps: Optional[int] = Field(default=None, ge=8, le=60)


class MographRuleConfig(BaseModel):
    density: Literal["low", "medium", "high"] = "medium"
    allowed_primitives: list[str] = Field(default_factory=list)
    behind_head_style: Literal[
        "cream_gold_rise",
        "cobalt_slam_marquee_drift",
        "neon_translucent_blink",
        "heavy_close_impact",
    ] = "cream_gold_rise"
    max_behind_head_beats: int = Field(default=3, ge=0, le=12)
    enable_cutaways: bool = True
    beat_cadence_sec: float = Field(default=4.0, ge=1.5, le=12.0)


class AudioPaceConfig(BaseModel):
    mode: Literal["normal", "whole_phrase_speedup", "voiceover_sync"] = "normal"
    speed_factor: float = Field(default=1.0, ge=0.8, le=1.25)
    preserve_pitch: bool = True
    default_music_mood: str = "lofi_podcast"
    enable_audio_vacuum: bool = True


class LookPresetConfig(BaseModel):
    preset_id: str
    display_name: str
    tagline: str
    category: Literal["talking_head", "faceless"] = "talking_head"
    matting_requirement: MattingReqLiteral = "hero_only"
    default_local_clip_cap_sec: Optional[float] = None
    supported_aspects: list[AspectRatioLiteral] = Field(default_factory=lambda: ["9:16"])
    default_aspect: AspectRatioLiteral = "9:16"
    allows_cutaways: bool = True
    subformats: list[str] = Field(default_factory=list)
    default_subformat: str = "default"
    accent_swatches: list[str] = Field(default_factory=list)
    room_grade: RoomGradeConfig = Field(default_factory=RoomGradeConfig)
    captions: CaptionLookConfig = Field(default_factory=CaptionLookConfig)
    camera_physics: CameraPhysicsConfig = Field(default_factory=CameraPhysicsConfig)
    mograph: MographRuleConfig = Field(default_factory=MographRuleConfig)
    audio_pace: AudioPaceConfig = Field(default_factory=AudioPaceConfig)


LOOK_PRESETS: dict[str, LookPresetConfig] = {
    "classic": LookPresetConfig(
        preset_id="classic",
        display_name="Classic Clipu",
        tagline="Clean reframed vertical clip with karaoke captions and selective behind-head hero words.",
        category="talking_head",
        matting_requirement="hero_only",
        default_local_clip_cap_sec=None,
        supported_aspects=["9:16"],
        default_aspect="9:16",
        allows_cutaways=True,
        accent_swatches=["#FFD700", "#E54826", "#38BDF8"],
        room_grade=RoomGradeConfig(mode="original"),
        captions=CaptionLookConfig(style_family="classic", template_id_fallback="hormozi_punch"),
        camera_physics=CameraPhysicsConfig(mode="standard"),
        mograph=MographRuleConfig(
            density="low",
            allowed_primitives=["behind_head_word"],
            behind_head_style="cream_gold_rise",
            max_behind_head_beats=3,
            enable_cutaways=True,
        ),
        audio_pace=AudioPaceConfig(mode="normal", speed_factor=1.0),
    ),
    "aurora": LookPresetConfig(
        preset_id="aurora",
        display_name="Aurora",
        tagline="Warm gold/amber film grain, dark-pill gold karaoke, glowing behind-head gauges & pull-quote cards.",
        category="talking_head",
        matting_requirement="hero_only",
        default_local_clip_cap_sec=None,
        supported_aspects=["9:16"],
        default_aspect="9:16",
        allows_cutaways=True,
        accent_swatches=["#F5C451", "#D97706", "#FFF8E7"],
        room_grade=RoomGradeConfig(
            mode="grade_tint",
            tint_hex="#1E1306",
            tint_strength=0.22,
            edge_light_wrap=0.24,
            rim_light_hex="#F5C451",
            rim_light_px=2,
            ambient_halo_strength=0.42,
            ambient_halo_hex="#F5C451",
            film_grain=0.045,
            warm_grade=0.20,
        ),
        captions=CaptionLookConfig(
            style_family="aurora_gold_pill",
            template_id_fallback="desi_podcast_pill",
            primary_font="Inter",
            accent_font="Playfair Display",
            primary_hex="#FFF8E7",
            active_hex="#F5C451",
            accent_hex="#D97706",
            outline_hex="#14110B",
            pill_bg_hex="#18120B",
            pill_bg_opacity=0.84,
            words_per_burst=3,
        ),
        camera_physics=CameraPhysicsConfig(
            mode="standard",
            overscan_zoom=1.04,
            enable_gold_wipe=True,
        ),
        mograph=MographRuleConfig(
            density="medium",
            allowed_primitives=[
                "behind_head_word",
                "behind_head_ambient_gfx",
                "blurred_pull_quote",
                "frosted_glass_card",
                "landing_page_card_dive",
            ],
            behind_head_style="cream_gold_rise",
            max_behind_head_beats=4,
            enable_cutaways=True,
            beat_cadence_sec=4.5,
        ),
        audio_pace=AudioPaceConfig(mode="normal", default_music_mood="lofi_podcast"),
    ),
    "layercut": LookPresetConfig(
        preset_id="layercut",
        display_name="Layercut",
        tagline="Clean studio glass plates, two-tier serif-italic accents, typing search bars & 3D video fly-overs.",
        category="talking_head",
        matting_requirement="hero_only",
        default_local_clip_cap_sec=None,
        supported_aspects=["9:16", "16:9"],
        default_aspect="9:16",
        allows_cutaways=True,
        accent_swatches=["#E5E7EB", "#F5C451", "#3B82F6"],
        room_grade=RoomGradeConfig(
            mode="grade_tint",
            tint_hex="#0F172A",
            tint_strength=0.14,
            edge_light_wrap=0.22,
            rim_light_hex="#E5E7EB",
            rim_light_px=1,
            ambient_halo_strength=0.24,
            ambient_halo_hex="#93C5FD",
            film_grain=0.02,
        ),
        captions=CaptionLookConfig(
            style_family="layercut_serif_accent",
            template_id_fallback="shamani_serif",
            primary_font="Inter",
            accent_font="Playfair Display",
            primary_hex="#FFFFFF",
            active_hex="#E5E7EB",
            accent_hex="#93C5FD",
            outline_hex="#0B0F17",
            words_per_burst=3,
        ),
        camera_physics=CameraPhysicsConfig(mode="standard", overscan_zoom=1.04),
        mograph=MographRuleConfig(
            density="high",
            allowed_primitives=[
                "behind_head_word",
                "frosted_glass_card",
                "typing_search_bar",
                "behind_head_ambient_gfx",
                "landing_page_card_dive",
                "checklist_and_rolling_numbers",
            ],
            behind_head_style="cream_gold_rise",
            max_behind_head_beats=4,
            enable_cutaways=True,
            beat_cadence_sec=3.8,
        ),
        audio_pace=AudioPaceConfig(mode="normal", default_music_mood="tech_minimal"),
    ),
    "billboard": LookPresetConfig(
        preset_id="billboard",
        display_name="Billboard",
        tagline="Head-locked 1.06x pace, translucent neon behind-head words, chat bubbles & impact whip cuts.",
        category="talking_head",
        matting_requirement="full_behind",
        default_local_clip_cap_sec=12.0,
        supported_aspects=["9:16"],
        default_aspect="9:16",
        allows_cutaways=False,
        subformats=["podcast", "real_estate"],
        default_subformat="podcast",
        accent_swatches=["#E8FF47", "#F59E0B", "#EF4444", "#84CC16", "#38BDF8"],
        room_grade=RoomGradeConfig(
            mode="grade_tint",
            tint_hex="#0B0F14",
            tint_strength=0.22,
            edge_light_wrap=0.22,
            rim_light_hex="#E8FF47",
            rim_light_px=2,
            ambient_halo_strength=0.28,
            ambient_halo_hex="#E8FF47",
            film_grain=0.03,
        ),
        captions=CaptionLookConfig(
            style_family="billboard_thin_outlined",
            template_id_fallback="devin_glow",
            primary_font="Inter",
            accent_font="Anton",
            primary_hex="#FFFFFF",
            active_hex="#E8FF47",
            accent_hex="#E8FF47",
            outline_hex="#000000",
            words_per_burst=3,
        ),
        camera_physics=CameraPhysicsConfig(
            mode="head_lock",
            head_lock_eye_x=0.50,
            head_lock_eye_y=0.34,
            overscan_zoom=1.10,
            enable_impact_shakes=True,
            enable_whip_cuts=True,
        ),
        mograph=MographRuleConfig(
            density="high",
            allowed_primitives=[
                "behind_head_word",
                "checklist_and_rolling_numbers",
                "chat_phone_avatar_card",
            ],
            behind_head_style="neon_translucent_blink",
            max_behind_head_beats=5,
            enable_cutaways=False,
            beat_cadence_sec=3.0,
        ),
        audio_pace=AudioPaceConfig(
            mode="whole_phrase_speedup",
            speed_factor=1.06,
            preserve_pitch=True,
            default_music_mood="tech_minimal",
        ),
    ),
    "wine": LookPresetConfig(
        preset_id="wine",
        display_name="Wine",
        tagline="Seamless wine-red velvet virtual studio, edge light-wrap, trend lines, gold orb fans & peach/gold karaoke.",
        category="talking_head",
        matting_requirement="full_behind",
        default_local_clip_cap_sec=12.0,
        supported_aspects=["9:16"],
        default_aspect="9:16",
        allows_cutaways=True,
        accent_swatches=["#4A0E1B", "#F5C451", "#FDBA74"],
        room_grade=RoomGradeConfig(
            mode="virtual_studio",
            studio_bg_hex="#4A0E1B",
            studio_vignette=0.38,
            edge_light_wrap=0.26,
            rim_light_hex="#8B1D36",
            rim_light_px=2,
            ambient_halo_strength=0.32,
            ambient_halo_hex="#F5C451",
            film_grain=0.03,
        ),
        captions=CaptionLookConfig(
            style_family="wine_peach_gold_karaoke",
            template_id_fallback="iman_editorial",
            primary_font="Inter",
            accent_font="Playfair Display",
            primary_hex="#FFFFFF",
            active_hex="#FDBA74",
            accent_hex="#F5C451",
            outline_hex="#1F080D",
            pill_bg_hex="#F5C451",
            pill_bg_opacity=0.92,
            words_per_burst=3,
        ),
        camera_physics=CameraPhysicsConfig(
            mode="standard",
            overscan_zoom=1.05,
            enable_rack_focus=True,
        ),
        mograph=MographRuleConfig(
            density="high",
            allowed_primitives=[
                "frosted_glass_card",
                "trend_line_cutaway",
                "gold_orb_card_fan",
                "behind_head_word",
            ],
            behind_head_style="heavy_close_impact",
            max_behind_head_beats=4,
            enable_cutaways=True,
            beat_cadence_sec=3.0,
        ),
        audio_pace=AudioPaceConfig(mode="normal", default_music_mood="cinematic_tension"),
    ),
    "eclipse": LookPresetConfig(
        preset_id="eclipse",
        display_name="Eclipse",
        tagline="Ink & cobalt continuous shot: slamming marquee behind-head words, dark-plate pop captions & top sticker chips.",
        category="talking_head",
        matting_requirement="full_behind",
        default_local_clip_cap_sec=12.0,
        supported_aspects=["9:16"],
        default_aspect="9:16",
        allows_cutaways=False,
        accent_swatches=["#2563EB", "#0B1020", "#FFFFFF"],
        room_grade=RoomGradeConfig(
            mode="grade_tint",
            tint_hex="#0B1020",
            tint_strength=0.28,
            edge_light_wrap=0.24,
            rim_light_hex="#2563EB",
            rim_light_px=2,
            ambient_halo_strength=0.30,
            ambient_halo_hex="#2563EB",
            film_grain=0.025,
        ),
        captions=CaptionLookConfig(
            style_family="eclipse_dark_plate_wipe",
            template_id_fallback="eclipse_depth",
            primary_font="Inter",
            accent_font="Playfair Display",
            primary_hex="#FFFFFF",
            active_hex="#60A5FA",
            accent_hex="#2563EB",
            outline_hex="#050814",
            pill_bg_hex="#0B1020",
            pill_bg_opacity=0.88,
            words_per_burst=3,
        ),
        camera_physics=CameraPhysicsConfig(
            mode="gentle_sway",
            overscan_zoom=1.08,
            enable_impact_shakes=True,
        ),
        mograph=MographRuleConfig(
            density="high",
            allowed_primitives=[
                "behind_head_word",
                "sticker_icon_chip",
            ],
            behind_head_style="cobalt_slam_marquee_drift",
            max_behind_head_beats=5,
            enable_cutaways=False,
            beat_cadence_sec=3.0,
        ),
        audio_pace=AudioPaceConfig(mode="normal", default_music_mood="cinematic_tension"),
    ),
    "spiral": LookPresetConfig(
        preset_id="spiral",
        display_name="Spiral",
        tagline="Violet-lit high-density 1.06x rhythm, 3D glass spiral ribbons, lit cream cards & ripple CTA clicks.",
        category="talking_head",
        matting_requirement="full_behind",
        default_local_clip_cap_sec=12.0,
        supported_aspects=["9:16"],
        default_aspect="9:16",
        allows_cutaways=True,
        accent_swatches=["#7C3AED", "#A3E635", "#FFFDF7"],
        room_grade=RoomGradeConfig(
            mode="grade_tint",
            tint_hex="#2E1065",
            tint_strength=0.34,
            edge_light_wrap=0.24,
            rim_light_hex="#7C3AED",
            rim_light_px=2,
            ambient_halo_strength=0.32,
            ambient_halo_hex="#7C3AED",
            film_grain=0.03,
        ),
        captions=CaptionLookConfig(
            style_family="aurora_gold_pill",
            template_id_fallback="devin_glow",
            primary_font="Inter",
            accent_font="Playfair Display",
            primary_hex="#FFFFFF",
            active_hex="#C4B5FD",
            accent_hex="#7C3AED",
            outline_hex="#13072E",
            pill_bg_hex="#160B2E",
            pill_bg_opacity=0.84,
            words_per_burst=3,
        ),
        camera_physics=CameraPhysicsConfig(
            mode="standard",
            overscan_zoom=1.08,
            enable_impact_shakes=True,
        ),
        mograph=MographRuleConfig(
            density="high",
            allowed_primitives=[
                "behind_head_ambient_gfx",
                "frosted_glass_card",
                "typing_search_bar",
                "cursor_button_click",
                "behind_head_word",
            ],
            behind_head_style="cream_gold_rise",
            max_behind_head_beats=4,
            enable_cutaways=True,
            beat_cadence_sec=2.5,
        ),
        audio_pace=AudioPaceConfig(
            mode="whole_phrase_speedup",
            speed_factor=1.06,
            preserve_pitch=True,
            default_music_mood="tech_minimal",
        ),
    ),
    "explainer": LookPresetConfig(
        preset_id="explainer",
        display_name="Explainer",
        tagline="Warm cream paper gliding whiteboard with tilted media cards, diagrams & animated hand-drawn marks.",
        category="faceless",
        matting_requirement="none",
        default_local_clip_cap_sec=None,
        supported_aspects=["1:1", "9:16"],
        default_aspect="1:1",
        allows_cutaways=True,
        accent_swatches=["#E85D4A", "#1A1A1A", "#F7F3EA"],
        room_grade=RoomGradeConfig(mode="original", film_grain=0.02),
        captions=CaptionLookConfig(
            style_family="layercut_serif_accent",
            template_id_fallback="ali_clean",
            primary_font="Inter",
            accent_font="Playfair Display",
            primary_hex="#1A1A1A",
            active_hex="#E85D4A",
            accent_hex="#E85D4A",
            outline_hex="#F7F3EA",
            words_per_burst=4,
        ),
        camera_physics=CameraPhysicsConfig(mode="glide_board"),
        mograph=MographRuleConfig(
            density="high",
            allowed_primitives=[
                "hand_drawn_marks",
                "checklist_and_rolling_numbers",
                "trend_line_cutaway",
            ],
            enable_cutaways=True,
            beat_cadence_sec=3.5,
        ),
        audio_pace=AudioPaceConfig(mode="voiceover_sync", default_music_mood="lofi_podcast"),
    ),
    "retro": LookPresetConfig(
        preset_id="retro",
        display_name="Retro",
        tagline="1980s print-poster 16fps film cadence, sunburst & stripe backdrops, 3D headlines, stamps & flip counters.",
        category="faceless",
        matting_requirement="none",
        default_local_clip_cap_sec=None,
        supported_aspects=["1:1", "9:16"],
        default_aspect="1:1",
        allows_cutaways=True,
        accent_swatches=["#B91C1C", "#1D4ED8", "#D97706", "#15803D"],
        room_grade=RoomGradeConfig(mode="original", film_grain=0.07, warm_grade=0.14),
        captions=CaptionLookConfig(
            style_family="retro_cream_outline",
            template_id_fallback="hormozi_punch",
            primary_font="Oswald",
            accent_font="Gloock",
            primary_hex="#FFF8E7",
            active_hex="#FDE047",
            accent_hex="#B91C1C",
            outline_hex="#1A1512",
            words_per_burst=3,
            case_transform="upper",
        ),
        camera_physics=CameraPhysicsConfig(mode="poster_cadence", stepped_fps=16, enable_whip_cuts=True),
        mograph=MographRuleConfig(
            density="high",
            allowed_primitives=["retro_poster_elements"],
            enable_cutaways=True,
            beat_cadence_sec=2.5,
        ),
        audio_pace=AudioPaceConfig(mode="voiceover_sync", default_music_mood="lofi_podcast"),
    ),
    "vox_collage": LookPresetConfig(
        preset_id="vox_collage",
        display_name="Vox Collage",
        tagline="1960s torn-paper magazine collage documentary in 9:16 & 16:9 with maps, charts & dusk-to-dawn timeline.",
        category="faceless",
        matting_requirement="none",
        default_local_clip_cap_sec=None,
        supported_aspects=["9:16", "16:9"],
        default_aspect="9:16",
        allows_cutaways=True,
        accent_swatches=["#1F5FA8", "#A9CCE3", "#F4EFE6"],
        room_grade=RoomGradeConfig(mode="original", film_grain=0.04, warm_grade=0.06),
        captions=CaptionLookConfig(
            style_family="layercut_serif_accent",
            template_id_fallback="iman_editorial",
            primary_font="Playfair Display",
            accent_font="Inter",
            primary_hex="#1A1A1A",
            active_hex="#1F5FA8",
            accent_hex="#1F5FA8",
            outline_hex="#F4EFE6",
            words_per_burst=4,
        ),
        camera_physics=CameraPhysicsConfig(mode="standard"),
        mograph=MographRuleConfig(
            density="high",
            allowed_primitives=[
                "hand_drawn_marks",
                "trend_line_cutaway",
                "retro_poster_elements",
            ],
            enable_cutaways=True,
            beat_cadence_sec=3.5,
        ),
        audio_pace=AudioPaceConfig(mode="voiceover_sync", default_music_mood="cinematic_tension"),
    ),
}

FULL_BEHIND_LOOK_IDS: frozenset[str] = frozenset(
    pid for pid, cfg in LOOK_PRESETS.items() if cfg.matting_requirement == "full_behind"
)
FACELESS_LOOK_IDS: frozenset[str] = frozenset(
    pid for pid, cfg in LOOK_PRESETS.items() if cfg.category == "faceless"
)


def list_look_presets() -> list[LookPresetConfig]:
    return [LOOK_PRESETS[k] for k in (
        "aurora",
        "layercut",
        "billboard",
        "wine",
        "eclipse",
        "spiral",
        "explainer",
        "retro",
        "vox_collage",
        "classic",
    )]


def resolve_look_preset(
    preset_id: str | None = None,
    custom_look_dict: Optional[dict[str, Any]] = None,
    brand_kit_override: Optional[dict[str, Any]] = None,
    accent_color_override: Optional[str] = None,
    fallback_domain: Optional[str] = None,
) -> LookPresetConfig:
    """Resolve a built-in, 'auto', or custom look preset cleanly, applying optional accent & Brand Kit overrides."""
    if custom_look_dict and isinstance(custom_look_dict, dict):
        base_cfg = LookPresetConfig.model_validate(custom_look_dict)
    else:
        pid = (preset_id or "classic").strip().lower()
        if pid == "auto":
            if fallback_domain:
                from worker.content_policy import get_content_policy

                pid = get_content_policy(fallback_domain).recommended_look_preset
            else:
                pid = "aurora"
        base_cfg = deepcopy(LOOK_PRESETS.get(pid, LOOK_PRESETS["classic"]))

    data = base_cfg.model_dump()

    if accent_color_override and str(accent_color_override).strip().startswith("#"):
        acc = str(accent_color_override).strip()
        data["captions"]["active_hex"] = acc
        data["captions"]["accent_hex"] = acc
        data["room_grade"]["rim_light_hex"] = acc
        if data["room_grade"]["mode"] == "virtual_studio":
            data["room_grade"]["studio_bg_hex"] = acc

    if brand_kit_override and isinstance(brand_kit_override, dict):
        fn = str(brand_kit_override.get("font_name") or "").strip()
        if fn:
            data["captions"]["primary_font"] = fn
        p_hex = str(brand_kit_override.get("primary_hex") or "").strip()
        if p_hex.startswith("#"):
            data["captions"]["primary_hex"] = p_hex
        a_hex = str(brand_kit_override.get("active_hex") or "").strip()
        if a_hex.startswith("#"):
            data["captions"]["active_hex"] = a_hex
            data["captions"]["accent_hex"] = a_hex
            data["room_grade"]["rim_light_hex"] = a_hex

    return LookPresetConfig.model_validate(data)
