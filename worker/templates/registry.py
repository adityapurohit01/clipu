"""Pydantic v2 schema and loader for Clipu's 10 versioned motion-typography templates."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field, model_validator

TEMPLATES_DIR = Path(__file__).resolve().parent
DEFAULT_TEMPLATE_ID = "hormozi_punch"

TEMPLATE_ORDER: tuple[str, ...] = (
    "hormozi_punch",
    "hormozi_box",
    "ali_clean",
    "iman_editorial",
    "devin_glow",
    "beast_pop",
    "shamani_serif",
    "desi_podcast_pill",
    "eclipse_depth",
    "monument_kumar_depth",
)

TEMPLATE_IDS = set(TEMPLATE_ORDER)

LEGACY_PRESET_TO_TEMPLATE: dict[str, str] = {
    "hormozi_yellow": "hormozi_punch",
    "clean_minimal": "ali_clean",
    "neon_pop": "devin_glow",
    "podcast_split": "desi_podcast_pill",
}


def hex_to_ass_abgr(hex_color: str, alpha_opacity: float = 1.0) -> str:
    """Convert #RRGGBB hex + opacity (1.0=opaque, 0.0=transparent) into ASS &HAABBGGRR."""
    raw = hex_color.strip().lstrip("#")
    if len(raw) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {hex_color!r}")
    rr = raw[0:2].upper()
    gg = raw[2:4].upper()
    bb = raw[4:6].upper()
    clamped = max(0.0, min(1.0, float(alpha_opacity)))
    # ASS alpha: 00 = opaque, FF = fully transparent
    aa = int(round((1.0 - clamped) * 255))
    return f"&H{aa:02X}{bb}{gg}{rr}"


class TemplateFontLayer(BaseModel):
    font_name: str
    font_file: str
    font_size: int = Field(ge=24, le=320)
    bold: int = -1
    italic: int = 0
    emphasis_font_name: str | None = None
    emphasis_font_file: str | None = None
    emphasis_font_size: int | None = None
    line_spacing_mult: float = Field(default=1.2, ge=1.0, le=2.5)
    pill_pad_v: int = Field(default=14, ge=4, le=60)


class TemplateColorSpec(BaseModel):
    primary_hex: str
    active_hex: str
    accent_hex: str
    outline_hex: str = "#000000"
    shadow_hex: str = "#000000"
    base_opacity: float = Field(default=1.0, ge=0.1, le=1.0)
    pill_palette_hex: list[str] = Field(default_factory=list)
    pill_bg_hex: str | None = None
    pill_bg_opacity: float = Field(default=0.85, ge=0.0, le=1.0)


class TemplateEffectSpec(BaseModel):
    outline: int = Field(default=0, ge=0, le=24)
    shadow: int = Field(default=0, ge=0, le=20)
    blur: float = Field(default=0.0, ge=0.0, le=30.0)
    active_scale_pct: int = Field(default=100, ge=90, le=160)
    animation: Literal[
        "pop_in",
        "pill_box",
        "none",
        "weight_shift",
        "glow_float",
        "scale_pop",
        "serif_rise",
        "capsule_slide",
        "depth_slam",
    ] = "pop_in"
    animation_ms: int = Field(default=0, ge=0, le=1000)
    pill_radius_px: int = Field(default=14, ge=0, le=40)
    pill_pad_h: int = Field(default=24, ge=4, le=80)
    pill_pad_v: int = Field(default=14, ge=4, le=60)
    has_pill_layer: bool = False
    has_depth_hero: bool = False
    has_top_teaser: bool = False
    default_y: int = Field(default=1150, ge=288, le=1248)
    split_y: int = Field(default=960, ge=288, le=1248)
    safe_box: dict[str, int] = Field(
        default_factory=lambda: {"x_min": 120, "x_max": 888, "y_min": 288, "y_max": 1248}
    )


class DepthLayerSpec(BaseModel):
    hero_y_min: int = Field(default=320, ge=288, le=900)
    hero_y_max: int = Field(default=780, ge=400, le=1100)
    latin_hero_font: str
    latin_hero_size: int = Field(ge=120, le=320)
    devanagari_hero_font: str
    devanagari_hero_size: int = Field(ge=120, le=320)
    hero_colors_hex: list[str] = Field(default_factory=lambda: ["#FFFFFF", "#FEF08A"])
    slam_ms: int = Field(default=180, ge=0, le=800)
    variants: dict[str, dict[str, Any]] = Field(default_factory=dict)


class CaptionTemplateSpec(BaseModel):
    schema_version: Literal["2.0"] = "2.0"
    template_id: str
    name: str
    tagline: str
    tier: Literal["free", "paid"] = "free"
    category: Literal["classic", "hindi_hinglish", "depth"] = "classic"
    director_role: str = ""
    play_res_x: int = 1080
    play_res_y: int = 1920
    case_transform: Literal["upper", "lower", "sentence", "none"] = "none"
    max_words_per_line: int = Field(default=3, ge=1, le=6)
    max_lines: int = Field(default=2, ge=1, le=3)
    latin: TemplateFontLayer
    devanagari: TemplateFontLayer
    colors: TemplateColorSpec
    style: TemplateEffectSpec
    depth: DepthLayerSpec | None = None

    @model_validator(mode="after")
    def validate_safe_zones_and_devanagari(self) -> "CaptionTemplateSpec":
        if self.play_res_x != 1080 or self.play_res_y != 1920:
            raise ValueError("Templates must be calibrated to 1080x1920")
        if self.devanagari.font_size < self.latin.font_size:
            raise ValueError(
                f"{self.template_id}: Devanagari font_size ({self.devanagari.font_size}) must be >= Latin ({self.latin.font_size})"
            )
        if self.devanagari.line_spacing_mult < 1.35:
            raise ValueError(
                f"{self.template_id}: Devanagari line_spacing_mult must be >= 1.35"
            )
        if self.style.has_depth_hero and self.depth is None:
            raise ValueError(f"{self.template_id}: has_depth_hero requires depth config")
        return self


@lru_cache(maxsize=1)
def _load_all_templates() -> dict[str, CaptionTemplateSpec]:
    loaded: dict[str, CaptionTemplateSpec] = {}
    for tid in TEMPLATE_ORDER:
        path = TEMPLATES_DIR / f"{tid}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing template JSON: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        spec = CaptionTemplateSpec.model_validate(raw)
        if spec.template_id != tid:
            raise ValueError(f"Template filename {tid}.json mismatches template_id={spec.template_id}")
        loaded[tid] = spec
    return loaded


def list_templates() -> list[CaptionTemplateSpec]:
    """Return all 10 curated templates in canonical display order."""
    all_t = _load_all_templates()
    return [all_t[tid] for tid in TEMPLATE_ORDER]


def get_template(template_id: str | None) -> CaptionTemplateSpec:
    """Resolve a template_id (or legacy caption preset name) to a validated CaptionTemplateSpec."""
    all_t = _load_all_templates()
    tid = (template_id or DEFAULT_TEMPLATE_ID).strip()
    if tid in all_t:
        return all_t[tid]
    mapped = LEGACY_PRESET_TO_TEMPLATE.get(tid)
    if mapped and mapped in all_t:
        return all_t[mapped]
    return all_t[DEFAULT_TEMPLATE_ID]


def resolve_template_for_clip(
    template_id: str | None,
    legacy_preset: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> CaptionTemplateSpec:
    """Resolve effective template spec applying any per-clip overrides cleanly."""
    effective_id = template_id or LEGACY_PRESET_TO_TEMPLATE.get(legacy_preset or "", DEFAULT_TEMPLATE_ID)
    spec = get_template(effective_id)
    if not overrides:
        return spec
    data = spec.model_dump()
    for section in ("colors", "style", "depth", "latin", "devanagari"):
        if isinstance(overrides.get(section), dict) and isinstance(data.get(section), dict):
            data[section].update(overrides[section])
    # Flat brand-kit convenience overrides
    if overrides.get("font_name"):
        fn = str(overrides["font_name"]).strip()
        if fn:
            data["latin"]["font_name"] = fn
    if overrides.get("primary_hex"):
        data["colors"]["primary_hex"] = str(overrides["primary_hex"]).strip()
    if overrides.get("active_hex"):
        data["colors"]["active_hex"] = str(overrides["active_hex"]).strip()
    if overrides.get("outline") is not None:
        data["style"]["outline"] = int(overrides["outline"])
    for top_k in ("case_transform", "max_words_per_line", "max_lines"):
        if top_k in overrides and overrides[top_k] is not None:
            data[top_k] = overrides[top_k]
    return CaptionTemplateSpec.model_validate(data)


TemplateModeLiteral = Literal["single", "auto", "auto_preferred"]


def normalize_template_selection(
    *,
    template_mode: str | None = None,
    template_id: str | None = None,
    preferred_template_ids: Sequence[str] | None = None,
    caption_preset: str | None = None,
) -> tuple[TemplateModeLiteral, str, list[str]]:
    """Normalize (template_mode, template_id, preferred_template_ids) with backwards compatibility.

    Rules:
    - template_id='auto' without template_mode -> template_mode='auto'
    - omitted template_mode with valid template_id -> template_mode='single'
    - template_mode='auto_preferred' with 1 ID -> coerces to template_mode='single'
    - template_mode='auto_preferred' with 0, >4, or unknown IDs -> raises ValueError (HTTP 422)
    """
    raw_mode = (template_mode or "").strip().lower() or None
    raw_tid = (template_id or "").strip() or None

    if raw_tid and raw_tid.lower() == "auto" and raw_mode is None:
        raw_mode = "auto"
        raw_tid = None

    eff_mode = raw_mode or "single"
    if eff_mode not in ("single", "auto", "auto_preferred"):
        raise ValueError(f"Invalid template_mode {eff_mode!r}; expected single, auto, or auto_preferred.")

    if eff_mode == "auto":
        return "auto", "auto", []

    if eff_mode == "auto_preferred":
        seen: set[str] = set()
        deduped: list[str] = []
        for item in (preferred_template_ids or []):
            tid = str(item or "").strip()
            if not tid:
                continue
            if tid not in TEMPLATE_IDS:
                raise ValueError(f"Unknown template_id in preferred_template_ids: {tid!r}")
            if tid not in seen:
                seen.add(tid)
                deduped.append(tid)
        if len(deduped) == 0:
            raise ValueError("preferred_template_ids must include 2 to 4 templates when template_mode='auto_preferred'.")
        if len(deduped) > 4:
            raise ValueError("preferred_template_ids supports at most 4 templates.")
        if len(deduped) == 1:
            return "single", deduped[0], []
        return "auto_preferred", deduped[0], deduped

    resolved_single = get_template(raw_tid or caption_preset).template_id
    return "single", resolved_single, []


def get_allowed_template_pool(
    *,
    template_mode: str,
    template_id: str | None = None,
    preferred_template_ids: Sequence[str] | None = None,
    plan_tier: str = "free",
) -> list[str]:
    """Return allowed template IDs for the Director planner based on mode and tier."""
    if template_mode == "auto":
        if (plan_tier or "free").strip().lower() == "free":
            return [t.template_id for t in list_templates() if t.tier == "free"]
        return list(TEMPLATE_ORDER)
    if template_mode == "auto_preferred":
        return [tid for tid in (preferred_template_ids or []) if tid in TEMPLATE_IDS]
    return [get_template(template_id).template_id]
