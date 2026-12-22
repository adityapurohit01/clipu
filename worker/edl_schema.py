"""Unified Canonical Editorial Decision List (ClipEDL) Schema for Clipu Multi-Agent Brain."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from worker.content_policy import ContentDomain, normalize_content_domain

MographPrimitiveName = Literal[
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
]


class TimeRange(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    reason: str = ""


class BriefConstraints(BaseModel):
    target_angles: list[str] = Field(default_factory=list)
    forbidden_topics: list[str] = Field(default_factory=list)
    forbid_reordering: bool = False
    require_ad_disclosure: bool = False
    ad_disclosure_text: str = "#Ad"
    copyright_music_risk: bool = False
    max_duration_sec: Optional[float] = Field(default=None, ge=5.0, le=180.0)
    required_handles: list[str] = Field(default_factory=list)
    brand_logo_path: Optional[str] = None


class HookPlan(BaseModel):
    hook_mode: Literal["straight_cold_open", "teaser_hook_swap", "question_lead"] = "straight_cold_open"
    teaser_source_range: Optional[TimeRange] = None
    teaser_transition: Literal["flash_whoosh", "hard_cut"] = "flash_whoosh"
    hook_bar_text: str = ""
    frame_zero_ts: float = Field(default=0.0, ge=0.0)
    hook_rationale: str = ""


class VisualBeat(BaseModel):
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    beat_type: Literal["depth_hero", "broll", "zoom_punch_in", "caption_card", "mograph"] = "zoom_punch_in"
    label: str = ""
    query_or_text: str = ""
    layer: Literal["behind_head", "foreground", "interstitial"] = "foreground"
    layout_hint: str = "center"
    enabled: bool = True


class MographCue(BaseModel):
    id: str
    primitive: MographPrimitiveName
    layer: Literal["behind_head", "foreground", "interstitial"] = "behind_head"
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    params: dict[str, Any] = Field(default_factory=dict)


class ApprovalRow(BaseModel):
    id: str
    time_range: str = ""
    start: float = Field(default=0.0, ge=0.0)
    end: float = Field(default=0.0, ge=0.0)
    kind: Literal["behind_head_word", "pull_quote", "cutaway", "sfx", "scene"] = "behind_head_word"
    text: str = ""
    primitive: Optional[str] = None
    enabled: bool = True


class CaptionBurst(BaseModel):
    id: str
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    text: str
    power_words: list[str] = Field(default_factory=list)
    emoji: Optional[str] = None
    role: Literal["hook", "body", "climax"] = "body"


class SfxCue(BaseModel):
    time_sec: float = Field(ge=0.0)
    sfx_key: Literal["riser_hook", "whoosh_soft", "pop_crisp", "subtle_hit"] = "pop_crisp"
    reason: str = ""


class AudioPlan(BaseModel):
    music_mood: Literal["none", "auto", "lofi_podcast", "tech_minimal", "cinematic_tension"] = "none"
    music_volume_db: float = Field(default=-21.0, ge=-40.0, le=-6.0)
    audio_vacuums: list[TimeRange] = Field(default_factory=list)
    sfx_cues: list[SfxCue] = Field(default_factory=list)


class CriticAxisScores(BaseModel):
    hook: float = Field(default=8.0, ge=0.0, le=10.0)
    clarity: float = Field(default=8.0, ge=0.0, le=10.0)
    pacing: float = Field(default=8.0, ge=0.0, le=10.0)
    visual: float = Field(default=8.0, ge=0.0, le=10.0)
    brief_fit: float = Field(default=8.0, ge=0.0, le=10.0)


class CriticScorecard(BaseModel):
    pass_stage: Literal["pass_a", "pass_b"] = "pass_a"
    axes: CriticAxisScores = Field(default_factory=CriticAxisScores)
    overall_score: float = Field(default=8.0, ge=0.0, le=10.0)
    passed: bool = True
    failing_agents: list[str] = Field(default_factory=list)
    lint_warnings: list[str] = Field(default_factory=list)
    visual_notes: list[str] = Field(default_factory=list)
    applied_nudges: list[dict[str, Any]] = Field(default_factory=list)


class ClipEDL(BaseModel):
    schema_version: str = "2.1"
    clip_id: str
    job_id: str
    genre: Literal[
        "comedy",
        "podcast",
        "educational",
        "debate",
        "gaming",
        "vlog",
        "explainer",
        "music",
        "podcast_talk",
        "educational_explainer",
        "standup_comedy",
        "movie_drama_scene",
        "cartoon_animation",
        "music_video",
        "vlog_story",
    ] = "podcast"
    content_domain: Optional[ContentDomain] = None
    content_domain_reason: str = ""
    effective_capabilities: list[str] = Field(default_factory=list)
    language: str = "en"
    duration_sec: float = Field(ge=0.0)
    climax_ts: Optional[float] = None
    ending_type: Literal["punchline", "takeaway", "cliffhanger", "reaction"] = "takeaway"
    protected_pauses: list[TimeRange] = Field(default_factory=list)

    look_preset: str = "classic"
    look_accent_color: Optional[str] = None
    look_subformat: Optional[str] = None
    output_aspect: Literal["9:16", "1:1", "16:9"] = "9:16"
    opening_photo_paths: list[str] = Field(default_factory=list)
    teaser_seam_sec: Optional[float] = None

    hook_plan: HookPlan = Field(default_factory=HookPlan)
    visual_beats: list[VisualBeat] = Field(default_factory=list)
    mograph_cues: list[MographCue] = Field(default_factory=list)
    approval_table: list[ApprovalRow] = Field(default_factory=list)
    caption_bursts: list[CaptionBurst] = Field(default_factory=list)
    template_arc: dict[str, str] = Field(default_factory=lambda: {"hook": "hormozi_punch", "body": "ali_clean", "climax": "shamani_serif"})
    audio_plan: AudioPlan = Field(default_factory=AudioPlan)
    brief_constraints: BriefConstraints = Field(default_factory=BriefConstraints)

    critic_pass_a: Optional[CriticScorecard] = None
    critic_pass_b: Optional[CriticScorecard] = None
    revision_count: int = 0

    @model_validator(mode="after")
    def _ensure_content_domain(self) -> "ClipEDL":
        if self.content_domain is None:
            self.content_domain = normalize_content_domain(self.genre)
        return self
