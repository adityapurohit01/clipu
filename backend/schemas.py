"""Pydantic schemas for FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.config import HARD_MAX_CLIP_DURATION_SEC, CaptionScript, DepthMode, PacingMode, STTMode
from worker.manifest import (
    ArcType,
    BestPlatform,
    CaptionPreset,
    ClipManifest,
    MusicBedType,
    SceneLayoutMap,
    TemplateDirectorPlan,
    TextLayoutConfig,
    ThumbnailConfig,
)


class CreateUrlJobRequest(BaseModel):
    url: Optional[str] = Field(default=None)
    youtube_url: Optional[str] = Field(default=None)
    r2_object_key: Optional[str] = Field(default=None)
    original_filename: Optional[str] = Field(default=None)
    target_clips: int = Field(default=6, ge=1, le=20)
    max_duration_sec: float = Field(default=HARD_MAX_CLIP_DURATION_SEC, ge=10.0, le=HARD_MAX_CLIP_DURATION_SEC)
    pacing_mode: PacingMode = "auto_complete"
    stt_mode: STTMode = "auto_cheap"
    caption_preset: CaptionPreset = "hormozi_yellow"
    template_id: Optional[str] = Field(default=None)
    template_mode: Optional[str] = Field(default=None)
    preferred_template_ids: Optional[list[str]] = Field(default=None)
    template_overrides: dict[str, Any] | None = None
    brand_kit_id: Optional[str] = Field(default=None)
    depth_mode: DepthMode = "selective_burst"
    include_nle_kit: bool = False
    bake_upfront: bool = False
    caption_script: CaptionScript = "original"
    show_hook_banner: bool = True
    enable_hook_reordering: bool = False
    enable_silence_trimming: bool = False
    enable_audio_polish: bool = True
    enable_dereverb: bool = False
    enable_jumpcuts: bool = False
    enable_dynamic_zooms: bool = True
    enable_sfx: bool = True
    music_bed: MusicBedType = "none"
    enable_broll: Optional[bool] = None
    custom_prompt: Optional[str] = Field(default=None, max_length=300)
    generate_episode_pack: bool = False
    look_preset: str = Field(default="classic", max_length=48)
    look_accent_color: Optional[str] = Field(default=None, max_length=24)
    look_subformat: Optional[str] = Field(default=None, max_length=32)
    output_aspect: Optional[Literal["9:16", "1:1", "16:9"]] = Field(default=None)
    full_clip: bool = False
    enable_hook_swap: bool = True
    brief_constraints: dict[str, Any] | None = None
    opening_photo_paths: list[str] = Field(default_factory=list)
    script_topic: Optional[str] = Field(default=None, max_length=400)
    script_text: Optional[str] = Field(default=None, max_length=8000)


class ClipSummary(BaseModel):
    clip_id: str
    job_id: str
    virality_score: int
    yt_shorts_score: int = 80
    ig_reels_score: int = 80
    best_platform: BestPlatform = "both"
    arc_type: ArcType = "insight"
    setup_summary: str = ""
    payoff_summary: str = ""
    duration_sec: float = 0.0
    virality_reason: str
    hook_title: str
    on_screen_hook: str = ""
    show_hook_banner: bool = True
    watermark: bool = False
    is_watermarked: bool = False
    watermark_rect: dict[str, Any] | None = None
    social_caption: str = ""
    one_line_caption: str = ""
    yt_shorts_title: str = ""
    ig_hashtags: list[str] = Field(default_factory=list)
    yt_hashtags: list[str] = Field(default_factory=list)
    scraped_tags_used: list[str] = Field(default_factory=list)
    credit_line: str = ""
    template_id: str = "hormozi_punch"
    template_mode: str = "single"
    preferred_template_ids: list[str] = Field(default_factory=list)
    template_plan: TemplateDirectorPlan | None = None
    render_state: str = "preview_ready"
    layout_revision: int = 1
    baked_revision: int = 0
    render_version: int
    video_url: str
    rendered_url: Optional[str] = None
    clean_video_url: str = ""
    source_url: str
    download_url: str
    thumbnail_url: str = ""
    thumbnail_clean_url: str = ""
    thumb_text_url: str = ""
    thumb_clean_url: str = ""
    preview_video_url: str = ""
    preview_thumb_text_url: str = ""
    preview_thumb_clean_url: str = ""
    preview_source_url: str = ""
    preview_clean_video_url: str = ""
    preview_depth_matte_url: str = ""
    depth_proxy_url: str = ""
    preview_depth_proxy_url: str = ""
    nle_unlocked: bool = False
    depth_mode: str = "selective_burst"
    brand_kit_id: str | None = None
    depth_applied: bool = False
    depth_fallback_reason: str = ""
    depth_matte_intervals: list[list[float]] = Field(default_factory=list)
    scene_layout_map: SceneLayoutMap | None = None
    text_layout: TextLayoutConfig | None = None
    assets_expired: bool = False
    thumbnail_ai_9x16_url: str = ""
    thumbnail_ai_16x9_url: str = ""
    ai_thumb_count: int = 0
    ai_thumb_limit: int = 3
    confidence_available: bool = False
    editorial_genre: str = "podcast"
    hook_mode: str = "straight_cold_open"
    has_teaser_intro: bool = False
    critic_scorecard: dict[str, Any] | None = None
    look_preset: str = "classic"
    look_accent_color: str | None = None
    approval_table: list[dict[str, Any]] = Field(default_factory=list)
    rendered_16x9_url: str | None = None
    thumbnail: ThumbnailConfig | None = None
    manifest: ClipManifest | None = None


class JobResponse(BaseModel):
    id: str
    user_id: str = ""
    source_type: str
    source_value: str
    original_filename: str | None = None
    status: str
    stage: str
    progress: int
    message: str
    error: str | None = None
    target_clips: int
    max_duration_sec: float = HARD_MAX_CLIP_DURATION_SEC
    pacing_mode: str = "auto_complete"
    stt_mode: str = "auto_cheap"
    caption_preset: str = "hormozi_yellow"
    template_id: str = "hormozi_punch"
    template_mode: str = "single"
    preferred_template_ids: list[str] = Field(default_factory=list)
    template_overrides: dict[str, Any] | None = None
    brand_kit_id: str | None = None
    depth_mode: str = "selective_burst"
    include_nle_kit: bool = False
    bake_upfront: bool = False
    caption_script: str = "original"
    show_hook_banner: bool = True
    enable_hook_reordering: bool = False
    enable_silence_trimming: bool = False
    enable_audio_polish: bool = True
    enable_dereverb: bool = False
    enable_jumpcuts: bool = False
    enable_dynamic_zooms: bool = True
    enable_sfx: bool = True
    music_bed: str = "none"
    enable_broll: bool = False
    custom_prompt: str | None = None
    look_preset: str = "classic"
    look_accent_color: str | None = None
    look_subformat: str | None = None
    output_aspect: str = "9:16"
    enable_hook_swap: bool = True
    script_topic: str | None = None
    episode_pack: dict[str, Any] | None = None
    openrouter_cost_usd: float = 0.0
    credits_reserved: int = 0
    credits_refunded: bool = False
    is_watermarked: bool = True
    source_duration_sec: float = 0.0
    expires_at: datetime | None = None
    assets_expired: bool = False
    source_metadata: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime
    clips: list[ClipSummary] = Field(default_factory=list)


class EstimateUrlRequest(BaseModel):
    url: Optional[str] = Field(default=None, min_length=4)
    youtube_url: Optional[str] = Field(default=None, min_length=4)
    template_id: Optional[str] = Field(default=None)
    template_mode: Optional[str] = Field(default=None)
    preferred_template_ids: Optional[list[str]] = Field(default=None)
    depth_mode: DepthMode = "selective_burst"
    include_nle_kit: bool = False
    bake_upfront: bool = False

    def resolved_url(self) -> str:
        return (self.youtube_url or self.url or "").strip()


class EstimateResponse(BaseModel):
    duration_sec: float
    estimated_credits: int
    multiplier: float = 1.0
    user_credit_balance: int
    can_afford: bool
    will_watermark: bool
    max_allowed_minutes: int
    plan_tier: str
    exceeds_tier_limit: bool
    tier_eligible: bool = True
    ineligible_code: str = ""
    ineligible_reason: str = ""
    nle_upgrade_credits_per_clip: int = 5
    source_title: str = ""


class DownloadUrlResponse(BaseModel):
    asset: str
    url: str
    expires_in: int = 3600


class UpdateManifestRequest(BaseModel):
    manifest: ClipManifest
    rerender: bool = True


class RerenderResponse(BaseModel):
    job_id: str
    clip_id: str
    render_version: int
    video_url: str
    used_fast_bake: bool = False
    rematted_intervals: list[list[float]] = Field(default_factory=list)
    render_state: str = "baked_current"
    layout_revision: int = 1
    baked_revision: int = 1
    manifest: ClipManifest


class UpdateTextLayoutRequest(BaseModel):
    text_layout: TextLayoutConfig


class TextLayoutResponse(BaseModel):
    job_id: str
    clip_id: str
    render_state: str = "dirty_layout"
    layout_revision: int = 1
    baked_revision: int = 0
    text_layout: TextLayoutConfig


class BakeClipRequest(BaseModel):
    text_layout: TextLayoutConfig | None = None


class ThumbnailUpdateRequest(BaseModel):
    job_id: str | None = None
    active_candidate_index: int | None = Field(default=None, ge=1)
    show_text_overlay: bool | None = None
    thumbnail_text: str | None = None


class ThumbnailResponse(BaseModel):
    job_id: str
    clip_id: str
    thumbnail_url: str
    thumbnail_clean_url: str
    thumbnail: ThumbnailConfig


class AiThumbnailGenerateRequest(BaseModel):
    job_id: str | None = None
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    style_preset: str | None = Field(default=None, max_length=64)
    headline_text: str | None = Field(default=None, max_length=80)
    regenerate: bool = False
    style_hint: str | None = Field(default=None, max_length=160)
    headline_override: str | None = Field(default=None, max_length=80)
    custom_prompt: str | None = Field(default=None, max_length=300)


class AiThumbnailResponse(BaseModel):
    job_id: str
    clip_id: str
    aspect_ratio: str = "9:16"
    cached: bool = False
    image_url: str
    thumbnail_url: str
    thumbnail_clean_url: str
    thumbnail_ai_9x16_url: str = ""
    thumbnail_ai_16x9_url: str = ""
    model_used: str
    cost_usd: float = 0.0
    ai_generation_count: int = 0
    remaining_for_clip: int = 0
    ai_thumb_count: int = 0
    ai_thumb_limit: int = 3
    thumbnail: ThumbnailConfig


class JsRuntimeInfo(BaseModel):
    name: str | None = None
    version: str | None = None
    status: str


class StorageStatsInfo(BaseModel):
    free_disk_gb: float
    raw_cache_bytes: int
    rendered_outputs_bytes: int


class HardwareParallelismInfo(BaseModel):
    clip_render_workers: int
    stt_batch_size: int
    vision_batch_size: int
    upload_workers: int
    ffmpeg_threads_per_worker: int


class HardwareHealthInfo(BaseModel):
    video_encoder: str
    stt_device: str
    cuda_available: bool
    cuda_vram_mb: int
    onnx_providers: list[str]
    cpu_count: int
    matting_backend: str = "MODNetBackend"
    parallelism: HardwareParallelismInfo


class SystemHealthResponse(BaseModel):
    yt_dlp_version: str | None = None
    yt_dlp_ejs_installed: bool
    js_runtime: JsRuntimeInfo
    ffmpeg_ok: bool
    h264_amf_available: bool
    libass_available: bool
    cookies_file_status: str
    matting_backend: str = "MODNetBackend"
    storage: StorageStatsInfo
    hardware: Optional[HardwareHealthInfo] = None


class CleanupRequest(BaseModel):
    force_completed: bool = True


class CleanupResponse(BaseModel):
    deleted_files_count: int
    skipped_locked_count: int
    freed_bytes: int
    remaining_raw_bytes: int


class PresignUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(default="video/mp4", max_length=128)
    file_size_bytes: Optional[int] = Field(default=None, ge=1)


class PresignUploadResponse(BaseModel):
    upload_url: str
    object_key: str
    expires_in: int = 900
    method: str = "PUT"
    headers: dict[str, str] = Field(default_factory=dict)


class BrandKitCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    overrides: dict[str, Any] = Field(default_factory=dict)


class BrandKitUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    overrides: Optional[dict[str, Any]] = None


class BrandKitResponse(BaseModel):
    id: str
    user_id: str
    name: str
    overrides: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class NleKitResponse(BaseModel):
    job_id: str
    clip_id: str
    status: str = "ready"
    nle_unlocked: bool = True
    credits_charged: int = 0
    bundle_url: str = ""
    files: list[str] = Field(default_factory=list)


class NleKitStatusResponse(BaseModel):
    job_id: str
    clip_id: str
    status: str
    nle_unlocked: bool = False
    nle_built_revision: int = 0
    credits_charged: int = 0
    progress_pct: int = 0
    message: str = ""
    error: str | None = None
    bundle_url: str = ""
    files: list[str] = Field(default_factory=list)


class DepthPreviewFrameResponse(BaseModel):
    image_base64: str
    template_id: str
    hero_text: str
    used_real_matte: bool = False
    message: str = ""


class CustomFontResponse(BaseModel):
    id: str
    user_id: str
    font_name: str
    original_filename: str
    ext: str
    file_size_bytes: int
    file_url: str
    created_at: datetime


class LookPresetSummary(BaseModel):
    preset_id: str
    display_name: str
    tagline: str
    default_aspect: str = "9:16"
    supported_aspects: list[str] = Field(default_factory=lambda: ["9:16"])
    matting_requirement: str = "hero_only"
    accent_hex: str = "#F5C451"
    is_faceless: bool = False
    is_custom: bool = False
    custom_id: str | None = None


class LooksListResponse(BaseModel):
    looks: list[LookPresetSummary] = Field(default_factory=list)


class CloneStyleRequest(BaseModel):
    style_name: str = Field(min_length=1, max_length=100)
    reference_urls: list[str] = Field(min_length=1, max_length=5)


class CustomLookResponse(BaseModel):
    id: str
    user_id: str
    name: str
    preset_id: str
    source_summary: dict[str, Any] = Field(default_factory=dict)
    preset_config: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ApprovalRowPatch(BaseModel):
    id: str
    text: Optional[str] = None
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = Field(default=None, gt=0.0)
    enabled: Optional[bool] = None


class PatchApprovalTableRequest(BaseModel):
    rows: list[ApprovalRowPatch] = Field(default_factory=list)
    pull_quote: Optional[str] = Field(default=None, max_length=160)
    accent_color: Optional[str] = Field(default=None, max_length=24)
    music_enabled: Optional[bool] = None
    speedup_enabled: Optional[bool] = None


class PatchApprovalTableResponse(BaseModel):
    job_id: str
    clip_id: str
    render_state: str
    needs_incremental_matte: bool = False
    approval_table: list[dict[str, Any]] = Field(default_factory=list)
    text_layout: TextLayoutConfig | None = None
