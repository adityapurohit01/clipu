"""Pydantic schemas for FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field

from backend.config import HARD_MAX_CLIP_DURATION_SEC, CaptionScript, PacingMode, STTMode
from worker.manifest import ArcType, BestPlatform, CaptionPreset, ClipManifest, ThumbnailConfig


class CreateUrlJobRequest(BaseModel):
    url: Optional[str] = Field(default=None)
    r2_object_key: Optional[str] = Field(default=None)
    original_filename: Optional[str] = Field(default=None)
    target_clips: int = Field(default=6, ge=1, le=20)
    max_duration_sec: float = Field(default=HARD_MAX_CLIP_DURATION_SEC, ge=10.0, le=HARD_MAX_CLIP_DURATION_SEC)
    pacing_mode: PacingMode = "auto_complete"
    stt_mode: STTMode = "auto_cheap"
    caption_preset: CaptionPreset = "hormozi_yellow"
    caption_script: CaptionScript = "original"
    show_hook_banner: bool = True
    enable_hook_reordering: bool = False
    enable_silence_trimming: bool = False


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
    social_caption: str = ""
    one_line_caption: str = ""
    yt_shorts_title: str = ""
    ig_hashtags: list[str] = Field(default_factory=list)
    yt_hashtags: list[str] = Field(default_factory=list)
    scraped_tags_used: list[str] = Field(default_factory=list)
    credit_line: str = ""
    render_version: int
    video_url: str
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
    assets_expired: bool = False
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
    caption_script: str = "original"
    show_hook_banner: bool = True
    enable_hook_reordering: bool = False
    enable_silence_trimming: bool = False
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
    url: str = Field(min_length=4)


class EstimateResponse(BaseModel):
    duration_sec: float
    estimated_credits: int
    user_credit_balance: int
    can_afford: bool
    will_watermark: bool
    max_allowed_minutes: int
    plan_tier: str
    exceeds_tier_limit: bool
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
    manifest: ClipManifest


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
    parallelism: HardwareParallelismInfo


class SystemHealthResponse(BaseModel):
    yt_dlp_version: str | None = None
    yt_dlp_ejs_installed: bool
    js_runtime: JsRuntimeInfo
    ffmpeg_ok: bool
    h264_amf_available: bool
    libass_available: bool
    cookies_file_status: str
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
