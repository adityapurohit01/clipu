"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

STTMode = Literal["auto_cheap", "hindi_clean", "hinglish_pro", "chinese_mixed"]
PacingMode = Literal["auto_complete", "punchy", "deep_dive"]
CaptionScript = Literal["original", "hinglish"]
DepthMode = Literal["selective_burst", "full_clip"]

HARD_MAX_CLIP_DURATION_SEC = 180.0
SAFE_RENDER_CEILING_SEC = 179.5
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB hard upload ceiling

STT_MODE_SPECS: dict[str, dict[str, str | None]] = {
    "auto_cheap": {"model": "openai/whisper-large-v3-turbo", "language": None},
    "hindi_clean": {"model": "openai/whisper-large-v3-turbo", "language": "hi"},
    "hinglish_pro": {"model": "deepgram/nova-3", "language": None},
    "chinese_mixed": {"model": "qwen/qwen3-asr-1.7b", "language": None},
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenRouter API + Stock Media APIs
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    youtube_api_key: str = Field(default="", alias="YOUTUBE_API_KEY")
    pixabay_api_key: str = Field(default="", alias="PIXABAY_API_KEY")
    coverr_api_key: str = Field(default="", alias="COVERR_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )
    openrouter_stt_model: str = Field(
        default="openai/whisper-large-v3-turbo",
        alias="OPENROUTER_STT_MODEL",
    )
    openrouter_stt_mode: STTMode = Field(
        default="auto_cheap",
        alias="OPENROUTER_STT_MODE",
    )
    openrouter_highlight_model: str = Field(
        default="deepseek/deepseek-v4.1-flash",
        alias="OPENROUTER_HIGHLIGHT_MODEL",
    )
    openrouter_llm_model: str = Field(
        default="deepseek/deepseek-v4.1-flash",
        alias="OPENROUTER_LLM_MODEL",
    )
    openrouter_highlight_fallback_model: str = Field(
        default="qwen/qwen3.8-flash",
        alias="OPENROUTER_HIGHLIGHT_FALLBACK_MODEL",
    )
    openrouter_layout_vlm_model: str = Field(
        default="qwen/qwen3.8-flash",
        alias="OPENROUTER_LAYOUT_VLM_MODEL",
    )
    openrouter_vlm_model: str = Field(
        default="qwen/qwen3.8-flash",
        alias="OPENROUTER_VLM_MODEL",
    )
    openrouter_layout_vlm_fallback_model: str = Field(
        default="qwen/qwen3.5-flash-02-23",
        alias="OPENROUTER_LAYOUT_VLM_FALLBACK_MODEL",
    )
    openrouter_thumb_primary_model: str = Field(
        default="meta/muse-image-2",
        alias="OPENROUTER_THUMB_PRIMARY_MODEL",
    )
    openrouter_thumb_fallback_model: str = Field(
        default="bytedance-seed/seedream-5-0-flash",
        alias="OPENROUTER_THUMB_FALLBACK_MODEL",
    )
    max_ai_thumbs_per_clip: int = Field(default=3, ge=1, le=20, alias="MAX_AI_THUMBS_PER_CLIP")
    max_vox_generated_assets: int = Field(default=5, ge=1, le=20, alias="MAX_VOX_GENERATED_ASSETS")
    enable_editorial_agents: bool = Field(default=True, alias="ENABLE_EDITORIAL_AGENTS")

    # Compute mode
    compute_mode: Literal["local_amd", "modal_cuda"] = Field(
        default="local_amd",
        alias="COMPUTE_MODE",
    )
    clip_render_workers: int = Field(default=0, ge=0, alias="CLIP_RENDER_WORKERS")
    stt_batch_size: int = Field(default=0, ge=0, alias="STT_BATCH_SIZE")
    vision_batch_size: int = Field(default=0, ge=0, alias="VISION_BATCH_SIZE")

    # Paths
    storage_dir: Path = Field(default=Path("./storage"), alias="STORAGE_DIR")
    database_url: str = Field(
        default="sqlite+aiosqlite:///./storage/clipforge.db",
        alias="DATABASE_URL",
    )
    assets_fonts_dir: Path = Field(default=Path("./assets/fonts"), alias="ASSETS_FONTS_DIR")
    assets_emojis_dir: Path = Field(default=Path("./assets/emojis"), alias="ASSETS_EMOJIS_DIR")
    assets_audio_dir: Path = Field(default=Path("./assets/audio"), alias="ASSETS_AUDIO_DIR")
    assets_branding_dir: Path = Field(default=Path("./assets/branding"), alias="ASSETS_BRANDING_DIR")
    models_dir: Path = Field(default=Path("./assets/models"), alias="MODELS_DIR")
    model_cache_dir: Path = Field(default=Path("./assets/models/cache"), alias="MODEL_CACHE_DIR")
    depth_mode: DepthMode = Field(default="selective_burst", alias="DEPTH_MODE")
    matte_choke_px: int = Field(default=0, ge=-8, le=8, alias="MATTE_CHOKE_PX")
    matte_feather_px: float = Field(default=1.5, ge=0.0, le=10.0, alias="MATTE_FEATHER_PX")

    # Server
    app_env: Literal["development", "staging", "production"] = Field(default="development", alias="APP_ENV")
    app_name: str = Field(default="Clipu", alias="APP_NAME")
    backend_host: str = Field(default="0.0.0.0", alias="BACKEND_HOST")
    backend_port: int = Field(default=8000, alias="BACKEND_PORT")
    frontend_base_url: str = Field(default="http://localhost:3000", alias="FRONTEND_BASE_URL")
    cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="CORS_ORIGINS",
    )

    # SaaS Auth, Storage, Billing & Concurrency
    dev_auth_bypass: bool = Field(default=False, alias="DEV_AUTH_BYPASS")
    supabase_url: str = Field(default="", alias="SUPABASE_URL")
    supabase_jwt_secret: str = Field(default="", alias="SUPABASE_JWT_SECRET")
    supabase_anon_key: str = Field(default="", alias="SUPABASE_ANON_KEY")
    amplify_backend_url: str = Field(default="", alias="AMPLIFY_BACKEND_URL")
    enable_personal_autopilot: bool = Field(default=False, alias="ENABLE_PERSONAL_AUTOPILOT")
    enable_legacy_autopilot: bool = Field(default=False, alias="ENABLE_LEGACY_AUTOPILOT")

    payment_provider: Literal["dodo", "mock", "razorpay"] = Field(default="dodo", alias="PAYMENT_PROVIDER")
    dodo_payments_api_key: str = Field(default="", alias="DODO_PAYMENTS_API_KEY")
    dodo_payments_webhook_key: str = Field(default="", alias="DODO_PAYMENTS_WEBHOOK_KEY")
    dodo_product_map: str = Field(default="{}", alias="DODO_PRODUCT_MAP")
    dodo_environment: Literal["test_mode", "live_mode"] = Field(default="test_mode", alias="DODO_ENVIRONMENT")

    storage_backend: Literal["local", "r2"] = Field(default="local", alias="STORAGE_BACKEND")
    r2_account_id: str = Field(default="", alias="R2_ACCOUNT_ID")
    r2_access_key_id: str = Field(default="", alias="R2_ACCESS_KEY_ID")
    r2_secret_access_key: str = Field(default="", alias="R2_SECRET_ACCESS_KEY")
    r2_bucket: str = Field(default="clipu-media", alias="R2_BUCKET")
    media_signing_secret: str = Field(
        default="dev-local-media-signing-secret-change-in-prod",
        alias="MEDIA_SIGNING_SECRET",
    )

    # Pipeline defaults
    default_target_clips: int = Field(default=6, alias="DEFAULT_TARGET_CLIPS")
    default_bake_upfront: bool = Field(default=False, alias="DEFAULT_BAKE_UPFRONT")
    max_duration_sec: float = Field(default=HARD_MAX_CLIP_DURATION_SEC, ge=10.0, le=HARD_MAX_CLIP_DURATION_SEC, alias="MAX_CLIP_DURATION_SEC")
    max_upload_mb: int = Field(default=2048, ge=1, le=2048, alias="MAX_UPLOAD_MB")
    max_concurrent_renders: int = Field(default=1, ge=1, alias="MAX_CONCURRENT_RENDERS")
    stt_chunk_seconds: int = Field(default=360, alias="STT_CHUNK_SECONDS")
    stt_max_concurrency: int = Field(default=1, alias="STT_MAX_CONCURRENCY")

    # Face Detection (Commercial-safe MIT OpenCV YuNet default; SCRFD disabled by default)
    face_detector: Literal["yunet", "scrfd", "mediapipe", "haar"] = Field(
        default="yunet", alias="FACE_DETECTOR"
    )
    allow_noncommercial_scrfd_benchmark: bool = Field(
        default=False, alias="ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK"
    )

    # yt-dlp resilience
    ytdlp_sleep_requests: float = Field(default=2.0, ge=0.0, alias="YTDLP_SLEEP_REQUESTS")
    ytdlp_concurrent_fragments: int = Field(default=8, ge=1, le=16, alias="YTDLP_CONCURRENT_FRAGMENTS")
    ytdlp_js_runtime: Literal["auto", "deno", "node"] = Field(default="auto", alias="YTDLP_JS_RUNTIME")
    ytdlp_cookies_path: str = Field(default="", alias="YTDLP_COOKIES_PATH")
    ytdlp_proxy_url: str = Field(default="", alias="YTDLP_PROXY_URL")

    # Windows-safe disk cleanup
    auto_cleanup_raw_media: bool = Field(default=True, alias="AUTO_CLEANUP_RAW_MEDIA")
    raw_media_ttl_hours: int = Field(default=24, ge=0, alias="RAW_MEDIA_TTL_HOURS")

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def jobs_dir(self) -> Path:
        return self.storage_dir / "jobs"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def YTDLP_SLEEP_REQUESTS(self) -> float:
        return self.ytdlp_sleep_requests

    @property
    def YTDLP_JS_RUNTIME(self) -> str:
        return self.ytdlp_js_runtime

    @property
    def YTDLP_COOKIES_PATH(self) -> str:
        return self.ytdlp_cookies_path

    @property
    def YTDLP_PROXY_URL(self) -> str:
        return self.ytdlp_proxy_url

    @property
    def ENABLE_PERSONAL_AUTOPILOT(self) -> bool:
        return bool(self.enable_personal_autopilot or self.enable_legacy_autopilot)

    @property
    def is_personal_autopilot_enabled(self) -> bool:
        return bool(self.enable_personal_autopilot or self.enable_legacy_autopilot)

    @property
    def max_upload_bytes(self) -> int:
        return min(MAX_UPLOAD_BYTES, max(1, int(self.max_upload_mb)) * 1024 * 1024)

    @property
    def CLIP_RENDER_WORKERS(self) -> int:
        return self.clip_render_workers

    @property
    def STT_BATCH_SIZE(self) -> int:
        return self.stt_batch_size

    @property
    def VISION_BATCH_SIZE(self) -> int:
        return self.vision_batch_size

    @property
    def AUTO_CLEANUP_RAW_MEDIA(self) -> bool:
        return self.auto_cleanup_raw_media

    @property
    def RAW_MEDIA_TTL_HOURS(self) -> int:
        return self.raw_media_ttl_hours

    def resolve_stt_spec(self, stt_mode: str | None = None) -> tuple[str, str | None]:
        mode = stt_mode or self.openrouter_stt_mode
        spec = STT_MODE_SPECS.get(mode)
        if spec:
            model = str(spec["model"] or self.openrouter_stt_model)
            return model, spec["language"]
        return self.openrouter_stt_model, None

    def ensure_dirs(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.assets_fonts_dir.mkdir(parents=True, exist_ok=True)
        self.assets_audio_dir.mkdir(parents=True, exist_ok=True)
        self.assets_branding_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


def validate_runtime_security(settings: Settings | None = None) -> None:
    """Fail loudly if insecure development flags are enabled under APP_ENV=production."""
    cfg = settings or get_settings()
    if cfg.app_env == "production":
        if cfg.dev_auth_bypass:
            raise RuntimeError(
                "SECURITY ERROR: DEV_AUTH_BYPASS=true cannot be enabled when APP_ENV=production."
            )
        if cfg.payment_provider == "mock":
            raise RuntimeError(
                "SECURITY ERROR: PAYMENT_PROVIDER=mock cannot be enabled when APP_ENV=production."
            )
