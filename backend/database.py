"""SQLAlchemy async database engine, SQLite PRAGMAs/safe migrations, and Postgres-ready ORM schema."""

from __future__ import annotations

import json as _json
from datetime import datetime
from pathlib import Path as _Path
from typing import AsyncGenerator

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, event, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.config import get_settings
from backend.models.base import DEV_USER_EMAIL, DEV_USER_ID, SIGNUP_BONUS_CREDITS, Base, utcnow

_utcnow = utcnow


class JobRecord(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        default=DEV_USER_ID,
        nullable=False,
    )
    source_type: Mapped[str] = mapped_column(String(16), nullable=False)  # upload | url
    source_value: Mapped[str] = mapped_column(Text, nullable=False)
    original_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="queued", nullable=False)
    stage: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    progress: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    message: Mapped[str] = mapped_column(Text, default="Queued for processing", nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    target_clips: Mapped[int] = mapped_column(Integer, default=6, nullable=False)
    max_duration_sec: Mapped[float] = mapped_column(Float, default=180.0, nullable=False)
    pacing_mode: Mapped[str] = mapped_column(String(32), default="auto_complete", nullable=False)
    stt_mode: Mapped[str] = mapped_column(String(32), default="auto_cheap", nullable=False)
    caption_preset: Mapped[str] = mapped_column(String(32), default="hormozi_yellow", nullable=False)
    template_id: Mapped[str] = mapped_column(String(48), default="hormozi_punch", nullable=False)
    template_mode: Mapped[str] = mapped_column(String(24), default="single", nullable=False)
    preferred_template_ids_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    template_overrides_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    brand_kit_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    depth_mode: Mapped[str] = mapped_column(String(24), default="selective_burst", nullable=False)
    include_nle_kit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    bake_upfront: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    caption_script: Mapped[str] = mapped_column(String(16), default="original", nullable=False)
    show_hook_banner: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    enable_hook_reordering: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    enable_silence_trimming: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    enable_audio_polish: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    enable_dereverb: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    enable_jumpcuts: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    enable_dynamic_zooms: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    enable_sfx: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    music_bed: Mapped[str] = mapped_column(String(32), default="none", nullable=False)
    enable_broll: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    custom_prompt: Mapped[str | None] = mapped_column(String(300), nullable=True)
    look_preset: Mapped[str] = mapped_column(String(48), default="classic", nullable=False)
    look_accent_color: Mapped[str | None] = mapped_column(String(24), nullable=True)
    look_subformat: Mapped[str | None] = mapped_column(String(32), nullable=True)
    output_aspect: Mapped[str] = mapped_column(String(12), default="9:16", nullable=False)
    full_clip: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    enable_hook_swap: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    brief_constraints_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    script_topic: Mapped[str | None] = mapped_column(Text, nullable=True)
    script_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    opening_photo_paths_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    episode_pack_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    openrouter_cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    source_metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    credits_reserved: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    credits_refunded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_watermarked: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    source_duration_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    assets_expired: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    clips: Mapped[list["ClipRecord"]] = relationship(
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="ClipRecord.clip_id",
    )


class ClipRecord(Base):
    __tablename__ = "clips"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(String(64), ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    clip_id: Mapped[str] = mapped_column(String(32), nullable=False)
    virality_score: Mapped[int] = mapped_column(Integer, default=80, nullable=False)
    yt_shorts_score: Mapped[int] = mapped_column(Integer, default=80, nullable=False)
    ig_reels_score: Mapped[int] = mapped_column(Integer, default=80, nullable=False)
    best_platform: Mapped[str] = mapped_column(String(32), default="both", nullable=False)
    arc_type: Mapped[str] = mapped_column(String(24), default="insight", nullable=False)
    setup_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    payoff_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    virality_reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    hook_title: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    social_caption: Mapped[str] = mapped_column(Text, default="", nullable=False)
    manifest_path: Mapped[str] = mapped_column(Text, nullable=False)
    source_clip_path: Mapped[str] = mapped_column(Text, nullable=False)
    rendered_path: Mapped[str] = mapped_column(Text, nullable=False)
    video_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    clean_object_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    thumb_text_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    thumb_clean_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    depth_proxy_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    depth_matte_object_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    depth_matte_intervals_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    scene_layout_map_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    text_layout_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    nle_clean_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    nle_matte_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    nle_srt_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    nle_ass_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    nle_depth_ass_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    otio_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    premiere_xml_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    fcpxml_object_key: Mapped[str] = mapped_column(Text, default="", nullable=False)
    nle_unlocked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    include_nle_kit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    nle_built_revision: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    render_state: Mapped[str] = mapped_column(String(24), default="preview_ready", nullable=False)
    layout_revision: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    baked_revision: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    depth_mode: Mapped[str] = mapped_column(String(24), default="selective_burst", nullable=False)
    depth_applied: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    depth_fallback_reason: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    brand_kit_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    template_id: Mapped[str] = mapped_column(String(48), default="hormozi_punch", nullable=False)
    template_mode: Mapped[str] = mapped_column(String(24), default="single", nullable=False)
    preferred_template_ids_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    template_plan_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    template_overrides_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    edl_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    critic_scorecard_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    editorial_genre: Mapped[str] = mapped_column(String(32), default="podcast", nullable=False)
    hook_mode: Mapped[str] = mapped_column(String(32), default="straight_cold_open", nullable=False)
    look_preset: Mapped[str] = mapped_column(String(48), default="classic", nullable=False)
    look_accent_color: Mapped[str | None] = mapped_column(String(24), nullable=True)
    mograph_plan_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    approval_table_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    rendered_16x9_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    render_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    job: Mapped[JobRecord] = relationship(back_populates="clips")


_engine = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


async def reset_db_globals() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        settings.ensure_dirs()
        _engine = create_async_engine(settings.database_url, echo=False, future=True)
        if _engine.dialect.name == "sqlite":

            @event.listens_for(_engine.sync_engine, "connect")
            def _set_sqlite_pragmas(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=15000")
                cursor.close()

    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _session_factory


async def ensure_dev_user_seeded() -> None:
    """Idempotently seed the local dev user with its 30-credit signup bonus."""
    from backend.models.saas import CreditTransactionRecord, UserRecord

    factory = get_session_factory()
    async with factory() as session:
        existing = await session.get(UserRecord, DEV_USER_ID)
        if existing is not None:
            return
        try:
            session.add(
                UserRecord(
                    id=DEV_USER_ID,
                    email=DEV_USER_EMAIL,
                    full_name="Clipu Local Dev",
                    plan_tier="free",
                    credit_balance=SIGNUP_BONUS_CREDITS,
                )
            )
            await session.flush()
            session.add(
                CreditTransactionRecord(
                    user_id=DEV_USER_ID,
                    delta=SIGNUP_BONUS_CREDITS,
                    reason="signup_bonus",
                    external_payment_id=f"signup_bonus:{DEV_USER_ID}",
                    metadata_json={"source": "local_dev_seed"},
                )
            )
            await session.commit()
        except IntegrityError:
            await session.rollback()


async def _migrate_sqlite_schema(conn) -> None:
    """Idempotently add missing columns to legacy clipforge.db & backfill user_id safely."""
    job_cols = {row[1] for row in (await conn.execute(text("PRAGMA table_info(jobs)"))).fetchall()}
    job_migrations = {
        "user_id": f"VARCHAR(64) NOT NULL DEFAULT '{DEV_USER_ID}'",
        "max_duration_sec": "FLOAT NOT NULL DEFAULT 180.0",
        "pacing_mode": "VARCHAR(32) NOT NULL DEFAULT 'auto_complete'",
        "stt_mode": "VARCHAR(32) NOT NULL DEFAULT 'auto_cheap'",
        "caption_preset": "VARCHAR(32) NOT NULL DEFAULT 'hormozi_yellow'",
        "template_id": "VARCHAR(48) NOT NULL DEFAULT 'hormozi_punch'",
        "template_mode": "VARCHAR(24) NOT NULL DEFAULT 'single'",
        "preferred_template_ids_json": "TEXT",
        "template_overrides_json": "TEXT",
        "brand_kit_id": "VARCHAR(64)",
        "depth_mode": "VARCHAR(24) NOT NULL DEFAULT 'selective_burst'",
        "include_nle_kit": "BOOLEAN NOT NULL DEFAULT 0",
        "bake_upfront": "BOOLEAN NOT NULL DEFAULT 0",
        "caption_script": "VARCHAR(16) NOT NULL DEFAULT 'original'",
        "show_hook_banner": "BOOLEAN NOT NULL DEFAULT 1",
        "enable_hook_reordering": "BOOLEAN NOT NULL DEFAULT 0",
        "enable_silence_trimming": "BOOLEAN NOT NULL DEFAULT 0",
        "enable_audio_polish": "BOOLEAN NOT NULL DEFAULT 1",
        "enable_dereverb": "BOOLEAN NOT NULL DEFAULT 0",
        "enable_jumpcuts": "BOOLEAN NOT NULL DEFAULT 0",
        "enable_dynamic_zooms": "BOOLEAN NOT NULL DEFAULT 1",
        "enable_sfx": "BOOLEAN NOT NULL DEFAULT 1",
        "music_bed": "VARCHAR(32) NOT NULL DEFAULT 'none'",
        "enable_broll": "BOOLEAN NOT NULL DEFAULT 0",
        "custom_prompt": "VARCHAR(300)",
        "look_preset": "VARCHAR(48) NOT NULL DEFAULT 'classic'",
        "look_accent_color": "VARCHAR(24)",
        "look_subformat": "VARCHAR(32)",
        "output_aspect": "VARCHAR(12) NOT NULL DEFAULT '9:16'",
        "full_clip": "BOOLEAN NOT NULL DEFAULT 0",
        "enable_hook_swap": "BOOLEAN NOT NULL DEFAULT 1",
        "brief_constraints_json": "TEXT",
        "script_topic": "TEXT",
        "script_text": "TEXT",
        "opening_photo_paths_json": "TEXT",
        "episode_pack_json": "TEXT",
        "openrouter_cost_usd": "FLOAT NOT NULL DEFAULT 0.0",
        "source_metadata_json": "TEXT",
        "credits_reserved": "INTEGER NOT NULL DEFAULT 0",
        "credits_refunded": "BOOLEAN NOT NULL DEFAULT 0",
        "is_watermarked": "BOOLEAN NOT NULL DEFAULT 1",
        "source_duration_sec": "FLOAT NOT NULL DEFAULT 0.0",
        "expires_at": "DATETIME",
        "assets_expired": "BOOLEAN NOT NULL DEFAULT 0",
    }
    for col_name, col_def in job_migrations.items():
        if col_name not in job_cols:
            await conn.execute(text(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}"))

    await conn.execute(
        text(
            f"UPDATE jobs SET user_id = '{DEV_USER_ID}' "
            "WHERE user_id IS NULL OR user_id = '' OR user_id NOT IN (SELECT id FROM users)"
        )
    )
    await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_jobs_user_id ON jobs (user_id)"))

    clip_cols = {row[1] for row in (await conn.execute(text("PRAGMA table_info(clips)"))).fetchall()}
    clip_migrations = {
        "yt_shorts_score": "INTEGER NOT NULL DEFAULT 80",
        "ig_reels_score": "INTEGER NOT NULL DEFAULT 80",
        "best_platform": "VARCHAR(32) NOT NULL DEFAULT 'both'",
        "arc_type": "VARCHAR(24) NOT NULL DEFAULT 'insight'",
        "setup_summary": "TEXT NOT NULL DEFAULT ''",
        "payoff_summary": "TEXT NOT NULL DEFAULT ''",
        "duration_sec": "FLOAT NOT NULL DEFAULT 0.0",
        "video_object_key": "TEXT NOT NULL DEFAULT ''",
        "clean_object_key": "TEXT",
        "thumb_text_object_key": "TEXT NOT NULL DEFAULT ''",
        "thumb_clean_object_key": "TEXT NOT NULL DEFAULT ''",
        "depth_proxy_object_key": "TEXT NOT NULL DEFAULT ''",
        "depth_matte_object_key": "TEXT",
        "depth_matte_intervals_json": "TEXT",
        "scene_layout_map_json": "TEXT",
        "text_layout_json": "TEXT",
        "nle_clean_object_key": "TEXT NOT NULL DEFAULT ''",
        "nle_matte_object_key": "TEXT NOT NULL DEFAULT ''",
        "nle_srt_object_key": "TEXT NOT NULL DEFAULT ''",
        "nle_ass_object_key": "TEXT NOT NULL DEFAULT ''",
        "nle_depth_ass_object_key": "TEXT NOT NULL DEFAULT ''",
        "otio_object_key": "TEXT NOT NULL DEFAULT ''",
        "premiere_xml_object_key": "TEXT NOT NULL DEFAULT ''",
        "fcpxml_object_key": "TEXT NOT NULL DEFAULT ''",
        "nle_unlocked": "BOOLEAN NOT NULL DEFAULT 0",
        "include_nle_kit": "BOOLEAN NOT NULL DEFAULT 0",
        "nle_built_revision": "INTEGER NOT NULL DEFAULT 0",
        "render_state": "VARCHAR(24) NOT NULL DEFAULT 'preview_ready'",
        "layout_revision": "INTEGER NOT NULL DEFAULT 1",
        "baked_revision": "INTEGER NOT NULL DEFAULT 0",
        "depth_mode": "VARCHAR(24) NOT NULL DEFAULT 'selective_burst'",
        "depth_applied": "BOOLEAN NOT NULL DEFAULT 0",
        "depth_fallback_reason": "VARCHAR(128) NOT NULL DEFAULT ''",
        "brand_kit_id": "VARCHAR(64)",
        "template_id": "VARCHAR(48) NOT NULL DEFAULT 'hormozi_punch'",
        "template_mode": "VARCHAR(24) NOT NULL DEFAULT 'single'",
        "preferred_template_ids_json": "TEXT",
        "template_plan_json": "TEXT",
        "template_overrides_json": "TEXT",
        "edl_json": "TEXT",
        "critic_scorecard_json": "TEXT",
        "editorial_genre": "VARCHAR(32) NOT NULL DEFAULT 'podcast'",
        "hook_mode": "VARCHAR(32) NOT NULL DEFAULT 'straight_cold_open'",
        "look_preset": "VARCHAR(48) NOT NULL DEFAULT 'classic'",
        "look_accent_color": "VARCHAR(24)",
        "mograph_plan_json": "TEXT",
        "approval_table_json": "TEXT",
        "rendered_16x9_path": "TEXT",
        "updated_at": "DATETIME",
    }
    for col_name, col_def in clip_migrations.items():
        if col_name not in clip_cols:
            await conn.execute(text(f"ALTER TABLE clips ADD COLUMN {col_name} {col_def}"))


async def init_db() -> None:
    """Create all tables, seed dev user BEFORE FK backfills, migrate legacy columns safely."""
    from backend.models.discovery import (
        AutopilotConfigRecord,
        DiscoveredVideoRecord,
        WatchedChannelRecord,
    )
    from backend.models.saas import (
        BrandKitRecord,
        CreditTransactionRecord,
        CustomLookRecord,
        EditorialFeedbackLogRecord,
        PaymentOrderRecord,
        StockMediaCacheRecord,
        UserFontRecord,
        UserRecord,
    )

    _ = (
        BrandKitRecord,
        CustomLookRecord,
        DiscoveredVideoRecord,
        EditorialFeedbackLogRecord,
        CreditTransactionRecord,
        PaymentOrderRecord,
        StockMediaCacheRecord,
        UserFontRecord,
        UserRecord,
    )
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # Seed dev user first so legacy jobs backfill always points to a valid user FK row
    await ensure_dev_user_seeded()

    if engine.dialect.name == "sqlite":
        async with engine.begin() as conn:
            await _migrate_sqlite_schema(conn)
    else:
        async with engine.begin() as conn:
            pg_cols = (
                ("jobs", "look_preset", "VARCHAR(48) NOT NULL DEFAULT 'classic'"),
                ("jobs", "look_accent_color", "VARCHAR(24)"),
                ("jobs", "look_subformat", "VARCHAR(32)"),
                ("jobs", "output_aspect", "VARCHAR(12) NOT NULL DEFAULT '9:16'"),
                ("jobs", "full_clip", "BOOLEAN NOT NULL DEFAULT FALSE"),
                ("jobs", "enable_hook_swap", "BOOLEAN NOT NULL DEFAULT TRUE"),
                ("jobs", "brief_constraints_json", "TEXT"),
                ("jobs", "script_topic", "TEXT"),
                ("jobs", "script_text", "TEXT"),
                ("jobs", "opening_photo_paths_json", "TEXT"),
                ("clips", "edl_json", "TEXT"),
                ("clips", "critic_scorecard_json", "TEXT"),
                ("clips", "editorial_genre", "VARCHAR(32) NOT NULL DEFAULT 'podcast'"),
                ("clips", "hook_mode", "VARCHAR(32) NOT NULL DEFAULT 'straight_cold_open'"),
                ("clips", "look_preset", "VARCHAR(48) NOT NULL DEFAULT 'classic'"),
                ("clips", "look_accent_color", "VARCHAR(24)"),
                ("clips", "mograph_plan_json", "TEXT"),
                ("clips", "approval_table_json", "TEXT"),
                ("clips", "rendered_16x9_path", "TEXT"),
            )
            for tbl, col, col_def in pg_cols:
                await conn.execute(text(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS {col} {col_def}"))

    # Seed autopilot config & watched_channels if empty
    factory = get_session_factory()
    async with factory() as session:
        cfg = await session.get(AutopilotConfigRecord, 1)
        if cfg is None:
            session.add(AutopilotConfigRecord(id=1))
        existing_ch = (await session.execute(select(WatchedChannelRecord.id).limit(1))).first()
        if existing_ch is None:
            seed_path = _Path(__file__).resolve().parent / "discovery" / "seed_channels.json"
            if seed_path.exists():
                for item in _json.loads(seed_path.read_text(encoding="utf-8")):
                    session.add(
                        WatchedChannelRecord(
                            channel_id=item["channel_id"],
                            name=item["name"],
                            category=item.get("category", "comedy"),
                            region=item.get("region", "IN"),
                            language_mode=item.get("language_mode", "auto_cheap"),
                            median_views=int(item.get("median_views", 50000)),
                            enabled=bool(item.get("enabled", True)),
                        )
                    )
        await session.commit()


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    factory = get_session_factory()
    async with factory() as session:
        yield session
