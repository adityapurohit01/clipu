"""SQLAlchemy models for the Daily Trending Autopilot Discovery Engine."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.models.base import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class WatchedChannelRecord(Base):
    __tablename__ = "watched_channels"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    channel_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="comedy", nullable=False)
    region: Mapped[str] = mapped_column(String(16), default="IN", nullable=False)
    language_mode: Mapped[str] = mapped_column(String(32), default="auto_cheap", nullable=False)
    median_views: Mapped[int] = mapped_column(Integer, default=50000, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )


class DiscoveredVideoRecord(Base):
    __tablename__ = "discovered_videos"
    __table_args__ = (
        Index("ix_discovered_videos_youtube_video_id", "youtube_video_id", unique=True),
        Index("ix_discovered_videos_channel_discovered", "channel_id", "discovered_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    youtube_video_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    channel_id: Mapped[str] = mapped_column(String(64), nullable=False)
    channel_name: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="comedy", nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_title: Mapped[str] = mapped_column(Text, nullable=False)
    thumbnail_url: Mapped[str] = mapped_column(Text, default="", nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    duration_sec: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    view_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    like_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    comment_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    velocity_per_hr: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    outlier_multiplier: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    trend_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    llm_clippability_reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(
        String(24), default="CANDIDATE", nullable=False
    )  # CANDIDATE | QUEUED | PROCESSING | COMPLETED | FAILED | SKIPPED
    clipforge_job_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("jobs.id", ondelete="SET NULL"), nullable=True
    )
    discovered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AutopilotConfigRecord(Base):
    __tablename__ = "autopilot_config"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    autopilot_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    schedule_hour: Mapped[int] = mapped_column(Integer, default=9, nullable=False)
    schedule_minute: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    daily_limit: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    auto_queue: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    enabled_categories_json: Mapped[str] = mapped_column(
        Text, default='["comedy", "vlog", "gaming_stream", "podcast"]', nullable=False
    )
    enabled_regions_json: Mapped[str] = mapped_column(
        Text, default='["IN", "US", "GLOBAL"]', nullable=False
    )
    last_scan_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )
