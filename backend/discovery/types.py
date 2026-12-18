"""Shared candidate data structures for the Autopilot discovery pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class RawVideoCandidate:
    youtube_video_id: str
    channel_id: str
    channel_name: str
    category: str
    title: str
    published_at: datetime
    thumbnail_url: str = ""
    duration_sec: int = 0
    view_count: int = 0
    like_count: int = 0
    comment_count: int = 0
    category_id: str = ""
    live_broadcast_content: str = "none"
    tags: list[str] = field(default_factory=list)
    language_mode: str = "auto_cheap"
    channel_median_views: int = 50000
    velocity_per_hr: float = 0.0
    outlier_multiplier: float = 1.0
    trend_score: float = 0.0
    llm_clippability_reason: str = ""

    def age_hours(self, now: datetime | None = None) -> float:
        ref = now or datetime.now(timezone.utc)
        pub = self.published_at
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=timezone.utc)
        delta = (ref - pub).total_seconds() / 3600.0
        return max(0.0, delta)
