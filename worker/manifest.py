"""Single Unified Render Manifest schema (v1.0) shared across pipeline, API, and frontend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.config import HARD_MAX_CLIP_DURATION_SEC, SAFE_RENDER_CEILING_SEC

LayoutType = Literal["TRACK", "SPLIT", "SCREENCAST", "GAMING", "WIDE_BLUR"]
PaneMode = Literal["STATIONARY", "DYNAMIC_PAN"]
CaptionPreset = Literal[
    "hormozi_yellow",
    "clean_minimal",
    "neon_pop",
    "podcast_split",
]
CaptionScript = Literal["original", "hinglish"]
SegmentRole = Literal["reordered_hook", "body", "outro"]
ArcType = Literal["joke", "story", "insight", "debate", "scene"]
BestPlatform = Literal["youtube_shorts", "instagram_reels", "both"]


class VideoDimensions(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0.0)


class EDLSegment(BaseModel):
    source_start: float = Field(ge=0.0)
    source_end: float = Field(gt=0.0)
    role: SegmentRole = "body"

    @model_validator(mode="after")
    def validate_span(self) -> "EDLSegment":
        if self.source_end <= self.source_start:
            raise ValueError(
                f"Invalid EDLSegment [{self.source_start}, {self.source_end}]: end must exceed start"
            )
        if self.role == "reordered_hook" and (self.source_end - self.source_start) > 5.05:
            raise ValueError(
                f"reordered_hook duration {self.source_end - self.source_start:.2f}s exceeds 5.0s cap"
            )
        return self


class BoundaryAdjustments(BaseModel):
    original_start: float = 0.0
    original_end: float = 0.0
    pre_roll_sec: float = 0.0
    reaction_tail_sec: float = 0.0
    scene_snap_start_sec: float = 0.0
    scene_snap_end_sec: float = 0.0
    final_start: float = 0.0
    final_end: float = 0.0


class PaneKeyframe(BaseModel):
    t: float = Field(ge=0.0, description="Timestamp relative to shot start in seconds")
    crop_box: list[int] = Field(min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    zoom: float = Field(default=1.0, ge=0.5, le=3.0)


class PaneSpec(BaseModel):
    mode: PaneMode = "STATIONARY"
    crop_box: list[int] = Field(min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    keyframes: list[PaneKeyframe] = Field(default_factory=list)

    @field_validator("crop_box")
    @classmethod
    def validate_crop_box(cls, v: list[int]) -> list[int]:
        x1, y1, x2, y2 = v
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid crop_box {v}: expected x2 > x1 and y2 > y1")
        return v


class ShotSpec(BaseModel):
    shot_id: str
    start: float = Field(ge=0.0)
    end: float = Field(gt=0.0)
    layout: LayoutType = "TRACK"
    panes: dict[str, PaneSpec] = Field(default_factory=dict)
    caption_y: int = Field(default=1150, ge=288, le=1248)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ShotSpec":
        if self.end <= self.start:
            raise ValueError(f"Shot {self.shot_id} has invalid span [{self.start}, {self.end}]")
        return self


class CaptionWord(BaseModel):
    id: str
    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    emphasis: bool = False


class CaptionsConfig(BaseModel):
    preset: CaptionPreset = "hormozi_yellow"
    script: CaptionScript = "original"
    enabled: bool = True
    words: list[CaptionWord] = Field(default_factory=list)


class AudioConfig(BaseModel):
    target_lufs: float = Field(default=-14.0, ge=-30.0, le=-5.0)
    silence_trim_ms: int = Field(default=0, ge=0, le=3000)


class ViralityAxes(BaseModel):
    hook_strength: int = Field(default=80, ge=0, le=100)
    standalone_coherence: int = Field(default=80, ge=0, le=100)
    emotional_escalation: int = Field(default=80, ge=0, le=100)
    information_density_or_payoff: int = Field(default=80, ge=0, le=100)
    acoustic_energy: int = Field(default=75, ge=0, le=100)


class EngineMetadata(BaseModel):
    shot_detector: str = "pyscenedetect_adaptive"
    layout_router: str = "qwen/qwen3.8-flash"
    face_detector: str = "mediapipe"
    active_speaker_detector: str = "mar_audio_fusion"
    aligner: str = "whisper_verbose_json"
    encoder: str = "libx264"


class ThumbnailCandidate(BaseModel):
    index: int = Field(ge=1)
    path: str
    timestamp_sec: float = Field(ge=0.0)
    score: float = 0.0


class ThumbnailConfig(BaseModel):
    active_candidate_index: int = Field(default=1, ge=1)
    show_text_overlay: bool = True
    thumbnail_text: str = ""
    clean_path: str = ""
    rendered_path: str = ""
    candidates: list[ThumbnailCandidate] = Field(default_factory=list)


class ClipManifest(BaseModel):
    schema_version: str = "1.0"
    clip_id: str
    job_id: str
    language: str = "en"
    virality_score: int = Field(default=80, ge=0, le=100)
    yt_shorts_score: int = Field(default=80, ge=0, le=100)
    ig_reels_score: int = Field(default=80, ge=0, le=100)
    best_platform: BestPlatform = "both"
    virality_reason: str = ""
    virality_axes: ViralityAxes | None = None
    arc_type: ArcType = "insight"
    setup_summary: str = ""
    payoff_summary: str = ""
    boundary_adjustments: BoundaryAdjustments | None = None
    hook_title: str = ""
    hook_title_enabled: bool = False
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
    thumbnail: ThumbnailConfig = Field(default_factory=ThumbnailConfig)
    source_video: VideoDimensions
    output_video: VideoDimensions = Field(
        default_factory=lambda: VideoDimensions(width=1080, height=1920, fps=30.0)
    )
    segments: list[EDLSegment] = Field(default_factory=list)
    shots: list[ShotSpec] = Field(default_factory=list)
    captions: CaptionsConfig = Field(default_factory=CaptionsConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    metadata: EngineMetadata = Field(default_factory=EngineMetadata)

    @model_validator(mode="after")
    def validate_timeline_invariants(self) -> "ClipManifest":
        # 1. Segments must be strictly disjoint in source time (no repeating/restarting footage)
        if len(self.segments) > 1:
            ordered = sorted(self.segments, key=lambda s: (s.source_start, s.source_end))
            for i in range(1, len(ordered)):
                if ordered[i].source_start < ordered[i - 1].source_end - 0.02:
                    raise ValueError(
                        f"Overlapping EDL segments detected: {ordered[i - 1]} and {ordered[i]}"
                    )

        # Enforce strict 3-minute cumulative segment duration cap (<= 179.5s render ceiling, <= 180.0s hard cap)
        if self.segments:
            total_seg_dur = sum(s.source_end - s.source_start for s in self.segments)
            if total_seg_dur > HARD_MAX_CLIP_DURATION_SEC:
                raise ValueError(
                    f"Cumulative segment duration {total_seg_dur:.2f}s exceeds {HARD_MAX_CLIP_DURATION_SEC:.1f}s limit"
                )

        # 2. Shots must be strictly monotonically increasing, contiguous, and non-overlapping
        if len(self.shots) > 1:
            for i in range(1, len(self.shots)):
                prev = self.shots[i - 1]
                curr = self.shots[i]
                if curr.start < prev.end - 0.02:
                    raise ValueError(
                        f"Overlapping or non-monotonic shots: {prev.shot_id} ({prev.end}) -> {curr.shot_id} ({curr.start})"
                    )
                if abs(curr.start - prev.end) > 0.05:
                    raise ValueError(
                        f"Non-contiguous shots: {prev.shot_id} ends at {prev.end}, {curr.shot_id} starts at {curr.start}"
                    )
        if self.shots and max(s.end for s in self.shots) > SAFE_RENDER_CEILING_SEC + 0.5:
            raise ValueError(
                f"Shot timeline exceeds hard {HARD_MAX_CLIP_DURATION_SEC:.1f}s clip limit"
            )
        return self

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ClipManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)
