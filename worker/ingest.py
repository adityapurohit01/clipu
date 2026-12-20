"""Stage 1: Ingestion, media source adapters, YouTube heatmap extraction, ffprobe, and 16 kHz mono MP3."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from backend.utils.ytdlp_config import (
    YtDlpBotCheckError,
    build_ytdlp_opts,
    format_ytdlp_actionable_error,
    is_ytdlp_bot_or_runtime_error,
)

logger = logging.getLogger(__name__)

LONG_VOD_THRESHOLD_SEC = 5400.0  # 90 minutes

SPAM_OR_JUNK_TAGS: set[str] = {
    "subscribe",
    "like4like",
    "followme",
    "viral",
    "fyp",
    "trending",
    "foryou",
    "explorepage",
    "shorts",
    "reels",
    "youtubeshorts",
    "instareels",
    "foryoupage",
    "viralshorts",
    "trendingshorts",
    "explore",
    "like",
    "share",
    "comment",
    "follow",
}
_STALE_YEAR_RE = re.compile(r"^(?:19\d{2}|20[0-1]\d|202[0-5])$")
_ALLOWED_TAG_CHAR_RE = re.compile(r"[A-Za-z0-9\u0900-\u0963\u0966-\u097F]")
_RAW_HASHTAG_RE = re.compile(r"#([^\s#]+)")


def clean_hashtag_token(raw: str) -> str | None:
    """Normalize a raw hashtag/tag token with Unicode-safe Latin+Devanagari filtering."""
    if not raw:
        return None
    stripped = raw.strip().lstrip("#")
    chars = []
    for ch in stripped:
        if _ALLOWED_TAG_CHAR_RE.match(ch):
            chars.append(ch.lower() if ("A" <= ch <= "Z") else ch)
    token = "".join(chars)
    if len(token) < 2 or len(token) > 30 or token.isdigit():
        return None
    if token in SPAM_OR_JUNK_TAGS or _STALE_YEAR_RE.match(token):
        return None
    return f"#{token}"


def extract_description_hashtags(description: str | None) -> list[str]:
    """Extract, clean, and deduplicate Unicode hashtags from a video description."""
    if not description:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for match in _RAW_HASHTAG_RE.finditer(description):
        tag = clean_hashtag_token(match.group(1))
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    return cleaned


def clean_source_tags(raw_tags: Sequence[str] | None) -> list[str]:
    """Normalize, deduplicate, and filter raw yt-dlp video tags."""
    if not raw_tags:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in raw_tags:
        tag = clean_hashtag_token(str(raw))
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    return cleaned


def extract_source_metadata_from_info(info: dict[str, Any] | None) -> dict[str, Any]:
    """Extract channel, category, and cleaned description/video tags from yt-dlp info."""
    if not info:
        return {
            "source_title": "",
            "source_channel_name": "",
            "source_category": "",
            "scraped_description_hashtags": [],
            "scraped_video_tags": [],
        }
    categories = info.get("categories") or []
    category = str(categories[0]).strip() if categories else str(info.get("category") or "").strip()
    return {
        "source_title": str(info.get("title") or "").strip(),
        "source_channel_name": str(info.get("channel") or info.get("uploader") or "").strip(),
        "source_category": category,
        "scraped_description_hashtags": extract_description_hashtags(info.get("description")),
        "scraped_video_tags": clean_source_tags(info.get("tags") or []),
    }


@dataclass(frozen=True)
class MediaMetadata:
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool
    video_codec: str = "unknown"
    audio_codec: str | None = None
    heatmap_peaks: list[int] = field(default_factory=list)
    source_title: str = ""
    source_channel_name: str = ""
    source_category: str = ""
    scraped_description_hashtags: list[str] = field(default_factory=list)
    scraped_video_tags: list[str] = field(default_factory=list)
    source_slice_offset_sec: float = 0.0


class IngestionError(RuntimeError):
    """Raised when media ingestion or probing fails."""


def extract_heatmap_peaks(
    heatmap: list[dict[str, Any]] | None,
    min_value: float = 0.72,
    min_spacing_sec: int = 12,
) -> list[int]:
    """Extract notable YouTube Most Replayed peak seconds from yt-dlp heatmap metadata."""
    if not heatmap:
        return []
    candidates: list[tuple[float, int]] = []
    for entry in heatmap:
        try:
            val = float(entry.get("value", 0.0))
            s_t = float(entry.get("start_time", 0.0))
            e_t = float(entry.get("end_time", s_t))
        except (TypeError, ValueError):
            continue
        if val >= min_value:
            mid = int(round((s_t + e_t) / 2.0))
            candidates.append((val, max(0, mid)))

    # Keep highest-scoring peaks spaced at least min_spacing_sec apart
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[int] = []
    for _val, sec in candidates:
        if all(abs(sec - prev) >= min_spacing_sec for prev in selected):
            selected.append(sec)
    return sorted(selected)


def build_peak_windows(
    heatmap: list[dict[str, Any]] | None,
    total_duration: float,
    padding_sec: float = 60.0,
    max_total_sec: float = 1680.0,  # ~28 minutes (within 25-30 min cap)
) -> list[tuple[float, float]]:
    """Select top heatmap replay windows (±60s, merged) capped at ~25-30 minutes for long VODs."""
    dur = max(1.0, float(total_duration))
    ranked: list[tuple[float, float, float]] = []

    if heatmap:
        for entry in heatmap:
            try:
                val = float(entry.get("value", 0.0))
                s_t = max(0.0, float(entry.get("start_time", 0.0)) - padding_sec)
                e_t = min(dur, float(entry.get("end_time", s_t + padding_sec)) + padding_sec)
                if e_t > s_t + 5.0:
                    ranked.append((val, s_t, e_t))
            except (TypeError, ValueError):
                continue

    if not ranked:
        # Fallback if VOD has no heatmap: sample 6 evenly spaced 4-minute blocks (~24 min)
        step = dur / 6.0
        for i in range(6):
            mid = (i + 0.5) * step
            ranked.append((1.0, max(0.0, mid - 120.0), min(dur, mid + 120.0)))

    ranked.sort(key=lambda item: item[0], reverse=True)

    selected: list[tuple[float, float]] = []
    for _val, s_t, e_t in ranked:
        trial = sorted([*selected, (s_t, e_t)], key=lambda w: w[0])
        merged: list[tuple[float, float]] = []
        for ws, we in trial:
            if not merged or ws > merged[-1][1] + 1.0:
                merged.append((round(ws, 2), round(we, 2)))
            else:
                merged[-1] = (merged[-1][0], round(max(merged[-1][1], we), 2))
        total_merged = sum(we - ws for ws, we in merged)
        if total_merged > max_total_sec and selected:
            continue
        selected = merged
        if total_merged >= max_total_sec * 0.90:
            break

    return selected


def pre_slice_peak_windows(
    video_path: Path,
    windows: list[tuple[float, float]],
    output_path: Path,
) -> Path:
    """Pre-slice and concatenate top peak windows from a >90 min VOD before STT."""
    if not windows:
        return video_path

    work_dir = output_path.parent
    seg_files: list[Path] = []
    for idx, (ws, we) in enumerate(windows):
        seg_dur = max(1.0, we - ws)
        seg_path = work_dir / f"_vod_peak_{idx:02d}.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{ws:.3f}",
            "-t",
            f"{seg_dur:.3f}",
            "-i",
            str(video_path),
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            str(seg_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not seg_path.exists():
            raise IngestionError(f"Failed pre-slicing long VOD window {idx}: {proc.stderr.strip()}")
        seg_files.append(seg_path)

    if len(seg_files) == 1:
        seg_files[0].replace(output_path)
        return output_path


def terminate_subprocess_safely(proc: subprocess.Popen[Any] | None) -> None:
    """Terminate and reap a child subprocess cleanly on cancellation or upstream errors."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except Exception:
                proc.kill()
                proc.wait(timeout=4)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def acquire_url_audio_first(
    source_url: str,
    job_dir: Path,
    concurrent_fragments: int = 8,
) -> tuple[Path, Path, dict[str, Any], list[dict[str, Any]], float]:
    """Phase 1a for remote URLs: download lightweight bestaudio + metadata/heatmap, then encode 16 kHz mono MP3."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise IngestionError("yt-dlp is not installed") from exc

    source_dir = job_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    audio_tmpl = str(source_dir / "%(id)s_audio.%(ext)s")
    ydl_opts = build_ytdlp_opts(
        base_opts={
            "outtmpl": audio_tmpl,
            "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
            "concurrent_fragment_downloads": max(1, int(concurrent_fragments)),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
        }
    )
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(source_url, download=True)
            if info is None:
                raise IngestionError(f"yt-dlp returned empty metadata for URL: {source_url}")
            raw_heatmap = info.get("heatmap")
            heatmap = raw_heatmap if isinstance(raw_heatmap, list) and raw_heatmap else []
            if heatmap:
                (source_dir / "heatmap.json").write_text(json.dumps(heatmap), encoding="utf-8")
            src_meta = extract_source_metadata_from_info(info)
            (source_dir / "source_metadata.json").write_text(
                json.dumps(src_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            dur = float(info.get("duration") or 0.0)
            audio_file = Path(ydl.prepare_filename(info))
            if not audio_file.exists():
                cand = sorted(source_dir.glob("*_audio.*"), key=lambda p: p.stat().st_mtime, reverse=True)
                if not cand:
                    raise IngestionError(f"Audio-first download file missing in {source_dir}")
                audio_file = cand[0]
    except IngestionError:
        raise
    except Exception as exc:
        err_str = str(exc)
        if is_ytdlp_bot_or_runtime_error(err_str):
            raise YtDlpBotCheckError(format_ytdlp_actionable_error(err_str)) from exc
        raise IngestionError(f"Audio-first URL ingestion failed: {err_str}") from exc

    audio_mp3 = extract_mono_audio(
        audio_file,
        job_dir / "audio_16k_mono.mp3",
        duration_hint=dur or None,
        has_audio=True,
    )
    if dur <= 0.0:
        try:
            p = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "quiet",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(audio_mp3),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if p.returncode == 0 and p.stdout.strip():
                dur = max(0.0, float(p.stdout.strip()))
        except Exception:
            pass
    return audio_file, audio_mp3, src_meta, heatmap, dur


def spawn_parallel_video_download(
    source_url: str,
    source_dir: Path,
    concurrent_fragments: int = 8,
    proxy_url: str = "",
    cookies_path: str = "",
) -> subprocess.Popen[bytes]:
    """Launch full <=1080p yt-dlp -N N download as a cancellable background subprocess."""
    source_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(source_dir / "%(id)s_full.%(ext)s")
    fmt = (
        "bestvideo[ext=mp4][vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/"
        "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/"
        "best[ext=mp4][height<=1080]/best[height<=1080]/best"
    )
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-N",
        str(max(1, int(concurrent_fragments))),
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "-o",
        out_tmpl,
    ]
    if proxy_url:
        cmd.extend(["--proxy", proxy_url])
    if cookies_path:
        cmd.extend(["--cookies", cookies_path])
    cmd.append(source_url)
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def resolve_parallel_video_download(
    proc: subprocess.Popen[bytes],
    source_dir: Path,
    timeout_sec: float = 1800.0,
) -> Path:
    """Wait for background yt-dlp -N N video subprocess and return the downloaded MP4 path."""
    try:
        _, stderr_bytes = proc.communicate(timeout=timeout_sec)
    except Exception:
        terminate_subprocess_safely(proc)
        raise

    if proc.returncode != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip() if stderr_bytes else "unknown error"
        if is_ytdlp_bot_or_runtime_error(err_msg):
            raise YtDlpBotCheckError(format_ytdlp_actionable_error(err_msg))
        raise IngestionError(f"Parallel yt-dlp video download failed: {err_msg}")

    candidates = sorted(
        [p for p in source_dir.glob("*_full.*") if p.is_file() and "_audio." not in p.name],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        candidates = sorted(
            [p for p in source_dir.glob("*.mp4") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if not candidates:
        raise IngestionError(f"Parallel downloaded video missing in {source_dir}")
    mp4_cand = candidates[0].with_suffix(".mp4")
    return mp4_cand if mp4_cand.exists() else candidates[0]

    concat_txt = work_dir / "_vod_concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.name}'" for p in seg_files), encoding="utf-8")
    concat_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_txt),
        "-c",
        "copy",
        str(output_path),
    ]
    proc = subprocess.run(concat_cmd, capture_output=True, text=True, timeout=180)
    for sf in seg_files:
        sf.unlink(missing_ok=True)
    concat_txt.unlink(missing_ok=True)
    if proc.returncode != 0 or not output_path.exists():
        raise IngestionError(f"Failed concatenating long VOD peak windows: {proc.stderr.strip()}")
    return output_path


def terminate_subprocess_safely(proc: subprocess.Popen[Any] | None) -> None:
    """Terminate and reap a child subprocess cleanly on cancellation or upstream errors."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except Exception:
                proc.kill()
                proc.wait(timeout=4)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def acquire_url_audio_first(
    source_url: str,
    job_dir: Path,
    concurrent_fragments: int = 8,
) -> tuple[Path, Path, dict[str, Any], list[dict[str, Any]], float]:
    """Phase 1a for remote URLs: download lightweight bestaudio + metadata/heatmap, then encode 16 kHz mono MP3."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise IngestionError("yt-dlp is not installed") from exc

    source_dir = job_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    audio_tmpl = str(source_dir / "%(id)s_audio.%(ext)s")
    ydl_opts = build_ytdlp_opts(
        base_opts={
            "outtmpl": audio_tmpl,
            "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
            "concurrent_fragment_downloads": max(1, int(concurrent_fragments)),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
        }
    )
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(source_url, download=True)
            if info is None:
                raise IngestionError(f"yt-dlp returned empty metadata for URL: {source_url}")
            raw_heatmap = info.get("heatmap")
            heatmap = raw_heatmap if isinstance(raw_heatmap, list) and raw_heatmap else []
            if heatmap:
                (source_dir / "heatmap.json").write_text(json.dumps(heatmap), encoding="utf-8")
            src_meta = extract_source_metadata_from_info(info)
            (source_dir / "source_metadata.json").write_text(
                json.dumps(src_meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            dur = float(info.get("duration") or 0.0)
            audio_file = Path(ydl.prepare_filename(info))
            if not audio_file.exists():
                cand = sorted(source_dir.glob("*_audio.*"), key=lambda p: p.stat().st_mtime, reverse=True)
                if not cand:
                    raise IngestionError(f"Audio-first download file missing in {source_dir}")
                audio_file = cand[0]
    except IngestionError:
        raise
    except Exception as exc:
        err_str = str(exc)
        if is_ytdlp_bot_or_runtime_error(err_str):
            raise YtDlpBotCheckError(format_ytdlp_actionable_error(err_str)) from exc
        raise IngestionError(f"Audio-first URL ingestion failed: {err_str}") from exc

    audio_mp3 = extract_mono_audio(
        audio_file,
        job_dir / "audio_16k_mono.mp3",
        duration_hint=dur or None,
        has_audio=True,
    )
    if dur <= 0.0:
        try:
            p = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "quiet",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(audio_mp3),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if p.returncode == 0 and p.stdout.strip():
                dur = max(0.0, float(p.stdout.strip()))
        except Exception:
            pass
    return audio_file, audio_mp3, src_meta, heatmap, dur


def spawn_parallel_video_download(
    source_url: str,
    source_dir: Path,
    concurrent_fragments: int = 8,
    proxy_url: str = "",
    cookies_path: str = "",
) -> subprocess.Popen[bytes]:
    """Launch full <=1080p yt-dlp -N N download as a cancellable background subprocess."""
    source_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(source_dir / "%(id)s_full.%(ext)s")
    fmt = (
        "bestvideo[ext=mp4][vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/"
        "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/"
        "best[ext=mp4][height<=1080]/best[height<=1080]/best"
    )
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-N",
        str(max(1, int(concurrent_fragments))),
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-f",
        fmt,
        "--merge-output-format",
        "mp4",
        "-o",
        out_tmpl,
    ]
    if proxy_url:
        cmd.extend(["--proxy", proxy_url])
    if cookies_path:
        cmd.extend(["--cookies", cookies_path])
    cmd.append(source_url)
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def resolve_parallel_video_download(
    proc: subprocess.Popen[bytes],
    source_dir: Path,
    timeout_sec: float = 1800.0,
) -> Path:
    """Wait for background yt-dlp -N N video subprocess and return the downloaded MP4 path."""
    try:
        _, stderr_bytes = proc.communicate(timeout=timeout_sec)
    except Exception:
        terminate_subprocess_safely(proc)
        raise

    if proc.returncode != 0:
        err_msg = stderr_bytes.decode("utf-8", errors="replace").strip() if stderr_bytes else "unknown error"
        if is_ytdlp_bot_or_runtime_error(err_msg):
            raise YtDlpBotCheckError(format_ytdlp_actionable_error(err_msg))
        raise IngestionError(f"Parallel yt-dlp video download failed: {err_msg}")

    candidates = sorted(
        [p for p in source_dir.glob("*_full.*") if p.is_file() and "_audio." not in p.name],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        candidates = sorted(
            [p for p in source_dir.glob("*.mp4") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if not candidates:
        raise IngestionError(f"Parallel downloaded video missing in {source_dir}")
    mp4_cand = candidates[0].with_suffix(".mp4")
    return mp4_cand if mp4_cand.exists() else candidates[0]


class MediaSourceAdapter(ABC):
    """Interface for acquiring source media (local upload, yt-dlp, or managed API)."""

    last_heatmap: list[dict[str, Any]] = []
    last_source_metadata: dict[str, Any] = {}

    @abstractmethod
    def acquire(self, source: str, dest_dir: Path) -> Path:
        """Acquire media into dest_dir and return the local file path."""


class LocalFileAdapter(MediaSourceAdapter):
    """Acquires an already-uploaded local file (leaves scraped tags empty)."""

    def __init__(self) -> None:
        self.last_heatmap = []
        self.last_source_metadata = extract_source_metadata_from_info(None)

    def acquire(self, source: str, dest_dir: Path) -> Path:
        src = Path(source)
        if not src.exists():
            raise IngestionError(f"Source video file not found: {source}")
        dest_dir.mkdir(parents=True, exist_ok=True)
        heatmap_file = src.parent / "heatmap.json"
        if heatmap_file.exists():
            try:
                self.last_heatmap = json.loads(heatmap_file.read_text(encoding="utf-8"))
            except Exception:
                self.last_heatmap = []
        if src.parent.resolve() == dest_dir.resolve():
            return src
        target = dest_dir / src.name
        if target.resolve() != src.resolve():
            shutil.copy2(src, target)
        return target


class R2MediaAdapter(MediaSourceAdapter):
    """Acquire an uploaded video from private R2 object storage onto local job workspace."""

    def __init__(self) -> None:
        self.last_heatmap = []
        self.last_source_metadata = extract_source_metadata_from_info(None)

    def acquire(self, source: str, dest_dir: Path) -> Path:
        from backend.storage.manager import get_storage_backend

        dest_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(source).suffix or ".mp4"
        target = dest_dir / f"source{suffix}"
        storage = get_storage_backend()
        return storage.download_to_path(source, target)


class YtDlpMediaAdapter(MediaSourceAdapter):
    """Best-effort public URL ingestion via yt-dlp (including YouTube heatmap & tag scraping)."""

    def __init__(self) -> None:
        self.last_heatmap = []
        self.last_source_metadata = extract_source_metadata_from_info(None)

    def acquire(self, source: str, dest_dir: Path) -> Path:
        try:
            import yt_dlp
        except ImportError as exc:
            raise IngestionError("yt-dlp is not installed") from exc

        dest_dir.mkdir(parents=True, exist_ok=True)
        out_template = str(dest_dir / "%(id)s.%(ext)s")
        ydl_opts = build_ytdlp_opts(
            base_opts={
                "outtmpl": out_template,
                "format": (
                    "bestvideo[ext=mp4][vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/"
                    "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/"
                    "best[ext=mp4][height<=1080]/best[height<=1080]/best"
                ),
                "merge_output_format": "mp4",
                "concurrent_fragment_downloads": 8,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
            }
        )
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(source, download=True)
                if info is None:
                    raise IngestionError(f"yt-dlp returned empty metadata for URL: {source}")

                heatmap = info.get("heatmap")
                if isinstance(heatmap, list) and heatmap:
                    self.last_heatmap = heatmap
                    (dest_dir / "heatmap.json").write_text(
                        json.dumps(heatmap), encoding="utf-8"
                    )
                else:
                    self.last_heatmap = []

                self.last_source_metadata = extract_source_metadata_from_info(info)
                (dest_dir / "source_metadata.json").write_text(
                    json.dumps(self.last_source_metadata, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                filename = Path(ydl.prepare_filename(info))
                mp4_candidate = filename.with_suffix(".mp4")
                if mp4_candidate.exists():
                    return mp4_candidate
                if filename.exists():
                    return filename
                files = sorted(dest_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
                if files:
                    return files[0]
                raise IngestionError(f"Downloaded file missing in {dest_dir}")
        except IngestionError:
            raise
        except Exception as exc:
            err_str = str(exc)
            if is_ytdlp_bot_or_runtime_error(err_str):
                raise YtDlpBotCheckError(format_ytdlp_actionable_error(err_str)) from exc
            raise IngestionError(
                f"Failed to download URL via yt-dlp (site may block scraping or require auth): {err_str}"
            ) from exc


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            if den > 0 and num > 0:
                return round(num / den, 4)
        except ValueError:
            return 30.0
    try:
        val = float(rate_str)
        return val if val > 0 else 30.0
    except ValueError:
        return 30.0


def probe_media_url(video_url: str) -> MediaMetadata:
    """Inspect remote/presigned media URL header via ffprobe without downloading full file into RAM."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        video_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise IngestionError(f"ffprobe failed on remote media URL: {proc.stderr.strip()}")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise IngestionError("Invalid ffprobe JSON output for remote media") from exc

    streams = payload.get("streams", [])
    fmt = payload.get("format", {})
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise IngestionError("No video stream found in uploaded media")
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    duration_raw = video_stream.get("duration") or fmt.get("duration") or "0"
    try:
        duration = max(0.0, float(duration_raw))
    except ValueError:
        duration = 0.0
    if duration <= 0.0:
        raise IngestionError("Could not determine video duration from uploaded media")
    return MediaMetadata(
        width=max(1, width),
        height=max(1, height),
        fps=fps,
        duration=duration,
        has_audio=audio_stream is not None,
        video_codec=str(video_stream.get("codec_name", "unknown")),
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream else None,
    )


def probe_media(
    video_path: Path,
    heatmap_peaks: list[int] | None = None,
    source_metadata: dict[str, Any] | None = None,
) -> MediaMetadata:
    """Inspect source video metadata using ffprobe."""
    if not video_path.exists():
        raise IngestionError(f"Cannot probe missing file: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise IngestionError(f"ffprobe failed on {video_path}: {proc.stderr.strip()}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise IngestionError(f"Invalid ffprobe JSON output for {video_path}") from exc

    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise IngestionError(f"No video stream found in {video_path}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    if width <= 0 or height <= 0:
        raise IngestionError(f"Invalid video dimensions ({width}x{height}) in {video_path}")

    fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    duration_raw = video_stream.get("duration") or fmt.get("duration") or "0"
    try:
        duration = max(0.0, float(duration_raw))
    except ValueError:
        duration = 0.0

    src_meta = source_metadata or {}
    return MediaMetadata(
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        has_audio=audio_stream is not None,
        video_codec=str(video_stream.get("codec_name", "unknown")),
        audio_codec=str(audio_stream.get("codec_name")) if audio_stream else None,
        heatmap_peaks=list(heatmap_peaks or []),
        source_title=str(src_meta.get("source_title", "")),
        source_channel_name=str(src_meta.get("source_channel_name", "")),
        source_category=str(src_meta.get("source_category", "")),
        scraped_description_hashtags=list(src_meta.get("scraped_description_hashtags") or []),
        scraped_video_tags=list(src_meta.get("scraped_video_tags") or []),
    )


def extract_mono_audio(
    video_path: Path,
    output_mp3: Path,
    duration_hint: float | None = None,
    has_audio: bool = True,
) -> Path:
    """Extract lightweight 16 kHz mono MP3 (64 kbps) for STT and acoustic energy."""
    output_mp3.parent.mkdir(parents=True, exist_ok=True)

    if has_audio:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            "-f",
            "mp3",
            str(output_mp3),
        ]
    else:
        dur = max(1.0, float(duration_hint or 10.0))
        logger.warning("Source %s has no audio stream; generating silent 16kHz MP3", video_path)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=16000:cl=mono:d={dur:.3f}",
            "-b:a",
            "64k",
            "-f",
            "mp3",
            str(output_mp3),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not output_mp3.exists():
        raise IngestionError(f"Failed extracting mono 16kHz MP3: {proc.stderr.strip()}")
    return output_mp3


def ingest_media(
    source_type: str,
    source_value: str,
    job_dir: Path,
    adapter: MediaSourceAdapter | None = None,
) -> tuple[Path, MediaMetadata, Path]:
    """Run Stage 1 ingestion: acquire video, guard >90m VODs via heatmap windows, extract 16 kHz mono MP3."""
    source_dir = job_dir / "source"
    if adapter is None:
        if source_type == "url":
            adapter = YtDlpMediaAdapter()
        elif source_type == "r2":
            adapter = R2MediaAdapter()
        else:
            adapter = LocalFileAdapter()

    video_path = adapter.acquire(source_value, source_dir)
    raw_heatmap = getattr(adapter, "last_heatmap", None)
    raw_src_meta = getattr(adapter, "last_source_metadata", None)
    heatmap_peaks = extract_heatmap_peaks(raw_heatmap)
    meta = probe_media(video_path, heatmap_peaks=heatmap_peaks, source_metadata=raw_src_meta)

    # Long Gaming Stream / >90 min VOD Guard: pre-slice top ~25-30 min of heatmap peaks before STT
    if meta.duration > LONG_VOD_THRESHOLD_SEC:
        logger.info(
            "Long VOD detected (%.1fs > %.1fs); pre-slicing top heatmap windows before STT",
            meta.duration,
            LONG_VOD_THRESHOLD_SEC,
        )
        windows = build_peak_windows(raw_heatmap, meta.duration, padding_sec=60.0, max_total_sec=1680.0)
        trimmed_path = source_dir / "peaks_trimmed.mp4"
        video_path = pre_slice_peak_windows(video_path, windows, trimmed_path)
        meta = probe_media(video_path, heatmap_peaks=[], source_metadata=raw_src_meta)
        if windows:
            meta = replace(meta, source_slice_offset_sec=float(windows[0][0]))

    audio_mp3 = extract_mono_audio(
        video_path=video_path,
        output_mp3=job_dir / "audio_16k_mono.mp3",
        duration_hint=meta.duration,
        has_audio=meta.has_audio,
    )
    return video_path, meta, audio_mp3
