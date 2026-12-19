"""Windows-safe automatic raw-media & temp chunk cleanup (preserves deliverables & source_clip.mp4)."""

from __future__ import annotations

import logging
import shutil
import sqlite3
import time
from pathlib import Path

from backend.config import get_settings

logger = logging.getLogger(__name__)

CLEANABLE_STATUSES: set[str] = {"COMPLETED", "FAILED"}
RAW_SUBDIR_NAMES: set[str] = {"stt_chunks", "audio_chunks", "chunks"}
CLIP_TEMP_DIR_NAMES: set[str] = {"thumbs_raw"}
SOURCE_KEEP_FILES: set[str] = {"source_metadata.json", "heatmap.json"}
DELIVERABLE_EXACT_NAMES: set[str] = {
    "rendered.mp4",
    "clean_reframed.mp4",
    "depth_matte.mp4",
    "stacked_depth_proxy.mp4",
    "source_clip.mp4",
    "thumbnail_clean.jpg",
    "thumbnail_text.jpg",
    "manifest.json",
    "clip.ass",
}


def _safe_unlink(path: Path) -> tuple[bool, bool, int]:
    """Delete a file with Windows WinError 32 / PermissionError protection."""
    try:
        size = path.stat().st_size if path.exists() else 0
        path.unlink()
        return True, False, size
    except (PermissionError, OSError) as exc:
        logger.debug("Skipped locked or protected file %s: %s", path, exc)
        return False, True, 0


def _safe_rmdir(dir_path: Path) -> None:
    try:
        if dir_path.is_dir() and not any(dir_path.iterdir()):
            dir_path.rmdir()
    except (PermissionError, OSError):
        pass


def _collect_job_raw_targets(job_dir: Path) -> tuple[list[Path], list[Path]]:
    """Return (files_to_delete, dirs_to_prune) strictly excluding all deliverables & source_clip.mp4."""
    files: list[Path] = []
    dirs: list[Path] = []
    if not job_dir.is_dir():
        return files, dirs

    # 1. Direct raw files at job root (source_video.*, source_audio.*, audio_16k_mono.mp3, *.part, *.ytdl)
    for item in job_dir.iterdir():
        if item.is_file():
            name_low = item.name.lower()
            if (
                name_low.startswith("source_video.")
                or name_low.startswith("source_audio.")
                or name_low == "audio_16k_mono.mp3"
                or name_low.endswith(".part")
                or name_low.endswith(".ytdl")
            ):
                files.append(item)

    # 2. Raw downloaded source directory (keep metadata/heatmap JSONs)
    src_dir = job_dir / "source"
    if src_dir.is_dir():
        for item in src_dir.rglob("*"):
            if item.is_file() and item.name not in SOURCE_KEEP_FILES:
                files.append(item)
        dirs.append(src_dir)

    # 3. Temp STT audio chunk directories
    for dname in RAW_SUBDIR_NAMES:
        dpath = job_dir / dname
        if dpath.is_dir():
            for item in dpath.rglob("*"):
                if item.is_file():
                    files.append(item)
            dirs.append(dpath)

    # 4. Per-clip temporary buffers & unpicked raw frames ONLY (NEVER delete source_clip.mp4 / rendered.mp4 / thumbs / manifests / .ass)
    clips_dir = job_dir / "clips"
    if clips_dir.is_dir():
        for clip_sub in clips_dir.iterdir():
            if not clip_sub.is_dir():
                continue
            for tname in CLIP_TEMP_DIR_NAMES:
                tdir = clip_sub / tname
                if tdir.is_dir():
                    for item in tdir.rglob("*"):
                        if item.is_file():
                            files.append(item)
                    dirs.append(tdir)
            for item in clip_sub.iterdir():
                if not item.is_file():
                    continue
                low = item.name.lower()
                if (
                    low == "_buffered.mp4"
                    or low in ("matte_temp.mp4", "reframed_clip.mp4", "reframed_filter.txt", "depth_hero.ass", "foreground_captions.ass")
                    or low.startswith("_seg_")
                    or low == "_concat.txt"
                    or low.endswith(".part")
                    or low.endswith(".ytdl")
                ):
                    files.append(item)

    # Deduplicate preserving order
    unique_files = list(dict.fromkeys(files))
    unique_dirs = list(dict.fromkeys(dirs))
    return unique_files, unique_dirs


def cleanup_job_raw_media(job_dir: Path, job_status: str) -> dict[str, int]:
    """Delete heavy raw downloads & temp chunks for COMPLETED/FAILED jobs only; preserve deliverables."""
    status_norm = (job_status or "").strip().upper()
    if status_norm not in CLEANABLE_STATUSES:
        return {
            "deleted_files_count": 0,
            "skipped_locked_count": 0,
            "freed_bytes": 0,
        }

    files, dirs = _collect_job_raw_targets(job_dir)
    deleted_count = 0
    skipped_count = 0
    freed_bytes = 0

    for fpath in files:
        ok, skipped, size = _safe_unlink(fpath)
        if ok:
            deleted_count += 1
            freed_bytes += size
        elif skipped:
            skipped_count += 1

    # Prune empty temp subdirectories (deepest first)
    for dpath in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        if dpath.is_dir():
            for sub in sorted(dpath.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                if sub.is_dir():
                    _safe_rmdir(sub)
            _safe_rmdir(dpath)

    return {
        "deleted_files_count": deleted_count,
        "skipped_locked_count": skipped_count,
        "freed_bytes": freed_bytes,
    }


def _load_job_statuses_from_db(storage_root: Path) -> dict[str, str]:
    """Synchronously read job_id -> status from SQLite clipforge.db if present."""
    candidates = [storage_root / "clipforge.db"]
    try:
        db_url = get_settings().database_url
        if "sqlite" in db_url and "///" in db_url:
            db_path = Path(db_url.split("///", 1)[1])
            candidates.insert(0, db_path)
    except Exception:
        pass

    for db_path in candidates:
        if db_path.is_file():
            try:
                conn = sqlite3.connect(str(db_path))
                rows = conn.execute("SELECT id, status FROM jobs").fetchall()
                conn.close()
                return {str(r[0]): str(r[1]).upper() for r in rows}
            except Exception:
                continue
    return {}


def compute_storage_stats(storage_root: Path) -> dict[str, float | int]:
    """Compute free disk space (GB), reclaimable raw_cache_bytes, and rendered_outputs_bytes."""
    storage_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(storage_root).free
    free_disk_gb = round(free_bytes / (1024**3), 2)

    raw_cache_bytes = 0
    rendered_outputs_bytes = 0

    jobs_root = storage_root / "jobs" if (storage_root / "jobs").is_dir() else storage_root
    if jobs_root.is_dir():
        for job_dir in jobs_root.iterdir():
            if not job_dir.is_dir():
                continue
            raw_files, _ = _collect_job_raw_targets(job_dir)
            raw_set = {p.resolve() for p in raw_files}
            for f in raw_files:
                try:
                    raw_cache_bytes += f.stat().st_size
                except OSError:
                    pass
            clips_dir = job_dir / "clips"
            if clips_dir.is_dir():
                for item in clips_dir.rglob("*"):
                    if item.is_file() and item.resolve() not in raw_set:
                        try:
                            rendered_outputs_bytes += item.stat().st_size
                        except OSError:
                            pass

    uploads_dir = storage_root / "uploads"
    if uploads_dir.is_dir():
        for item in uploads_dir.iterdir():
            if item.is_file():
                try:
                    raw_cache_bytes += item.stat().st_size
                except OSError:
                    pass

    return {
        "free_disk_gb": free_disk_gb,
        "raw_cache_bytes": raw_cache_bytes,
        "rendered_outputs_bytes": rendered_outputs_bytes,
    }


def sweep_expired_raw_media(
    storage_root: Path,
    ttl_hours: int = 24,
    status_lookup: dict[str, str] | None = None,
    force_completed: bool = False,
) -> dict[str, int]:
    """Sweep completed/failed jobs older than ttl_hours (or all completed if force_completed=True)."""
    jobs_root = storage_root / "jobs" if (storage_root / "jobs").is_dir() else storage_root
    statuses = status_lookup if status_lookup is not None else _load_job_statuses_from_db(storage_root)
    now = time.time()
    cutoff_sec = max(0, int(ttl_hours)) * 3600

    total_deleted = 0
    total_skipped = 0
    total_freed = 0

    if jobs_root.is_dir():
        for job_dir in sorted(jobs_root.iterdir()):
            if not job_dir.is_dir():
                continue
            status = (statuses.get(job_dir.name) or "UNKNOWN").upper()
            if status not in CLEANABLE_STATUSES:
                continue

            raw_files, _ = _collect_job_raw_targets(job_dir)
            if not raw_files:
                continue

            if not force_completed and cutoff_sec > 0:
                try:
                    newest_mtime = max(f.stat().st_mtime for f in raw_files if f.exists())
                except (ValueError, OSError):
                    newest_mtime = job_dir.stat().st_mtime
                if (now - newest_mtime) < cutoff_sec:
                    continue

            res = cleanup_job_raw_media(job_dir, status)
            total_deleted += res["deleted_files_count"]
            total_skipped += res["skipped_locked_count"]
            total_freed += res["freed_bytes"]

    # Also clean completed/failed uploaded source files in storage_root/uploads
    uploads_dir = storage_root / "uploads"
    if uploads_dir.is_dir():
        for up_file in uploads_dir.iterdir():
            if not up_file.is_file():
                continue
            # Upload names are `<job_id>_<filename>` (e.g. `job_abcdef1234_video.mp4`)
            parts = up_file.name.split("_", 2)
            candidate_id = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else ""
            status = (statuses.get(candidate_id) or "UNKNOWN").upper()
            if status not in CLEANABLE_STATUSES:
                continue
            if not force_completed and cutoff_sec > 0:
                try:
                    if (now - up_file.stat().st_mtime) < cutoff_sec:
                        continue
                except OSError:
                    continue
            ok, skipped, size = _safe_unlink(up_file)
            if ok:
                total_deleted += 1
                total_freed += size
            elif skipped:
                total_skipped += 1

    remaining = int(compute_storage_stats(storage_root)["raw_cache_bytes"])
    return {
        "deleted_files_count": total_deleted,
        "skipped_locked_count": total_skipped,
        "freed_bytes": total_freed,
        "remaining_raw_bytes": remaining,
    }
