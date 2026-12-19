"""Pro Custom .ttf/.otf Font Uploads (5 MB cap, SFNT magic-byte check) & Noto Emoji PNG endpoints."""

from __future__ import annotations

import json
import re
import struct
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth.supabase_auth import get_current_user
from backend.config import get_settings
from backend.database import get_db_session
from backend.models.saas import UserFontRecord, UserRecord
from backend.schemas import CustomFontResponse
from backend.storage.manager import get_storage_backend

fonts_router = APIRouter(prefix="/api", tags=["fonts-and-emojis"])

MAX_CUSTOM_FONT_BYTES = 5 * 1024 * 1024  # 5 MB hard cap
_SFNT_MAGIC = (b"\x00\x01\x00\x00", b"true", b"OTTO")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9 _-]+")
_SAFE_SHORTCODE_RE = re.compile(r"^[a-z0-9_]{1,40}$")


def sanitize_font_filename(filename: str) -> tuple[str, str]:
    """Sanitize uploaded font filename and enforce .ttf/.otf extension."""
    raw = Path(filename or "custom.ttf").name
    ext = Path(raw).suffix.lower().lstrip(".")
    if ext not in ("ttf", "otf"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only .ttf and .otf custom font files are supported.",
        )
    stem = _SAFE_NAME_RE.sub("", Path(raw).stem).strip() or "CustomFont"
    return f"{stem[:64]}.{ext}", ext


def extract_sfnt_family_name(data: bytes) -> str | None:
    """Parse SFNT `name` table (NameID 16 or 1) using pure Python struct so libass matches Fontname."""
    try:
        if len(data) < 12:
            return None
        num_tables = struct.unpack(">H", data[4:6])[0]
        name_offset = None
        name_len = 0
        for idx in range(min(num_tables, 64)):
            rec_off = 12 + idx * 16
            if rec_off + 16 > len(data):
                break
            tag = data[rec_off : rec_off + 4]
            if tag == b"name":
                name_offset, name_len = struct.unpack(">II", data[rec_off + 8 : rec_off + 16])
                break
        if name_offset is None or name_offset + 6 > len(data):
            return None
        count, str_off = struct.unpack(">HH", data[name_offset + 2 : name_offset + 6])
        storage_base = name_offset + str_off
        candidates: dict[int, str] = {}
        for idx in range(min(count, 128)):
            r_off = name_offset + 6 + idx * 12
            if r_off + 12 > len(data):
                break
            plat_id, _enc_id, _lang_id, name_id, length, offset = struct.unpack(
                ">HHHHHH", data[r_off : r_off + 12]
            )
            if name_id not in (1, 16) or length <= 0:
                continue
            s0 = storage_base + offset
            s1 = s0 + length
            if s1 > min(len(data), name_offset + name_len):
                continue
            raw_bytes = data[s0:s1]
            decoded = (
                raw_bytes.decode("utf-16-be", errors="ignore")
                if plat_id in (0, 3)
                else raw_bytes.decode("latin-1", errors="ignore")
            ).strip("\x00 ").strip()
            if decoded and name_id not in candidates:
                candidates[name_id] = decoded
        fam = candidates.get(16) or candidates.get(1)
        if fam:
            cleaned = _SAFE_NAME_RE.sub("", fam).strip()
            return cleaned[:80] or None
    except Exception:
        return None
    return None


def validate_font_magic_bytes(data: bytes) -> None:
    if len(data) < 12 or data[:4] not in _SFNT_MAGIC:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid font file header: expected TrueType (00010000/true) or OpenType (OTTO) magic bytes.",
        )


def _to_font_response(row: UserFontRecord) -> CustomFontResponse:
    return CustomFontResponse(
        id=row.id,
        user_id=row.user_id,
        font_name=row.font_name,
        original_filename=row.original_filename,
        ext=row.ext,
        file_size_bytes=row.file_size_bytes,
        file_url=f"/api/fonts/{row.id}/file",
        created_at=row.created_at,
    )


@fonts_router.get("/fonts", response_model=list[CustomFontResponse])
async def list_custom_fonts(
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> list[CustomFontResponse]:
    rows = (
        await session.execute(
            select(UserFontRecord)
            .where(UserFontRecord.user_id == current_user.id)
            .order_by(UserFontRecord.created_at.desc())
        )
    ).scalars().all()
    return [_to_font_response(r) for r in rows]


@fonts_router.post("/fonts", response_model=CustomFontResponse, status_code=201)
async def upload_custom_font(
    file: UploadFile = File(...),
    font_name: Optional[str] = Form(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> CustomFontResponse:
    tier = (current_user.plan_tier or "free").strip().lower()
    if tier != "pro":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "FONT_REQUIRES_PRO",
                "message": "Custom .ttf/.otf font uploads require a Pro pack.",
            },
        )

    safe_filename, ext = sanitize_font_filename(file.filename or "custom.ttf")
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(256 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_CUSTOM_FONT_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Custom font file exceeds the 5 MB maximum upload limit.",
            )
        chunks.append(chunk)
    data = b"".join(chunks)
    validate_font_magic_bytes(data)

    detected_name = extract_sfnt_family_name(data)
    requested_name = _SAFE_NAME_RE.sub("", (font_name or "").strip()).strip()
    resolved_font_name = (requested_name or detected_name or Path(safe_filename).stem)[:90]

    font_id = f"fnt_{uuid.uuid4().hex[:10]}"
    storage = get_storage_backend()
    object_key = storage.upload_font_bytes(current_user.id, font_id, ext, data)

    row = UserFontRecord(
        id=font_id,
        user_id=current_user.id,
        font_name=resolved_font_name,
        original_filename=safe_filename,
        ext=ext,
        object_key=object_key,
        file_size_bytes=len(data),
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return _to_font_response(row)


@fonts_router.get("/fonts/{font_id}/file")
async def download_custom_font_file(
    font_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> FileResponse:
    row = (
        await session.execute(
            select(UserFontRecord).where(
                UserFontRecord.id == font_id,
                UserFontRecord.user_id == current_user.id,
            )
        )
    ).scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Font not found")

    settings = get_settings()
    storage = get_storage_backend(settings)
    if storage.backend_name == "local":
        local_path = settings.storage_dir / row.object_key
        if not local_path.exists():
            raise HTTPException(status_code=404, detail="Font file missing")
        mt = "font/otf" if row.ext == "otf" else "font/ttf"
        return FileResponse(local_path, media_type=mt, filename=row.original_filename)

    tmp = Path(tempfile.gettempdir()) / f"{row.id}.{row.ext}"
    storage.download_to_path(row.object_key, tmp)
    mt = "font/otf" if row.ext == "otf" else "font/ttf"
    return FileResponse(tmp, media_type=mt, filename=row.original_filename)


@fonts_router.delete("/fonts/{font_id}")
async def delete_custom_font(
    font_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, str]:
    row = (
        await session.execute(
            select(UserFontRecord).where(
                UserFontRecord.id == font_id,
                UserFontRecord.user_id == current_user.id,
            )
        )
    ).scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Font not found")

    storage = get_storage_backend()
    storage.delete_object(row.object_key)
    await session.delete(row)
    await session.commit()
    return {"status": "deleted", "id": font_id}


@fonts_router.get("/emojis")
async def list_noto_emojis() -> list[dict[str, str]]:
    """Return available local Noto Color Emoji shortcodes and PNG URLs."""
    settings = get_settings()
    emojis_dir = settings.assets_emojis_dir
    if not emojis_dir.exists():
        return []
    manifest_file = emojis_dir / "manifest.json"
    if manifest_file.exists():
        try:
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            items = data.get("emojis") or {}
            return [
                {"shortcode": sc, "url": f"/api/emojis/{sc}.png"}
                for sc in sorted(items.keys())
                if (emojis_dir / f"{sc}.png").exists()
            ]
        except Exception:
            pass
    return [
        {"shortcode": p.stem, "url": f"/api/emojis/{p.stem}.png"}
        for p in sorted(emojis_dir.glob("*.png"))
    ]


@fonts_router.get("/emojis/{shortcode}.png")
async def serve_noto_emoji_png(shortcode: str) -> FileResponse:
    """Serve bundled 72x72 Noto Color Emoji PNG safely by sanitized shortcode."""
    clean = shortcode.strip().lower()
    if not _SAFE_SHORTCODE_RE.match(clean):
        raise HTTPException(status_code=404, detail="Emoji not found")
    path = get_settings().assets_emojis_dir / f"{clean}.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Emoji not found")
    return FileResponse(path, media_type="image/png")
