"""Tenant-isolated Brand Kits CRUD API (1 kit on Starter/Creator, unlimited on Pro)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth.supabase_auth import get_current_user
from backend.database import get_db_session
from backend.models.saas import BrandKitRecord, UserRecord
from backend.schemas import BrandKitCreateRequest, BrandKitResponse, BrandKitUpdateRequest

brand_kits_router = APIRouter(prefix="/api", tags=["brand-kits"])


def _to_response(row: BrandKitRecord) -> BrandKitResponse:
    return BrandKitResponse(
        id=row.id,
        user_id=row.user_id,
        name=row.name,
        overrides=dict(row.overrides_json or {}),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@brand_kits_router.get("/brand-kits", response_model=list[BrandKitResponse])
async def list_brand_kits(
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> list[BrandKitResponse]:
    rows = (
        await session.execute(
            select(BrandKitRecord)
            .where(BrandKitRecord.user_id == current_user.id)
            .order_by(BrandKitRecord.created_at.desc())
        )
    ).scalars().all()
    return [_to_response(r) for r in rows]


@brand_kits_router.post("/brand-kits", response_model=BrandKitResponse, status_code=201)
async def create_brand_kit(
    payload: BrandKitCreateRequest,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> BrandKitResponse:
    tier = (current_user.plan_tier or "free").strip().lower()
    if tier == "free":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "BRAND_KIT_REQUIRES_PAID",
                "message": "Saved Brand Kits require a Starter, Creator, or Pro pack.",
            },
        )
    if tier in ("starter", "creator"):
        existing_count = int(
            (
                await session.execute(
                    select(func.count(BrandKitRecord.id)).where(
                        BrandKitRecord.user_id == current_user.id
                    )
                )
            ).scalar_one()
            or 0
        )
        if existing_count >= 1:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "BRAND_KIT_LIMIT_REACHED",
                    "message": "Starter and Creator tiers allow 1 saved Brand Kit. Upgrade to Pro for unlimited Brand Kits.",
                },
            )

    row = BrandKitRecord(
        id=f"bk_{uuid.uuid4().hex[:10]}",
        user_id=current_user.id,
        name=payload.name.strip(),
        overrides_json=dict(payload.overrides or {}),
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return _to_response(row)


@brand_kits_router.patch("/brand-kits/{kit_id}", response_model=BrandKitResponse)
async def update_brand_kit(
    kit_id: str,
    payload: BrandKitUpdateRequest,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> BrandKitResponse:
    row = (
        await session.execute(
            select(BrandKitRecord).where(
                BrandKitRecord.id == kit_id,
                BrandKitRecord.user_id == current_user.id,
            )
        )
    ).scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Brand kit not found")
    if payload.name is not None:
        row.name = payload.name.strip()
    if payload.overrides is not None:
        row.overrides_json = dict(payload.overrides)
    await session.commit()
    await session.refresh(row)
    return _to_response(row)


@brand_kits_router.delete("/brand-kits/{kit_id}")
async def delete_brand_kit(
    kit_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, str]:
    row = (
        await session.execute(
            select(BrandKitRecord).where(
                BrandKitRecord.id == kit_id,
                BrandKitRecord.user_id == current_user.id,
            )
        )
    ).scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Brand kit not found")
    await session.delete(row)
    await session.commit()
    return {"status": "deleted", "id": kit_id}
