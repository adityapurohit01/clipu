"""Billing, credit balance/ledger, checkout sessions, and Dodo/Mock webhook endpoints."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from backend.auth.supabase_auth import get_current_user
from backend.billing.credits import get_tier_limits
from backend.billing.payments import (
    MOCK_WEBHOOK_SECRET,
    WebhookVerificationError,
    create_checkout_order,
    fulfill_credit_order,
    get_payment_provider,
)
from backend.billing.plans import CREDIT_PACKS, get_credit_pack
from backend.config import get_settings
from backend.database import get_db_session
from backend.models.saas import CreditTransactionRecord, UserRecord

billing_router = APIRouter(prefix="/api/billing", tags=["billing"])
auth_router = APIRouter(prefix="/api/auth", tags=["auth"])


class CheckoutRequest(BaseModel):
    pack_code: str = Field(min_length=2)
    return_url: str | None = None


class MockCompleteRequest(BaseModel):
    order_id: str = Field(min_length=2)
    external_payment_id: str | None = None


@billing_router.get("/packs")
@billing_router.get("/plans")
async def list_credit_packs() -> list[dict[str, Any]]:
    return [asdict(p) for p in CREDIT_PACKS.values()]


@billing_router.get("/balance")
async def get_billing_balance(
    current_user: UserRecord = Depends(get_current_user),
) -> dict[str, Any]:
    settings = get_settings()
    limits = get_tier_limits(current_user.plan_tier)
    return {
        "credit_balance": current_user.credit_balance,
        "plan_tier": current_user.plan_tier,
        "payment_provider": settings.payment_provider,
        "user": {
            "id": current_user.id,
            "email": current_user.email,
            "full_name": current_user.full_name,
            "plan_tier": current_user.plan_tier,
            "credit_balance": current_user.credit_balance,
        },
        "limits": {
            "max_minutes": limits.max_minutes,
            "max_active_jobs": limits.max_active_jobs,
            "watermark": limits.watermark,
            "retention_days": limits.retention_days,
        },
    }


@billing_router.get("/ledger")
async def get_billing_ledger(
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> list[dict[str, Any]]:
    txs = (
        await session.execute(
            select(CreditTransactionRecord)
            .where(CreditTransactionRecord.user_id == current_user.id)
            .order_by(CreditTransactionRecord.created_at.desc(), CreditTransactionRecord.id.desc())
            .limit(100)
        )
    ).scalars().all()
    return [
        {
            "id": t.id,
            "delta": t.delta,
            "reason": t.reason,
            "job_id": t.job_id,
            "external_payment_id": t.external_payment_id,
            "metadata": t.metadata_json,
            "created_at": t.created_at.isoformat() if t.created_at else None,
        }
        for t in txs
    ]


@auth_router.get("/me")
@billing_router.get("/me")
async def get_billing_me(
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> dict[str, Any]:
    settings = get_settings()
    limits = get_tier_limits(current_user.plan_tier)
    txs = (
        await session.execute(
            select(CreditTransactionRecord)
            .where(CreditTransactionRecord.user_id == current_user.id)
            .order_by(CreditTransactionRecord.created_at.desc(), CreditTransactionRecord.id.desc())
            .limit(100)
        )
    ).scalars().all()

    return {
        "user": {
            "id": current_user.id,
            "email": current_user.email,
            "full_name": current_user.full_name,
            "plan_tier": current_user.plan_tier,
            "credit_balance": current_user.credit_balance,
        },
        "limits": {
            "max_minutes": limits.max_minutes,
            "max_active_jobs": limits.max_active_jobs,
            "watermark": limits.watermark,
            "retention_days": limits.retention_days,
        },
        "payment_provider": settings.payment_provider,
        "transactions": [
            {
                "id": t.id,
                "delta": t.delta,
                "reason": t.reason,
                "job_id": t.job_id,
                "external_payment_id": t.external_payment_id,
                "metadata": t.metadata_json,
                "created_at": t.created_at.isoformat() if t.created_at else None,
            }
            for t in txs
        ],
    }


@billing_router.post("/checkout")
async def create_checkout(
    payload: CheckoutRequest,
    current_user: UserRecord = Depends(get_current_user),
) -> dict[str, Any]:
    settings = get_settings()
    try:
        get_credit_pack(payload.pack_code)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    order, checkout = await create_checkout_order(
        user=current_user,
        pack_code=payload.pack_code,
        return_url=payload.return_url,
        settings=settings,
    )
    return {
        "order_id": order.id,
        "provider": checkout.provider,
        "checkout_url": checkout.checkout_url,
        "provider_checkout_id": checkout.provider_checkout_id,
    }


@billing_router.post("/webhooks/dodo")
async def dodo_webhook(request: Request) -> dict[str, Any]:
    """Read raw body BEFORE JSON parsing, verify Standard Webhooks signature + 5m replay window."""
    raw_body = await request.body()
    settings = get_settings()
    provider = get_payment_provider(settings)
    headers = {k.lower(): v for k, v in request.headers.items()}
    try:
        event = provider.verify_and_parse_webhook(raw_body=raw_body, headers=headers)
    except WebhookVerificationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        return await fulfill_credit_order(event)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@billing_router.post("/mock/complete")
async def mock_complete_checkout(
    payload: MockCompleteRequest,
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> dict[str, Any]:
    """Dev-only helper simulating a signed Standard Webhooks `payment.succeeded` callback."""
    import json
    import time
    from backend.billing.payments import sign_standard_webhook
    from backend.models.saas import PaymentOrderRecord

    settings = get_settings()
    if settings.app_env == "production" or settings.payment_provider != "mock":
        raise HTTPException(status_code=404, detail="Mock checkout is disabled")

    order = await session.get(PaymentOrderRecord, payload.order_id)
    if not order or order.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Order not found")

    ext_pay_id = payload.external_payment_id or f"mock_pay_{order.id}"
    body_dict = {
        "type": "payment.succeeded",
        "data": {
            "payment_id": ext_pay_id,
            "total_amount": order.amount_minor,
            "currency": order.currency,
            "metadata": {
                "order_id": order.id,
                "user_id": order.user_id,
                "pack_code": order.pack_code,
            },
        },
    }
    raw_body = json.dumps(body_dict).encode("utf-8")
    ts = int(time.time())
    msg_id = f"msg_{order.id}"
    secret = settings.dodo_payments_webhook_key.strip() or MOCK_WEBHOOK_SECRET
    sig = sign_standard_webhook(msg_id, ts, raw_body, secret)

    provider = get_payment_provider(settings)
    event = provider.verify_and_parse_webhook(
        raw_body,
        {"webhook-id": msg_id, "webhook-timestamp": str(ts), "webhook-signature": sig},
    )
    return await fulfill_credit_order(event)
