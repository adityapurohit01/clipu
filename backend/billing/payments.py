"""Pluggable PaymentProvider interface (Dodo Payments primary + local Mock provider)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from backend.billing.plans import get_credit_pack, upgrade_tier_if_higher
from backend.config import Settings, get_settings, validate_runtime_security
from backend.database import get_session_factory
from backend.models.base import utcnow
from backend.models.saas import CreditTransactionRecord, PaymentOrderRecord, UserRecord

logger = logging.getLogger(__name__)


class WebhookVerificationError(ValueError):
    """Raised when webhook signature or timestamp validation fails (HTTP 400)."""


@dataclass(frozen=True)
class CheckoutResult:
    order_id: str
    provider: str
    checkout_url: str
    provider_checkout_id: str


@dataclass(frozen=True)
class WebhookEvent:
    event_type: str
    external_payment_id: str
    order_id: str | None
    user_id: str | None
    pack_code: str | None
    amount_minor: int | None
    currency: str | None
    raw_payload: dict[str, Any]


def _decode_webhook_secret(secret: str) -> bytes:
    cleaned = (secret or "").strip()
    if cleaned.startswith("whsec_"):
        cleaned = cleaned[len("whsec_") :]
    try:
        return base64.b64decode(cleaned, validate=True)
    except Exception:
        return cleaned.encode("utf-8")


def sign_standard_webhook(
    msg_id: str,
    timestamp: int,
    raw_body: bytes,
    secret: str,
) -> str:
    """Produce a Standard Webhooks `v1,<base64>` header value."""
    key = _decode_webhook_secret(secret)
    signed_content = f"{msg_id}.{timestamp}.{raw_body.decode('utf-8')}".encode("utf-8")
    sig_b64 = base64.b64encode(hmac.new(key, signed_content, hashlib.sha256).digest()).decode("ascii")
    return f"v1,{sig_b64}"


def verify_standard_webhook_signature(
    raw_body: bytes,
    headers: dict[str, str],
    secret: str,
    max_age_sec: int = 300,
    now_ts: int | None = None,
) -> None:
    """Verify Standard Webhooks (`webhook-id`, `webhook-timestamp`, `webhook-signature`) + 5-min replay guard."""
    if not (secret or "").strip():
        raise WebhookVerificationError("Webhook verification secret is not configured.")

    norm_headers = {k.lower(): v for k, v in headers.items()}
    msg_id = norm_headers.get("webhook-id", "").strip()
    ts_raw = norm_headers.get("webhook-timestamp", "").strip()
    sig_header = norm_headers.get("webhook-signature", "").strip()
    if not msg_id or not ts_raw or not sig_header:
        raise WebhookVerificationError("Missing required Standard Webhooks headers.")

    try:
        ts_int = int(ts_raw)
    except ValueError as exc:
        raise WebhookVerificationError("Invalid webhook-timestamp header.") from exc

    now = int(time.time()) if now_ts is None else int(now_ts)
    if abs(now - ts_int) > max_age_sec:
        raise WebhookVerificationError("Webhook timestamp is outside the 5-minute replay tolerance window.")

    key = _decode_webhook_secret(secret)
    signed_content = f"{msg_id}.{ts_int}.{raw_body.decode('utf-8')}".encode("utf-8")
    expected_b64 = base64.b64encode(hmac.new(key, signed_content, hashlib.sha256).digest()).decode("ascii")

    matched = False
    for token in sig_header.split():
        if "," not in token:
            continue
        ver, provided_b64 = token.split(",", 1)
        if ver == "v1" and hmac.compare_digest(provided_b64.strip(), expected_b64):
            matched = True
            break

    if not matched:
        raise WebhookVerificationError("Invalid webhook signature.")


class PaymentProvider(ABC):
    provider_name: str

    @abstractmethod
    async def create_checkout_session(
        self,
        user: UserRecord,
        pack_code: str,
        order_id: str,
        return_url: str,
    ) -> CheckoutResult: ...

    @abstractmethod
    def verify_and_parse_webhook(
        self,
        raw_body: bytes,
        headers: dict[str, str],
    ) -> WebhookEvent: ...


class DodoPaymentProvider(PaymentProvider):
    provider_name = "dodo"

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.settings = settings
        self.transport = transport

    async def create_checkout_session(
        self,
        user: UserRecord,
        pack_code: str,
        order_id: str,
        return_url: str,
    ) -> CheckoutResult:
        pack = get_credit_pack(pack_code)
        try:
            product_map = json.loads(self.settings.dodo_product_map or "{}")
        except json.JSONDecodeError:
            product_map = {}
        product_id = str(product_map.get(pack.code) or "").strip()
        if not product_id:
            raise RuntimeError(f"DODO_PRODUCT_MAP missing product ID for pack '{pack.code}'")
        if not self.settings.dodo_payments_api_key.strip():
            raise RuntimeError("DODO_PAYMENTS_API_KEY is missing")

        base_api = (
            "https://live.dodopayments.com"
            if self.settings.dodo_environment == "live_mode"
            else "https://test.dodopayments.com"
        )
        payload = {
            "product_cart": [{"product_id": product_id, "quantity": 1}],
            "customer": {"email": user.email, "name": user.full_name or user.email},
            "return_url": return_url,
            "metadata": {
                "user_id": user.id,
                "pack_code": pack.code,
                "order_id": order_id,
            },
        }
        headers = {
            "Authorization": f"Bearer {self.settings.dodo_payments_api_key}",
            "Content-Type": "application/json",
        }
        client_kwargs: dict[str, Any] = {}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.post(
                f"{base_api}/checkouts",
                headers=headers,
                json=payload,
                timeout=20.0,
            )
            resp.raise_for_status()
            data = resp.json()

        return CheckoutResult(
            order_id=order_id,
            provider="dodo",
            checkout_url=str(data.get("checkout_url") or ""),
            provider_checkout_id=str(data.get("session_id") or data.get("checkout_id") or ""),
        )

    def verify_and_parse_webhook(
        self,
        raw_body: bytes,
        headers: dict[str, str],
    ) -> WebhookEvent:
        verify_standard_webhook_signature(
            raw_body=raw_body,
            headers=headers,
            secret=self.settings.dodo_payments_webhook_key,
        )
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise WebhookVerificationError("Invalid webhook JSON body.") from exc

        event_type = str(payload.get("type") or payload.get("event_type") or "")
        data = payload.get("data") or payload
        meta = data.get("metadata") or payload.get("metadata") or {}
        ext_id = str(
            data.get("payment_id")
            or data.get("id")
            or payload.get("id")
            or headers.get("webhook-id")
            or ""
        ).strip()
        amt_raw = data.get("total_amount") or data.get("amount") or data.get("amount_minor")
        amount_minor = int(amt_raw) if amt_raw is not None else None
        currency = str(data.get("currency") or "").upper() or None

        return WebhookEvent(
            event_type=event_type,
            external_payment_id=ext_id,
            order_id=str(meta.get("order_id") or "") or None,
            user_id=str(meta.get("user_id") or "") or None,
            pack_code=str(meta.get("pack_code") or "") or None,
            amount_minor=amount_minor,
            currency=currency,
            raw_payload=payload,
        )


MOCK_WEBHOOK_SECRET = "whsec_Y2xpcHVfbW9ja193ZWJob29rX3NlY3JldF8xMjM0NTY="


class MockPaymentProvider(PaymentProvider):
    """Local dev-only payment provider simulating hosted checkout + signed webhooks."""

    provider_name = "mock"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def create_checkout_session(
        self,
        user: UserRecord,
        pack_code: str,
        order_id: str,
        return_url: str,
    ) -> CheckoutResult:
        validate_runtime_security(self.settings)
        sep = "&" if "?" in return_url else "?"
        checkout_url = f"{return_url}{sep}mock_order_id={order_id}&pack_code={pack_code}"
        return CheckoutResult(
            order_id=order_id,
            provider="mock",
            checkout_url=checkout_url,
            provider_checkout_id=f"mock_chk_{order_id}",
        )

    def verify_and_parse_webhook(
        self,
        raw_body: bytes,
        headers: dict[str, str],
    ) -> WebhookEvent:
        validate_runtime_security(self.settings)
        secret = self.settings.dodo_payments_webhook_key.strip() or MOCK_WEBHOOK_SECRET
        verify_standard_webhook_signature(raw_body=raw_body, headers=headers, secret=secret)
        payload = json.loads(raw_body.decode("utf-8"))
        data = payload.get("data") or payload
        meta = data.get("metadata") or {}
        return WebhookEvent(
            event_type=str(payload.get("type") or "payment.succeeded"),
            external_payment_id=str(data.get("payment_id") or headers.get("webhook-id") or uuid.uuid4().hex),
            order_id=str(meta.get("order_id") or "") or None,
            user_id=str(meta.get("user_id") or "") or None,
            pack_code=str(meta.get("pack_code") or "") or None,
            amount_minor=int(data["total_amount"]) if data.get("total_amount") is not None else None,
            currency=str(data.get("currency") or "USD").upper(),
            raw_payload=payload,
        )


def get_payment_provider(settings: Settings | None = None) -> PaymentProvider:
    cfg = settings or get_settings()
    validate_runtime_security(cfg)
    if cfg.payment_provider == "mock":
        return MockPaymentProvider(cfg)
    return DodoPaymentProvider(cfg)


async def create_checkout_order(
    user: UserRecord,
    pack_code: str,
    return_url: str | None = None,
    settings: Settings | None = None,
    provider_override: PaymentProvider | None = None,
) -> tuple[PaymentOrderRecord, CheckoutResult]:
    """Create PENDING PaymentOrderRecord and hosted checkout URL."""
    cfg = settings or get_settings()
    pack = get_credit_pack(pack_code)
    provider = provider_override or get_payment_provider(cfg)

    order_id = f"ord_{uuid.uuid4().hex[:12]}"
    resolved_return = return_url or f"{cfg.frontend_base_url.rstrip('/')}/billing"

    order = PaymentOrderRecord(
        id=order_id,
        user_id=user.id,
        provider=provider.provider_name,
        pack_code=pack.code,
        amount_minor=pack.amount_minor,
        currency=pack.currency,
        credits_granted=pack.credits,
        status="PENDING",
    )
    checkout_res = await provider.create_checkout_session(
        user=user,
        pack_code=pack.code,
        order_id=order_id,
        return_url=resolved_return,
    )
    order.provider_checkout_id = checkout_res.provider_checkout_id

    factory = get_session_factory()
    async with factory() as session:
        session.add(order)
        await session.commit()
        await session.refresh(order)

    return order, checkout_res


async def fulfill_credit_order(event: WebhookEvent) -> dict[str, Any]:
    """Idempotently mark payment PAID, upgrade tier, insert ledger row, and grant credits."""
    if event.event_type != "payment.succeeded":
        return {"status": "ignored", "event_type": event.event_type, "already_processed": False}

    if not event.external_payment_id:
        raise ValueError("Webhook event missing external_payment_id")

    factory = get_session_factory()
    async with factory() as session:
        # 1. Resolve order & pack details
        order: PaymentOrderRecord | None = None
        if event.order_id:
            order = await session.get(PaymentOrderRecord, event.order_id)

        user_id = event.user_id or (order.user_id if order else None)
        pack_code = event.pack_code or (order.pack_code if order else None)
        if not user_id or not pack_code:
            raise ValueError("Webhook metadata missing user_id or pack_code")

        pack = get_credit_pack(pack_code)
        ext_id = event.external_payment_id

        # Fast-path idempotency check
        if order is not None and order.status == "PAID":
            return {"status": "ok", "already_processed": True, "order_id": order.id}

        # Guard order status atomically if order row exists
        if order is not None:
            upd_order = await session.execute(
                update(PaymentOrderRecord)
                .where(PaymentOrderRecord.id == order.id, PaymentOrderRecord.status != "PAID")
                .values(
                    status="PAID",
                    external_payment_id=ext_id,
                    amount_minor=event.amount_minor if event.amount_minor is not None else pack.amount_minor,
                    currency=event.currency or pack.currency,
                    credits_granted=pack.credits,
                    completed_at=utcnow(),
                )
            )
            if (upd_order.rowcount or 0) == 0:
                await session.rollback()
                return {"status": "ok", "already_processed": True, "order_id": order.id}
        else:
            order_id = f"ord_{uuid.uuid4().hex[:12]}"
            order = PaymentOrderRecord(
                id=order_id,
                user_id=user_id,
                provider="dodo",
                external_payment_id=ext_id,
                pack_code=pack.code,
                amount_minor=event.amount_minor if event.amount_minor is not None else pack.amount_minor,
                currency=event.currency or pack.currency,
                credits_granted=pack.credits,
                status="PAID",
                completed_at=utcnow(),
            )
            session.add(order)

        user = await session.get(UserRecord, user_id)
        if user is None:
            await session.rollback()
            raise ValueError(f"User {user_id} not found for order fulfillment")

        new_tier = upgrade_tier_if_higher(user.plan_tier, pack.tier_name)
        ledger = CreditTransactionRecord(
            user_id=user_id,
            delta=pack.credits,
            reason="pack_purchase",
            external_payment_id=ext_id,
            metadata_json={
                "order_id": order.id,
                "pack_code": pack.code,
                "amount_minor": event.amount_minor if event.amount_minor is not None else pack.amount_minor,
                "currency": event.currency or pack.currency,
            },
        )
        try:
            session.add(ledger)
            await session.flush()
            await session.execute(
                update(UserRecord)
                .where(UserRecord.id == user_id)
                .values(
                    credit_balance=UserRecord.credit_balance + pack.credits,
                    plan_tier=new_tier,
                )
            )
            await session.commit()
        except IntegrityError:
            await session.rollback()
            return {"status": "ok", "already_processed": True, "order_id": order.id}

        await session.refresh(user)
        return {
            "status": "ok",
            "already_processed": False,
            "order_id": order.id,
            "credits_granted": pack.credits,
            "credit_balance": user.credit_balance,
            "plan_tier": new_tier,
        }
