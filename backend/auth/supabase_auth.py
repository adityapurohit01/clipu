"""Supabase JWT verification (JWKS + optional HS256 secret), idempotent 30-credit provisioning, & dev bypass."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
import jwt
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.exc import IntegrityError

from backend.config import Settings, get_settings, validate_runtime_security
from backend.database import ensure_dev_user_seeded, get_session_factory
from backend.models.base import DEV_USER_ID, SIGNUP_BONUS_CREDITS
from backend.models.saas import CreditTransactionRecord, UserRecord

JWKS_CACHE_TTL_SEC = 300.0
_JWKS_CACHE: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}
_JWKS_TEST_TRANSPORT: httpx.AsyncBaseTransport | None = None


def set_jwks_transport(transport: httpx.AsyncBaseTransport | None) -> None:
    """Allow tests to inject a mock httpx transport for Supabase JWKS fetches."""
    global _JWKS_TEST_TRANSPORT
    _JWKS_TEST_TRANSPORT = transport


def clear_jwks_cache() -> None:
    _JWKS_CACHE.clear()


async def _fetch_jwks(jwks_url: str, force_refresh: bool = False) -> dict[str, dict[str, Any]]:
    now = time.monotonic()
    if not force_refresh and jwks_url in _JWKS_CACHE:
        ts, keys = _JWKS_CACHE[jwks_url]
        if (now - ts) < JWKS_CACHE_TTL_SEC:
            return keys

    kwargs: dict[str, Any] = {}
    if _JWKS_TEST_TRANSPORT is not None:
        kwargs["transport"] = _JWKS_TEST_TRANSPORT

    async with httpx.AsyncClient(**kwargs) as client:
        resp = await client.get(jwks_url, timeout=10.0)
        resp.raise_for_status()
        payload = resp.json()

    keys_by_kid: dict[str, dict[str, Any]] = {}
    for k in payload.get("keys") or []:
        kid = str(k.get("kid") or "")
        if kid:
            keys_by_kid[kid] = k
        elif "keys" not in keys_by_kid:
            keys_by_kid["_default"] = k
    _JWKS_CACHE[jwks_url] = (now, keys_by_kid)
    return keys_by_kid


def _jwk_to_key(jwk_dict: dict[str, Any]):
    kty = str(jwk_dict.get("kty") or "").upper()
    jwk_json = json.dumps(jwk_dict)
    if kty == "RSA":
        return jwt.algorithms.RSAAlgorithm.from_jwk(jwk_json)
    if kty == "EC":
        return jwt.algorithms.ECAlgorithm.from_jwk(jwk_json)
    if kty == "OKP":
        return jwt.algorithms.OKPAlgorithm.from_jwk(jwk_json)
    raise ValueError(f"Unsupported JWK key type: {kty}")


async def verify_supabase_jwt(token: str, settings: Settings | None = None) -> dict[str, Any]:
    """Verify Supabase JWT or Amplify Gen 3 Auth JWT via JWKS endpoint (or optional HS256 secret)."""
    cfg = settings or get_settings()
    try:
        header = jwt.get_unverified_header(token)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token header") from exc

    alg = str(header.get("alg") or "RS256")
    kid = str(header.get("kid") or "")
    expected_iss = f"{cfg.supabase_url.rstrip('/')}/auth/v1" if cfg.supabase_url.strip() else None
    decode_options = {
        "verify_signature": True,
        "verify_exp": True,
        "verify_aud": True,
        "verify_iss": bool(expected_iss),
    }

    # 1. Primary: Supabase JWKS verification
    if cfg.supabase_url.strip() and alg != "HS256":
        jwks_url = f"{cfg.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json"
        try:
            keys = await _fetch_jwks(jwks_url, force_refresh=False)
            jwk_dict = keys.get(kid) or (keys.get("_default") if not kid else None)
            if jwk_dict is None:
                keys = await _fetch_jwks(jwks_url, force_refresh=True)
                jwk_dict = keys.get(kid) or keys.get("_default")
            if jwk_dict is None:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unknown signing key")
            pub_key = _jwk_to_key(jwk_dict)
            claims = jwt.decode(
                token,
                key=pub_key,
                algorithms=[alg],
                audience="authenticated",
                issuer=expected_iss,
                options=decode_options,
            )
            return dict(claims)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid or expired token: {exc}",
            ) from exc

    # 1b. Amplify Gen 3 BetterAuth JWKS verification (ES256 / EdDSA / RS256)
    if cfg.amplify_backend_url.strip() and alg != "HS256":
        amp_jwks_url = f"{cfg.amplify_backend_url.rstrip('/')}/auth/jwks"
        try:
            keys = await _fetch_jwks(amp_jwks_url, force_refresh=False)
            jwk_dict = keys.get(kid) or (keys.get("_default") if not kid else None)
            if jwk_dict is None:
                keys = await _fetch_jwks(amp_jwks_url, force_refresh=True)
                jwk_dict = keys.get(kid) or keys.get("_default")
            if jwk_dict is None:
                raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unknown Amplify signing key")
            pub_key = _jwk_to_key(jwk_dict)
            claims = jwt.decode(
                token,
                key=pub_key,
                algorithms=[alg],
                options={
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_aud": False,
                    "verify_iss": False,
                },
            )
            return dict(claims)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid or expired Amplify token: {exc}",
            ) from exc

    # 2. Optional HS256 secret fallback
    if cfg.supabase_jwt_secret.strip():
        try:
            claims = jwt.decode(
                token,
                key=cfg.supabase_jwt_secret,
                algorithms=["HS256"],
                audience="authenticated",
                issuer=expected_iss,
                options=decode_options,
            )
            return dict(claims)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Invalid or expired HS256 token: {exc}",
            ) from exc

    # 3. Last resort if SUPABASE_URL set with HS256 but asymmetric fallback not used
    if cfg.supabase_url.strip():
        jwks_url = f"{cfg.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json"
        try:
            keys = await _fetch_jwks(jwks_url, force_refresh=False)
            jwk_dict = keys.get(kid) or keys.get("_default")
            if jwk_dict:
                pub_key = _jwk_to_key(jwk_dict)
                return dict(
                    jwt.decode(
                        token,
                        key=pub_key,
                        algorithms=[alg],
                        audience="authenticated",
                        issuer=expected_iss,
                        options=decode_options,
                    )
                )
        except Exception:
            pass

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication is not configured (missing SUPABASE_URL, AMPLIFY_BACKEND_URL, or SUPABASE_JWT_SECRET).",
    )


async def ensure_user_provisioned(
    user_id: str,
    email: str,
    full_name: str = "",
) -> UserRecord:
    """Atomically provision a new user with a one-time 30-credit signup bonus (concurrency-safe)."""
    factory = get_session_factory()
    async with factory() as session:
        existing = await session.get(UserRecord, user_id)
        if existing is not None:
            return existing

        clean_email = (email or f"{user_id}@users.clipu.app").strip().lower()
        user = UserRecord(
            id=user_id,
            email=clean_email,
            full_name=(full_name or "").strip(),
            plan_tier="free",
            credit_balance=SIGNUP_BONUS_CREDITS,
        )
        ledger = CreditTransactionRecord(
            user_id=user_id,
            delta=SIGNUP_BONUS_CREDITS,
            reason="signup_bonus",
            external_payment_id=f"signup_bonus:{user_id}",
            metadata_json={"source": "auto_provision"},
        )
        try:
            session.add(user)
            await session.flush()
            session.add(ledger)
            await session.commit()
            await session.refresh(user)
            return user
        except IntegrityError:
            await session.rollback()
            existing_after = await session.get(UserRecord, user_id)
            if existing_after is not None:
                return existing_after
            raise HTTPException(status_code=409, detail="User provisioning conflict; please retry.")


async def get_current_user(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> UserRecord:
    """Resolve authenticated tenant UserRecord via Supabase JWT or DEV_AUTH_BYPASS."""
    validate_runtime_security(settings)

    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if not token:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Empty Bearer token")
        claims = await verify_supabase_jwt(token, settings=settings)
        sub = str(claims.get("sub") or "").strip()
        if not sub:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token missing 'sub' claim")
        user_meta = claims.get("user_metadata") or {}
        email = str(claims.get("email") or user_meta.get("email") or f"{sub}@users.clipu.app")
        full_name = str(
            claims.get("name") or user_meta.get("full_name") or user_meta.get("name") or ""
        )
        return await ensure_user_provisioned(user_id=sub, email=email, full_name=full_name)

    if settings.dev_auth_bypass:
        await ensure_dev_user_seeded()
        factory = get_session_factory()
        async with factory() as session:
            dev_user = await session.get(UserRecord, DEV_USER_ID)
            if dev_user is not None:
                return dev_user

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing Authorization Bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )
