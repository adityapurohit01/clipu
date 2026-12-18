"""Shared test fixtures & real RS256 JWKS auth helpers (zero auth bypass needed)."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from backend.auth.supabase_auth import clear_jwks_cache, set_jwks_transport
from backend.config import get_settings
from backend.models.base import DEV_USER_EMAIL, DEV_USER_ID
from backend.storage.manager import set_storage_backend_override

TEST_SUPABASE_URL = "https://test.supabase.co"
TEST_JWT_ISSUER = f"{TEST_SUPABASE_URL}/auth/v1"
TEST_JWK_KID = "clipu-test-rsa-1"


@lru_cache(maxsize=1)
def get_test_rsa_keypair() -> tuple[Any, dict[str, Any]]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    pub_jwk["kid"] = TEST_JWK_KID
    pub_jwk["alg"] = "RS256"
    pub_jwk["use"] = "sig"
    return priv, pub_jwk


def make_test_supabase_jwt(
    user_id: str = DEV_USER_ID,
    email: str = DEV_USER_EMAIL,
    aud: str = "authenticated",
    iss: str = TEST_JWT_ISSUER,
    exp_offset_sec: int = 3600,
    kid: str = TEST_JWK_KID,
) -> str:
    priv, _ = get_test_rsa_keypair()
    now = int(time.time())
    return jwt.encode(
        {
            "sub": user_id,
            "email": email,
            "user_metadata": {"full_name": "Clipu Test User"},
            "iat": now,
            "exp": now + exp_offset_sec,
            "aud": aud,
            "iss": iss,
        },
        priv,
        algorithm="RS256",
        headers={"kid": kid},
    )


def configure_authenticated_test_user(
    monkeypatch,
    user_id: str = DEV_USER_ID,
    email: str = DEV_USER_EMAIL,
) -> dict[str, str]:
    """Configure real JWKS JWT auth (DEV_AUTH_BYPASS=false) and return Bearer headers."""
    _, jwk_pub = get_test_rsa_keypair()
    clear_jwks_cache()

    async def jwks_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/v1/.well-known/jwks.json":
            return httpx.Response(200, json={"keys": [jwk_pub]})
        return httpx.Response(404)

    set_jwks_transport(httpx.MockTransport(jwks_handler))
    monkeypatch.setenv("DEV_AUTH_BYPASS", "false")
    monkeypatch.setenv("SUPABASE_URL", TEST_SUPABASE_URL)
    get_settings.cache_clear()
    token = make_test_supabase_jwt(user_id=user_id, email=email)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def auth_headers_factory(monkeypatch):
    """Pytest fixture factory setting up real JWKS JWT auth and returning Bearer headers."""

    def _factory(
        user_id: str = DEV_USER_ID,
        email: str = DEV_USER_EMAIL,
    ) -> dict[str, str]:
        return configure_authenticated_test_user(monkeypatch, user_id=user_id, email=email)

    return _factory


@pytest.fixture
def make_test_jwt():
    return make_test_supabase_jwt


@pytest.fixture(autouse=True)
def _cleanup_global_test_hooks():
    yield
    set_jwks_transport(None)
    clear_jwks_cache()
    set_storage_backend_override(None)
    get_settings.cache_clear()
