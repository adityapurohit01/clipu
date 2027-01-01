"""Tests for Amplify Gen 3 BetterAuth JWKS verification and CORS configuration."""

from __future__ import annotations

import json
import time

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from backend.auth.supabase_auth import clear_jwks_cache, set_jwks_transport, verify_supabase_jwt
from backend.config import Settings
from backend.main import create_app


@pytest.mark.asyncio
async def test_verify_amplify_es256_jwt_via_jwks():
    clear_jwks_cache()
    priv = ec.generate_private_key(ec.SECP256R1())
    pub = priv.public_key()
    jwk_dict = json.loads(jwt.algorithms.ECAlgorithm.to_jwk(pub))
    jwk_dict["kid"] = "amp-test-key-1"
    jwk_dict["alg"] = "ES256"

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://clipu.backend.amplify.app/auth/jwks"
        return httpx.Response(200, json={"keys": [jwk_dict]})

    set_jwks_transport(httpx.MockTransport(handler))
    try:
        now = int(time.time())
        token = jwt.encode(
            {
                "sub": "amp_user_123",
                "email": "creator@clipu.app",
                "name": "Aditya",
                "role": "authenticated",
                "iat": now,
                "exp": now + 900,
            },
            priv,
            algorithm="ES256",
            headers={"kid": "amp-test-key-1"},
        )
        cfg = Settings(
            AMPLIFY_BACKEND_URL="https://clipu.backend.amplify.app",
            SUPABASE_URL="",
            SUPABASE_JWT_SECRET="",
        )
        claims = await verify_supabase_jwt(token, settings=cfg)
        assert claims["sub"] == "amp_user_123"
        assert claims["email"] == "creator@clipu.app"
        assert claims["name"] == "Aditya"
    finally:
        set_jwks_transport(None)
        clear_jwks_cache()


def test_cors_allows_amplify_production_and_preview_origins():
    app = create_app()
    cors_mw = next(m for m in app.user_middleware if m.cls.__name__ == "CORSMiddleware")
    import re

    pattern = re.compile(cors_mw.kwargs["allow_origin_regex"])
    assert pattern.match("https://clipu.amplify.app")
    assert pattern.match("https://preview-oezp--clipu.amplify.app")
    assert not pattern.match("https://evil-clipu.amplify.app")
