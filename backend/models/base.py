"""Shared SQLAlchemy DeclarativeBase and UTC timestamp helper."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import DeclarativeBase

DEV_USER_ID = "00000000-0000-4000-8000-000000000001"
DEV_USER_EMAIL = "dev@clipu.local"
SIGNUP_BONUS_CREDITS = 30


class Base(DeclarativeBase):
    pass


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
