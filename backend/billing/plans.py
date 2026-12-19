"""One-time Credit Packs & Plan Tiers for Clipu SaaS."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CreditPack:
    code: str
    name: str
    tier_name: str
    credits: int
    display_price: str
    display_price_inr: str
    amount_minor: int
    currency: str
    badge: str = ""
    features: tuple[str, ...] = ()


CREDIT_PACKS: dict[str, CreditPack] = {
    "micro_99": CreditPack(
        code="micro_99",
        name="Micro Pack",
        tier_name="starter",
        credits=15,
        display_price="$1.49",
        display_price_inr="₹99",
        amount_minor=149,
        currency="USD",
        badge="",
        features=(
            "15 video-minute credits",
            "No Clipu watermark",
            "Up to 120-min source videos",
            "Unlocks Selective Depth templates",
        ),
    ),
    "starter_100": CreditPack(
        code="starter_100",
        name="Starter Pack",
        tier_name="starter",
        credits=100,
        display_price="$9",
        display_price_inr="₹749",
        amount_minor=900,
        currency="USD",
        badge="",
        features=(
            "100 video-minute credits",
            "No Clipu watermark",
            "Up to 120-min source videos",
            "30-day cloud retention",
        ),
    ),
    "creator_350": CreditPack(
        code="creator_350",
        name="Creator Pack",
        tier_name="creator",
        credits=350,
        display_price="$24",
        display_price_inr="₹1,999",
        amount_minor=2400,
        currency="USD",
        badge="Best Value",
        features=(
            "350 video-minute credits",
            "No Clipu watermark",
            "Up to 2 concurrent jobs",
            "YouTube + Instagram ZIP Export Kits",
        ),
    ),
    "pro_1000": CreditPack(
        code="pro_1000",
        name="Pro Pack",
        tier_name="pro",
        credits=1000,
        display_price="$59",
        display_price_inr="₹4,999",
        amount_minor=5900,
        currency="USD",
        badge="Power Creators",
        features=(
            "1,000 video-minute credits",
            "No Clipu watermark",
            "Priority creator export kits",
            "Best per-minute rate",
        ),
    ),
}

TIER_RANK: dict[str, int] = {
    "free": 0,
    "starter": 1,
    "creator": 2,
    "pro": 3,
}


def get_credit_pack(pack_code: str) -> CreditPack:
    pack = CREDIT_PACKS.get((pack_code or "").strip())
    if pack is None:
        raise KeyError(f"Unknown credit pack: {pack_code}")
    return pack


def upgrade_tier_if_higher(current_tier: str, pack_tier: str) -> str:
    cur_r = TIER_RANK.get((current_tier or "free").lower(), 0)
    new_r = TIER_RANK.get((pack_tier or "starter").lower(), 1)
    if new_r > cur_r:
        return pack_tier.lower()
    return (current_tier or "free").lower()
