"""Core data models and input validation for PayShield.

Standard library only. Every transaction that enters the engine is validated
here first: types, ranges, string lengths and timestamp sanity are all checked
so downstream rule code can trust its inputs.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

MAX_ID_LENGTH = 128
MAX_AMOUNT = 1_000_000.0
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
_CATEGORY_RE = re.compile(r"^[a-z0-9_]{1,64}$")

#: Merchant categories treated as elevated risk by the rule engine.
HIGH_RISK_CATEGORIES = frozenset(
    {"crypto_exchange", "gift_cards", "gambling", "wire_transfer", "money_order"}
)
MEDIUM_RISK_CATEGORIES = frozenset({"electronics", "jewellery", "travel", "luxury_goods"})


class ValidationError(ValueError):
    """Raised when a transaction payload fails validation."""


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{name} must be a non-empty string")
    value = value.strip()
    if len(value) > MAX_ID_LENGTH:
        raise ValidationError(f"{name} exceeds {MAX_ID_LENGTH} characters")
    return value


def _require_number(value: Any, name: str) -> float:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValidationError(f"{name} must be finite")
    return value


def parse_timestamp(value: Any) -> datetime:
    """Accept an aware datetime, epoch seconds, or an ISO-8601 string."""
    if isinstance(value, datetime):
        ts = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise ValidationError("timestamp must be finite")
        try:
            ts = datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValidationError(f"timestamp out of range: {value!r}") from exc
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            ts = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValidationError(f"timestamp is not valid ISO-8601: {value!r}") from exc
    else:
        raise ValidationError("timestamp must be a datetime, epoch seconds, or ISO-8601 string")
    if ts.tzinfo is None:
        raise ValidationError("timestamp must include a timezone")
    return ts.astimezone(timezone.utc)


@dataclass(frozen=True)
class Transaction:
    """One payment attempt. ``label``/``pattern`` exist only for evaluation
    on synthetic data; the engine never reads them."""

    transaction_id: str
    user_id: str
    amount: float
    timestamp: datetime
    latitude: float
    longitude: float
    device_id: str
    merchant_id: str
    merchant_category: str
    currency: str = "USD"
    channel: str = "online"
    label: int | None = None  # 1 = fraud, 0 = legitimate (synthetic eval only)
    pattern: str | None = None  # synthetic pattern name (eval only)

    def __post_init__(self) -> None:
        object.__setattr__(self, "transaction_id", _require_str(self.transaction_id, "transaction_id"))
        object.__setattr__(self, "user_id", _require_str(self.user_id, "user_id"))
        object.__setattr__(self, "device_id", _require_str(self.device_id, "device_id"))
        object.__setattr__(self, "merchant_id", _require_str(self.merchant_id, "merchant_id"))

        amount = _require_number(self.amount, "amount")
        if amount <= 0:
            raise ValidationError("amount must be greater than zero")
        if amount > MAX_AMOUNT:
            raise ValidationError(f"amount exceeds maximum of {MAX_AMOUNT}")
        object.__setattr__(self, "amount", round(amount, 2))

        lat = _require_number(self.latitude, "latitude")
        lon = _require_number(self.longitude, "longitude")
        if not -90.0 <= lat <= 90.0:
            raise ValidationError("latitude must be between -90 and 90")
        if not -180.0 <= lon <= 180.0:
            raise ValidationError("longitude must be between -180 and 180")
        object.__setattr__(self, "latitude", lat)
        object.__setattr__(self, "longitude", lon)

        category = _require_str(self.merchant_category, "merchant_category").lower()
        if not _CATEGORY_RE.match(category):
            raise ValidationError("merchant_category must be lowercase letters, digits or underscores")
        object.__setattr__(self, "merchant_category", category)

        currency = _require_str(self.currency, "currency").upper()
        if not _CURRENCY_RE.match(currency):
            raise ValidationError("currency must be a 3-letter code")
        object.__setattr__(self, "currency", currency)

        channel = _require_str(self.channel, "channel").lower()
        if channel not in {"online", "pos", "atm", "mobile"}:
            raise ValidationError("channel must be one of online, pos, atm, mobile")
        object.__setattr__(self, "channel", channel)

        object.__setattr__(self, "timestamp", parse_timestamp(self.timestamp))

        if self.label is not None and self.label not in (0, 1):
            raise ValidationError("label must be 0 or 1")

    @classmethod
    def from_dict(cls, data: Any) -> "Transaction":
        if not isinstance(data, dict):
            raise ValidationError("transaction payload must be a JSON object")
        required = (
            "transaction_id", "user_id", "amount", "timestamp", "latitude",
            "longitude", "device_id", "merchant_id", "merchant_category",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValidationError(f"missing required fields: {', '.join(missing)}")
        allowed = set(required) | {"currency", "channel"}
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValidationError(f"unknown fields: {', '.join(unknown)}")
        return cls(
            transaction_id=data["transaction_id"],
            user_id=data["user_id"],
            amount=data["amount"],
            timestamp=data["timestamp"],
            latitude=data["latitude"],
            longitude=data["longitude"],
            device_id=data["device_id"],
            merchant_id=data["merchant_id"],
            merchant_category=data["merchant_category"],
            currency=data.get("currency", "USD"),
            channel=data.get("channel", "online"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "user_id": self.user_id,
            "amount": self.amount,
            "currency": self.currency,
            "timestamp": self.timestamp.isoformat(),
            "latitude": self.latitude,
            "longitude": self.longitude,
            "device_id": self.device_id,
            "merchant_id": self.merchant_id,
            "merchant_category": self.merchant_category,
            "channel": self.channel,
        }


@dataclass(frozen=True)
class Reason:
    """One explainable rule hit: stable code, points added, human detail."""

    code: str
    points: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "points": self.points, "detail": self.detail}


@dataclass
class Decision:
    transaction_id: str
    user_id: str
    score: int  # 0-100
    action: str  # approve | review | block
    reasons: list[Reason] = field(default_factory=list)
    features: dict[str, Any] = field(default_factory=dict)
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "user_id": self.user_id,
            "score": self.score,
            "action": self.action,
            "reasons": [r.to_dict() for r in self.reasons],
            "features": self.features,
            "idempotent_replay": self.idempotent_replay,
        }
