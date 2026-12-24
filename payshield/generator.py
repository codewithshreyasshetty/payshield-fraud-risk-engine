"""Seeded synthetic payment generator with labelled fraud patterns.

Synthetic data only — no real cards, users or payments. Legitimate traffic
deliberately includes occasional new devices, high-risk categories, off-hours
purchases, travel and large amounts, so the evaluation is not trivially
separable. Fraud is injected as six named patterns:

* ``velocity_burst``      — many attempts in a few minutes
* ``impossible_travel``   — far-away location minutes after a home purchase
* ``amount_anomaly``      — amount many times the user's typical spend
* ``new_device_cashout``  — new device + high-risk category + large amount
* ``card_testing``        — repeated micro-charges (< $2)
* ``off_hours_takeover``  — 01:00-04:00 UTC, new device, high-risk category
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .models import Transaction

CITIES = [
    ("New York", 40.7128, -74.0060),
    ("Chicago", 41.8781, -87.6298),
    ("Denver", 39.7392, -104.9903),
    ("Seattle", 47.6062, -122.3321),
    ("Austin", 30.2672, -97.7431),
    ("Miami", 25.7617, -80.1918),
    ("London", 51.5074, -0.1278),
    ("Mumbai", 19.0760, 72.8777),
    ("Singapore", 1.3521, 103.8198),
    ("Sydney", -33.8688, 151.2093),
]

LEGIT_CATEGORIES = [
    "groceries", "restaurant", "fuel", "pharmacy", "clothing",
    "subscription", "transport", "entertainment", "utilities", "books",
]
FRAUD_CATEGORIES = ["crypto_exchange", "gift_cards", "gambling", "wire_transfer", "electronics"]

FRAUD_PATTERNS = (
    "velocity_burst",
    "impossible_travel",
    "amount_anomaly",
    "new_device_cashout",
    "card_testing",
    "off_hours_takeover",
)

START = datetime(2026, 12, 1, tzinfo=timezone.utc)


@dataclass
class _User:
    user_id: str
    city: tuple[str, float, float]
    typical_amount: float  # median legit amount
    device_id: str
    merchants: list[tuple[str, str]]  # (merchant_id, category)


def _jitter(rng: random.Random, lat: float, lon: float, km: float = 8.0) -> tuple[float, float]:
    d_lat = rng.gauss(0, km / 111.0)
    d_lon = rng.gauss(0, km / (111.0 * max(0.2, math.cos(math.radians(lat)))))
    return round(lat + d_lat, 6), round(lon + d_lon, 6)


def _make_users(rng: random.Random, count: int) -> list[_User]:
    users = []
    for i in range(count):
        merchants = [
            (f"merchant_{rng.randrange(400):03d}", rng.choice(LEGIT_CATEGORIES))
            for _ in range(rng.randint(4, 8))
        ]
        users.append(
            _User(
                user_id=f"user_{i:03d}",
                city=rng.choice(CITIES),
                typical_amount=round(math.exp(rng.gauss(math.log(55), 0.45)), 2),
                device_id=f"device_{i:03d}_primary",
                merchants=merchants,
            )
        )
    return users


def generate_dataset(
    total: int = 5000,
    fraud_rate: float = 0.06,
    seed: int = 42,
    user_count: int = 100,
    days: int = 14,
) -> list[Transaction]:
    """Return ``total`` labelled transactions in chronological order."""
    if total < 100:
        raise ValueError("total must be at least 100")
    if not 0.0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5")
    rng = random.Random(seed)
    users = _make_users(rng, user_count)
    fraud_target = int(total * fraud_rate)
    legit_target = total - fraud_target

    txns: list[Transaction] = []
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"txn_{counter:06d}"

    # ---- legitimate traffic -------------------------------------------------
    # Each user gets a timeline so spacing, location and amounts stay coherent.
    # Counts are distributed exactly so the dataset size matches the request;
    # ``days`` is the approximate window the mean gap is scaled to.
    base_per_user, remainder = divmod(legit_target, user_count)
    mean_gap_hours = max(1.0, days * 24.0 / max(1, base_per_user))
    for user_index, user in enumerate(users):
        per_user = base_per_user + (1 if user_index < remainder else 0)
        t = START + timedelta(hours=rng.uniform(6, 12))
        travelling_until: datetime | None = None
        travel_city = user.city
        for _ in range(per_user):
            t += timedelta(hours=rng.expovariate(1 / mean_gap_hours))
            # Legitimate spending concentrates in waking hours: most would-be
            # 00:00-05:00 purchases slide to the morning instead.
            if t.hour < 6 and rng.random() < 0.94:
                t = t.replace(hour=rng.randint(6, 9), minute=rng.randint(0, 59))
            elif t.hour >= 23 and rng.random() < 0.7:
                t = (t + timedelta(days=1)).replace(hour=rng.randint(6, 9), minute=rng.randint(0, 59))
            # Occasional legitimate trip: far city, but reached with time to fly.
            if travelling_until is None and rng.random() < 0.012:
                travel_city = rng.choice([c for c in CITIES if c[0] != user.city[0]])
                travelling_until = t + timedelta(days=rng.uniform(1, 3))
                t += timedelta(hours=rng.uniform(12, 22))  # flight time
            if travelling_until is not None and t > travelling_until:
                travelling_until = None
                travel_city = user.city
                t += timedelta(hours=rng.uniform(12, 22))  # flight home
            city = travel_city if travelling_until else user.city
            lat, lon = _jitter(rng, city[1], city[2])

            amount = round(math.exp(rng.gauss(math.log(user.typical_amount), 0.55)), 2)
            if rng.random() < 0.01:  # occasional legit micro-charge
                amount = round(rng.uniform(0.5, 1.9), 2)
            if rng.random() < 0.02:  # occasional legit large purchase
                amount = round(amount * rng.uniform(4, 9), 2)
            amount = max(0.5, min(amount, 4500.0))

            if rng.random() < 0.88:
                merchant_id, category = rng.choice(user.merchants)
            elif rng.random() < 0.10:
                merchant_id = f"merchant_{rng.randrange(60):03d}"
                category = rng.choice(FRAUD_CATEGORIES)  # legit use of risky category
            else:
                merchant_id = f"merchant_{rng.randrange(60):03d}"
                category = rng.choice(LEGIT_CATEGORIES)
            device = user.device_id if rng.random() < 0.95 else f"device_{user.user_id}_new{rng.randrange(3)}"
            txns.append(
                Transaction(
                    transaction_id=next_id(), user_id=user.user_id, amount=amount,
                    timestamp=t, latitude=lat, longitude=lon, device_id=device,
                    merchant_id=merchant_id, merchant_category=category,
                    channel=rng.choice(["online", "pos", "mobile"]),
                    label=0, pattern="legit",
                )
            )

    legit = sorted((t for t in txns if t.label == 0), key=lambda t: t.timestamp)
    txns = list(legit)

    # ---- fraud injection ------------------------------------------------------
    # Anchor each fraud sequence just after a real legit transaction of the same
    # user, so velocity / travel / profile features have realistic context.
    legit_by_user: dict[str, list[Transaction]] = {}
    for txn in legit:
        legit_by_user.setdefault(txn.user_id, []).append(txn)
    users_by_id = {u.user_id: u for u in users}
    eligible = [uid for uid, items in legit_by_user.items() if len(items) >= 8]

    fraud: list[Transaction] = []
    pattern_counts = {pattern: 0 for pattern in FRAUD_PATTERNS}
    while len(fraud) < fraud_target and eligible:
        # Balance patterns by transaction count, not sequence count, so
        # single-transaction patterns are not drowned out by bursts.
        pattern = min(FRAUD_PATTERNS, key=lambda p: pattern_counts[p])
        user = users_by_id[rng.choice(eligible)]
        anchor = rng.choice(legit_by_user[user.user_id][5:])
        base = anchor.timestamp
        far_city = rng.choice([c for c in CITIES if c[0] != user.city[0]])
        home_lat, home_lon = _jitter(rng, user.city[1], user.city[2])
        far_lat, far_lon = _jitter(rng, far_city[1], far_city[2])
        attacker_device = f"device_attacker_{rng.randrange(10000):04d}"
        category = rng.choice(FRAUD_CATEGORIES)
        merchant = f"merchant_fraud_{rng.randrange(200):03d}"

        def add(amount: float, when: datetime, lat: float, lon: float,
                device: str, merch: str, cat: str) -> None:
            pattern_counts[pattern] += 1
            fraud.append(
                Transaction(
                    transaction_id=next_id(), user_id=user.user_id,
                    amount=round(max(0.5, amount), 2), timestamp=when,
                    latitude=lat, longitude=lon, device_id=device,
                    merchant_id=merch, merchant_category=cat,
                    channel="online", label=1, pattern=pattern,
                )
            )

        if pattern == "velocity_burst":
            start = base + timedelta(minutes=rng.uniform(5, 50))
            for k in range(rng.randint(7, 10)):
                add(user.typical_amount * rng.uniform(2.5, 5),
                    start + timedelta(minutes=k * rng.uniform(0.7, 1.6)),
                    home_lat, home_lon, attacker_device, merchant, category)
        elif pattern == "impossible_travel":
            for k in range(rng.randint(1, 2)):
                add(user.typical_amount * rng.uniform(6, 14),
                    base + timedelta(minutes=rng.uniform(20, 70) + k * 25),
                    far_lat, far_lon, attacker_device, merchant, category)
        elif pattern == "amount_anomaly":
            add(user.typical_amount * rng.uniform(12, 30),
                base + timedelta(hours=rng.uniform(1, 5)),
                home_lat, home_lon, attacker_device, merchant, category)
        elif pattern == "new_device_cashout":
            for k in range(rng.randint(2, 3)):
                add(rng.uniform(900, 2600),
                    base + timedelta(minutes=rng.uniform(30, 120) + k * rng.uniform(8, 20)),
                    home_lat, home_lon, attacker_device, merchant,
                    rng.choice(["crypto_exchange", "gift_cards", "wire_transfer"]))
        elif pattern == "card_testing":
            start = base + timedelta(minutes=rng.uniform(10, 90))
            for k in range(rng.randint(6, 9)):
                add(rng.uniform(0.5, 1.9),
                    start + timedelta(minutes=k * rng.uniform(0.8, 2.0)),
                    home_lat, home_lon, attacker_device, merchant,
                    rng.choice(["subscription", "entertainment", "gift_cards"]))
        elif pattern == "off_hours_takeover":
            night = (base + timedelta(days=1)).replace(
                hour=rng.randint(1, 3), minute=rng.randint(0, 59), second=0, microsecond=0
            )
            for k in range(rng.randint(2, 3)):
                add(user.typical_amount * rng.uniform(8, 18),
                    night + timedelta(minutes=k * rng.uniform(4, 12)),
                    home_lat, home_lon, attacker_device, merchant, category)

    fraud = fraud[:fraud_target]
    combined = sorted(txns + fraud, key=lambda t: (t.timestamp, t.transaction_id))
    # Re-number ids in chronological order for a clean, stable dataset.
    renumbered = []
    for i, txn in enumerate(combined, start=1):
        renumbered.append(
            Transaction(
                transaction_id=f"txn_{i:06d}", user_id=txn.user_id, amount=txn.amount,
                timestamp=txn.timestamp, latitude=txn.latitude, longitude=txn.longitude,
                device_id=txn.device_id, merchant_id=txn.merchant_id,
                merchant_category=txn.merchant_category, currency=txn.currency,
                channel=txn.channel, label=txn.label, pattern=txn.pattern,
            )
        )
    return renumbered
