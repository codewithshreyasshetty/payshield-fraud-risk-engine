"""PayShield risk engine: feature extraction + explainable rule scoring.

Design notes
------------
* Per-user profile state is kept in memory: attempt history (for velocity and
  card-testing windows), approved history (for amount profile, known devices /
  merchants and last approved location).
* Amount profile, known devices and last location update only on APPROVE, so
  a blocked fraud attempt cannot poison the profile or make the next
  legitimate transaction look like impossible travel.
* Velocity windows count every attempt (approved, review or blocked), because
  repeated attempts are themselves the signal.
* Idempotency: a repeated ``transaction_id`` returns the original decision
  (flagged ``idempotent_replay``) and is not counted again anywhere.
* Every point of score comes from a named rule with a reason code, so each
  decision is fully explainable. Score is capped at 100.
"""

from __future__ import annotations

import math
import statistics
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from .models import HIGH_RISK_CATEGORIES, MEDIUM_RISK_CATEGORIES, Decision, Reason, Transaction

REVIEW_THRESHOLD = 30
BLOCK_THRESHOLD = 70
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class _Attempt:
    timestamp: datetime
    amount: float


@dataclass
class UserProfile:
    user_id: str
    attempts: deque[_Attempt] = field(default_factory=deque)  # all attempts, time-ordered
    approved_amounts: list[float] = field(default_factory=list)
    known_devices: set[str] = field(default_factory=set)
    known_merchants: set[str] = field(default_factory=set)
    last_approved_at: datetime | None = None
    last_approved_lat: float | None = None
    last_approved_lon: float | None = None
    total_attempts: int = 0
    total_approved: int = 0
    total_reviewed: int = 0
    total_blocked: int = 0

    def prune(self, now: datetime, keep: timedelta = timedelta(hours=24)) -> None:
        cutoff = now - keep
        while self.attempts and self.attempts[0].timestamp < cutoff:
            self.attempts.popleft()


class RiskEngine:
    """Stateful, thread-safe fraud/risk scoring engine."""

    def __init__(
        self,
        review_threshold: int = REVIEW_THRESHOLD,
        block_threshold: int = BLOCK_THRESHOLD,
    ) -> None:
        if not 0 < review_threshold < block_threshold <= 100:
            raise ValueError("thresholds must satisfy 0 < review < block <= 100")
        self.review_threshold = review_threshold
        self.block_threshold = block_threshold
        self._profiles: dict[str, UserProfile] = {}
        self._decisions: dict[str, Decision] = {}  # idempotency store
        self._audit: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    # -- public API -------------------------------------------------------

    def decide(self, txn: Transaction) -> Decision:
        if not isinstance(txn, Transaction):
            raise TypeError("decide() expects a Transaction; use Transaction.from_dict for payloads")
        with self._lock:
            prior = self._decisions.get(txn.transaction_id)
            if prior is not None:
                replay = Decision(
                    transaction_id=prior.transaction_id,
                    user_id=prior.user_id,
                    score=prior.score,
                    action=prior.action,
                    reasons=list(prior.reasons),
                    features=dict(prior.features),
                    idempotent_replay=True,
                )
                self._audit.append(self._audit_record(txn, replay))
                return replay

            profile = self._profiles.get(txn.user_id)
            if profile is None:
                profile = UserProfile(user_id=txn.user_id)
                self._profiles[txn.user_id] = profile

            features = self._extract_features(txn, profile)
            reasons = self._apply_rules(txn, features)
            score = min(100, sum(r.points for r in reasons))
            if score >= self.block_threshold:
                action = "block"
            elif score >= self.review_threshold:
                action = "review"
            else:
                action = "approve"

            decision = Decision(
                transaction_id=txn.transaction_id,
                user_id=txn.user_id,
                score=score,
                action=action,
                reasons=reasons,
                features=features,
            )
            self._record(txn, profile, decision)
            self._decisions[txn.transaction_id] = decision
            self._audit.append(self._audit_record(txn, decision))
            return decision

    def profile_snapshot(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            profile = self._profiles.get(user_id)
            if profile is None:
                return None
            amounts = profile.approved_amounts
            return {
                "user_id": user_id,
                "total_attempts": profile.total_attempts,
                "total_approved": profile.total_approved,
                "total_reviewed": profile.total_reviewed,
                "total_blocked": profile.total_blocked,
                "approved_count": len(amounts),
                "approved_amount_mean": round(statistics.fmean(amounts), 2) if amounts else None,
                "approved_amount_max": max(amounts) if amounts else None,
                "known_devices": sorted(profile.known_devices),
                "known_merchant_count": len(profile.known_merchants),
                "last_approved_at": profile.last_approved_at.isoformat() if profile.last_approved_at else None,
            }

    def audit_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(record) for record in self._audit]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            actions = {"approve": 0, "review": 0, "block": 0}
            for decision in self._decisions.values():
                actions[decision.action] += 1
            return {
                "users": len(self._profiles),
                "unique_transactions": len(self._decisions),
                "audit_records": len(self._audit),
                "actions": actions,
                "review_threshold": self.review_threshold,
                "block_threshold": self.block_threshold,
            }

    # -- feature extraction ----------------------------------------------

    def _extract_features(self, txn: Transaction, profile: UserProfile) -> dict[str, Any]:
        now = txn.timestamp
        profile.prune(now)
        attempts = list(profile.attempts)

        def in_window(minutes: float) -> list[_Attempt]:
            cutoff = now - timedelta(minutes=minutes)
            return [a for a in attempts if cutoff <= a.timestamp <= now]

        last_10m = in_window(10)
        last_60m = in_window(60)
        micro_60m = [a for a in last_60m if a.amount < 2.0]

        amounts = profile.approved_amounts
        if len(amounts) >= 3:
            mean = statistics.fmean(amounts)
            # Spending is heavily right-skewed, so the z-score is computed on
            # log-amounts; a raw-amount z-score flags ordinary large purchases.
            log_amounts = [math.log(a) for a in amounts]
            log_mean = statistics.fmean(log_amounts)
            log_stdev = statistics.pstdev(log_amounts) or 0.5
            z_score = (math.log(txn.amount) - log_mean) / max(log_stdev, 0.25)
            amount_ratio = txn.amount / mean if mean > 0 else 0.0
        elif amounts:
            mean = statistics.fmean(amounts)
            z_score = 0.0
            amount_ratio = txn.amount / mean if mean > 0 else 0.0
        else:
            mean = 0.0
            z_score = 0.0
            amount_ratio = 0.0

        distance_km = None
        speed_kmh = None
        if profile.last_approved_at is not None:
            distance_km = haversine_km(
                profile.last_approved_lat, profile.last_approved_lon,  # type: ignore[arg-type]
                txn.latitude, txn.longitude,
            )
            hours = (now - profile.last_approved_at).total_seconds() / 3600.0
            if hours > 0:
                speed_kmh = distance_km / hours
            elif distance_km > 1.0:
                speed_kmh = float("inf")

        seconds_since_last_attempt = None
        if attempts:
            seconds_since_last_attempt = (now - attempts[-1].timestamp).total_seconds()

        return {
            "count_prev_10m": len(last_10m),
            "count_prev_60m": len(last_60m),
            "sum_prev_60m": round(sum(a.amount for a in last_60m), 2),
            "micro_count_prev_60m": len(micro_60m),
            "seconds_since_last_attempt": (
                round(seconds_since_last_attempt, 1) if seconds_since_last_attempt is not None else None
            ),
            "approved_history_count": len(amounts),
            "approved_amount_mean": round(mean, 2) if amounts else None,
            "amount_log_z_score": round(z_score, 2),
            "amount_ratio_to_mean": round(amount_ratio, 2),
            "distance_from_last_approved_km": round(distance_km, 1) if distance_km is not None else None,
            "implied_speed_kmh": (
                round(speed_kmh, 1) if speed_kmh is not None and math.isfinite(speed_kmh) else speed_kmh
            ),
            "is_new_device": bool(profile.known_devices) and txn.device_id not in profile.known_devices,
            "is_new_merchant": bool(profile.known_merchants) and txn.merchant_id not in profile.known_merchants,
            "hour_utc": now.hour,
            "is_micro_charge": txn.amount < 2.0,
        }

    # -- rules -------------------------------------------------------------

    def _apply_rules(self, txn: Transaction, f: dict[str, Any]) -> list[Reason]:
        reasons: list[Reason] = []

        count_10m = f["count_prev_10m"]
        if count_10m >= 6:
            reasons.append(Reason("VELOCITY_BURST_10M", 40, f"{count_10m} attempts in previous 10 minutes"))
        elif count_10m >= 4:
            reasons.append(Reason("VELOCITY_BURST_10M", 25, f"{count_10m} attempts in previous 10 minutes"))
        elif count_10m >= 2:
            reasons.append(Reason("VELOCITY_ELEVATED_10M", 10, f"{count_10m} attempts in previous 10 minutes"))

        count_60m = f["count_prev_60m"]
        if count_60m >= 10:
            reasons.append(Reason("VELOCITY_HIGH_60M", 20, f"{count_60m} attempts in previous 60 minutes"))
        elif count_60m >= 6:
            reasons.append(Reason("VELOCITY_ELEVATED_60M", 10, f"{count_60m} attempts in previous 60 minutes"))

        if f["sum_prev_60m"] >= 3000:
            reasons.append(Reason("SPEND_VELOCITY_60M", 15, f"${f['sum_prev_60m']:.2f} attempted in previous 60 minutes"))
        elif f["sum_prev_60m"] >= 1500:
            reasons.append(Reason("SPEND_VELOCITY_60M", 8, f"${f['sum_prev_60m']:.2f} attempted in previous 60 minutes"))

        z = f["amount_log_z_score"]
        ratio = f["amount_ratio_to_mean"]
        if f["approved_history_count"] >= 3:
            if z >= 4 or ratio >= 10:
                reasons.append(Reason("AMOUNT_ANOMALY_EXTREME", 30,
                                      f"amount is {ratio:.1f}x the user's approved mean (log-z={z:.1f})"))
            elif z >= 3 or ratio >= 5:
                reasons.append(Reason("AMOUNT_ANOMALY_HIGH", 20,
                                      f"amount is {ratio:.1f}x the user's approved mean (log-z={z:.1f})"))
            elif z >= 2.2 or ratio >= 3:
                reasons.append(Reason("AMOUNT_ANOMALY_ELEVATED", 10,
                                      f"amount is {ratio:.1f}x the user's approved mean (log-z={z:.1f})"))

        speed = f["implied_speed_kmh"]
        distance = f["distance_from_last_approved_km"]
        if speed is not None and distance is not None and distance >= 100:
            if speed > 900:
                reasons.append(Reason("IMPOSSIBLE_TRAVEL", 35,
                                      f"{distance:.0f} km from last approved location implies {speed:.0f} km/h"))
            elif speed > 500:
                reasons.append(Reason("UNUSUAL_TRAVEL_SPEED", 20,
                                      f"{distance:.0f} km from last approved location implies {speed:.0f} km/h"))

        if f["is_new_device"]:
            reasons.append(Reason("NEW_DEVICE", 15, "device has no previously approved transaction"))

        if txn.merchant_category in HIGH_RISK_CATEGORIES:
            reasons.append(Reason("HIGH_RISK_MERCHANT_CATEGORY", 15,
                                  f"merchant category '{txn.merchant_category}' is high risk"))
        elif txn.merchant_category in MEDIUM_RISK_CATEGORIES:
            reasons.append(Reason("MEDIUM_RISK_MERCHANT_CATEGORY", 7,
                                  f"merchant category '{txn.merchant_category}' is medium risk"))

        micro_prev = f["micro_count_prev_60m"]
        if f["is_micro_charge"] and micro_prev >= 4:
            reasons.append(Reason("CARD_TESTING_PATTERN", 40,
                                  f"{micro_prev} micro-charges (<$2) in previous 60 minutes"))
        elif f["is_micro_charge"] and micro_prev >= 2:
            reasons.append(Reason("CARD_TESTING_PATTERN", 25,
                                  f"{micro_prev} micro-charges (<$2) in previous 60 minutes"))
        elif f["is_micro_charge"] and micro_prev >= 1:
            reasons.append(Reason("REPEATED_MICRO_CHARGE", 10,
                                  f"{micro_prev} micro-charge(s) (<$2) in previous 60 minutes"))

        if 0 <= f["hour_utc"] <= 4:
            reasons.append(Reason("OFF_HOURS", 10, f"transaction at {f['hour_utc']:02d}:00 UTC, outside typical hours"))

        if txn.amount >= 5000:
            reasons.append(Reason("VERY_LARGE_AMOUNT", 20, f"amount ${txn.amount:.2f} is very large"))
        elif txn.amount >= 2000:
            reasons.append(Reason("LARGE_AMOUNT", 10, f"amount ${txn.amount:.2f} is large"))

        if f["is_new_merchant"]:
            reasons.append(Reason("NEW_MERCHANT", 5, "merchant has no previously approved transaction"))

        # Deterministic, most-severe-first ordering for explainability.
        reasons.sort(key=lambda r: (-r.points, r.code))
        return reasons

    # -- bookkeeping --------------------------------------------------------

    def _record(self, txn: Transaction, profile: UserProfile, decision: Decision) -> None:
        profile.attempts.append(_Attempt(timestamp=txn.timestamp, amount=txn.amount))
        profile.total_attempts += 1
        if decision.action == "approve":
            profile.total_approved += 1
            # A micro-charge (< $2) must not establish device/merchant trust or
            # enter the amount profile: that is exactly how card-testing probes
            # would otherwise whitelist the attacker's device.
            if txn.amount >= 2.0:
                profile.approved_amounts.append(txn.amount)
                profile.known_devices.add(txn.device_id)
                profile.known_merchants.add(txn.merchant_id)
            profile.last_approved_at = txn.timestamp
            profile.last_approved_lat = txn.latitude
            profile.last_approved_lon = txn.longitude
        elif decision.action == "review":
            profile.total_reviewed += 1
        else:
            profile.total_blocked += 1

    @staticmethod
    def _audit_record(txn: Transaction, decision: Decision) -> dict[str, Any]:
        return {
            "transaction_id": txn.transaction_id,
            "user_id": txn.user_id,
            "amount": txn.amount,
            "currency": txn.currency,
            "timestamp": txn.timestamp.isoformat(),
            "merchant_id": txn.merchant_id,
            "merchant_category": txn.merchant_category,
            "score": decision.score,
            "action": decision.action,
            "reason_codes": [r.code for r in decision.reasons],
            "idempotent_replay": decision.idempotent_replay,
        }
