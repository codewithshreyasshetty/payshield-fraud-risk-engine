"""Engine rule, boundary, idempotency and profile-state tests."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from payshield.engine import RiskEngine, haversine_km
from payshield.models import Transaction

BASE = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)
NYC = (40.7128, -74.0060)
LONDON = (51.5074, -0.1278)
_counter = [0]


def make_txn(**overrides):
    _counter[0] += 1
    fields = dict(
        transaction_id=f"test_{_counter[0]:04d}",
        user_id="alice",
        amount=50.0,
        timestamp=BASE,
        latitude=NYC[0],
        longitude=NYC[1],
        device_id="alice_phone",
        merchant_id="grocer_1",
        merchant_category="groceries",
    )
    fields.update(overrides)
    return Transaction(**fields)


def seeded_engine(amounts=(20, 40, 60, 90, 140)):
    """Engine where alice has approved history (mean amount 70) at NYC."""
    engine = RiskEngine()
    for i, amount in enumerate(amounts):
        decision = engine.decide(make_txn(
            amount=float(amount),
            timestamp=BASE - timedelta(days=len(amounts) - i),
        ))
        assert decision.action == "approve", decision
    return engine


def codes(decision):
    return [r.code for r in decision.reasons]


class TestScoringBasics(unittest.TestCase):
    def test_first_normal_transaction_approves_with_zero_score(self):
        decision = RiskEngine().decide(make_txn())
        self.assertEqual(decision.action, "approve")
        self.assertEqual(decision.score, 0)
        self.assertEqual(decision.reasons, [])

    def test_score_is_capped_at_100(self):
        engine = seeded_engine()
        decision = engine.decide(make_txn(
            amount=9000.0, device_id="attacker", merchant_id="unknown",
            merchant_category="crypto_exchange",
            latitude=LONDON[0], longitude=LONDON[1],
            timestamp=BASE - timedelta(days=1) + timedelta(minutes=20),
        ))
        self.assertEqual(decision.score, 100)
        self.assertEqual(decision.action, "block")
        self.assertGreater(sum(r.points for r in decision.reasons), 100)

    def test_review_threshold_boundary_exactly_30(self):
        engine = seeded_engine()
        decision = engine.decide(make_txn(amount=800.0))  # 11.4x mean -> +30 only
        self.assertEqual(decision.score, 30)
        self.assertEqual(decision.action, "review")
        self.assertEqual(codes(decision), ["AMOUNT_ANOMALY_EXTREME"])

    def test_block_threshold_boundary_exactly_70(self):
        engine = seeded_engine()
        engine.decide(make_txn(timestamp=BASE))  # last approved: NYC 10:00
        decision = engine.decide(make_txn(
            amount=400.0, device_id="new_device",  # amount high +20, new device +15
            latitude=LONDON[0], longitude=LONDON[1],  # impossible travel +35
            timestamp=BASE + timedelta(minutes=30),
        ))
        self.assertEqual(decision.score, 70)
        self.assertEqual(decision.action, "block")

    def test_just_below_review_threshold_approves(self):
        engine = seeded_engine()
        decision = engine.decide(make_txn(
            device_id="new_device",  # +15
            timestamp=BASE.replace(hour=2) + timedelta(days=1),  # off-hours +10
        ))
        self.assertEqual(decision.score, 25)
        self.assertEqual(decision.action, "approve")

    def test_custom_thresholds(self):
        engine = RiskEngine(review_threshold=10, block_threshold=20)
        decision = engine.decide(make_txn(merchant_category="crypto_exchange",
                                          timestamp=BASE.replace(hour=2)))
        self.assertEqual(decision.score, 25)
        self.assertEqual(decision.action, "block")

    def test_invalid_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            RiskEngine(review_threshold=70, block_threshold=70)
        with self.assertRaises(ValueError):
            RiskEngine(review_threshold=0, block_threshold=50)

    def test_decide_rejects_raw_dict(self):
        with self.assertRaises(TypeError):
            RiskEngine().decide({"transaction_id": "x"})

    def test_reasons_sorted_and_explainable(self):
        engine = seeded_engine()
        decision = engine.decide(make_txn(
            amount=800.0, device_id="new", merchant_id="new_m",
            merchant_category="gambling",
        ))
        points = [r.points for r in decision.reasons]
        self.assertEqual(points, sorted(points, reverse=True))
        for reason in decision.reasons:
            self.assertTrue(reason.code)
            self.assertGreater(reason.points, 0)
            self.assertTrue(reason.detail)
        self.assertEqual(decision.score, min(100, sum(points)))

    def test_features_are_reported(self):
        engine = seeded_engine()
        decision = engine.decide(make_txn())
        for key in ("count_prev_10m", "count_prev_60m", "sum_prev_60m",
                    "amount_log_z_score", "amount_ratio_to_mean",
                    "distance_from_last_approved_km", "implied_speed_kmh",
                    "is_new_device", "is_new_merchant", "hour_utc"):
            self.assertIn(key, decision.features)


class TestVelocity(unittest.TestCase):
    def test_velocity_burst_escalates(self):
        engine = seeded_engine()
        decisions = [
            engine.decide(make_txn(timestamp=BASE + timedelta(minutes=i)))
            for i in range(7)
        ]
        self.assertEqual(decisions[0].score, 0)
        self.assertIn("VELOCITY_ELEVATED_10M", codes(decisions[2]))  # 2 previous
        self.assertIn("VELOCITY_BURST_10M", codes(decisions[4]))  # 4 previous
        self.assertEqual(decisions[6].features["count_prev_10m"], 6)
        self.assertEqual(decisions[6].score, 50)  # 40 burst + 10 hourly
        self.assertEqual(decisions[6].action, "review")

    def test_velocity_window_expires(self):
        engine = seeded_engine()
        engine.decide(make_txn(timestamp=BASE))
        engine.decide(make_txn(timestamp=BASE + timedelta(minutes=11)))
        decision = engine.decide(make_txn(timestamp=BASE + timedelta(minutes=22)))
        self.assertEqual(decision.features["count_prev_10m"], 0)
        self.assertNotIn("VELOCITY_ELEVATED_10M", codes(decision))

    def test_hourly_velocity_without_burst(self):
        engine = seeded_engine()
        decision = None
        for i in range(7):  # one every 9 minutes: no 10-minute burst
            decision = engine.decide(make_txn(timestamp=BASE + timedelta(minutes=9 * i)))
        self.assertEqual(decision.features["count_prev_60m"], 6)
        self.assertIn("VELOCITY_ELEVATED_60M", codes(decision))
        self.assertNotIn("VELOCITY_BURST_10M", codes(decision))

    def test_spend_velocity(self):
        engine = RiskEngine()
        engine.decide(make_txn(amount=1600.0, timestamp=BASE))
        engine.decide(make_txn(amount=1600.0, timestamp=BASE + timedelta(minutes=20)))
        decision = engine.decide(make_txn(amount=100.0, timestamp=BASE + timedelta(minutes=40)))
        self.assertEqual(decision.features["sum_prev_60m"], 3200.0)
        self.assertIn("SPEND_VELOCITY_60M", codes(decision))


class TestGeoAndAmount(unittest.TestCase):
    def test_haversine_known_distances(self):
        self.assertAlmostEqual(haversine_km(*NYC, *NYC), 0.0, places=6)
        nyc_la = haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
        self.assertTrue(3900 < nyc_la < 4050, nyc_la)
        antipode = haversine_km(0, 0, 0, 180)
        self.assertTrue(19900 < antipode < 20150, antipode)

    def test_impossible_travel_flagged(self):
        engine = seeded_engine()
        engine.decide(make_txn(timestamp=BASE))
        decision = engine.decide(make_txn(
            latitude=LONDON[0], longitude=LONDON[1],
            timestamp=BASE + timedelta(hours=1),
        ))
        self.assertIn("IMPOSSIBLE_TRAVEL", codes(decision))
        self.assertGreater(decision.features["implied_speed_kmh"], 900)

    def test_plausible_travel_not_flagged(self):
        engine = seeded_engine()
        engine.decide(make_txn(timestamp=BASE))
        decision = engine.decide(make_txn(
            latitude=LONDON[0], longitude=LONDON[1],
            timestamp=BASE + timedelta(hours=24),
        ))
        self.assertNotIn("IMPOSSIBLE_TRAVEL", codes(decision))
        self.assertNotIn("UNUSUAL_TRAVEL_SPEED", codes(decision))

    def test_amount_anomaly_tiers(self):
        cases = [(210.0, "AMOUNT_ANOMALY_ELEVATED", 10),
                 (400.0, "AMOUNT_ANOMALY_HIGH", 20),
                 (800.0, "AMOUNT_ANOMALY_EXTREME", 30)]
        for amount, code, points in cases:
            with self.subTest(amount=amount):
                decision = seeded_engine().decide(make_txn(amount=amount))
                self.assertEqual(codes(decision), [code])
                self.assertEqual(decision.score, points)

    def test_normal_amount_no_anomaly(self):
        decision = seeded_engine().decide(make_txn(amount=65.0))
        self.assertEqual(decision.score, 0)

    def test_large_amount_tiers_without_history(self):
        self.assertEqual(RiskEngine().decide(make_txn(amount=2500.0)).score, 10)
        decision = RiskEngine().decide(make_txn(amount=6000.0))
        self.assertEqual(decision.score, 20)
        self.assertIn("VERY_LARGE_AMOUNT", codes(decision))


class TestDeviceMerchantCategory(unittest.TestCase):
    def test_new_device_flagged_known_device_not(self):
        engine = seeded_engine()
        self.assertNotIn("NEW_DEVICE", codes(engine.decide(make_txn())))
        decision = engine.decide(make_txn(device_id="stranger",
                                          timestamp=BASE + timedelta(hours=3)))
        self.assertIn("NEW_DEVICE", codes(decision))

    def test_first_transaction_device_is_not_new(self):
        decision = RiskEngine().decide(make_txn())
        self.assertFalse(decision.features["is_new_device"])

    def test_merchant_category_risk_tiers(self):
        high = RiskEngine().decide(make_txn(merchant_category="crypto_exchange"))
        medium = RiskEngine().decide(make_txn(merchant_category="electronics"))
        normal = RiskEngine().decide(make_txn(merchant_category="groceries"))
        self.assertIn("HIGH_RISK_MERCHANT_CATEGORY", codes(high))
        self.assertEqual(high.score, 15)
        self.assertIn("MEDIUM_RISK_MERCHANT_CATEGORY", codes(medium))
        self.assertEqual(medium.score, 7)
        self.assertEqual(normal.score, 0)

    def test_new_merchant_small_points(self):
        engine = seeded_engine()
        decision = engine.decide(make_txn(merchant_id="brand_new_shop"))
        self.assertEqual(codes(decision), ["NEW_MERCHANT"])
        self.assertEqual(decision.score, 5)

    def test_off_hours_boundaries(self):
        for hour, expected in [(0, True), (4, True), (5, False), (10, False), (23, False)]:
            with self.subTest(hour=hour):
                decision = RiskEngine().decide(make_txn(timestamp=BASE.replace(hour=hour)))
                self.assertEqual("OFF_HOURS" in codes(decision), expected)


class TestCardTesting(unittest.TestCase):
    def test_card_testing_sequence_escalates_to_block(self):
        engine = seeded_engine()
        decisions = [
            engine.decide(make_txn(
                amount=1.0, device_id="attacker", merchant_id="probe_shop",
                merchant_category="subscription",
                timestamp=BASE + timedelta(minutes=2 * i),
            ))
            for i in range(7)
        ]
        self.assertEqual(decisions[0].action, "approve")   # single micro-charge
        self.assertEqual(decisions[1].action, "review")    # repeated micro-charge
        self.assertIn("CARD_TESTING_PATTERN", codes(decisions[2]))
        self.assertEqual(decisions[6].action, "block")

    def test_micro_charge_does_not_establish_device_trust(self):
        engine = seeded_engine()
        engine.decide(make_txn(amount=1.0, device_id="attacker", merchant_id="probe_shop",
                               merchant_category="subscription"))
        snapshot = engine.profile_snapshot("alice")
        self.assertNotIn("attacker", snapshot["known_devices"])
        second = engine.decide(make_txn(amount=1.0, device_id="attacker",
                                        merchant_id="probe_shop",
                                        merchant_category="subscription",
                                        timestamp=BASE + timedelta(minutes=2)))
        self.assertIn("NEW_DEVICE", codes(second))

    def test_single_legit_micro_charge_approves(self):
        engine = seeded_engine()
        decision = engine.decide(make_txn(amount=0.99))
        self.assertEqual(decision.action, "approve")


class TestIdempotencyAndProfiles(unittest.TestCase):
    def test_duplicate_transaction_returns_original_decision(self):
        engine = seeded_engine()
        txn = make_txn(amount=800.0)
        first = engine.decide(txn)
        replay = engine.decide(txn)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.score, first.score)
        self.assertEqual(replay.action, first.action)
        self.assertEqual(codes(replay), codes(first))

    def test_duplicate_does_not_double_count_velocity(self):
        engine = seeded_engine()
        txn = make_txn(timestamp=BASE)
        engine.decide(txn)
        engine.decide(txn)
        engine.decide(txn)
        decision = engine.decide(make_txn(timestamp=BASE + timedelta(minutes=1)))
        self.assertEqual(decision.features["count_prev_10m"], 1)
        snapshot = engine.profile_snapshot("alice")
        self.assertEqual(snapshot["total_attempts"], 5 + 2)  # 5 seed + txn + follow-up

    def test_duplicate_id_with_different_amount_returns_original(self):
        engine = RiskEngine()
        first = engine.decide(make_txn(transaction_id="same-id", amount=50.0))
        replay = engine.decide(make_txn(transaction_id="same-id", amount=9999.0))
        self.assertEqual(replay.score, first.score)
        self.assertTrue(replay.idempotent_replay)

    def test_blocked_attempt_does_not_poison_profile(self):
        engine = seeded_engine()
        engine.decide(make_txn(timestamp=BASE))  # approved in NYC
        mean_before = engine.profile_snapshot("alice")["approved_amount_mean"]
        blocked = engine.decide(make_txn(
            amount=400.0, device_id="attacker",
            latitude=LONDON[0], longitude=LONDON[1],
            timestamp=BASE + timedelta(minutes=30),
        ))
        self.assertEqual(blocked.action, "block")
        snapshot = engine.profile_snapshot("alice")
        self.assertEqual(snapshot["approved_amount_mean"], mean_before)
        self.assertNotIn("attacker", snapshot["known_devices"])
        # Next legitimate NYC purchase must not look like impossible travel.
        legit = engine.decide(make_txn(timestamp=BASE + timedelta(hours=2)))
        self.assertEqual(legit.action, "approve")
        self.assertNotIn("IMPOSSIBLE_TRAVEL", codes(legit))

    def test_review_attempt_does_not_establish_trust(self):
        engine = seeded_engine()
        review = engine.decide(make_txn(amount=800.0, device_id="maybe_attacker"))
        self.assertEqual(review.action, "review")
        self.assertNotIn("maybe_attacker", engine.profile_snapshot("alice")["known_devices"])

    def test_profile_snapshot_and_unknown_user(self):
        engine = seeded_engine()
        snapshot = engine.profile_snapshot("alice")
        self.assertEqual(snapshot["total_approved"], 5)
        self.assertEqual(snapshot["approved_count"], 5)
        self.assertEqual(snapshot["known_devices"], ["alice_phone"])
        self.assertIsNone(engine.profile_snapshot("nobody"))

    def test_audit_log_records_every_decision(self):
        engine = seeded_engine()
        txn = make_txn(amount=800.0)
        engine.decide(txn)
        engine.decide(txn)  # replay is audited too
        audit = engine.audit_log()
        self.assertEqual(len(audit), 7)
        self.assertEqual(audit[-2]["action"], "review")
        self.assertFalse(audit[-2]["idempotent_replay"])
        self.assertTrue(audit[-1]["idempotent_replay"])
        self.assertIn("AMOUNT_ANOMALY_EXTREME", audit[-2]["reason_codes"])

    def test_stats_counts(self):
        engine = seeded_engine()
        engine.decide(make_txn(amount=800.0))
        stats = engine.stats()
        self.assertEqual(stats["unique_transactions"], 6)
        self.assertEqual(stats["actions"], {"approve": 5, "review": 1, "block": 0})

    def test_concurrent_decisions_are_counted_once_each(self):
        engine = RiskEngine()
        txns = [make_txn(user_id=f"user_{i % 10}",
                         timestamp=BASE + timedelta(minutes=i)) for i in range(200)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            decisions = list(pool.map(engine.decide, txns))
        self.assertEqual(len(decisions), 200)
        self.assertEqual(engine.stats()["unique_transactions"], 200)


if __name__ == "__main__":
    unittest.main()
