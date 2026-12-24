"""Input-validation and synthetic-generator tests."""

import math
import unittest
from datetime import datetime, timezone

from payshield.generator import FRAUD_PATTERNS, generate_dataset
from payshield.models import Transaction, ValidationError

VALID = {
    "transaction_id": "t1",
    "user_id": "alice",
    "amount": 49.99,
    "timestamp": "2026-12-10T10:00:00Z",
    "latitude": 40.7128,
    "longitude": -74.0060,
    "device_id": "alice_phone",
    "merchant_id": "grocer_1",
    "merchant_category": "groceries",
}


def build(**overrides):
    payload = dict(VALID)
    payload.update(overrides)
    return Transaction.from_dict(payload)


class TestValidation(unittest.TestCase):
    def test_valid_payload_round_trips(self):
        txn = build()
        self.assertEqual(txn.amount, 49.99)
        self.assertEqual(txn.currency, "USD")
        again = Transaction.from_dict(txn.to_dict())
        self.assertEqual(again.transaction_id, txn.transaction_id)
        self.assertEqual(again.timestamp, txn.timestamp)

    def test_epoch_and_offset_timestamps_accepted(self):
        epoch = build(timestamp=1765360800)
        self.assertEqual(epoch.timestamp.tzinfo, timezone.utc)
        offset = build(timestamp="2026-12-10T15:30:00+05:30")
        self.assertEqual(offset.timestamp.hour, 10)  # converted to UTC

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValidationError):
            build(timestamp="2026-12-10T10:00:00")

    def test_garbage_timestamp_rejected(self):
        with self.assertRaises(ValidationError):
            build(timestamp="not-a-time")

    def test_non_positive_amounts_rejected(self):
        for amount in (0, -5, -0.01):
            with self.subTest(amount=amount):
                with self.assertRaises(ValidationError):
                    build(amount=amount)

    def test_non_finite_and_bool_amounts_rejected(self):
        for amount in (math.nan, math.inf, -math.inf, True, "50"):
            with self.subTest(amount=amount):
                with self.assertRaises(ValidationError):
                    build(amount=amount)

    def test_amount_above_cap_rejected(self):
        with self.assertRaises(ValidationError):
            build(amount=1_000_001)

    def test_coordinate_ranges_enforced(self):
        for field, value in [("latitude", 91), ("latitude", -90.1),
                             ("longitude", 181), ("longitude", -180.5)]:
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError):
                    build(**{field: value})

    def test_currency_and_category_and_channel_validated(self):
        with self.assertRaises(ValidationError):
            build(currency="US")
        with self.assertRaises(ValidationError):
            build(currency="US1")
        with self.assertRaises(ValidationError):
            build(merchant_category="Gift Cards!")
        with self.assertRaises(ValidationError):
            build(channel="carrier_pigeon")
        self.assertEqual(build(currency="inr").currency, "INR")

    def test_missing_and_unknown_fields_rejected(self):
        payload = dict(VALID)
        del payload["amount"]
        with self.assertRaises(ValidationError):
            Transaction.from_dict(payload)
        with self.assertRaises(ValidationError):
            build(card_number="4111111111111111")  # no card data accepted, ever
        with self.assertRaises(ValidationError):
            Transaction.from_dict(["not", "an", "object"])

    def test_empty_and_overlong_ids_rejected(self):
        with self.assertRaises(ValidationError):
            build(user_id="   ")
        with self.assertRaises(ValidationError):
            build(transaction_id="x" * 129)

    def test_invalid_label_rejected(self):
        with self.assertRaises(ValidationError):
            Transaction(label=2, timestamp=datetime(2026, 12, 10, tzinfo=timezone.utc),
                        transaction_id="t", user_id="u", amount=10, latitude=0, longitude=0,
                        device_id="d", merchant_id="m", merchant_category="groceries")


class TestGenerator(unittest.TestCase):
    def test_exact_size_and_fraud_count(self):
        txns = generate_dataset(total=2000, fraud_rate=0.06, seed=42)
        self.assertEqual(len(txns), 2000)
        self.assertEqual(sum(t.label for t in txns), 120)

    def test_chronological_with_unique_ids(self):
        txns = generate_dataset(total=1500, seed=7)
        timestamps = [t.timestamp for t in txns]
        self.assertEqual(timestamps, sorted(timestamps))
        self.assertEqual(len({t.transaction_id for t in txns}), len(txns))

    def test_deterministic_per_seed(self):
        first = generate_dataset(total=1000, seed=99)
        second = generate_dataset(total=1000, seed=99)
        self.assertEqual(
            [(t.transaction_id, t.amount, t.timestamp) for t in first],
            [(t.transaction_id, t.amount, t.timestamp) for t in second],
        )
        other = generate_dataset(total=1000, seed=100)
        self.assertNotEqual([t.amount for t in first], [t.amount for t in other])

    def test_all_fraud_patterns_present_and_balanced(self):
        txns = generate_dataset(total=5000, seed=42)
        patterns = {}
        for txn in txns:
            if txn.label == 1:
                patterns[txn.pattern] = patterns.get(txn.pattern, 0) + 1
        self.assertEqual(set(patterns), set(FRAUD_PATTERNS))
        for pattern, count in patterns.items():
            self.assertGreater(count, 25, pattern)

    def test_card_testing_amounts_are_micro_charges(self):
        txns = generate_dataset(total=3000, seed=3)
        micro = [t for t in txns if t.pattern == "card_testing"]
        self.assertTrue(micro)
        self.assertTrue(all(t.amount < 2.0 for t in micro))

    def test_legitimate_traffic_is_not_trivially_clean(self):
        # Legit traffic must contain some risky-looking signals, otherwise the
        # evaluation would overstate precision.
        txns = generate_dataset(total=5000, seed=42)
        legit = [t for t in txns if t.label == 0]
        self.assertTrue(any(t.merchant_category in
                            {"crypto_exchange", "gift_cards", "gambling"} for t in legit))
        self.assertTrue(any(t.timestamp.hour <= 4 for t in legit))
        self.assertTrue(any(t.amount > 500 for t in legit))

    def test_invalid_generator_arguments(self):
        with self.assertRaises(ValueError):
            generate_dataset(total=50)
        with self.assertRaises(ValueError):
            generate_dataset(fraud_rate=0)
        with self.assertRaises(ValueError):
            generate_dataset(fraud_rate=0.9)


if __name__ == "__main__":
    unittest.main()
