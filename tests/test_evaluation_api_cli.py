"""Evaluation-math, HTTP API, CLI and dashboard tests."""

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path

from payshield.api import make_handler
from payshield.cli import main
from payshield.dashboard import build_dashboard_data, write_dashboard
from payshield.engine import RiskEngine
from payshield.evaluation import confusion_metrics, evaluate_transactions, run_evaluation
from payshield.generator import generate_dataset

PAYLOAD = {
    "transaction_id": "api_1",
    "user_id": "alice",
    "amount": 42.50,
    "timestamp": "2026-12-10T10:00:00Z",
    "latitude": 40.7128,
    "longitude": -74.0060,
    "device_id": "alice_phone",
    "merchant_id": "grocer_1",
    "merchant_category": "groceries",
}


class TestEvaluationMath(unittest.TestCase):
    def test_confusion_metrics_known_values(self):
        metrics = confusion_metrics(tp=80, fp=20, tn=880, fn=20)
        self.assertEqual(metrics["precision"], 0.8)
        self.assertEqual(metrics["recall"], 0.8)
        self.assertEqual(metrics["f1"], 0.8)
        self.assertAlmostEqual(metrics["false_positive_rate"], 20 / 900, places=4)
        self.assertEqual(metrics["accuracy"], 0.96)

    def test_confusion_metrics_zero_division_safe(self):
        metrics = confusion_metrics(tp=0, fp=0, tn=10, fn=0)
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1"], 0.0)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_evaluate_transactions_structure_and_sums(self):
        txns = generate_dataset(total=1000, seed=42)
        result = evaluate_transactions(txns)
        self.assertEqual(result["transactions"], 1000)
        self.assertEqual(sum(result["action_split"].values()), 1000)
        flagged = result["flagged_review_or_block"]
        self.assertEqual(flagged["tp"] + flagged["fn"], result["fraud_transactions"])
        self.assertEqual(flagged["fp"] + flagged["tn"], result["legit_transactions"])
        self.assertGreater(result["latency"]["throughput_txns_per_sec"], 0)

    def test_engine_never_reads_labels(self):
        # Same stream with labels stripped must produce identical decisions:
        # labels exist for evaluation only.
        txns = generate_dataset(total=800, seed=5)
        labelled = evaluate_transactions(txns)
        from payshield.models import Transaction
        stripped = [
            Transaction(transaction_id=t.transaction_id, user_id=t.user_id, amount=t.amount,
                        timestamp=t.timestamp, latitude=t.latitude, longitude=t.longitude,
                        device_id=t.device_id, merchant_id=t.merchant_id,
                        merchant_category=t.merchant_category, currency=t.currency,
                        channel=t.channel)
            for t in txns
        ]
        unlabelled = evaluate_transactions(stripped)
        self.assertEqual(labelled["action_split"], unlabelled["action_split"])

    def test_run_evaluation_reports_dataset_config(self):
        result = run_evaluation(total=1000, fraud_rate=0.1, seed=11)
        self.assertEqual(result["dataset"], {"total_requested": 1000, "fraud_rate": 0.1, "seed": 11})
        self.assertEqual(result["fraud_transactions"], 100)


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RiskEngine()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.engine))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, content_type="application/json"):
        data = None
        headers = {}
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            headers["Content-Type"] = content_type
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_health(self):
        status, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")

    def test_score_approves_normal_transaction(self):
        status, body = self.request("POST", "/score", PAYLOAD)
        self.assertEqual(status, 200)
        self.assertEqual(body["action"], "approve")
        self.assertEqual(body["score"], 0)
        self.assertFalse(body["idempotent_replay"])

    def test_score_is_idempotent_over_http(self):
        payload = dict(PAYLOAD, transaction_id="api_dup")
        _, first = self.request("POST", "/score", payload)
        _, second = self.request("POST", "/score", payload)
        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(first["score"], second["score"])

    def test_score_rejects_invalid_payloads(self):
        status, body = self.request("POST", "/score", dict(PAYLOAD, amount=-10))
        self.assertEqual(status, 400)
        self.assertIn("amount", body["error"])
        status, _ = self.request("POST", "/score", b"{not json")
        self.assertEqual(status, 400)
        status, _ = self.request("POST", "/score", dict(PAYLOAD, card_number="4111"))
        self.assertEqual(status, 400)

    def test_score_requires_json_content_type(self):
        status, _ = self.request("POST", "/score", PAYLOAD, content_type="text/plain")
        self.assertEqual(status, 415)

    def test_oversized_body_rejected(self):
        status, _ = self.request("POST", "/score", b"x" * 20_000)
        self.assertEqual(status, 413)

    def test_profile_and_audit_endpoints(self):
        self.request("POST", "/score", dict(PAYLOAD, transaction_id="api_profile"))
        status, body = self.request("GET", "/profile/alice")
        self.assertEqual(status, 200)
        self.assertEqual(body["user_id"], "alice")
        status, _ = self.request("GET", "/profile/ghost")
        self.assertEqual(status, 404)
        status, body = self.request("GET", "/audit?limit=5")
        self.assertEqual(status, 200)
        self.assertLessEqual(body["count"], 5)
        status, _ = self.request("GET", "/audit?limit=abc")
        self.assertEqual(status, 400)

    def test_unknown_route_404(self):
        status, _ = self.request("GET", "/nope")
        self.assertEqual(status, 404)
        status, _ = self.request("POST", "/nope", PAYLOAD)
        self.assertEqual(status, 404)


class TestCliAndDashboard(unittest.TestCase):
    def run_cli(self, argv):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exit_code = main(argv)
        return exit_code, buffer.getvalue()

    def test_evaluate_json_output(self):
        exit_code, output = self.run_cli(["evaluate", "--count", "1000", "--json"])
        self.assertEqual(exit_code, 0)
        result = json.loads(output)
        self.assertEqual(result["transactions"], 1000)
        self.assertIn("precision", result["flagged_review_or_block"])

    def test_demo_output_summarises_metrics(self):
        exit_code, output = self.run_cli(["demo", "--count", "1000", "--show", "3"])
        self.assertEqual(exit_code, 0)
        self.assertIn("PayShield demo", output)
        self.assertIn("precision=", output)
        self.assertIn("Throughput", output)

    def test_score_command(self):
        exit_code, output = self.run_cli(["score", json.dumps(PAYLOAD)])
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output)["action"], "approve")

    def test_score_command_invalid_json_returns_error_code(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(main(["score", "{oops"]), 2)

    def test_dashboard_data_histogram_sums_to_total(self):
        data = build_dashboard_data(total=1000, seed=42)
        self.assertEqual(sum(b["count"] for b in data["score_histogram"]), 1000)
        self.assertTrue(data["transactions"])
        self.assertTrue(all("reasons" in row for row in data["transactions"]))

    def test_dashboard_file_is_self_contained(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = write_dashboard(Path(tmp) / "index.html", total=1000, seed=42)
            html = target.read_text(encoding="utf-8")
        self.assertIn("PayShield", html)
        self.assertNotIn('src="http', html)
        self.assertNotIn('href="http', html)
        self.assertNotIn("__PAYSHIELD_DATA__", html)


if __name__ == "__main__":
    unittest.main()
