"""Small stdlib HTTP API for PayShield (demo/local use).

Endpoints
---------
GET  /health          -> {"status": "ok", ...engine stats}
POST /score           -> score one transaction JSON object, return the decision
GET  /profile/<user>  -> per-user profile snapshot
GET  /audit?limit=N   -> most recent audit records

Security notes: binds to 127.0.0.1 by default, request bodies are size-capped,
payloads are strictly validated, and there is no authentication — do not expose
this demo server to a network. It stores no secrets and no card data.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .engine import RiskEngine
from .models import Transaction, ValidationError

MAX_BODY_BYTES = 16_384


def make_handler(engine: RiskEngine) -> type[BaseHTTPRequestHandler]:
    class PayShieldHandler(BaseHTTPRequestHandler):
        server_version = "PayShield/1.0"

        # -- helpers -----------------------------------------------------
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib name
            pass  # keep demo output clean; audit log holds the record

        # -- routes --------------------------------------------------------
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(200, {"status": "ok", **engine.stats()})
            elif path.startswith("/profile/"):
                user_id = unquote(path[len("/profile/"):])
                snapshot = engine.profile_snapshot(user_id)
                if snapshot is None:
                    self._send_json(404, {"error": f"unknown user: {user_id}"})
                else:
                    self._send_json(200, snapshot)
            elif path == "/audit":
                raw_limit = parse_qs(parsed.query).get("limit", ["50"])[0]
                try:
                    limit = max(1, min(500, int(raw_limit)))
                except ValueError:
                    self._send_json(400, {"error": "limit must be an integer"})
                    return
                records = engine.audit_log()[-limit:]
                self._send_json(200, {"count": len(records), "records": records})
            elif path == "/":
                self._send_json(200, {
                    "service": "PayShield fraud & risk scoring (demo)",
                    "endpoints": ["GET /health", "POST /score", "GET /profile/<user_id>", "GET /audit?limit=N"],
                })
            else:
                self._send_json(404, {"error": f"not found: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path.rstrip("/") != "/score":
                self._send_json(404, {"error": f"not found: {parsed.path}"})
                return
            content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip()
            if content_type != "application/json":
                self._send_json(415, {"error": "Content-Type must be application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length <= 0:
                self._send_json(400, {"error": "request body is empty"})
                return
            if length > MAX_BODY_BYTES:
                self._send_json(413, {"error": f"request body exceeds {MAX_BODY_BYTES} bytes"})
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "request body is not valid JSON"})
                return
            try:
                txn = Transaction.from_dict(payload)
            except ValidationError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            decision = engine.decide(txn)
            self._send_json(200, decision.to_dict())

    return PayShieldHandler


def serve(host: str = "127.0.0.1", port: int = 8080, engine: RiskEngine | None = None) -> None:
    engine = engine or RiskEngine()
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"PayShield API listening on http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
