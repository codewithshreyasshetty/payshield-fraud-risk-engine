# PayShield — Real-Time Payment Fraud & Risk Scoring Engine

PayShield scores payment transactions in real time and returns an
**approve / review / block** decision with a 0–100 risk score and a list of
**explainable reason codes** showing exactly which signals added which points.
It is built with the Python standard library only — no packages to install.

> Synthetic data only. PayShield is a portfolio/learning project, not a
> payment product: it must not be used to process or judge real payments.

## Measured results

From `python3 -m payshield demo --output sample_evaluation.json`
(full output in [`sample_output.txt`](sample_output.txt) and
[`sample_evaluation.json`](sample_evaluation.json)): 5,000 seeded synthetic
transactions (seed 42), 300 labelled fraud (6%) and 4,700 legitimate, scored
in chronological order through one stateful engine. "Flagged" means the
engine returned `review` or `block`.

| Metric | Flagged (review or block) | Blocked only |
| --- | ---: | ---: |
| Precision | 0.8592 | 1.0000 |
| Recall | 0.9767 | 0.5967 |
| F1 | 0.9142 | 0.7474 |
| False-positive rate | 0.0102 | 0.0000 |
| Accuracy | 0.9890 | 0.9758 |
| Confusion (TP / FP / TN / FN) | 293 / 48 / 4,652 / 7 | 179 / 0 / 4,700 / 121 |

Decision split: **approve 4,659 · review 162 · block 179**.

Per fraud pattern (flagged = review or block):

| Pattern | Flagged | Blocked |
| --- | ---: | ---: |
| Amount anomaly | 48 / 48 | 9 |
| Card testing (micro-charges) | 52 / 55 | 29 |
| Impossible travel | 48 / 48 | 48 |
| New-device cashout | 49 / 49 | 36 |
| Off-hours takeover | 49 / 49 | 36 |
| Velocity burst | 47 / 51 | 21 |

Latency on the same run (single process, this machine; expect variation):
mean **0.0597 ms**, p95 **0.0816 ms**, max 0.1469 ms per decision —
**16,697 transactions/sec**.

Seed robustness (same configuration, flagged metrics): F1 was 0.8746
(seed 1), 0.8970 (seed 7), 0.9142 (seed 42), 0.8889 (seed 123) and 0.8970
(seed 2026); precision ranged 0.7919–0.8592 and recall 0.9600–0.9867.

## How it works

```mermaid
flowchart LR
    A[Transaction JSON / object] --> B[Validation<br/>types, ranges, timezone]
    B --> C{transaction_id<br/>seen before?}
    C -- yes --> D[Return original decision<br/>idempotent_replay = true]
    C -- no --> E[Feature extraction<br/>per-user profile state]
    E --> F[Rule engine<br/>named rules, points]
    F --> G[Score 0-100 + reason codes]
    G --> H{Thresholds}
    H -- "< 30" --> I[APPROVE<br/>update profile trust]
    H -- "30-69" --> J[REVIEW<br/>no trust update]
    H -- ">= 70" --> K[BLOCK<br/>no trust update]
    I --> L[Audit log]
    J --> L
    K --> L
```

### Features extracted per transaction

- **Velocity:** attempt counts in the previous 10 and 60 minutes, amount sum
  in the previous 60 minutes, micro-charge count, seconds since last attempt.
- **Amount profile:** ratio to the user's approved mean and a z-score computed
  on **log-amounts** (spending is right-skewed; a raw-amount z-score flags
  ordinary large purchases).
- **Geo:** haversine distance from the last *approved* location and the
  implied travel speed in km/h.
- **Trust signals:** new device, new merchant, merchant-category risk tier,
  off-hours (00:00–04:00 UTC), micro-charge, large-amount tiers.

### Decision thresholds and rule weights

Score is the sum of rule points, capped at 100.
**Approve < 30 · Review 30–69 · Block ≥ 70.**

| Reason code | Points | Trigger |
| --- | ---: | --- |
| `VELOCITY_BURST_10M` | 25 / 40 | ≥4 / ≥6 attempts in previous 10 min |
| `VELOCITY_ELEVATED_10M` | 10 | ≥2 attempts in previous 10 min |
| `VELOCITY_HIGH_60M` / `VELOCITY_ELEVATED_60M` | 20 / 10 | ≥10 / ≥6 attempts in previous 60 min |
| `SPEND_VELOCITY_60M` | 8 / 15 | ≥$1,500 / ≥$3,000 attempted in previous 60 min |
| `AMOUNT_ANOMALY_ELEVATED` / `HIGH` / `EXTREME` | 10 / 20 / 30 | log-z ≥2.2 / 3 / 4 or ≥3× / 5× / 10× approved mean |
| `IMPOSSIBLE_TRAVEL` / `UNUSUAL_TRAVEL_SPEED` | 35 / 20 | implied speed >900 / >500 km/h over ≥100 km |
| `NEW_DEVICE` | 15 | device has no previously approved transaction |
| `HIGH_RISK_MERCHANT_CATEGORY` | 15 | crypto, gift cards, gambling, wire transfer, money order |
| `MEDIUM_RISK_MERCHANT_CATEGORY` | 7 | electronics, jewellery, travel, luxury goods |
| `CARD_TESTING_PATTERN` | 25 / 40 | micro-charge with ≥2 / ≥4 micro-charges in previous 60 min |
| `REPEATED_MICRO_CHARGE` | 10 | micro-charge with 1 previous micro-charge in 60 min |
| `OFF_HOURS` | 10 | 00:00–04:00 UTC |
| `LARGE_AMOUNT` / `VERY_LARGE_AMOUNT` | 10 / 20 | amount ≥$2,000 / ≥$5,000 |
| `NEW_MERCHANT` | 5 | merchant has no previously approved transaction |

### Profile-state rules that matter

- Amount profile, known devices/merchants and last location update **only on
  approve**, so a blocked fraud attempt cannot poison the profile or make the
  next legitimate purchase look like impossible travel.
- A micro-charge (< $2) never establishes device/merchant trust and never
  enters the amount profile — otherwise card-testing probes would whitelist
  the attacker's device.
- Velocity windows count **every** attempt (approved, review or blocked),
  because repeated attempts are themselves the signal.
- **Idempotency:** a repeated `transaction_id` returns the original decision
  flagged `idempotent_replay`, is written to the audit log, and is not
  counted again in any velocity window or profile counter.

### Synthetic data

`payshield/generator.py` builds seeded, labelled data for 100 users: coherent
per-user timelines, home cities, typical spend, known devices/merchants, plus
occasional legitimate new devices, high-risk categories, off-hours purchases,
flights and large amounts — so the evaluation is not trivially separable.
Fraud is injected as six patterns (velocity burst, impossible travel, amount
anomaly, new-device cashout, card testing, off-hours takeover), balanced by
transaction count. Labels exist for evaluation only; the engine never reads
them (a test verifies identical decisions with labels stripped).

## Run it

Requires Python 3.10+. No dependencies, no configuration, no secrets.

```bash
# Demo: score 5,000 synthetic transactions, print flagged decisions + metrics
python3 demo.py
# equivalent: python3 -m payshield demo --count 5000 --seed 42

# Evaluation only (add --json for machine-readable output)
python3 -m payshield evaluate --count 5000 --seed 42

# Dashboard: regenerate the self-contained index.html from a real run
python3 -m payshield dashboard        # then open index.html in a browser

# HTTP API (local demo, binds 127.0.0.1:8080)
python3 -m payshield serve --port 8080
curl -X POST localhost:8080/score -H 'Content-Type: application/json' -d '{
  "transaction_id": "t1", "user_id": "alice", "amount": 42.50,
  "timestamp": "2026-12-10T10:00:00Z", "latitude": 40.7128, "longitude": -74.0060,
  "device_id": "alice_phone", "merchant_id": "grocer_1",
  "merchant_category": "groceries"}'
# GET /health · GET /profile/<user_id> · GET /audit?limit=50

# Score one transaction from the CLI
python3 -m payshield score '{"transaction_id":"t1","user_id":"alice","amount":42.5,
  "timestamp":"2026-12-10T10:00:00Z","latitude":40.7128,"longitude":-74.006,
  "device_id":"alice_phone","merchant_id":"grocer_1","merchant_category":"groceries"}'

# Tests (75 tests, stdlib unittest)
python3 -m unittest discover -s tests -v
```

The committed [`index.html`](index.html) dashboard embeds the results of a
real evaluation run (KPI cards, decision split, score distribution, pattern
detection, reason-code frequency, and a filterable table of scored
transactions with their reason codes). It has no external requests, so it
works from `file://` and on GitHub Pages as-is.

## Project layout

```text
payshield/
  models.py      Transaction/Decision/Reason + strict input validation
  engine.py      Per-user profiles, feature extraction, rule scoring, audit log
  generator.py   Seeded synthetic labelled data (6 fraud patterns)
  evaluation.py  Precision/recall/F1/FPR, pattern recall, latency benchmark
  api.py         Stdlib HTTP API (/score, /health, /profile, /audit)
  dashboard.py   Generates the self-contained index.html dashboard
  cli.py         demo / evaluate / dashboard / serve / score commands
tests/           75 unittest tests (rules, boundaries, idempotency, API, CLI)
index.html       Generated dashboard (real run embedded)
sample_output.txt, sample_evaluation.json   Captured demo run
demo.py          Convenience entry point
```

## Security notes

- No secrets, API keys or card data anywhere; the API rejects unknown fields
  (including anything card-like) and strictly validates types, ranges,
  currency/category formats and timezone-aware timestamps.
- No SQL and no string-built queries — there is no database; state is
  in-memory per process.
- The HTTP API caps request bodies at 16 KB, requires
  `Content-Type: application/json`, returns `X-Content-Type-Options: nosniff`,
  and binds to `127.0.0.1` by default. It has **no authentication** and is a
  local demo only — do not expose it to a network.
- The dashboard contains only synthetic data and no credentials; all values
  are rendered with `textContent`, not `innerHTML`.
- `.env` files are git-ignored; the project needs no environment variables.

## Limitations

- Rules and weights are hand-tuned on the included synthetic generator, so the
  metrics above measure separation on that generator, not on real fraud.
- State is in-memory and single-process: profiles, idempotency keys and the
  audit log are lost on restart, and there is no persistence or sharding.
- Off-hours uses UTC, not the user's local timezone; there is no
  device-fingerprint, IP-reputation, chargeback-feedback or ML component.
- A first-ever transaction has no profile history, so amount/geo/device
  signals cannot fire until the user builds approved history.
- Review decisions do not feed back into trust; a real system would update
  profiles after analyst confirmation.
