"""Command-line interface: demo, evaluate, dashboard, serve, score."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import serve
from .dashboard import write_dashboard
from .engine import RiskEngine
from .evaluation import run_evaluation
from .generator import generate_dataset
from .models import Transaction, ValidationError


def _print_evaluation(result: dict) -> None:
    flagged = result["flagged_review_or_block"]
    blocked = result["blocked_only"]
    latency = result["latency"]
    print(f"Transactions scored : {result['transactions']} "
          f"({result['fraud_transactions']} fraud / {result['legit_transactions']} legitimate)")
    split = result["action_split"]
    print(f"Decision split      : approve={split['approve']}  review={split['review']}  block={split['block']}")
    print(f"Flagged (review+)   : precision={flagged['precision']:.4f}  recall={flagged['recall']:.4f}  "
          f"F1={flagged['f1']:.4f}  FPR={flagged['false_positive_rate']:.4f}")
    print(f"Blocked only        : precision={blocked['precision']:.4f}  recall={blocked['recall']:.4f}  "
          f"F1={blocked['f1']:.4f}  FPR={blocked['false_positive_rate']:.4f}")
    print("Pattern detection (flagged rate):")
    for pattern, stats in result["pattern_recall"].items():
        print(f"  {pattern:<22} {stats['flagged']:>3}/{stats['total']:<3} flagged, {stats['blocked']} blocked")
    print(f"Latency             : mean={latency['mean_ms']} ms  p95={latency['p95_ms']} ms  "
          f"max={latency['max_ms']} ms")
    print(f"Throughput          : {latency['throughput_txns_per_sec']:,.1f} transactions/sec")


def cmd_demo(args: argparse.Namespace) -> int:
    txns = generate_dataset(total=args.count, fraud_rate=args.fraud_rate, seed=args.seed)
    engine = RiskEngine()
    print(f"PayShield demo — scoring {len(txns)} synthetic transactions (seed {args.seed})\n")
    shown = 0
    for txn in txns:
        decision = engine.decide(txn)
        if decision.action != "approve" and shown < args.show:
            shown += 1
            reasons = ", ".join(f"{r.code}(+{r.points})" for r in decision.reasons)
            print(f"{txn.timestamp:%Y-%m-%d %H:%M}  {txn.user_id}  ${txn.amount:>8.2f}  "
                  f"{txn.merchant_category:<16} score={decision.score:>3}  {decision.action.upper():<7} {reasons}")
    print()
    result = run_evaluation(total=args.count, fraud_rate=args.fraud_rate, seed=args.seed)
    _print_evaluation(result)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\nFull evaluation JSON written to {args.output}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    result = run_evaluation(total=args.count, fraud_rate=args.fraud_rate, seed=args.seed)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_evaluation(result)
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    target = write_dashboard(args.output, total=args.count, fraud_rate=args.fraud_rate, seed=args.seed)
    print(f"Dashboard written to {target} ({target.stat().st_size:,} bytes). "
          "Open it in a browser or publish it with GitHub Pages.")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    serve(host=args.host, port=args.port)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    try:
        payload = json.loads(args.json)
        txn = Transaction.from_dict(payload)
    except (json.JSONDecodeError, ValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    decision = RiskEngine().decide(txn)
    print(json.dumps(decision.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="payshield", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_dataset_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--count", type=int, default=5000, help="synthetic transactions (default 5000)")
        p.add_argument("--fraud-rate", type=float, default=0.06, help="labelled fraud share (default 0.06)")
        p.add_argument("--seed", type=int, default=42, help="generator seed (default 42)")

    demo = sub.add_parser("demo", help="score a synthetic stream and print flagged decisions + metrics")
    add_dataset_args(demo)
    demo.add_argument("--show", type=int, default=12, help="flagged decisions to print")
    demo.add_argument("--output", help="also write full evaluation JSON to this path")
    demo.set_defaults(func=cmd_demo)

    evaluate = sub.add_parser("evaluate", help="precision/recall/F1/FPR + latency on labelled synthetic data")
    add_dataset_args(evaluate)
    evaluate.add_argument("--json", action="store_true", help="print JSON instead of a summary")
    evaluate.add_argument("--output", help="also write evaluation JSON to this path")
    evaluate.set_defaults(func=cmd_evaluate)

    dashboard = sub.add_parser("dashboard", help="generate the self-contained index.html dashboard")
    add_dataset_args(dashboard)
    dashboard.add_argument("--output", default="index.html")
    dashboard.set_defaults(func=cmd_dashboard)

    server = sub.add_parser("serve", help="run the local HTTP API (demo, no auth)")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8080)
    server.set_defaults(func=cmd_serve)

    score = sub.add_parser("score", help="score one transaction given as a JSON string")
    score.add_argument("json", help='e.g. \'{"transaction_id":"t1", ...}\'')
    score.set_defaults(func=cmd_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
