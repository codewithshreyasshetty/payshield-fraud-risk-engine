"""Offline evaluation of the engine on labelled synthetic data.

A transaction counts as *flagged* when the engine returns ``review`` or
``block``; ``block``-only metrics are reported separately. Latency is measured
per ``decide()`` call with ``time.perf_counter``.
"""

from __future__ import annotations

import gc
import statistics
import time
from collections import Counter, defaultdict
from typing import Any

from .engine import RiskEngine
from .generator import generate_dataset
from .models import Transaction


def confusion_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    accuracy = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "accuracy": round(accuracy, 4),
    }


def evaluate_transactions(txns: list[Transaction], engine: RiskEngine | None = None) -> dict[str, Any]:
    engine = engine or RiskEngine()
    latencies_ms: list[float] = []
    decisions = []
    gc.disable()  # keep GC pauses out of the latency measurement
    try:
        start = time.perf_counter()
        for txn in txns:
            t0 = time.perf_counter()
            decision = engine.decide(txn)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            decisions.append(decision)
        elapsed = time.perf_counter() - start
    finally:
        gc.enable()

    def counts(positive_actions: set[str]) -> tuple[int, int, int, int]:
        tp = fp = tn = fn = 0
        for txn, decision in zip(txns, decisions):
            predicted = decision.action in positive_actions
            actual = txn.label == 1
            if predicted and actual:
                tp += 1
            elif predicted and not actual:
                fp += 1
            elif not predicted and actual:
                fn += 1
            else:
                tn += 1
        return tp, fp, tn, fn

    flag_tp, flag_fp, flag_tn, flag_fn = counts({"review", "block"})
    block_tp, block_fp, block_tn, block_fn = counts({"block"})
    action_split = Counter(d.action for d in decisions)

    pattern_total: Counter[str] = Counter()
    pattern_flagged: Counter[str] = Counter()
    pattern_blocked: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    for txn, decision in zip(txns, decisions):
        for reason in decision.reasons:
            reason_counts[reason.code] += 1
        if txn.label == 1 and txn.pattern:
            pattern_total[txn.pattern] += 1
            if decision.action in {"review", "block"}:
                pattern_flagged[txn.pattern] += 1
            if decision.action == "block":
                pattern_blocked[txn.pattern] += 1

    pattern_recall = {
        pattern: {
            "total": pattern_total[pattern],
            "flagged": pattern_flagged[pattern],
            "blocked": pattern_blocked[pattern],
            "flagged_rate": round(pattern_flagged[pattern] / pattern_total[pattern], 4)
            if pattern_total[pattern] else 0.0,
        }
        for pattern in sorted(pattern_total)
    }

    sorted_latency = sorted(latencies_ms)
    p95_index = min(len(sorted_latency) - 1, int(0.95 * len(sorted_latency))) if sorted_latency else 0
    return {
        "transactions": len(txns),
        "fraud_transactions": sum(1 for t in txns if t.label == 1),
        "legit_transactions": sum(1 for t in txns if t.label == 0),
        "action_split": {action: action_split.get(action, 0) for action in ("approve", "review", "block")},
        "flagged_review_or_block": {
            "tp": flag_tp, "fp": flag_fp, "tn": flag_tn, "fn": flag_fn,
            **confusion_metrics(flag_tp, flag_fp, flag_tn, flag_fn),
        },
        "blocked_only": {
            "tp": block_tp, "fp": block_fp, "tn": block_tn, "fn": block_fn,
            **confusion_metrics(block_tp, block_fp, block_tn, block_fn),
        },
        "pattern_recall": pattern_recall,
        "top_reason_codes": dict(reason_counts.most_common(10)),
        "latency": {
            "mean_ms": round(statistics.fmean(latencies_ms), 4) if latencies_ms else 0.0,
            "p95_ms": round(sorted_latency[p95_index], 4) if sorted_latency else 0.0,
            "max_ms": round(max(latencies_ms), 4) if latencies_ms else 0.0,
            "throughput_txns_per_sec": round(len(txns) / elapsed, 1) if elapsed > 0 else 0.0,
            "total_seconds": round(elapsed, 4),
        },
    }


def run_evaluation(total: int = 5000, fraud_rate: float = 0.06, seed: int = 42) -> dict[str, Any]:
    txns = generate_dataset(total=total, fraud_rate=fraud_rate, seed=seed)
    result = evaluate_transactions(txns)
    result["dataset"] = {"total_requested": total, "fraud_rate": fraud_rate, "seed": seed}
    return result
