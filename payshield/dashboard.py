"""Generate the self-contained static dashboard (``index.html``).

The page embeds the results of a real evaluation run as JSON and renders them
with inline CSS/JS — no CDN, no external requests, no secrets — so it works
from ``file://`` and on GitHub Pages exactly as generated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .engine import RiskEngine
from .evaluation import evaluate_transactions
from .generator import generate_dataset

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PayShield — Payment Fraud &amp; Risk Scoring</title>
<style>
  :root{--bg:#0b1220;--panel:#121c30;--panel2:#16233c;--text:#e8eef7;--muted:#93a4bd;
        --teal:#2dd4bf;--amber:#fbbf24;--red:#f87171;--border:#223354}
  *{box-sizing:border-box}
  body{margin:0;font-family:-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
       background:var(--bg);color:var(--text)}
  header{padding:28px 24px 8px;max-width:1180px;margin:0 auto}
  h1{margin:0;font-size:30px;letter-spacing:.2px}
  h1 .shield{color:var(--teal)}
  .sub{color:var(--muted);margin:8px 0 0;max-width:760px;line-height:1.5}
  main{max-width:1180px;margin:0 auto;padding:18px 24px 40px}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:14px 0}
  .kpi{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
  .kpi .value{font-size:26px;font-weight:700}
  .kpi .label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.08em;margin-top:2px}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;margin:12px 0}
  .panel{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
  .panel h2{margin:0 0 12px;font-size:16px}
  .bar-row{display:grid;grid-template-columns:110px 1fr 52px;align-items:center;gap:10px;margin:7px 0;font-size:13px}
  .bar-track{background:var(--panel2);border-radius:6px;height:14px;overflow:hidden}
  .bar-fill{height:100%;border-radius:6px;background:var(--teal)}
  .bar-fill.review{background:var(--amber)} .bar-fill.block{background:var(--red)}
  .muted{color:var(--muted)} .small{font-size:12px}
  .controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:16px 0 10px}
  .controls button{background:var(--panel);color:var(--text);border:1px solid var(--border);
    border-radius:999px;padding:7px 16px;cursor:pointer;font-size:13px}
  .controls button.active{background:var(--teal);color:#06231f;border-color:var(--teal);font-weight:700}
  .controls input{background:var(--panel);color:var(--text);border:1px solid var(--border);
    border-radius:999px;padding:7px 14px;font-size:13px;min-width:200px}
  table{width:100%;border-collapse:collapse;font-size:13px}
  th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--border);vertical-align:top}
  th{color:var(--muted);text-transform:uppercase;font-size:11px;letter-spacing:.07em}
  .badge{display:inline-block;padding:2px 10px;border-radius:999px;font-weight:700;font-size:11px;text-transform:uppercase}
  .badge.approve{background:rgba(45,212,191,.15);color:var(--teal)}
  .badge.review{background:rgba(251,191,36,.15);color:var(--amber)}
  .badge.block{background:rgba(248,113,113,.15);color:var(--red)}
  .scorebar{width:74px;height:8px;background:var(--panel2);border-radius:5px;overflow:hidden;display:inline-block;vertical-align:middle;margin-right:6px}
  .scorefill{height:100%}
  .chip{display:inline-block;background:var(--panel2);border:1px solid var(--border);border-radius:6px;
    padding:1px 7px;margin:1px 2px 1px 0;font-size:11px;color:var(--muted)}
  footer{max-width:1180px;margin:0 auto;padding:0 24px 34px;color:var(--muted);font-size:12px;line-height:1.6}
  .table-wrap{overflow-x:auto;background:var(--panel);border:1px solid var(--border);border-radius:12px}
</style>
</head>
<body>
<header>
  <h1><span class="shield">&#128737;</span> PayShield</h1>
  <p class="sub">Real-time payment fraud &amp; risk scoring with explainable reason codes.
  Every number below comes from an actual run of the engine on a seeded synthetic dataset
  (no real payments). Decisions: <b>approve</b> below 30, <b>review</b> 30&ndash;69, <b>block</b> 70+.</p>
</header>
<main>
  <section class="kpis" id="kpis"></section>
  <section class="grid">
    <div class="panel"><h2>Decision split</h2><div id="split"></div></div>
    <div class="panel"><h2>Risk-score distribution</h2><div id="histogram"></div></div>
    <div class="panel"><h2>Fraud-pattern detection (flagged = review or block)</h2><div id="patterns"></div></div>
    <div class="panel"><h2>Most frequent reason codes</h2><div id="reasons"></div></div>
  </section>
  <h2 style="margin:22px 0 0">Scored transactions <span class="muted small" id="row-count"></span></h2>
  <div class="controls" id="filters">
    <button data-action="all" class="active">All</button>
    <button data-action="approve">Approve</button>
    <button data-action="review">Review</button>
    <button data-action="block">Block</button>
    <input id="search" type="search" placeholder="Search user, category, reason code...">
  </div>
  <div class="table-wrap"><table>
    <thead><tr><th>Time (UTC)</th><th>User</th><th>Amount</th><th>Category</th>
    <th>Risk score</th><th>Decision</th><th>Why — reason codes</th></tr></thead>
    <tbody id="rows"></tbody>
  </table></div>
</main>
<footer id="footer"></footer>
<script>
"use strict";
const DATA = __PAYSHIELD_DATA__;
const el = (tag, cls, text) => { const n = document.createElement(tag);
  if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
const pct = x => (x * 100).toFixed(1) + "%";

// KPI cards
const m = DATA.metrics, f = m.flagged_review_or_block;
[["Transactions scored", m.transactions.toLocaleString()],
 ["Precision (flagged)", pct(f.precision)],
 ["Recall (flagged)", pct(f.recall)],
 ["F1 score", f.f1.toFixed(3)],
 ["False-positive rate", pct(f.false_positive_rate)],
 ["Throughput", Math.round(m.latency.throughput_txns_per_sec).toLocaleString() + " /s"],
].forEach(([label, value]) => {
  const card = el("div", "kpi");
  card.append(el("div", "value", value), el("div", "label", label));
  document.getElementById("kpis").append(card);
});

function barRows(targetId, rows) {
  const target = document.getElementById(targetId);
  const max = Math.max(...rows.map(r => r.value), 1);
  rows.forEach(r => {
    const row = el("div", "bar-row");
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill" + (r.cls ? " " + r.cls : ""));
    fill.style.width = (100 * r.value / max).toFixed(1) + "%";
    track.append(fill);
    row.append(el("span", "", r.label), track, el("span", "muted", r.display));
    target.append(row);
  });
}
barRows("split", ["approve", "review", "block"].map(a => ({
  label: a, value: m.action_split[a], cls: a === "approve" ? "" : a,
  display: m.action_split[a].toLocaleString() })));
barRows("histogram", DATA.score_histogram.map(b => ({
  label: b.bucket, value: b.count, display: b.count.toLocaleString(),
  cls: b.bucket.startsWith("7") || b.bucket.startsWith("8") || b.bucket.startsWith("9") ? "block"
       : (b.bucket.startsWith("3") || b.bucket.startsWith("4") || b.bucket.startsWith("5") || b.bucket.startsWith("6")) ? "review" : "" })));
barRows("patterns", Object.entries(m.pattern_recall).map(([name, p]) => ({
  label: name.replaceAll("_", " "), value: p.flagged_rate * 100,
  display: pct(p.flagged_rate) })));
barRows("reasons", Object.entries(m.top_reason_codes).slice(0, 8).map(([code, count]) => ({
  label: code, value: count, display: count.toLocaleString() })));

// Transaction table with filter + search
let activeAction = "all";
const tbody = document.getElementById("rows");
function render() {
  const query = document.getElementById("search").value.trim().toLowerCase();
  tbody.replaceChildren();
  let shown = 0;
  for (const t of DATA.transactions) {
    if (activeAction !== "all" && t.action !== activeAction) continue;
    const haystack = (t.user_id + " " + t.merchant_category + " " + t.reasons.join(" ")).toLowerCase();
    if (query && !haystack.includes(query)) continue;
    shown++;
    const tr = el("tr");
    tr.append(el("td", "muted", t.timestamp.replace("T", " ").slice(0, 16)));
    tr.append(el("td", "", t.user_id));
    tr.append(el("td", "", "$" + t.amount.toFixed(2)));
    tr.append(el("td", "", t.merchant_category));
    const scoreCell = el("td");
    const bar = el("span", "scorebar"), fill = el("div", "scorefill");
    fill.style.width = t.score + "%";
    fill.style.background = t.action === "block" ? "var(--red)"
      : t.action === "review" ? "var(--amber)" : "var(--teal)";
    bar.append(fill);
    scoreCell.append(bar, el("span", "", String(t.score)));
    tr.append(scoreCell);
    const badgeCell = el("td");
    badgeCell.append(el("span", "badge " + t.action, t.action));
    tr.append(badgeCell);
    const why = el("td");
    if (t.reasons.length === 0) why.append(el("span", "muted small", "no risk signals"));
    t.reasons.forEach(code => why.append(el("span", "chip", code)));
    tr.append(why);
    tbody.append(tr);
  }
  document.getElementById("row-count").textContent =
    "(showing " + shown + " of " + DATA.transactions.length + " sampled rows)";
}
document.getElementById("filters").addEventListener("click", event => {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  activeAction = button.dataset.action;
  document.querySelectorAll("#filters button").forEach(b =>
    b.classList.toggle("active", b === button));
  render();
});
document.getElementById("search").addEventListener("input", render);
render();

document.getElementById("footer").textContent =
  "Generated by `python3 -m payshield dashboard` from a real run: " +
  m.transactions.toLocaleString() + " synthetic transactions (" +
  m.fraud_transactions + " labelled fraud, seed " + DATA.seed + "), mean scoring latency " +
  m.latency.mean_ms + " ms, p95 " + m.latency.p95_ms + " ms. Synthetic data only — " +
  "not for real payments. Table shows every flagged transaction plus a sample of approvals.";
</script>
</body>
</html>
"""


def build_dashboard_data(total: int = 5000, fraud_rate: float = 0.06, seed: int = 42,
                         approved_sample: int = 60) -> dict[str, Any]:
    txns = generate_dataset(total=total, fraud_rate=fraud_rate, seed=seed)
    engine = RiskEngine()
    decisions = [engine.decide(txn) for txn in txns]
    metrics = evaluate_transactions(txns)  # fresh engine inside; same decisions

    histogram = []
    for low in range(0, 100, 10):
        high = low + 10
        count = sum(1 for d in decisions if low <= d.score < high or (high == 100 and d.score == 100))
        histogram.append({"bucket": f"{low}-{high - 1}", "count": count})

    rows: list[dict[str, Any]] = []
    approved_seen = 0
    approve_stride = max(1, sum(1 for d in decisions if d.action == "approve") // max(1, approved_sample))
    for txn, decision in zip(txns, decisions):
        if decision.action == "approve":
            approved_seen += 1
            if approved_seen % approve_stride != 0:
                continue
        rows.append({
            "timestamp": txn.timestamp.isoformat(),
            "user_id": txn.user_id,
            "amount": txn.amount,
            "merchant_category": txn.merchant_category,
            "score": decision.score,
            "action": decision.action,
            "reasons": [r.code for r in decision.reasons],
        })
    rows.sort(key=lambda r: r["timestamp"])
    return {"seed": seed, "metrics": metrics, "score_histogram": histogram, "transactions": rows}


def write_dashboard(path: str | Path = "index.html", **kwargs: Any) -> Path:
    data = build_dashboard_data(**kwargs)
    payload = json.dumps(data).replace("</", "<\\/")
    html = _TEMPLATE.replace("__PAYSHIELD_DATA__", payload)
    target = Path(path)
    target.write_text(html, encoding="utf-8")
    return target
