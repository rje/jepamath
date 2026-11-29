"""Select a freshly qualified proven host within the remaining shared research allowance."""

from datetime import datetime, timezone
from pathlib import Path
import sys
from postlanding_score import read
from paired_future_train import atomic_json

root = Path("/mnt/data/jepamath/history-confirm")
stage = sys.argv[1]
if stage not in ("payload", "open", "opaque"):
    raise ValueError("Unknown stage")
q = read(root / f"quote-history-{stage}.json")
if (
    not 0
    <= (datetime.now(timezone.utc) - datetime.fromisoformat(q["utc"])).total_seconds()
    < 120
):
    raise ValueError("A fresh quote is required")
cut = datetime(2026, 11, 28, tzinfo=timezone.utc).timestamp()
states = [read(p) for p in (root.parent / "cloud/state").glob("*.json")]
book = sum(
    s["spent"] for s in states if any(x["start"] >= cut for x in s.get("episodes", []))
)
inflight = [
    (s, e)
    for s in states
    for e in s.get("episodes", [])
    if e.get("start", 0) >= cut and e.get("end") is None
]
reservation = sum(max(0.50, e.get("rate", 0) * 2.5) for _, e in inflight)
allowed = min(0.5, 30 - book - reservation)
if allowed < 0.50:
    raise SystemExit(
        "Remaining cumulative allowance cannot cover the complete half-hour hard cap"
    )
offers = [
    x
    for x in q["offers"]
    if x["machine"] in q["successful_machines"] and x["estimated"] <= allowed
]
best = {
    k: next((v for v in offers if v["mode"] == k), None) for k in ("on-demand", "bid")
}
od, bid = best["on-demand"], best["bid"]
if not (od or bid):
    raise SystemExit("No proven host fits the hard half-hour budget")
selected = (
    od if od and (bid is None or od["estimated"] <= bid["estimated"] + 0.03) else bid
)
hosts = list(
    dict.fromkeys(x["machine"] for x in offers if x["mode"] == selected["mode"])
)[:5]
# Preserve the signed quote as well as the chosen observed host; launch can safely fall back.
atomic_json(
    root / f"decision-{stage}.json",
    dict(
        quote_utc=q["utc"],
        best=best,
        selected=selected,
        hard_limit=0.50,
        hard_minutes=30,
        authorized_remaining=allowed,
        completed_book=book,
        active_reserved=reservation,
        verified_machines=hosts,
    ),
)
print(selected["mode"], f"{allowed:.6f}", *hosts)
