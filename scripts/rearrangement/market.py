import argparse
from pathlib import Path
from factorial_visible import market_common as market
from rearrangement.qualify import ROOT

p = argparse.ArgumentParser()
p.add_argument(
    "job", choices=("rearrangement-s0", "rearrangement-s1", "rearrangement-eval")
)
p.add_argument("--mode", choices=("on-demand", "bid"))
p.add_argument("--machines", type=int, nargs="+")
p.add_argument("--max-estimate", type=float, default=0.70)
p.add_argument("--launch", action="store_true")
a = p.parse_args()
params = dict(job=a.job, quote_path=ROOT / f"quote-{a.job}.json")
refs = ROOT.parent / "site-choice-s0/payload"
if a.job.endswith("eval"):
    sources = [
        ROOT / "heldout/inputs",
        ROOT / "arrays/inputs",
        ROOT / "weights",
        refs / "plain0",
        refs / "plain1",
    ]
else:
    sources = [ROOT / "train/inputs", refs / f"plain{a.job[-1]}"]
if a.mode:
    if not a.machines:
        p.error("Select a quoted host")
    raise SystemExit(
        market.launch(0, a.mode, a.machines, a.launch, a.max_estimate, **params)
    )
if a.launch:
    p.error("Select a quoted mode")
market.compare(0, sources=sources, **params)
