import argparse
from pathlib import Path
from factorial_visible import market_common as market

ROOT = Path("/mnt/data/jepamath/object-pretraining")

p = argparse.ArgumentParser()
p.add_argument(
    "job",
    choices=(
        "object-comparison-s0",
        "object-comparison-s1",
        "object-comparison-eval",
        "object-comparison-joint",
    ),
)
p.add_argument("--mode", choices=("on-demand", "bid"))
p.add_argument("--machines", type=int, nargs="+")
p.add_argument("--max-estimate", type=float, default=0.70)
p.add_argument("--launch", action="store_true")
a = p.parse_args()
params = dict(job=a.job, quote_path=ROOT / f"quote-{a.job}.json")
refs = ROOT / "refs"
if a.job.endswith(("eval", "joint")):
    sources = [
        ROOT / "heldout/inputs",
        ROOT / "arrays/inputs",
        ROOT / "weights",
        refs / "object0",
        refs / "object1",
    ]
    if a.job.endswith("joint"):
        sources.append(ROOT.parent / "shape-transfer/inputs")
else:
    sources = [ROOT / "train/inputs", refs / f"object{a.job[-1]}"]
if a.mode:
    if not a.machines:
        p.error("Select a quoted host")
    raise SystemExit(
        market.launch(0, a.mode, a.machines, a.launch, a.max_estimate, **params)
    )
if a.launch:
    p.error("Select a quoted mode")
market.compare(0, sources=sources, **params)
