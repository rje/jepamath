"""Compare the same GPUs and every signed-evaluation transfer before spending."""

import argparse
from pathlib import Path
from factorial_visible import market_common as market

r = Path("/mnt/data/jepamath/shape-confirmation")
job = "shape-confirmation"
args = dict(job=job, quote_path=r / "quote-eval.json")
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=("on-demand", "bid"))
p.add_argument("--machines", type=int, nargs="+")
p.add_argument("--max-estimate", type=float, default=0.20)
p.add_argument("--launch", action="store_true")
a = p.parse_args()
if a.mode:
    if not a.machines:
        raise SystemExit("Select quoted hosts")
    raise SystemExit(
        market.launch(0, a.mode, a.machines, a.launch, a.max_estimate, **args)
    )
if a.launch:
    raise SystemExit("Choose quoted mode before launch")
market.compare(
    0,
    sources=[
        r.parent / "visible-rearrangements/weights",
        r / "inputs",
        r.parent / "object-pretraining/weights",
        r.parent / "object-pretraining/refs",
        *[r.parent / f"site-choice-s0/payload/plain{i}" for i in range(2)],
    ],
    **args,
)
