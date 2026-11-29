import argparse
from pathlib import Path
from factorial_visible import market_common as market

r = Path("/mnt/data/jepamath/visible-factorial/confirmation")
args = dict(job="visible-factorial-103m", quote_path=r / "quote.json")
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=("on-demand", "bid"))
p.add_argument("--machines", type=int, nargs="+")
p.add_argument("--max-estimate", type=float, default=0.20)
p.add_argument("--launch", action="store_true")
a = p.parse_args()
if a.mode:
    if not a.machines:
        raise SystemExit("Select a quoted host")
    raise SystemExit(
        market.launch(0, a.mode, a.machines, a.launch, a.max_estimate, **args)
    )
if a.launch:
    raise SystemExit("Choose a quoted mode")
market.compare(
    0,
    sources=[
        r / "inputs",
        *[r.parents[1] / f"site-choice-s0/payload/plain{i}" for i in range(2)],
    ],
    **args,
)
