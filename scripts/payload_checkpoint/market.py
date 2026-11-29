import argparse
from pathlib import Path
from screened_confirmation import market_ordinary8192 as m

m.r = Path("/mnt/data/jepamath/payload-checkpoint-audit")
p = argparse.ArgumentParser()
p.add_argument("--launch", action="store_true")
p.add_argument("--machines", nargs="+", type=int)
p.add_argument("--mode", choices=("on-demand", "bid"))
p.add_argument("--max-estimate", type=float, default=0.15)
a = p.parse_args()
if a.mode:
    if not a.machines:
        p.error("Select a quoted machine")
    raise SystemExit(
        m.launch(a.mode, a.machines, a.launch, "payload-checkpoint", a.max_estimate)
    )
if a.launch:
    p.error("Select a mode")
m.compare("payload-checkpoint")
