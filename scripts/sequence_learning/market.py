import argparse
from pathlib import Path
from spatial_motion_staging import market

r = Path("/mnt/data/jepamath/sequence-learning")
p = argparse.ArgumentParser()
p.add_argument(
    "job",
    choices=("sequence-learning-s0", "sequence-learning-s1", "sequence-learning-eval"),
)
p.add_argument("--mode", choices=("bid", "on-demand"))
p.add_argument("--machines", type=int, nargs="+")
p.add_argument("--max-estimate", type=float, default=0.7)
p.add_argument("--launch", action="store_true")
a = p.parse_args()
settings = dict(job=a.job, quote_path=r / f"quote-{a.job}.json")
refs = r.parent / "site-choice-s0/payload"
if a.mode:
    if not a.machines:
        p.error("Choose quoted machines")
    raise SystemExit(
        market.launch(0, a.mode, a.machines, a.launch, a.max_estimate, **settings)
    )
if a.launch:
    p.error("Choose quoted mode")
sources = (
    [
        r / "heldout",
        r / "weights",
        r.parent / "two-trip-score/weights-history",
        refs / "plain0",
        refs / "plain1",
    ]
    if a.job.endswith("eval")
    else [r / "payload", refs / f"plain{a.job[-1]}"]
)
market.compare(0, sources=sources, **settings)
