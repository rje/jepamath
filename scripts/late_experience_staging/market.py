"""Live proven-host fit-only price comparison and optional supervised launch."""

import argparse
from pathlib import Path
from patch_focus_staging import market

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=(0, 1))
    p.add_argument("--mode", choices=("on-demand", "bid"))
    p.add_argument("--machines", type=int, nargs="+")
    p.add_argument("--launch", action="store_true")
    a = p.parse_args()
    r = Path("/mnt/data/jepamath/late-experience")
    market.r = r
    name = f"late-experience-s{a.seed}"
    if a.mode:
        if not a.machines:
            raise ValueError("Select proven machines")
        raise SystemExit(
            market.launch(a.seed, a.mode, a.machines, a.launch, job_name=name)
        )
    if a.launch:
        raise ValueError("Select price mode and proven machines")
    market.compare(
        a.seed,
        job_name=name,
        inputs=(r / "payload", r.parent / f"site-choice-s0/payload/plain{a.seed}"),
    )
