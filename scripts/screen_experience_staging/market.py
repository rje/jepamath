"""Compare live on-demand and interruptible all-in prices on proven hosts after release."""

import argparse
from pathlib import Path
from patch_focus_staging import market

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("0", "1", "confirm"))
    p.add_argument("--mode", choices=("on-demand", "bid"))
    p.add_argument("--machines", type=int, nargs="+")
    p.add_argument("--launch", action="store_true")
    a = p.parse_args()
    r = Path("/mnt/data/jepamath/screen-experience")
    market.r = r
    refs = r.parent / "site-choice-s0/payload"
    if a.task == "confirm":
        job = "screen-experience-confirm"
        dirs = [r / "held", r / "qualified", refs / "plain0", refs / "plain1"]
    else:
        job = f"screen-experience-s{a.task}"
        dirs = [r / "payload", refs / f"plain{a.task}"]
    if any(not d.is_dir() for d in dirs):
        raise ValueError("Required qualified local material unavailable")
    if a.mode:
        if not a.machines:
            raise ValueError("Select previously successful machines")
        raise SystemExit(
            market.launch(a.task, a.mode, a.machines, a.launch, job_name=job)
        )
    if a.launch:
        raise ValueError("Select a price mode and machines")
    market.compare(a.task, job_name=job, inputs=dirs)
