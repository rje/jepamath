"""Confirm both frozen motion curricula on the alternate appearance family."""

import argparse
from pathlib import Path
from mover_tempo.score import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(
        **vars(p.parse_args()),
        arms=("standard", "mixed"),
        lock_path=Path(__file__).with_name("lock.json"),
    )
