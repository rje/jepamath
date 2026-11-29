"""Shared matched continuation with separate inputs and explicit arm names."""

import argparse
from pathlib import Path
from resize_lesson.fit import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("fit", "test", "models", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(
        a.fit,
        a.test,
        a.models,
        a.refs,
        a.out,
        lock_path=Path(__file__).with_name("lock.json"),
        arms=("fixed", "shifted"),
    )
