import argparse
from pathlib import Path
from signed_visual.train import run

p = argparse.ArgumentParser(
    description="Fit the unchanged signed predictor on the expanded training population."
)
for k in ("data", "refs", "out"):
    p.add_argument(k, type=Path)
p.add_argument("parent", choices=("plain0", "plain1"))
a = p.parse_args()
run(a.data, a.refs, a.out, a.parent, expanded=True)
