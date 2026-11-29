"""Assemble the nested layout pool with verified historical and new scene hashes."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from ordinary_scale_train import validate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
root = parser.parse_args().root.resolve()
out = root / "payload"
out.mkdir(exist_ok=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_cell(split, cell):
    return json.loads(
        (root / "scenes" / f"{split}-{cell}" / "manifest.json").read_text()
    )["rows"]


previous = root.parent / "layout-scale-s0"
old_manifest = json.loads((previous / "payload/manifest.json").read_text())
old = [r for r in old_manifest["rows"] if r["split"] == "fit"]
new_cells = [read_cell("fit", c) for c in range(4)]
if list(map(len, new_cells)) != [1536] * 4:
    raise ValueError("Missing new training layouts")
rows = old.copy()
for block in range(12):
    for cell in new_cells:
        rows.extend(cell[block * 128 : (block + 1) * 128])
rows.extend(r for c in range(4) for r in read_cell("test", c))
validate(rows)
tmp = out / "scenes.tmp"
with tarfile.open(tmp, "w") as tar:
    for i, row in enumerate(rows):
        src = (
            root.parent / "paired-future-s0"
            if i < 512
            else previous
            if i < 2048
            else root
        )
        path = src / "scenes" / row["file"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Scene changed: {row['seed']}")
        tar.add(path, arcname="scenes/" + row["file"])
tmp.replace(out / "scenes.tar")
heads = {}
stamps = {}
parents = {}
for seed in range(2):
    parent = f"plain{seed}"
    prev = root.parent / f"layout-scale-s{seed}"
    manifest = prev / "payload/manifest.json"
    prior = json.loads(manifest.read_text())
    if old != [r for r in prior["rows"] if r["split"] == "fit"]:
        raise ValueError("Historical pretrained arms used different training data")
    parents[parent] = prior[parent]
    heads[parent] = {}
    stamps[parent] = digest(manifest)
    for step in (5000, 30000, 100000):
        dest = out / f"{parent}-{step}.pt"
        shutil.copyfile(prev / "results" / f"head-expanded-{step:06d}.pt", dest)
        heads[parent][step] = digest(dest)
for parent in parents:
    directory = out / parent
    directory.mkdir(exist_ok=True)
    (directory / "manifest.json").write_text(
        json.dumps(
            dict(rows=rows, parent=parent, heads=heads, fit_stamps=stamps, **parents),
            indent=1,
        )
    )
print(
    f"Hash-verified {len(rows)} distinct layouts, six historical heads, and both seed manifests",
    flush=True,
)
