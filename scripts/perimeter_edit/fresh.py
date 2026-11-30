"""Build independent matched edits in fixed seed order, stopping at each cell's quota."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

from inventory_material.exact import run as source_bank
from inventory_material.verify import verify
from inventory_static.model import read
from perimeter_edit.fill import cached
from quantity_extension.render import run as extend_bank


def collect(args):
    root, cell, family, first_stream = args
    dest = root / "qualified" / f"cell-{cell}"
    dest.mkdir(parents=True, exist_ok=True)
    cache = root / "cache" / f"cell-{cell}" / family
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    tried = []
    rejected = Counter()
    for stream in range(4):
        base = (first_stream + 2 * stream + int(family == "dispersed")) * 1000000
        for shard, n in enumerate((11, 11, 10)):
            branch = root / "candidates" / str(base) / str(shard)
            raw = branch / "source" / family
            ext = branch / "test" / family
            f = raw / f"cell-{cell}" / "manifest.json"
            if not f.exists() or len(read(f)["rows"]) != n:
                source_bank(raw, base + 1000 * shard, cell, n, family, True)
            g = ext / f"cell-{cell}" / "manifest.json"
            if not g.exists():
                extend_bank(raw, ext, cell, n)
            originals = read(f)["rows"]
            for o, e in zip(originals, read(g)["rows"], strict=True):
                rec = cached((cache, None, (cell, family, ext / f"cell-{cell}", o, e)))
                tried.append(o["seed"])
                rejected.update(rec["rejected"])
                if rec["row"] is None:
                    continue
                row = dict(rec["row"], source=str(branch.resolve()))
                rows.append(row)
                name = f"{o['seed']}.npz"
                if not (dest / name).exists():
                    os.link(cache / name, dest / name)
                if len(rows) == 16:
                    assert len(set(tried)) == len(tried)
                    (dest / f"{family}.json").write_text(
                        json.dumps(dict(rows=rows, tried=tried, rejected=rejected))
                    )
                    print("quota", cell, family, len(tried), flush=True)
                    return
    raise ValueError(
        f"Exhausted registered streams in {cell} {family}: {len(rows)} eligible"
    )


def run(root, first_stream=268):
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(
                collect,
                [
                    (root, c, f, first_stream)
                    for c in range(4)
                    for f in ("dominant", "dispersed")
                ],
            )
        )
    for cell in range(4):
        dest = root / "qualified" / f"cell-{cell}"
        fam = [read(dest / f"{k}.json") for k in ("dominant", "dispersed")]
        rows = [r for d in fam for r in d["rows"]]
        assert len(rows) == 32
        (dest / "manifest.json").write_text(
            json.dumps(dict(rows=rows, attempted=sum(len(d["tried"]) for d in fam)))
        )
    # A raw source can contain several camera cells completed by independent workers.
    for d in sorted((root / "candidates").glob("*/*/source/*")):
        checks = verify(d, True, True)
        (d / "audit.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--first-stream", choices=(268, 322), default=268, type=int)
    run(**vars(p.parse_args()))
