"""Fill fixed input quotas in seed order, preserving successful edits and reusing completed work."""

import argparse, io, json, os
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from collections import Counter
import numpy as np

from inventory_static.model import read
from perimeter_edit.render import candidate


def cached(task):
    store, reference, args = task
    sid = args[3]["seed"]
    meta = store / f"{sid}.json"
    frames = store / f"{sid}.npz"
    if meta.exists():
        record = read(meta)
        if record["row"] is not None:
            assert frames.exists()
        return record
    row, blob, rejections = candidate(args)
    if reference is not None:
        assert row is not None
        with np.load(io.BytesIO(blob)) as generated, np.load(reference) as saved:
            assert all(np.array_equal(generated[k], saved[k]) for k in saved.files)
        if not frames.exists():
            os.link(reference, frames)
    elif row is not None:
        frames.write_bytes(blob)
    result = dict(row=row, rejected=rejections)
    meta.write_text(json.dumps(result))
    return result


def run(root, reserves, cell):
    name = f"cell-{cell}"
    original = root / "confirmation" / name
    dest = root / "qualified" / name
    cache = root / "candidate-cache" / name
    for p in (dest, cache):
        p.mkdir(parents=True, exist_ok=True)
    if (original / "manifest.json").exists():
        book = read(original / "manifest.json")
        assert len(book["rows"]) == 32
        for r in book["rows"]:
            r["source"] = str(root.resolve())
            n = f"{r['seed']}.npz"
            if not (dest / n).exists():
                os.link(original / n, dest / n)
        (dest / "manifest.json").write_text(json.dumps(book))
        return
    log = (root / f"confirmation-{cell}.log").read_text()
    failed = next(
        (
            fam
            for fam in ("dominant", "dispersed")
            if f"incomplete {fam} cell {cell}:" in log
        ),
        None,
    )
    if failed is None:
        raise RuntimeError(
            "Initial cell is still active or did not report its terminal quota."
        )
    rows = []
    counts = Counter()
    skipped = Counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fam in ("dominant", "dispersed"):
            goal = 16
            for source in (root, *reserves):
                src = source / "source" / fam / name
                ext = source / "test" / fam / name
                pairs = list(
                    zip(
                        read(src / "manifest.json")["rows"],
                        read(ext / "manifest.json")["rows"],
                        strict=True,
                    )
                )
                tasks = []
                for book, ed in pairs:
                    sid = book["seed"]
                    old = original / f"{sid}.npz"
                    existing = source == root and old.exists()
                    ran = source == root and (
                        fam == "dominant" or failed == "dispersed"
                    )
                    if ran and not existing:
                        skipped[f"{fam}_primary_unselected"] += 1
                        continue
                    tasks.append(
                        (cache, old if existing else None, (cell, fam, ext, book, ed))
                    )
                it = iter(tasks)
                while goal and (batch := list(islice(it, min(4, goal)))):
                    for record in pool.map(cached, batch):
                        counts.update(record["rejected"])
                        row = record["row"]
                        if row is not None:
                            row["source"] = str(source.resolve())
                            rows.append(row)
                            n = f"{row['seed']}.npz"
                            if not (dest / n).exists():
                                os.link(cache / n, dest / n)
                            goal -= 1
                if goal == 0:
                    break
            if goal:
                raise RuntimeError(
                    f"Need {goal} more {fam} layouts in cell {cell}; candidate results cached."
                )
    assert len({r["seed"] for r in rows}) == len(rows) == 32
    (dest / "manifest.json").write_text(
        json.dumps(dict(rows=rows, rejected=counts, original_unselected=skipped))
    )
    print(cell, "quota complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("cell", type=int)
    p.add_argument("reserves", nargs="*", type=Path)
    run(**vars(p.parse_args()))
