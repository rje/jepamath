"""Qualify rendered training inputs without fitting or selecting on evaluation scenes."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from center_lesson.qualify import measures


def audit(root):
    summary = {}
    totals = []
    for arm in ("narrow", "varied"):
        pieces = Counter()
        cells = []
        rejected = Counter()
        core = []
        cues = {k: [] for k in ("area", "component_center")}
        for manifest in sorted(root.glob("cell-*/manifest.json")):
            book = json.loads(manifest.read_text())
            cellcounts = Counter()
            for row in book["rows"]:
                seed = row["seed"]
                path = manifest.parent / arm / f"{seed}.npz"
                if row["offset"] == 0:
                    with (
                        np.load(path) as z,
                        np.load(manifest.parent / "narrow" / path.name) as narrow,
                    ):
                        assert all(np.array_equal(z[k], narrow[k]) for k in z.files)
                meta = row[arm]
                offset = 0 if arm == "narrow" else row["offset"]
                expected = [3 + offset] * 4 + [4 + offset] * 4
                assert [len(v["r0"]) for v in meta["meta"]] == expected
                cellcounts.update(expected)
                core.append(meta["core"])
                stats = measures(path)
                for k in cues:
                    cues[k].append(
                        [stats[k]["shifted"][d][0] for d in ("forward", "reverse")]
                    )
            rejected.update(book["rejected"])
            pieces.update(cellcounts)
            cells.append(dict(cellcounts))
        assert len(cells) == 4 and all(c == cells[0] for c in cells)
        totals.append(sum(k * v for k, v in pieces.items()))
        summary[arm] = dict(
            stocks_by_quantity=dict(sorted(pieces.items())),
            min_core=min(core),
            shifted_correspondence={
                k: np.mean(v, axis=0).tolist() for k, v in cues.items()
            },
            layout_rejections=dict(rejected),
            layouts=len(core),
        )
    assert totals[0] == totals[1]
    (root / "audit.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    audit(**vars(p.parse_args()))
