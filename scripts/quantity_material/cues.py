"""Measure shortcut availability in each edited query and the actual fixed reference banks."""

import argparse, json
from pathlib import Path
import numpy as np
from inventory_static.model import read


def describe(mask):
    width = len(mask.shape)
    pad = np.pad(mask, [(0, 0)] * (width - 2) + [(1, 1), (1, 1)])
    return np.stack(
        [
            mask.sum((-2, -1)),
            sum(np.diff(pad, axis=axis).sum((-2, -1)) for axis in (-1, -2)),
        ],
        axis=-1,
    )


def run(root):
    records = []
    for m in sorted((root / "confirmation").glob("cell-*/manifest.json")):
        for rec in read(m)["rows"]:
            n = f"{rec['seed']}.npz"
            with (
                np.load(m.parent / n) as z,
                np.load(root / "test" / rec["family"] / m.parent.name / n) as refs,
            ):
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                flags = (
                    abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
                values = describe(flags)
                bank = describe(
                    (
                        abs(refs["frames"][2].astype(np.int16) - refs["empty"]).max(-1)
                        > 10
                    )
                    & keep
                )
                assert np.array_equal(bank[:, 0], bank[:, 1])
                for role, cue in enumerate(values):
                    assert cue[1, 0] == cue[2, 0]
                    records.append(
                        dict(
                            seed=rec["seed"],
                            role=role,
                            perimeter_enlarged=int(cue[1, 1]),
                            perimeter_added=int(cue[2, 1]),
                            area=int(cue[2, 0]),
                        )
                    )
    delta = np.array([v["perimeter_added"] - v["perimeter_enlarged"] for v in records])
    summary = dict(
        triplets=len(records),
        perimeter_favors_add=int((delta > 0).sum()),
        perimeter_tied=int((delta == 0).sum()),
        perimeter_favors_grow=int((delta < 0).sum()),
        min_difference=int(min(delta)),
        max_difference=int(max(delta)),
        reference_bank_ties=True,
    )
    (root / "cues.json").write_text(
        json.dumps(dict(summary=summary, rows=records), indent=2)
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
