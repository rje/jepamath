"""Check the voting readout with analytically known motion-mask displacements."""

import argparse, json
from pathlib import Path
import numpy as np
from center_voting.readout import targets, proposals
from instance_discovery.detect import point_hits


def run(pilot):
    rng = np.random.default_rng(164031)
    scores = {k: [] for k in (0, 1, 2, 4)}
    for f in sorted((pilot / "broader").glob("cell-*/manifest.json")):
        for rec in json.loads(f.read_text())["rows"]:
            with np.load(f.parent / f"{rec['seed']}.npz") as z:
                c = z["clips"].astype(np.int16)
                masks = (abs(c[:, 0] - c[:, 4]).max(-1) > 10) & (
                    abs(c[:, 0] - c[:, 8]).max(-1) > 10
                )
                field = targets(masks)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for std in scores:
                    offs = field + rng.normal(0, std, field.shape)
                    pts = proposals(offs, masks.any(0), keep, 0.4)
                    scores[std].append(
                        (point_hits(pts, z["reference"]), len(pts), len(masks))
                    )
    out = {}
    for std, rows in scores.items():
        arr = np.array(rows)
        assert len(arr) == 64
        hit, pred, truth = arr.T
        out[std] = dict(
            exact=float((pred == truth).mean()),
            every_piece=float(((hit == truth) & (pred == truth)).mean()),
            f1=float(2 * hit.sum() / (pred + truth).sum()),
        )
    print(json.dumps(out, indent=2))
    assert out[0]["every_piece"] >= 0.98


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pilot", type=Path)
    run(**vars(p.parse_args()))
