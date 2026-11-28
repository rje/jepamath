"""Frozen candidate distances under a within-layout cast-shadow intervention."""

import argparse
import json
from pathlib import Path
import numpy as np
from destination_timing import extract
from jepatrain.placement_eval import scene
from site_choice_score import MODELS


def windows(q):
    idx = np.arange(-3, 17)
    yield "movie", q[:, np.where(idx < 0, idx % 4, idx)]
    yield "still", np.repeat(q[:, 16:17], 20, axis=1)
    yield "preaction", q[:, np.arange(20) % 4]


def score_scene(z, enc, tgt, pred):
    def compare(x, bank):
        return (
            (x[:, None] - bank[None])
            .abs()
            .mean((-1, -2))
            .reshape(len(x), 3, 4)
            .mean(-1)
            .cpu()
            .tolist()
        )

    out = {}
    for lighting in ("lit", "unshadowed"):
        part = scene(
            z,
            lighting + "_",
            enc,
            tgt,
            pred,
            False,
            windows=windows,
            compare_candidates=compare,
        )
        out.update({lighting + "_" + key: value for key, value in part.items()})
    return out


def main(models, data, out):
    meta = json.loads((data / "manifest.json").read_text())
    rows = meta["rows"]
    if len(rows) != 128 or len({r["seed"] for r in rows}) != 128:
        raise ValueError("expected 128 fresh layouts")
    # Use the validated checkpoint payload from the first study with the new scene tree.
    for name in MODELS:
        if not (data / name).exists():
            (data / name).symlink_to(models / name, target_is_directory=True)
    for i, name in enumerate(MODELS):
        extract(
            data,
            out,
            meta,
            rows,
            name,
            "cuda",
            True,
            score_scene=score_scene,
            progress_offset=i * len(rows),
        )
    (out / "complete.json").write_text(
        json.dumps(dict(layouts=len(rows), models=MODELS))
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "data", "out"):
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    main(a.models, a.data, a.out)
