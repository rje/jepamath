"""Cross independent query and reference sources at five/six with equal reference sizes."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from metric_geometry.score import vectors
from motion_grouping.analyze import describe
from set_comparison.train import Comparator, objects
from visible_reservoir.transfer_score import movies


def extract(folder, names, source, net, enc, det, reference):
    descriptors = []
    for name in names:
        with np.load(folder / name) as z:
            if source == "edit":
                frames = np.concatenate(
                    [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                )
            else:
                frames = z["frames"].copy()
                frames[:, z["hopper"]] = np.median(
                    z["empty"][z["ring"]], axis=0
                ).astype(np.uint8)
            descriptors.extend(objects(frames, z, enc, det, reference=reference))
    sizes = torch.tensor([len(v) for v in descriptors])
    x = pad_sequence(descriptors, batch_first=True)
    valid = torch.arange(x.shape[1]) < sizes[:, None]
    return (
        vectors(net, (x, valid))
        .numpy()
        .reshape(len(names), len(descriptors) // len(names), -1)
    )


def scores(query, bank):
    # Query and bank are each [two examples, five/six, latent dimension].
    distance = ((query[:, :, None, None] - bank[None, None]) ** 2).sum(-1).mean(2)
    margin = (distance[..., 1] - distance[..., 0]) * [1, -1]
    credit = (margin > 0) + 0.5 * (margin == 0)
    return [
        credit[:, 0].mean(),
        credit[:, 1].mean(),
        credit.mean(),
        credit.prod(1).mean(),
    ]


@torch.inference_mode()
def run(root, study, edit):
    names, counts, pairs = movies(root / "scenes/total-6", 6)
    rows = sorted(read(edit / "rows.json"))
    lock = read(Path("scripts/visible_reservoir/edit-lock.json"))
    assert all(sha(edit / n) == h for n, h in lock.items())
    assert len(rows) == 128
    rng = np.random.default_rng(289303)
    draws = np.concatenate(
        [rng.integers(8 * c, 8 * c + 8, (10000, 8)) for c in range(4)], axis=1
    )
    ids = [f"{r[3]}.npz" for r in rows]
    report = {}
    for seed in (0, 1):
        enc = patch_encoder(edit, seed, lock, "cpu")
        det = Detector().eval()
        det.load_state_dict(
            torch.load(
                edit / f"plain{seed}-wide.pt", map_location="cpu", weights_only=True
            )["detector"]
        )
        head = Comparator("sum").eval()
        path = study / "results" / f"plain{seed}-side.pt"
        assert sha(path) == read(study / "results/weights.json")[path.name]
        head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        for reference in (False, True):
            lesson = extract(root, names, "lesson", head, enc, det, reference)
            edits = extract(edit, ids, "edit", head, enc, det, reference)
            # Each movie contains one five and one six in each consecutive pair.
            ix = np.argsort(counts.reshape(64, 2, 2), axis=-1)
            lesson = np.take_along_axis(
                lesson.reshape(64, 2, 2, -1), ix[..., None], axis=2
            )
            q = edits[:, :6].reshape(128, 2, 3, -1)[:, :, 1:]
            b = edits[:, 6:].reshape(128, 5, 2, -1)
            by = {
                k: []
                for k in ("lesson_lesson", "lesson_edit", "edit_lesson", "edit_edit")
            }
            for i, lp in enumerate(pairs):
                block = {k: [] for k in by}
                for j in range(4):
                    e = i * 4 + j
                    assert rows[e][:2] == rows[e ^ 1][:2] and rows[e][0] == i // 8
                    a, donor = lp[j % 2], lp[1 - j % 2]
                    # Two prespecified exemplar indices rotate across edit donors.
                    eb = b[e ^ 1, [(j + i) % 5, (j + i + 2) % 5]]
                    for qsrc, query in (("lesson", lesson[a]), ("edit", q[e])):
                        for bsrc, bank in (("lesson", lesson[donor]), ("edit", eb)):
                            block[qsrc + "_" + bsrc].append(scores(query, bank))
                for k in by:
                    by[k].append(np.mean(block[k], axis=0))
            vals = {k: np.asarray(v) for k, v in by.items()}
            for qsrc in ("lesson", "edit"):
                vals[qsrc + "_reference_effect"] = (
                    vals[qsrc + "_lesson"] - vals[qsrc + "_edit"]
                )
            for bsrc in ("lesson", "edit"):
                vals[bsrc + "_query_effect"] = (
                    vals["lesson_" + bsrc] - vals["edit_" + bsrc]
                )
            key = f"{seed}_{'verified' if reference else 'detected'}"
            report[key] = {
                k: {
                    m: describe(a[:, j], draws)
                    for j, m in enumerate(("five", "six", "single", "both"))
                }
                for k, a in vals.items()
            }
            print(key, {k: round(report[key][k]["both"][0], 3) for k in by}, flush=True)
    (root / "crossed-sources.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "study", "edit"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
