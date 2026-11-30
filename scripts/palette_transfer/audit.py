"""Verify references and measure appearance visibility before testing any detector."""

import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.ndimage import label
from palette_transfer.render import NAMES
from geometry_lesson.pixel_baseline import predict
from appearance.frames import visibility
from instance_discovery.detect import match


def audit(root, total):
    report = {}
    for shape in ("box", "cylinder"):
        ids = set()
        obj = Counter()
        errors = Counter()
        changes = []
        cores = []
        weak = []
        rows = []
        for folder in sorted((root / shape).glob("cell-*")):
            man = json.loads((folder / "manifest.json").read_text())
            errors.update(man["rejections"])
            assert len(man["rows"]) == total // 4
            for row in man["rows"]:
                seed = row["seed"]
                assert seed not in ids
                ids.add(seed)
                obj.update(row["rejected_candidates"])
                changes.append(row["changed_blank_fraction"])
                cores.append(row["min_core"])
                with np.load(folder / f"{seed}.npz") as z:
                    frames = z["frames"]
                    refs = z["reference"]
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    assert refs.shape == (4, 21, 128, 128) and frames.shape == (
                        4,
                        7,
                        128,
                        128,
                        3,
                    )
                    assert np.array_equal(
                        frames[0, 0], frames[1, 0]
                    ) and np.array_equal(frames[2, 0], frames[3, 0])
                    vals = []
                    for j, name in enumerate(NAMES):
                        v = []
                        for q, im in enumerate(frames[j]):
                            sl = slice(q * (q - 1) // 2, q * (q + 1) // 2)
                            masks = refs[j, sl]
                            visible = (
                                abs(im.astype(np.int16) - frames[j, 0]).max(-1) > 10
                            )
                            assert (
                                np.array_equal(visible, masks.any(0))
                                and not (masks & ~keep).any()
                            )
                            assert (
                                not (masks.sum(0) > 1).any()
                                and label(visible, np.ones((3, 3)))[1] == q
                            )
                            if q:
                                orig = refs[0, sl]
                                iou = (orig & masks).sum((1, 2)) / (orig | masks).sum(
                                    (1, 2)
                                )
                                weak.extend(iou.tolist())
                            cc, h, sep = visibility(im, frames[j, 0], masks, keep)
                            predicted = predict(im, keep, 60)
                            v.append(
                                [
                                    q,
                                    cc,
                                    h,
                                    int(sep),
                                    len(predicted),
                                    match(predicted, masks),
                                ]
                            )
                        vals.append(v)
                    rows.append(vals)
        x = np.asarray(rows)
        assert x.shape == (total, 4, 7, 6)
        assert min(cores) >= 8
        panel = {}
        for j, name in enumerate(NAMES):
            q, cc, h, sep, p, m = np.moveaxis(x[:, j, 1:], -1, 0)
            panel[name] = dict(
                gray_visible_piece_fraction=float(h.sum() / q.sum()),
                gray_all_pieces_separate=float(sep.mean()),
                gray_reference_exact=float((cc == q).mean()),
                chroma_exact=float((p == q).mean()),
                chroma_every_mask=float(((p == q) & (m == q)).mean()),
                chroma_blank_false_positive=float((x[:, j, 0, 4] > 0).mean()),
            )
        report[shape] = dict(
            layouts=total,
            images=total * 7 * 4,
            objects=total * 21 * 4,
            min_core=min(cores),
            minimum_cross_palette_reference_iou=min(weak),
            median_cross_palette_reference_iou=float(np.median(weak)),
            median_changed_blank_fraction=float(np.median(changes)),
            rejected_layouts=dict(errors),
            rejected_candidates=dict(obj),
            conditions=panel,
        )
    (root / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        [
            (s, x["layouts"], x["min_core"], x["conditions"]["both"])
            for s, x in report.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("total", type=int)
    audit(**vars(p.parse_args()))
