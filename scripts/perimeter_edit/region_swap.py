"""Isolate query and reference segmentation errors on the archived paired edits."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read, sha
from metric_geometry.score import vectors, squared_margin
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from quantity_material.analyze import outcomes
from set_comparison.train import Comparator, region_features


def image_stats(pred, truth):
    count = len(truth)
    return [len(pred), count, match(pred, truth)]


def edited_object(pred, truth, base):
    novel = np.any(truth & ~base, axis=(1, 2))
    assert novel.sum() == 1
    piece = truth[novel]
    return [match(pred, piece), int(piece.sum()), int((piece & ~base).sum())]


@torch.inference_mode()
def run(root):
    data = root / "trace-input"
    lock = read(Path("scripts/perimeter_edit/lock.json"))
    assert all(sha(data / n) == h for n, h in lock.items())
    rows = sorted(read(data / "rows.json"))
    swap = np.arange(len(rows)) ^ 1
    assert len(rows) == 128 and all(
        rows[i][:2] == rows[i ^ 1][:2] and rows[i][2] != rows[i ^ 1][2]
        for i in range(len(rows))
    )
    rng = np.random.default_rng(281351)
    draw = np.concatenate(
        [rng.integers(c * 16, (c + 1) * 16, (10000, 16)) for c in range(4)], axis=1
    )

    def summarize(values):
        return describe(values.reshape(64, -1).mean(1), draw)

    report = {}
    save = {}
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, "cpu")
        det = Detector().eval()
        det.load_state_dict(
            torch.load(
                data / f"plain{seed}-wide.pt", map_location="cpu", weights_only=True
            )["detector"]
        )
        head = Comparator("sum").eval()
        head.load_state_dict(
            torch.load(
                data / f"plain{seed}-varied.pt", map_location="cpu", weights_only=True
            )
        )
        descriptors = {"detected": [], "verified": []}
        quality = []
        edit = []
        for *_, sid in rows:
            with np.load(data / f"{sid}.npz") as z:
                images = np.concatenate(
                    [z[key].reshape(-1, 128, 128, 3) for key in ("query", "bank")]
                )
                grid = frame_grid(view(images, "gray"), z, enc)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                fg = (abs(images.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                truth = [masks(m, False) for m in fg]
                pred = [
                    masks(m, True)
                    for m in (det(grid).sigmoid()[:, 0].numpy() >= 0.5) & keep
                ]
                assert [len(v) for v in truth] == [5, 5, 6] * 2 + [5, 6] * 5
                for k, partition in (("detected", pred), ("verified", truth)):
                    descriptors[k].extend(region_features(grid, partition))
                quality.append(
                    [image_stats(p, t) for p, t in zip(pred, truth, strict=True)]
                )
                edit.append(
                    [
                        [
                            edited_object(pred[start + i], truth[start + i], fg[start])
                            for i in (1, 2)
                        ]
                        for start in (0, 3)
                    ]
                )
        em = {}
        for k, desc in descriptors.items():
            x = pad_sequence(desc, batch_first=True)
            valid = (
                torch.arange(x.shape[1]) < torch.tensor([len(v) for v in desc])[:, None]
            )
            em[k] = vectors(head, (x, valid)).reshape(128, 16, -1)
        qual = np.array(quality)
        complete = (qual[..., 0] == qual[..., 1]) & (qual[..., 0] == qual[..., 2])
        qp = complete[:, :6].reshape(128, 2, 3)
        bp = complete[:, 6:].reshape(128, 5, 2)
        edits = np.array(edit)
        stats = {}
        for i, key in enumerate(("enlarged", "added")):
            ok = edits[:, :, i, 0].astype(bool)
            stats[key] = dict(
                complete=summarize(qp[:, :, i + 1]),
                edited_object_match=summarize(ok),
                missed=int((~ok).sum()),
                median_missed_area=float(np.median(edits[:, :, i, 1][~ok]))
                if (~ok).any()
                else None,
                median_matched_area=float(np.median(edits[:, :, i, 1][ok]))
                if ok.any()
                else None,
            )
        stats["bank"] = {str(n + 5): summarize(bp[:, :, n]) for n in (0, 1)}
        stats["both_query_partitions_complete"] = summarize(qp[:, :, 1:].all(-1))
        result = {}
        with np.load(root / "length-replay/results" / f"plain{seed}.npz") as archived:
            assert np.array_equal(archived["ids"], [r[3] for r in rows])
            for rule in ("raw", "normalized"):
                systems = {}
                vals = {}
                for qname, qe in em.items():
                    for bname, be in em.items():
                        q = qe[:, :6].reshape(128, 2, 3, -1)
                        b = be[swap, 6:].reshape(128, 5, 2, -1)
                        if rule == "normalized":
                            q, b = F.normalize(q, dim=-1), F.normalize(b, dim=-1)
                        margin = squared_margin(q, b).numpy()
                        k = qname + "_query_" + bname + "_bank"
                        vals[k] = outcomes(margin)
                        systems[k] = {
                            key: summarize(vals[k][key])
                            for key in ("order", "enlarged_five", "added_six", "both")
                        }
                        if qname == bname:
                            tag = ("varied_raw_" if rule == "raw" else "varied_") + (
                                "reference" if qname == "verified" else "detected"
                            )
                            systems[k]["archive_choice_disagreements"] = int(
                                (np.sign(margin) != np.sign(archived[tag])).sum()
                            )
                        save[f"{seed}_{rule}_{k}"] = margin
                baseline = vals["detected_query_detected_bank"]["both"]
                delta = {}
                for k, v in vals.items():
                    if k != "detected_query_detected_bank":
                        delta[k] = summarize(v["both"] - baseline)
                diff = (
                    vals["verified_query_verified_bank"]["both"]
                    - vals["verified_query_detected_bank"]["both"]
                    - vals["detected_query_verified_bank"]["both"]
                    + baseline
                )
                result[rule] = dict(
                    systems=systems, joint_gain=delta, joint_interaction=summarize(diff)
                )
        report[seed] = dict(partitions=stats, readouts=result)
        save[f"{seed}_partitions"] = qual
        save[f"{seed}_edit_matches"] = edits
        print(seed, stats, {k: v["joint_gain"] for k, v in result.items()}, flush=True)
    np.savez_compressed(root / "region-swap.npz", ids=[r[3] for r in rows], **save)
    (root / "region-swap.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
