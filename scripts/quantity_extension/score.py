"""Frozen object-set judgments across groups formed with zero, one or two additions."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from set_comparison.train import objects, bank_margins, tally_margins, Comparator


def features(data, rows, enc, det):
    vectors = []
    for name, _ in rows:
        with np.load(data / name) as z:
            frames = z["frames"]
            assert frames.shape == (3, 5, 2, 128, 128, 3)
            vectors.extend(objects(frames.reshape(-1, 128, 128, 3), z, enc, det))
    sizes = torch.tensor([len(v) for v in vectors], device=vectors[0].device)
    x = pad_sequence(vectors, batch_first=True)
    m = torch.arange(x.shape[1], device=x.device)[None] < sizes[:, None]
    return x.reshape(-1, 3, 5, 2, *x.shape[-2:]), m.reshape(-1, 3, 5, 2, m.shape[-1])


def paired_banks(a, b, margin):
    return torch.stack(
        [
            torch.stack([margin(a[:, i], b[:, j]) for j in range(3)], 1)
            for i in range(3)
        ],
        1,
    )


@torch.inference_mode()
def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    parts = []
    for k in ("dominant", "dispersed"):
        name = k + ".json"
        assert sha(data / name) == lock[name]
        rows = read(data / name)
        assert len(rows) == len({v[0] for v in rows}) == 128 and all(
            sha(data / n) == h for n, h in rows
        )
        parts.append(rows)
    assert not {Path(v[0]).stem for v in parts[0]} & {Path(v[0]).stem for v in parts[1]}
    out.mkdir(parents=True, exist_ok=True)
    for s in (0, 1):
        enc = patch_encoder(data, s, lock, device)
        det = Detector().to(device).eval()
        name = f"plain{s}-wide.pt"
        assert sha(data / name) == lock[name]
        det.load_state_dict(
            torch.load(data / name, weights_only=True, map_location=device)["detector"]
        )
        a, b = [features(data, rows, enc, det) for rows in parts]
        ca, cb = a[1].sum(-1), b[1].sum(-1)

        def two(left, right, margin):
            return (
                torch.stack(
                    [
                        paired_banks(left, right, margin),
                        paired_banks(right, left, margin),
                    ],
                    dim=1,
                )
                .cpu()
                .numpy()
            )

        vals = dict(
            tally=two(ca, cb, tally_margins),
            left_counts=ca.cpu().numpy(),
            right_counts=cb.cpu().numpy(),
            left_ids=[int(Path(r[0]).stem) for r in parts[0]],
            right_ids=[int(Path(r[0]).stem) for r in parts[1]],
        )
        oracle = (
            torch.arange(3, device=device)[:, None, None]
            + torch.tensor([3, 4], device=device)
        ).expand(128, 3, 5, 2)
        vals["oracle"] = two(oracle, oracle, tally_margins)
        for i, k in enumerate(
            ("initial_sum", "sum", "initial_mean", "mean", "shuffled")
        ):
            torch.manual_seed(218939 + s)
            h = Comparator("mean" if "mean" in k else "sum").to(device).eval()
            if not k.startswith("initial"):
                name = f"plain{s}-{k}.pt"
                assert sha(data / name) == lock[name]
                h.load_state_dict(
                    torch.load(data / name, weights_only=True, map_location=device)
                )
            embs = [
                torch.cat(
                    [h(x, m) for x, m in zip(xs.split(16), ms.split(16), strict=True)]
                )
                for xs, ms in (a, b)
            ]
            vals[k] = two(*embs, bank_margins)
            print("offset_step", s * 10 + i + 1, flush=True)
        np.savez_compressed(out / f"plain{s}.npz", **vals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
