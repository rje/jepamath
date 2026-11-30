"""Replace only the partition of each test image by a verified reference partition."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import frame_grid, Detector
from inventory_static.model import read
from palette_transfer.components import masks
from set_comparison.train import Comparator, bank_margins
from torch.nn.utils.rnn import pad_sequence


@torch.inference_mode()
def panel(root, enc, det, offsets=None):
    found = []
    oracle = []
    sizes = []
    ids = []
    for m in sorted(root.glob("cell-*/manifest.json")):
        for row in read(m)["rows"]:
            seed = row["seed"]
            ids.append(seed)
            with np.load(m.parent / f"{seed}.npz") as z:
                raw = z["frames"]
                assert raw.shape[:-3] in ((5, 2), (3, 5, 2), (4, 5, 2))
                if offsets is not None:
                    raw = raw[list(offsets)]
                bank_shape = raw.shape[:-3]
                frame = raw.reshape(-1, 128, 128, 3)
                grid = frame_grid(view(frame, "gray"), z, enc)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                fg = (det(grid).sigmoid()[:, 0].cpu().numpy() >= 0.5) & keep
                truth = (
                    np.abs(frame.astype(np.int16) - z["empty"]).max(-1) > 10
                ) & keep
                for i, g in enumerate(grid):
                    detected = masks(fg[i], True)
                    ref = masks(truth[i])
                    offset = i // 10 if offsets is None else offsets[i // 10]
                    assert len(ref) == 3 + offset + i % 2
                    sizes.append((len(detected), len(ref)))
                    for regions, dest in ((detected, found), (ref, oracle)):
                        w = torch.as_tensor(
                            regions.reshape(len(regions), 16, 8, 16, 8)
                            .sum((2, 4))
                            .reshape(len(regions), 256),
                            dtype=g.dtype,
                            device=g.device,
                        )
                        dest.append((w / w.sum(1, keepdim=True)) @ g.reshape(256, 384))

    def pack(seq):
        x = pad_sequence(seq, batch_first=True)
        v = (
            torch.arange(x.shape[1], device=x.device)[None]
            < torch.tensor([len(q) for q in seq], device=x.device)[:, None]
        )
        return x.reshape(-1, *bank_shape, *x.shape[1:]), v.reshape(
            -1, *bank_shape, v.shape[-1]
        )

    return pack(found), pack(oracle), np.array(sizes).reshape(-1, *bank_shape, 2), ids


def heads(s, path):
    out = {}
    for k in ("initial_sum", "sum", "initial_mean", "mean", "shuffled"):
        torch.manual_seed(218939 + s)
        h = Comparator("mean" if "mean" in k else "sum")
        if not k.startswith("initial"):
            h.load_state_dict(
                torch.load(
                    path / f"plain{s}-{k}.pt", weights_only=True, map_location="cpu"
                )
            )
        out[k] = h.eval()
    return out


@torch.inference_mode()
def run(root, weights, out):
    out.mkdir(exist_ok=True, parents=True)
    lock = read(Path("scripts/set_comparison/lock.json"))
    for s in (0, 1):
        enc = patch_encoder(weights, s, lock, "cpu")
        det = Detector().eval()
        det.load_state_dict(
            torch.load(
                weights / f"plain{s}-wide.pt", weights_only=True, map_location="cpu"
            )["detector"]
        )
        a, b = [panel(root / k, enc, det) for k in ("dominant", "dispersed")]
        result = {
            "counts_a": a[2],
            "counts_b": b[2],
            "left_ids": a[3],
            "right_ids": b[3],
        }
        for name, h in heads(s, root / "results").items():
            for ix, k in enumerate(("original", "reference")):
                l = h(*a[ix])
                r = h(*b[ix])
                result[name + "_" + k] = torch.stack(
                    (bank_margins(l, r), bank_margins(r, l)), dim=1
                ).numpy()
        np.savez_compressed(out / f"plain{s}.npz", **result)
    print("Two-seed diagnostic complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "weights", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
