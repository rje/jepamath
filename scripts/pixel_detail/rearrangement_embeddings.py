"""Cache frozen, main-tray-only set representations for a rearrangement-distance study."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from instance_discovery.detect import frame_grid
from inventory_static.model import read, sha
from metric_geometry.score import vectors, squared_margin
from palette_transfer.components import masks
from pixel_detail.completion_six import completed_regions
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.local_contrast import contrast_channels
from set_comparison.train import region_features, Comparator
from visible_reservoir.motion_axis import select


@torch.inference_mode()
def build(home, out, seed):
    out.mkdir(exist_ok=True, parents=True)
    edit = home / "conservation-confirm/trace-input"
    study = home / "visible-reservoir"
    enc, parent, old_heads = load_detectors(home, seed)
    completion = load_head(home / "mask-completion/results", seed, "appearance")
    head = Comparator("sum").eval()
    f = study / f"results/plain{seed}-side.pt"
    assert sha(f) == read(study / "results/weights.json")[f.name]
    head.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    edit_lock = read(Path("scripts/visible_reservoir/edit-lock.json"))
    assert all(sha(edit / k) == v for k, v in edit_lock.items())
    edit_names = [edit / f"{r[3]}.npz" for r in sorted(read(edit / "rows.json"))]
    all_ids = set()
    for split, (names, occupancy) in (
        ("fit", select(study / "fit", True)),
        ("held", select(study / "balanced-confirm", False)),
        ("edit", (edit_names, None)),
    ):
        ids = [int(Path(n).stem) for n in names]
        assert len(set(ids)) == len(ids) and not all_ids.intersection(ids)
        all_ids.update(ids)
        descriptors = []
        for name in names:
            with np.load(name) as z:
                if split == "edit":
                    images = np.concatenate(
                        [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                    )
                else:
                    images = z["frames"].copy()
                    images[:, z["hopper"]] = np.median(
                        z["empty"][z["ring"]], axis=0
                    ).astype(np.uint8)
                grid = frame_grid(view(images, "gray"), z, enc)
                logits = parent(grid)
                ch = contrast_channels(images, z, "cpu")
                pr = {
                    k: h(logits, ch, k).sigmoid()[:, 0].numpy()
                    for k, h in old_heads.items()
                }
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                regions = []
                for i, img in enumerate(images):
                    n, r = [
                        masks((pr[k][i] >= 0.5) & keep, True)
                        for k in ("neutral", "rgb")
                    ]
                    regs = completed_regions(
                        img, keep, pr["rgb"][i], n, r, {"appearance": completion}
                    )
                    regions.append(regs["appearance"])
                descriptors.extend(region_features(grid, regions))
        x = pad_sequence(descriptors, batch_first=True)
        valid = (
            torch.arange(x.shape[1])
            < torch.tensor([len(v) for v in descriptors])[:, None]
        )
        a = vectors(head, (x, valid)).reshape(len(names), -1, 32)
        data = dict(ids=ids, embedding=a.numpy())
        if occupancy is not None:
            data["occupancy"] = occupancy
        else:
            q = a[:, :6].reshape(128, 2, 3, 32)
            b = a[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32)
            raw = squared_margin(q, b).numpy()
            with np.load(
                home / "mask-completion/count-transfer" / f"seed-{seed}.npz"
            ) as z:
                assert np.array_equal(
                    np.sign(raw), np.sign(z["completion"])
                ) and np.array_equal(np.array(ids, dtype=str), z["ids"].astype(str))
        np.savez_compressed(out / f"{split}-{seed}.npz", **data)
        print(split, seed, a.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    build(**vars(p.parse_args()))
