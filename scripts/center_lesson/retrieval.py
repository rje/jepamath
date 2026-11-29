"""Check generalization of same-stock retrieval using pilot layouts withheld from training."""

import argparse, copy, json
from pathlib import Path
import numpy as np
import torch
from inventory_static.model import load_nets, read, sha
from rearrangement.features import tokens


@torch.inference_mode()
def run(data, models, refs, out):
    rows = read(data / "manifest.json")
    assert (
        sha(data / "manifest.json")
        == read(Path(__file__).with_name("pilot-lock.json"))["manifest"]
    )
    assert len(rows) == 32
    for p in ("plain0", "plain1"):
        target, old = load_nets(refs, models, p, "cuda")
        heads = {"original": old["true"]}
        for arm in ("fixed", "shifted"):
            f = torch.load(out / f"{p}-{arm}.pt", map_location="cpu", weights_only=True)
            h = copy.deepcopy(old["true"])
            assert f["arm"] == arm and f["inputs"] == read(
                Path(__file__).with_name("lock.json")
            )
            h.load_state_dict(f["head"])
            heads[arm] = h.eval()
        ds = {arm: [] for arm in heads}
        for fn, digest in rows:
            assert sha(data / fn) == digest
            with np.load(data / fn) as z:
                frames = np.repeat(
                    z["frames"].reshape(24, 128, 128, 3)[:, None], 4, axis=1
                )
                x = tokens(frames, z, target)
                w = x.new_full((1, x.size(1), 1), 1 / x.size(1))
                for name, h in heads.items():
                    y = h(x, w).reshape(8, 3, -1)
                    ds[name].append(
                        torch.stack([y[:, 0] @ y[:, j].T for j in (1, 2)]).cpu().numpy()
                    )
        np.savez_compressed(
            out / f"{p}-pilot.npz", seeds=[int(Path(fn).stem) for fn, _ in rows], **ds
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "models", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.data, a.models, a.refs, a.out)
