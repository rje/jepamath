"""Score frozen pretraining distances and archived learned comparisons on the same features."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch
from rearrangement.features import tokens, Comparison
from jepatrain.model import Encoder
from inventory_static.layout import indices, contrasts

HERE = Path(__file__).parent


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_nets(refs, models, parent, device):
    pins = read(HERE / "parents.json")
    for f, d in pins["parents"][parent].items():
        assert sha(refs / parent / f) == d
    ck = torch.load(
        refs / parent / "weights_100000.pt", map_location="cpu", weights_only=True
    )
    assert ck["step"] == 100000
    target = Encoder(dim=384, depth=8, heads=6)
    target.load_state_dict(ck["tgt"])
    target.to(device).eval()
    heads = {}
    for name in ("true", "shuffled"):
        p = models / f"{parent}-{name}.pt"
        assert sha(p) == pins["heads"]["heads"][parent][name]
        state = torch.load(p, map_location="cpu", weights_only=True)
        assert state["step"] == 100000 and state["stamp"][:3] == [
            pins["heads"]["fit"],
            parent,
            name,
        ]
        h = Comparison()
        h.load_state_dict(state["head"])
        heads[name] = h.to(device).eval()
    return target, heads


@torch.inference_mode()
def score(z, target, heads, reverse):
    keys, banks, q = indices()
    frames = np.repeat(z["frames"][:, None], 4, axis=1)
    f = tokens(frames, z, target)
    w = f.new_full((1, f.shape[1], 1), 1 / f.shape[1])
    res = {}
    for name, h in {"native": None, **heads}.items():
        v = f if h is None else h(f, w)
        # Compute every exemplar distance once. Alternate candidate presentation order by layout.
        order = banks[::-1].copy() if reverse else banks
        pairs = v[order.ravel()]
        if h is None:
            dist = torch.cat(
                [
                    torch.cdist(chunk.flatten(1), pairs.flatten(1), p=1)
                    / pairs[0].numel()
                    for chunk in v.split(16)
                ]
            )
            # The positive is a literal copy; the opposite count is always independently rendered.
            canonical = dist.reshape(len(keys), 2, 4, 4)
            for c in (0, 1):
                row = banks[c].ravel()
                own = (1 - c) if reverse else c
                true = canonical[row, own].reshape(16, 16).diagonal()
                other = canonical[row, 1 - own].reshape(16, 16).diagonal()
                if not ((true == 0) & (other > true)).all():
                    raise ValueError("Copy check failed")
        else:
            dist = 1 - v @ pairs.T
        d = dist.reshape(len(keys), 2, 4, 4).mean(-1).cpu().numpy()
        if reverse:
            d = d[:, ::-1]
        res[name] = contrasts(d[q]).astype("float32")
    return res


def run(data, models, refs, out):
    lock = read(HERE / "test-lock.json")
    assert sha(data / "manifest.json") == lock["manifest"]
    manifest = read(data / "manifest.json")
    out.mkdir(exist_ok=True, parents=True)
    assert len(manifest) == 256
    for s, parent in enumerate(("plain0", "plain1")):
        target, heads = load_nets(refs, models, parent, "cuda")
        block = {}
        for i, (fn, d) in enumerate(manifest):
            p = data / fn
            assert sha(p) == d
            with np.load(p) as z:
                row = score(z, target, heads, bool(i % 2))
            for k, v in row.items():
                block.setdefault(k, []).append(v)
            if i % 16 == 15:
                print("layouts_scored", s * 256 + i + 1, flush=True)
        f = out / f"{parent}.npz"
        with f.with_suffix(".part").open("wb") as fp:
            np.savez_compressed(
                fp, seeds=[int(Path(x).stem) for x, _ in manifest], **block
            )
        f.with_suffix(".part").replace(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "models", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.data, a.models, a.refs, a.out)
