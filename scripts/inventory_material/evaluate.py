"""Frozen visual comparisons within one family and across material distributions."""

import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from rearrangement.features import tokens
from inventory_static.model import read, sha, load_nets


@torch.inference_mode()
def encode(path, target, heads, frame_key="frames"):
    with np.load(path) as z:
        frames = z[frame_key].reshape(10, 128, 128, 3)
        x = tokens(np.repeat(frames[:, None], 4, axis=1), z, target)
        patches = np.flatnonzero(z["box"])
        weights = x.new_full((1, x.shape[1], 1), 1 / x.shape[1])
        vals = {"native": x}
        for k, h in heads.items():
            vals[k] = h(x, weights)
    return patches, vals


def save_embeddings(encoded, rows, split):
    # One vector per picture for a later diagnostic; the primary comparison stays frozen.
    for method in ("native", "original", "shifted"):
        x = encoded[1][method]
        if method == "native":
            x = x.mean(1)
        rows.setdefault(split + "_embedding_" + method, []).append(
            x.reshape(5, 2, -1).cpu().numpy()
        )


def margins(query, bank, same):
    iq, a = query
    ib, b = bank
    _, q_ix, b_ix = np.intersect1d(iq, ib, return_indices=True)
    if not len(q_ix):
        raise ValueError("Empty common tray region for native comparison")
    out = {}
    for k, v in a.items():
        if k == "native":
            x = v[:, q_ix].flatten(1)
            y = b[k][:, b_ix].flatten(1)
            d = torch.cdist(x, y, p=1) / x.shape[-1]
        else:
            d = 1 - v @ b[k].T
        if same:
            index = torch.arange(10, device=d.device)
            if not (d[index, index] < d[index, index ^ 1]).all():
                raise ValueError(f"Same-pair copy calibration failed: {k}")
        d = d.reshape(5, 2, 5, 2)
        if same:
            dist = torch.stack(
                [
                    d[i, :, torch.arange(5, device=d.device) != i].mean(1)
                    for i in range(5)
                ]
            )
        else:
            dist = d.mean(2)
        out[k] = (dist[:, :, 1] - dist[:, :, 0]).cpu().numpy()
    return out


def main(data, models, refs, adapted, out):
    out.mkdir(exist_ok=True, parents=True)
    lock = read(Path(__file__).with_name("material-lock.json"))
    splits = {}
    for name in ("ordinary", "dominant", "dispersed"):
        folder = data / name
        assert sha(folder / "manifest.json") == lock[name]
        splits[name] = [(folder / f, h) for f, h in read(folder / "manifest.json")]
        for p, h in splits[name]:
            assert sha(p) == h
    assert (
        len(splits["ordinary"]) == 256
        and len(splits["dominant"]) == len(splits["dispersed"]) == 128
    )
    all_names = [p.name for ls in splits.values() for p, h in ls]
    assert len(all_names) == len(set(all_names))
    for s, p in enumerate(("plain0", "plain1")):
        target, old = load_nets(refs, models, p, "cuda")
        heads = {"original": old["true"]}
        for arm in ("fixed", "shifted", "resizing"):
            f = adapted / f"{p}-{arm}.pt"
            assert sha(f) == lock["heads"][f.name]
            ck = torch.load(f, map_location="cpu", weights_only=True)
            assert ck["seed"] == s and ck["arm"] == arm
            h = copy.deepcopy(old["true"])
            h.load_state_dict(ck["head"])
            heads[arm] = h.eval()
        rows = {}
        ids = {}
        for i, (f, _) in enumerate(splits["ordinary"]):
            a = encode(f, target, heads)
            save_embeddings(a, rows, "ordinary")
            for k, v in margins(a, a, True).items():
                rows.setdefault("within_" + k, []).append(v)
            if i % 16 == 15:
                print("study_step", s * 512 + i + 1, flush=True)
        ids["ordinary"] = [int(f.stem) for f, _ in splits["ordinary"]]
        for fam in ("dominant", "dispersed"):
            ids[fam] = [int(f.stem) for f, _ in splits[fam]]
        for i, ((f, _), (g, _)) in enumerate(
            zip(splits["dominant"], splits["dispersed"], strict=True)
        ):
            a = encode(f, target, heads)
            b = encode(g, target, heads)
            save_embeddings(a, rows, "dominant")
            save_embeddings(b, rows, "dispersed")
            for z in (a, b):
                margins(z, z, True)
            ab = margins(a, b, False)
            ba = margins(b, a, False)
            for k in ab:
                rows.setdefault("cross_" + k, []).append(np.stack([ab[k], ba[k]]))
            if i % 8 == 7:
                print("study_step", s * 512 + 256 + (i + 1) * 2, flush=True)
        np.savez_compressed(out / f"{p}.npz", **rows, **ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "models", "refs", "adapted", "out"):
        p.add_argument(k, type=Path)
    main(**vars(p.parse_args()))
