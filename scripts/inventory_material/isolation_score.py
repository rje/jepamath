"""Frozen cross-family choices after removing the same shared objects from each pair."""

import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from inventory_material.evaluate import encode, margins
from inventory_static.model import read, sha, load_nets


def run(data, models, refs, adapted, out):
    out.mkdir(exist_ok=True, parents=True)
    lock = read(Path(__file__).with_name("isolation-lock.json"))
    pins = read(Path(__file__).with_name("material-lock.json"))["heads"]
    families = []
    for family in ("dominant", "dispersed"):
        folder = data / family
        assert sha(folder / "manifest.json") == lock[family]
        files = read(folder / "manifest.json")
        assert len(files) == 128
        paths = [folder / f for f, h in files]
        assert all(sha(p) == h for p, (_, h) in zip(paths, files, strict=True))
        families.append(paths)
    for s in (0, 1):
        parent = f"plain{s}"
        target, old = load_nets(refs, models, parent, "cuda")
        heads = {"original": old["true"]}
        for method in ("shifted", "fixed", "resizing"):
            f = adapted / f"{parent}-{method}.pt"
            assert sha(f) == pins[f.name]
            ck = torch.load(f, map_location="cpu", weights_only=True)
            assert ck["seed"] == s and ck["arm"] == method
            h = copy.deepcopy(old["true"])
            h.load_state_dict(ck["head"])
            heads[method] = h.eval()
        result = {}
        ids = {
            k: [int(f.stem) for f in v]
            for k, v in zip(("dominant", "dispersed"), families)
        }
        for i, (left, right) in enumerate(zip(*families, strict=True)):
            for mode in ("middle", "small", "large"):
                a = encode(left, target, heads, mode)
                b = encode(right, target, heads, mode)
                for v in (a, b):
                    margins(v, v, True)
                ab = margins(a, b, False)
                ba = margins(b, a, False)
                for k in ab:
                    result.setdefault(mode + "_" + k, []).append(
                        np.stack([ab[k], ba[k]])
                    )
            if i % 8 == 7:
                print("study_step", s * 128 + i + 1, flush=True)
        np.savez_compressed(out / f"{parent}.npz", **result, **ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "models", "refs", "adapted", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
