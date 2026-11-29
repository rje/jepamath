"""Compare equal video exposure with ordinary versus broader moving pieces."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from instance_discovery.detect import (
    cache,
    fit,
    layout_scores,
    threshold,
    GroupingHead,
    RADIUS,
)
from inventory_static.model import read, sha, load_nets


def dataset(root, key, lock):
    folder = root / key
    assert sha(folder / "manifest.json") == lock[key]
    return [folder / filename for filename, digest in read(folder / "manifest.json")]


def training_data(base, extra):
    # Only the detector learns in this experiment. It uses full-image RGB motion masks.
    return dict(
        ids=np.concatenate([base["ids"], extra["ids"]]),
        grid=torch.cat([base["grid"], extra["grid"]]),
        mask=torch.cat([base["mask"], extra["mask"]]),
        owner=torch.cat([base["owner"], extra["owner"] + len(base["ids"])]),
    )


def train(data, models, refs, grouping, out):
    out.mkdir(parents=True, exist_ok=True)
    lock = read(Path(__file__).with_name("lock.json"))
    inputs = {
        k: dataset(data, k, lock)
        for k in (
            "base",
            "ordinary",
            "broader",
            "dev",
            "box",
            "cylinder",
            "dominant",
            "dispersed",
        )
    }
    for k, files in inputs.items():
        assert len(files) == (
            256 if k in ("base", "ordinary", "broader") else 32 if k == "dev" else 128
        )
        assert all(
            sha(f) == h
            for f, (_, h) in zip(files, read(data / k / "manifest.json"), strict=True)
        )
    assert [f.name for f in inputs["ordinary"]] == [f.name for f in inputs["broader"]]
    ids = [p.stem for k, files in inputs.items() if k != "broader" for p in files]
    assert len(ids) == len(set(ids))
    keeps = []
    for p in inputs["dev"]:
        with np.load(p) as z:
            keeps.append(z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"])
    a = torch.arange(-RADIUS, RADIUS + 1, device="cuda")
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    off = torch.stack([xx.flatten(), yy.flatten()], -1)
    for seed in (0, 1):
        parent = f"plain{seed}"
        enc, _ = load_nets(refs, models, parent, "cuda")
        ck = grouping / f"{parent}-spatial.pt"
        assert sha(ck) == lock["heads"][ck.name]
        group = GroupingHead().to("cuda").eval()
        group.load_state_dict(
            torch.load(ck, map_location="cuda", weights_only=True)["head"]
        )
        base = cache(data / "base", enc, "cuda", True)
        dev = cache(data / "dev", enc, "cuda", False)
        for arm in ("ordinary", "broader"):
            extra = cache(data / arm, enc, "cuda", True, max_extent=None)
            d = training_data(base, extra)
            assert len(d["ids"]) == 512 and len(d["mask"]) == 1792
            model, loss = fit(d, seed)
            del d, extra
            cut, cal = threshold(dev, model, keeps)
            stem = f"{parent}-{arm}"
            torch.save(
                dict(
                    detector=model.state_dict(), cut=cut, seed=seed, arm=arm, lock=lock
                ),
                out / f"{stem}-detector.pt",
            )
            arrays = {}
            for k in ("box", "cylinder", "dominant", "dispersed"):
                rows = [
                    layout_scores(f, k, model, group, enc, cut, off) for f in inputs[k]
                ]
                arrays[k] = np.asarray(rows)
                arrays[k + "_seeds"] = [int(f.stem) for f in inputs[k]]
            np.savez_compressed(out / f"{stem}.npz", **arrays)
            (out / f"{stem}-fit.json").write_text(
                json.dumps(dict(loss=loss, cut=cut, calibration=cal))
            )
            print("finished", seed, arm, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("data", "models", "refs", "grouping", "out"):
        p.add_argument(arg, type=Path)
    train(**vars(p.parse_args()))
