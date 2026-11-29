"""Compare frozen inventory metrics across matched round and square displays."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from paired_future_train import atomic_json
from jepatrain.placement_eval import intervals
from parent_crosscheck import sha
from rearrangement.train import encoder
from rearrangement.features import tokens, Comparison
from shape_transfer.controls import DIRECTIONS
from site_choice_score import wins
from shape_transfer.qualify import HERE


def read(p):
    return json.loads(p.read_text())


@torch.inference_mode()
def score(z, target, heads):
    feats = []
    for key in ("images", "square_images"):
        arr = z[key][1:].reshape(40, 4, 128, 128, 3)
        feats.append(tokens(arr, z, target))
    out = {}
    for method, h in {"native": None, **heads}.items():
        f = []
        for x in feats:
            w = x.new_full((1, x.size(1), 1), 1 / x.size(1))
            y = x if h is None else h(x, w)
            f.append(y.reshape(2, 4, 5, *y.shape[1:]))
        results = []
        for a, b in DIRECTIONS:
            query = f[a][:, :, 0, None, None, None]
            bank = f[b][None, None, :, :, 1:]
            d = (
                (query - bank).abs().mean((-2, -1))
                if h is None
                else 1 - (query * bank).sum(-1)
            )
            results.append(d.cpu().numpy().mean(-1).tolist())
        out[method] = results
    return out


def summarize(rows, w):
    def stats(v):
        return dict(
            three=intervals(v[:, 0]),
            four=intervals(v[:, 1]),
            balanced=intervals(v.mean(-1)),
        )

    raw = {}
    for arm in ("true", "shuffled", "native"):
        distances = np.asarray([r["distances"][arm] for r in rows])
        if distances.shape != (256, 4, 2, 4, 2, 4) or not np.isfinite(distances).all():
            raise ValueError("Bad mean bank distances")
        delta = distances[:, :, :, :, 1, None, :] - distances[:, :, :, :, 0, :, None]
        parts = wins(delta * np.array([1, -1])[None, None, :, None, None, None])
        raw[arm] = (parts * w[:, None]).sum((-3, -2, -1))
    ds = {}
    names = ("round_to_square", "square_to_round", "round_to_round", "square_to_square")
    for j, k in enumerate(names):
        v = {arm: stats(x[:, j]) for arm, x in raw.items()}
        v["advantage"] = {
            arm: stats(raw["true"][:, j] - raw[arm][:, j])
            for arm in ("shuffled", "native")
        }
        ds[k] = v
    cross = {arm: stats(x[:, :2].mean(1)) for arm, x in raw.items()}
    delta = {names[j]: stats(raw["true"][:, j] - raw["true"][:, j + 2]) for j in (0, 1)}
    gain = all(
        ds[k]["advantage"][arm]["balanced"][1] > 0
        for k in names[:2]
        for arm in ("shuffled", "native")
    )
    absolute = all(
        ds[k]["true"][c][1] > 0.75 for k in names[:2] for c in ("three", "four")
    )
    return dict(
        directions=ds,
        cross_average=cross,
        change_from_within_shape=delta,
        learning_gain=gain,
        absolute=absolute,
        passed=gain and absolute,
    )


def run(stage, data, models, refs, out, prefix="plain"):
    out.mkdir(parents=True, exist_ok=True)
    m = read(data / "manifest.json")
    pin = sha(data / "manifest.json")
    digest = sha(models / "models.json")
    if prefix == "object":
        expected = read(HERE.parent / "object_pretraining/models-identity.json")[
            "manifest"
        ]
        orig = read(HERE.parent / "rearrangement/models-identity.json")["manifest"]
        if m["models"] != orig:
            raise ValueError("Original plain comparator identity differs")
    else:
        expected = m["models"]
    if (
        pin != read(HERE / "identity.json")["manifest"]
        or digest != expected
        or sha(data / "weights.npz") != m["weights"]
        or m["protocol"] != sha(HERE.parents[1] / "docs/2026-11-29-cross-shape-confirmation.md")
    ):
        raise ValueError("Changed registered inputs")
    spec = read(models / "models.json")
    with np.load(data / "weights.npz") as z:
        w = z["weights"]
        if [r["seed"] for r in m["rows"]] != z["seeds"].tolist() or len(
            set(z["seeds"])
        ) != 256:
            raise ValueError("Wrong layout order")
    parents = {}
    for idx in range(2):
        parent = f"{prefix}{idx}"
        if stage == "score":
            tgt = encoder(refs / parent, m, parent)
            heads = {}
            for name in ("true", "shuffled"):
                p = models / f"{parent}-{name}.pt"
                if sha(p) != spec["heads"][parent][name]:
                    raise ValueError("Wrong head weights")
                val = torch.load(p, map_location="cpu", weights_only=True)
                if val["step"] != 100000 or val["stamp"][:3] != [
                    spec["fit"],
                    parent,
                    name,
                ]:
                    raise ValueError("Wrong milestone")
                h = Comparison()
                h.load_state_dict(val["head"])
                heads[name] = h.cuda().eval()
        rows = []
        for start in range(0, 256, 16):
            block = m["rows"][start : start + 16]
            p = out / f"{parent}-{start:03}.json"
            if stage == "score" and not p.exists():
                values = []
                for r in block:
                    f = data / r["file"]
                    if sha(f) != r["sha256"]:
                        raise ValueError("Changed pair")
                    with np.load(f) as z:
                        values.append(
                            dict(seed=r["seed"], distances=score(z, tgt, heads))
                        )
                atomic_json(
                    p, dict(parent=parent, panel=pin, models=digest, rows=values)
                )
            v = read(p)
            if (
                v["parent"],
                v["panel"],
                v["models"],
                [r["seed"] for r in v["rows"]],
            ) != (parent, pin, digest, [r["seed"] for r in block]):
                raise ValueError("Incorrect result block")
            rows.extend(v["rows"])
            if stage == "score":
                print("layouts_scored", 256 * idx + len(rows), flush=True)
        s = summarize(rows, w)
        p = out / f"{parent}-summary.json"
        if stage == "score":
            atomic_json(p, s)
        elif read(p) != s:
            raise ValueError("Local report differs")
        parents[parent] = dict(
            passed=s["passed"],
            gain=s["learning_gain"],
            absolute=s["absolute"],
            summary=sha(p),
        )
    finish = dict(
        parents=parents,
        input=pin,
        models=digest,
        passed=all(s["passed"] for s in parents.values()),
    )
    if stage == "score":
        atomic_json(out / "complete.json", finish)
    elif read(out / "complete.json") != finish:
        raise ValueError("Local decision differs")
    print(finish)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("score", "audit"))
    for k in ("data", "models", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prefix", choices=("object", "plain"), default="plain")
    a = p.parse_args()
    run(a.stage, a.data, a.models, a.refs, a.out, a.prefix)
