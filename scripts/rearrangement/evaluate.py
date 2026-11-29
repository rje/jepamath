"""Test retained stock identity and transfer to independently arranged visible inventories."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from jepatrain.placement_eval import intervals
from paired_future_train import atomic_json
from parent_crosscheck import sha
from site_choice_score import wins
from rearrangement.features import Comparison, endpoints, tokens
from rearrangement.train import bound, encoder


@torch.inference_mode()
def compare(z, target, heads, arrays):
    if arrays:
        imgs = z["images"][1:]
        x = tokens(imgs.reshape(40, 4, 128, 128, 3), z, target)
    else:
        x = endpoints(z, target)
    weight = x.new_full((1, x.size(1), 1), 1 / x.size(1))
    results = {}
    for name, head in {"native": None, **heads}.items():
        f = x if head is None else head(x, weight)
        if arrays:
            f = f.reshape(2, 4, 5, *f.shape[1:])
            query = f[:, :, 0, None, None, None]
            banks = f[None, None, :, :, 1:]
        else:
            query = f[:2, None]
            banks = f[None, 2:]
        d = (
            (query - banks).abs().mean((-2, -1))
            if head is None
            else 1 - (query * banks).sum(-1)
        )
        results[name] = d.cpu().tolist()
    return results


def report(rows, weights=None):
    arrays = weights is not None
    observations = {}
    raw = {}
    methods = {}
    for name in ("true", "shuffled", "native"):
        dist = np.array([r[name] for r in rows])
        if arrays:
            if dist.shape != (256, 2, 4, 2, 4, 4):
                raise ValueError("Wrong bank distances")
            d = dist.mean(-1)
            delta = d[:, :, :, 1, None, :] - d[:, :, :, 0, :, None]
            outcomes = wins(delta * np.array([1, -1])[None, :, None, None, None])
            observations[name] = (weights * outcomes).sum((-3, -2, -1))
            raw[name] = outcomes.mean((-3, -2, -1))
        else:
            if dist.shape != (256, 2, 2):
                raise ValueError("Wrong endpoint distances")
            delta = dist[:, :, 1] - dist[:, :, 0]
            observations[name] = wins(delta * np.array([1, -1]))
            raw[name] = observations[name]

        def stats(v):
            return {
                "three": intervals(v[:, 0]),
                "four": intervals(v[:, 1]),
                "balanced": intervals(v.mean(1)),
            }

        if not np.isfinite(dist).all():
            raise ValueError("Invalid distances")
        methods[name] = {
            "primary": stats(observations[name]),
            "unweighted": stats(raw[name]),
        }
    gains = {
        name: intervals((observations["true"] - observations[name]).mean(1))
        for name in ("shuffled", "native")
    }
    ok = (
        all(methods["true"]["primary"][k][1] > 0.75 for k in ("three", "four"))
        and gains["shuffled"][1] > 0
    )
    if arrays:
        ok = ok and gains["native"][1] > 0
    return dict(methods=methods, true_advantage=gains, passed=bool(ok))


def run(action, heldout, arrays, models, refs, out, prefix="plain"):
    manifests = {
        k: bound(path, k) for k, path in (("heldout", heldout), ("arrays", arrays))
    }
    cert = json.loads((models / "models.json").read_text())
    if (
        sha(models / "models.json")
        != json.loads(
            (
                (Path(__file__).with_name("models-identity.json"))
                if prefix == "plain"
                else (
                    Path(__file__).resolve().parents[1]
                    / "object_pretraining/models-identity.json"
                )
            ).read_text()
        )["manifest"]
    ):
        raise ValueError("Unbound weights")
    with np.load(arrays / "weights.npz") as z:
        w = z["weights"]
        if (
            z["seeds"].tolist() != [r["seed"] for r in manifests["arrays"][0]["rows"]]
            or sha(arrays / "weights.npz") != manifests["arrays"][0]["weights"]
        ):
            raise ValueError("Comparison weights changed")
    out.mkdir(exist_ok=True, parents=True)
    outcomes = {}
    for i in range(2):
        parent = f"{prefix}{i}"
        if action == "score":
            tgt = encoder(refs / parent, manifests["heldout"][0], parent)
            heads = {}
            for name in ("true", "shuffled"):
                p = models / f"{parent}-{name}.pt"
                if sha(p) != cert["heads"][parent][name]:
                    raise ValueError("Wrong head")
                st = torch.load(p, map_location="cuda", weights_only=True)
                if st["step"] != 100000 or st["stamp"][:3] != [
                    cert["fit"],
                    parent,
                    name,
                ]:
                    raise ValueError("Wrong trained weights")
                h = Comparison().cuda().eval()
                h.load_state_dict(st["head"])
                heads[name] = h
        outcomes[parent] = {}
        for j, (split, data) in enumerate((("heldout", heldout), ("arrays", arrays))):
            m, pin = manifests[split]
            if (
                len(m["rows"]) != 256
                or m["parents"] != manifests["heldout"][0]["parents"]
            ):
                raise ValueError("Incorrect study panel")
            rows = []
            for start in range(0, 256, 16):
                part = m["rows"][start : start + 16]
                dest = out / f"{parent}-{split}-{start:03}.json"
                if action == "score" and not dest.exists():
                    values = []
                    for r in part:
                        f = data / r["file"]
                        if sha(f) != r["sha256"]:
                            raise ValueError("Changed observation")
                        with np.load(f) as z:
                            v = compare(z, tgt, heads, split == "arrays")
                        values.append(dict(seed=r["seed"], **v))
                    atomic_json(
                        dest,
                        dict(
                            input=pin,
                            model=sha(models / "models.json"),
                            parent=parent,
                            rows=values,
                        ),
                    )
                block = json.loads(dest.read_text())
                if (block["input"], block["model"], block["parent"]) != (
                    pin,
                    sha(models / "models.json"),
                    parent,
                ) or [r["seed"] for r in block["rows"]] != [r["seed"] for r in part]:
                    raise ValueError("Bad raw block")
                rows.extend(block["rows"])
                if action == "score":
                    print("layouts_scored", 512 * i + 256 * j + len(rows), flush=True)
            summary = report(rows, w if split == "arrays" else None)
            path = out / f"{parent}-{split}.json"
            if action == "score":
                atomic_json(path, summary)
            elif json.loads(path.read_text()) != summary:
                raise ValueError("Statistics replay failed")
            outcomes[parent][split] = summary["passed"]
    finished = dict(
        panels={k: p for k, (_, p) in manifests.items()},
        models=sha(models / "models.json"),
        parents=outcomes,
        joint=all(v for d in outcomes.values() for v in d.values()),
    )
    if action == "score":
        atomic_json(out / "complete.json", finished)
    elif json.loads((out / "complete.json").read_text()) != finished:
        raise ValueError("Wrong decisions")
    print(finished, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("score", "audit"))
    for k in ("heldout", "arrays", "models", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prefix", choices=("plain", "object"), default="plain")
    a = p.parse_args()
    run(a.action, a.heldout, a.arrays, a.models, a.refs, a.out, a.prefix)
