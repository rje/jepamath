"""Test native forecast choices for intact, shuffled, and common static forecasts after signed training."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from jepatrain.placement_eval import intervals
from parent_crosscheck import sha
from paired_future_train import atomic_json
from payload_history import masked_images
from payload_history_cache import read
from signed_visual.forecast import (
    VisualUpdate,
    canonical,
    endings,
    network_files,
    physical_inputs,
)
from signed_visual.rules import verify_rows, summarize
from signed_payload_choices import choices


def load_heads(weights, m, parent, net):
    spec = m["fit"][parent]
    heads = {}
    for arm in ("true", "swapped"):
        path = weights / f"{parent}-{arm}.pt"
        if sha(path) != spec[arm]:
            raise ValueError("Wrong fitted arm")
        d = torch.load(path, map_location="cpu", weights_only=True)
        if (d["parent"], d["arm"], d["step"], d["stamp"]) != (
            parent,
            arm,
            100000,
            spec["stamp"],
        ):
            raise ValueError("Different 100k example")
        head = VisualUpdate()
        head.load_state_dict(d["head"], strict=True)
        heads[arm] = head.to(net).eval()
    return heads


@torch.inference_mode()
def score_layout(z, models, heads, *, teacher_choices=False):
    device = next(models[0].parameters()).device
    q, fill = canonical(z["queries"], z["hopper"], z["ring"])
    tok = np.flatnonzero(z["box"])
    # Construct every prediction before reading any candidate pixels.
    obs = physical_inputs(q, tok, models)
    args = [obs[k][None].to(device) for k in ("base", "tokens", "observed", "still")]
    b = args[0].expand(4, -1, -1)
    pred = {"base": b}
    repeat = args[-1][:, None].expand(-1, 4, -1, -1)
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        for arm, head in heads.items():
            pred[arm] = head(*args)[0]
            static = head(args[0], args[1], repeat, args[3])[0]
            if not torch.equal(static, b):
                raise ValueError("Residual changed the static forecast")
    finally:
        torch.set_float32_matmul_precision(old)
    bank = masked_images(z["alternatives"], z["hopper"], fill)
    actual = endings(np.concatenate([q[:, -4:], bank]), tok, models).to(device)

    def distance(x):
        return (
            (x[:, None] - actual[None, 4:])
            .abs()
            .mean(-1)
            .mean(-1)
            .reshape(4, 3, 4)
            .mean(-1)
            .cpu()
            .tolist()
        )

    still = distance(b)
    if teacher_choices:
        if not torch.equal(actual[1], actual[3]):
            if not np.array_equal(q[1, -4:], q[3, -4:]):
                raise ValueError("The two unchanged teachers differ")
        teacher = actual[[2, 1, 0]]
        return {
            arm: dict(
                bank=distance(x),
                teacher=(x[:, None] - teacher[None]).abs().mean(-1).mean(-1).cpu().tolist(),
            )
            for arm, x in pred.items()
        }
    return dict(
        visible=distance(actual[:4]),
        still=still,
        late={a: distance(x) for a, x in pred.items()},
    )


def report(rows, ids):
    methods = ("true", "swapped", "base")
    outcomes = {}
    raw = {}
    for arm in methods:
        inp = [
            dict(
                seed=r["seed"],
                scores=dict(
                    visible=r["visible"],
                    still=r["still"],
                    late=r["late"][arm],
                ),
            )
            for r in rows
        ]
        v = summarize(inp, ids)
        raw[arm] = choices([r["late"][arm] for r in rows])
        outcomes[arm] = v
    gains = {
        other: {
            k: intervals(raw["true"][k] - raw[other][k])
            for k in ("incoming_balanced", "outgoing_balanced")
        }
        for other in ("swapped", "base")
    }
    attribution = all(v[1] > 0 for one in gains.values() for v in one.values())
    return dict(
        methods=outcomes,
        paired_gain=gains,
        attribution=attribution,
        passed=outcomes["true"]["passed"] and attribution,
    )


def run(action, data, weights, refs, out):
    here = Path(__file__).resolve().parent
    m = read(data / "manifest.json")
    pin = read(here / "test-identity.json")["manifest"]
    bind = read(weights / "models.json")
    fit = m["protocol"]
    if (
        sha(data / "manifest.json") != pin
        or bind["fit_manifest"] != read(here / "fit-identity.json")["manifest"]
        or fit != sha(here.parents[1] / "docs/2026-11-29-signed-visual-learning.md")
    ):
        raise ValueError("Unexpected test or training protocol")
    ids = verify_rows(m["rows"])
    summaries = {}
    for i, parent in enumerate(("plain0", "plain1")):
        stamp = hashlib.sha256(
            (pin + sha(weights / "models.json") + parent).encode()
        ).hexdigest()
        if action == "score":
            nets = network_files(weights, refs, bind, parent)
            heads = load_heads(weights, bind, parent, "cuda")
        allrows = []
        for start in range(0, 256, 16):
            path = out / f"{parent}-{start:03d}.json"
            block = m["rows"][start : start + 16]
            if action == "score" and not path.exists():
                rows = []
                for rec in block:
                    p = data / rec["file"]
                    if sha(p) != rec["sha256"]:
                        raise ValueError("Changed tested scene")
                    with np.load(p) as z:
                        rows.append(
                            dict(seed=rec["seed"], **score_layout(z, nets, heads))
                        )
                atomic_json(path, dict(stamp=stamp, rows=rows))
            saved = read(path)
            if (
                saved["stamp"] != stamp
                or [r["seed"] for r in saved["rows"]] != ids[start : start + 16]
            ):
                raise ValueError("Invalid scored block")
            allrows.extend(saved["rows"])
            if action == "score":
                print("scenes_done", 256 * i + len(allrows), flush=True)
        v = report(allrows, ids)
        p = out / f"{parent}-summary.json"
        if action == "score":
            atomic_json(p, v)
        elif read(p) != v:
            raise ValueError("Local bootstrap differs from cloud result")
        summaries[parent] = dict(passed=v["passed"], summary=sha(p))
    done = dict(
        parents=summaries,
        both_pass=all(v["passed"] for v in summaries.values()),
        models=sha(weights / "models.json"),
        panel=pin,
    )
    if action == "score":
        atomic_json(out / "complete.json", done)
    elif read(out / "complete.json") != done:
        raise ValueError("Aggregate decision mismatch")
    print(done)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("score", "audit"))
    for k in ("data", "weights", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.action, a.data, a.weights, a.refs, a.out)
