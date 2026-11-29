"""Compare both training populations on the same independent signed movies."""

import argparse
from pathlib import Path
import numpy as np
import torch
from jepatrain.placement_eval import intervals
from paired_future_train import atomic_json
from parent_crosscheck import sha
from signed_visual.evaluate import score_layout, report as original_report
from signed_visual.forecast import network_files, VisualUpdate
from signed_payload_choices import choices
from signed_scale.prepare import HERE, read


def report(items, ids):
    final = {}
    curves = {}
    raw = {}
    for name in ("original", "expanded"):

        def view(r):
            return dict(
                seed=r["seed"],
                visible=r["visible"],
                still=r["still"],
                late={
                    **{
                        arm: r["late"][f"{name}-{arm}-100000"]
                        for arm in ("true", "swapped")
                    },
                    "base": r["late"]["base"],
                },
            )

        final[name] = original_report([view(r) for r in items], ids)
        curves[name] = {}
        for arm in ("true", "swapped"):
            for step in (5000, 30000, 100000):
                vals = choices([r["late"][f"{name}-{arm}-{step}"] for r in items])
                curves[name][f"{arm}-{step}"] = {
                    k: intervals(x) for k, x in vals.items()
                }
                if arm == "true" and step == 100000:
                    raw[name] = vals
    diff = {
        k: intervals(raw["expanded"][k] - raw["original"][k]) for k in raw["original"]
    }
    pass_scale = all(
        diff[k][1] > 0
        for k in ("incoming_balanced", "outgoing_balanced", "three_way_final_count")
    )
    return dict(
        final=final,
        curves=curves,
        expanded_minus_original=diff,
        scale_pass=pass_scale,
        signed_pass=final["expanded"]["passed"],
    )


def run(stage, data, weights, refs, out):
    pin = sha(data / "manifest.json")
    m = read(data / "manifest.json")
    digest = sha(weights / "models.json")
    spec = read(weights / "models.json")
    if (
        pin != read(HERE / "test-identity.json")["manifest"]
        or digest != read(HERE / "models-identity.json")["manifest"]
        or m["protocol"]
        != sha(HERE.parents[1] / "docs/2026-11-29-signed-layout-scale.md")
    ):
        raise ValueError("Unexpected evaluation inputs")
    ids = [r["seed"] for r in m["rows"]]
    if (
        len(set(ids)) != 256
        or len(ids) != 256
        or any(
            not 112000000 + (j // 64) * 10000
            <= s
            < 112000000 + (j // 64) * 10000 + 1280
            for j, s in enumerate(ids)
        )
    ):
        raise ValueError("Wrong held-out population")
    decisions = {}
    for i, parent in enumerate(("plain0", "plain1")):
        if stage == "score":
            nets = network_files(weights, refs, spec, parent)
            heads = {}
            for k, cert in spec["checkpoints"][parent].items():
                p = weights / cert["file"]
                if sha(p) != cert["sha256"]:
                    raise ValueError("Checkpoint changed")
                h = VisualUpdate()
                h.load_state_dict(
                    torch.load(p, map_location="cpu", weights_only=True)["head"]
                )
                heads[k] = h.eval().cuda()
        rows = []
        for start in range(0, 256, 16):
            p = out / f"{parent}-{start:03}.json"
            if stage == "score" and not p.exists():
                part = []
                for rec in m["rows"][start : start + 16]:
                    f = data / rec["file"]
                    if sha(f) != rec["sha256"]:
                        raise ValueError("Movie changed")
                    with np.load(f) as z:
                        part.append(
                            dict(seed=rec["seed"], **score_layout(z, nets, heads))
                        )
                atomic_json(p, dict(parent=parent, panel=pin, models=digest, rows=part))
            v = read(p)
            if (
                v["parent"],
                v["panel"],
                v["models"],
                [r["seed"] for r in v["rows"]],
            ) != (parent, pin, digest, ids[start : start + 16]):
                raise ValueError("Wrong results block")
            rows.extend(v["rows"])
            if stage == "score":
                print("scenes_done", i * 256 + len(rows), flush=True)
        v = report(rows, ids)
        p = out / f"{parent}-summary.json"
        if stage == "score":
            atomic_json(p, v)
        elif read(p) != v:
            raise ValueError("Local evaluation differs")
        decisions[parent] = dict(
            scale=v["scale_pass"], signed=v["signed_pass"], summary=sha(p)
        )
    final = dict(
        parents=decisions,
        scale_pass=all(x["scale"] for x in decisions.values()),
        signed_pass=all(x["signed"] for x in decisions.values()),
        models=digest,
        panel=pin,
    )
    if stage == "score":
        atomic_json(out / "complete.json", final)
    elif final != read(out / "complete.json"):
        raise ValueError("Local decisions differ")
    print(final)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("score", "audit"))
    for k in ("data", "weights", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.stage, a.data, a.weights, a.refs, a.out)
