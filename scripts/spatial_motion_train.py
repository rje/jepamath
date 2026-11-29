"""Train matched aligned and pooled corrections with real settled targets and frozen experts."""

import argparse
import hashlib
import json
from pathlib import Path
import torch
from paired_future_train import atomic_json, save
from parent_crosscheck import sha
from phase_routing import bank_distance, LIGHTS, MODES, PHASES
from spatial_motion import MILESTONES, STEPS, SpatialCorrection, update
from spatial_motion_cache import prepare


@torch.inference_mode()
def evaluate(test, method, correction=None):
    scenes = {p: {} for p in PHASES}
    for light, rows in test.items():
        for p in PHASES:
            views = {mode: [] for mode in ("visible", *MODES)}
            for r in rows:
                d = r["phases"][p]
                views["visible"].append(d["visible"])
                for mode in MODES:
                    record = d[mode]
                    if correction is None:
                        val = record["frozen"][method]
                    elif record["grids"] is None:
                        val = record["frozen"]["routed"]
                    else:
                        tokens = r["tokens"][None].cuda()
                        grids = record["grids"][None].cuda()
                        delta = correction(grids, tokens, method == "pooled")[0]
                        base = record["base"].cuda()
                        flag = record["moving"].cuda()[:, None, None]
                        result = torch.where(flag, base + delta, base)
                        val = bank_distance(result, r["bank"].cuda())
                    views[mode].append(val)
            scenes[p][light] = views
    return scenes


def run(data, refs, out, arm):
    path = data / "manifest.json"
    m = json.loads(path.read_text())
    stamp = hashlib.sha256((sha(path) + arm).encode()).hexdigest()
    if sha(data / "weights.npz") != m["weights_sha256"]:
        raise ValueError("Fit-only weight archive changed")
    fit = [r for r in m["rows"] if r["split"] == "fit"]
    fresh = [r for r in m["rows"] if r["split"] == "confirm"]
    if (
        len(fit) != 2048
        or len(fresh) != 512
        or len({r["seed"] for r in m["rows"]}) != 2560
        or any(r["seed"] // 1000000 != 77 for r in fresh)
    ):
        raise ValueError("Unexpected ordinary training or test inventory")
    dim, train, test = prepare(data, refs, out, m, arm)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True

    def score(method, step, correction=None):
        result = evaluate(test, method, correction)
        name = method if correction is None else f"{method}-{step:06d}"
        atomic_json(
            out / f"{name}.json",
            dict(stamp=stamp, parent=arm, treatment=method, step=step, scenes=result),
        )

    for method in ("located", "varied", "routed"):
        score(method, 100000)
    counts = {
        p: {
            l: {
                mode: torch.stack([r["phases"][p][mode]["moving"] for r in test[l]])
                .sum(0)
                .tolist()
                for mode in MODES
            }
            for l in LIGHTS
        }
        for p in PHASES
    }
    atomic_json(
        out / "moving-counts.json",
        dict(stamp=stamp, fit=train["moving"].sum(0).tolist(), test=counts),
    )
    schedule = torch.randint(
        2048, (STEPS, 16), generator=torch.Generator().manual_seed(741911)
    ).cuda()
    for index, method in enumerate(("aligned", "pooled")):
        torch.manual_seed(830451)
        model = SpatialCorrection(dim).cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0003, weight_decay=0.01, fused=True
        )
        resume = out / f"resume-{method}.pt"
        start = 0
        if resume.exists():
            s = torch.load(resume, map_location="cuda", weights_only=True)
            if s["stamp"] != stamp or s["method"] != method:
                raise ValueError("Conflicting resume state")
            start = s["step"]
            model.load_state_dict(s["head"])
            opt.load_state_dict(s["optimizer"])
        for k in range(start + 1, STEPS + 1):
            loss = update(model, opt, train, schedule[k - 1], k, method == "pooled")
            if k in MILESTONES:
                if not loss.isfinite():
                    raise ValueError("Nonfinite loss")
                score(method, k, model)
                save(
                    out / f"head-{method}-{k:06d}.pt",
                    dict(stamp=stamp, step=k, head=model.state_dict(), method=method),
                )
            if k % 1000 == 0:
                if not loss.isfinite():
                    raise ValueError("Nonfinite loss")
                save(
                    resume,
                    dict(
                        stamp=stamp,
                        step=k,
                        method=method,
                        head=model.state_dict(),
                        optimizer=opt.state_dict(),
                    ),
                )
                print(
                    "updates",
                    index * STEPS + k,
                    "loss",
                    float(loss.detach()),
                    flush=True,
                )
    atomic_json(out / "complete.json", dict(stamp=stamp, parent=arm, steps=STEPS))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("arm", choices=("plain0", "plain1"))
    a = p.parse_args()
    run(a.data, a.refs, a.out, a.arm)
