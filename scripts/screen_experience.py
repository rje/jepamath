"""Train late/rest forecast heads with coherent or randomly reassigned hidden outcomes."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from context_future_train import ContextResidual
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast, inputs, grouped_loss, stack_fit
from paired_future_train import MILESTONES, STEPS, atomic_json, save
from parent_crosscheck import sha
from phase_routing import bank_distance, moving, restore


def read(p):
    return json.loads(p.read_text())


def windows(q, fit=False, covered=False):
    yield "pre", q[:, np.arange(20) % 4]
    if not fit:
        ix = np.arange(-3, 17)
        early = q[:, np.where(ix < 0, ix % 4, ix)]
        yield "early", early
        yield "still_early", np.repeat(early[:, -1:], 20, axis=1)
    late = q[:, 7:27]
    yield "late", late
    yield "still_late", np.repeat(late[:, -1:], 20, axis=1)
    if covered:
        carry = late.copy()
        carry[:, 10:] = q[0, 26]
        yield "carry_then_covered", carry


@torch.no_grad()
def encode(z, view, models, anchor, fit=False, covered=False):
    prefix = view + "_"
    data = {k: z[prefix + k] for k in ("queries", "box", "hopper", "ring")}
    data["alternatives"] = (
        np.empty((0, 4, 128, 128, 3), dtype=np.uint8)
        if fit
        else z[prefix + "alternatives"]
    )
    reps = {}
    flags = {}
    names = ["visible"]

    def observe(q):
        for key, frames in windows(q, fit, covered):
            flags[key] = moving(frames, data["hopper"])
            names.append(key)
            yield key, frames

    def collect(rep, bank):
        reps[names.pop(0)] = rep
        reps["bank"] = bank
        return []

    scene(data, "", *models, False, windows=observe, compare_candidates=collect)
    precision = torch.get_float32_matmul_precision()
    try:
        if reps["visible"].is_cuda:
            torch.set_float32_matmul_precision("high")
        stages = ("late",) if fit else tuple(flags)
        features = {}
        for stage in stages:
            mode = (
                "pre"
                if stage == "pre"
                else ("still" if stage.startswith("still_") else "movie")
            )
            ref = (
                "pre"
                if stage == "pre"
                else (
                    "still_early" if stage in ("early", "still_early") else "still_late"
                )
            )
            views = {"pre": reps["pre"], "still": reps[ref], mode: reps[stage]}
            x, g = inputs(views, anchor, mode)
            features[stage] = (x, g, torch.from_numpy(flags[stage].copy()))
        return dict(
            visible=reps["visible"].cpu(), bank=reps["bank"].cpu(), features=features
        )
    finally:
        torch.set_float32_matmul_precision(precision)


@torch.inference_mode()
def scores(d, located, rest):
    bank = d["bank"].cuda()
    out = {"visible": bank_distance(d["visible"].cuda(), bank)}
    for stage, (x, g, flag) in d["features"].items():
        x, g = x.cuda(), g.cuda()
        choose = flag.to(x.device)
        if choose.all():
            pred = located(x, g)
        elif not choose.any():
            pred = rest(x, g)
        else:
            pred = torch.where(choose[:, None, None], located(x, g), rest(x, g))
        out[stage] = bank_distance(pred, bank)
    return out


def identity(manifest, arm):
    return hashlib.sha256((sha(manifest) + arm).encode()).hexdigest()


def load_models(data, refs, m, arm):
    parent = refs / arm
    if any(sha(parent / k) != v for k, v in m["parents"][arm].items()):
        raise ValueError("Parent identity")
    enc, tgt, pred, step = load_run(str(parent), "weights_100000.pt", device="cuda")
    if step != 100000:
        raise ValueError("Parent step")
    models = tuple(v.eval() for v in (enc, tgt, pred))
    dim = read(parent / "args.json")["dim"]
    anchor = restore(ContextResidual(dim), data / f"{arm}-anchor.pt", m["anchors"][arm])
    located = restore(
        MotionForecast(dim, anchor), data / f"{arm}-located.pt", m["located"][arm]
    )
    start = restore(
        MotionForecast(dim, anchor), data / f"{arm}-varied.pt", m["varied"][arm]
    )
    return models, anchor, located, start


def prepare_fit(data, m, models, anchor):
    rows = m["fit"]
    layouts = [r["seed"] for r in rows]
    if (
        len(rows) != 1024
        or len(set(layouts)) != 1024
        or any(s // 1_000_000 != 73 for s in layouts)
    ):
        raise ValueError("Wrong fit inventory")
    paired = [[], []]
    wfile = data / "fit-weights.npz"
    if sha(wfile) != m["fit_weights_sha256"]:
        raise ValueError("Revealed-outcome saliency checksum")
    with np.load(wfile) as stored:
        if set(stored.files) != {str(seed) for seed in layouts}:
            raise ValueError("Fit weights layout identity")
        weights = [torch.from_numpy(stored[str(seed)]) for seed in layouts]
    for i, row in enumerate(rows):
        p = data / "fit" / row["file"]
        if sha(p) != row["sha256"]:
            raise ValueError("Fit movie checksum")
        with np.load(p) as z:
            op = encode(z, "open", models, anchor, True)
            hidden = encode(z, "hidden", models, anchor, True)
            if len(weights[i]) != z["open_box"].sum():
                raise ValueError("Revealed weights do not match this layout")
            for pending, view in zip(paired, (op, hidden), strict=True):
                x, g, _ = view["features"]["late"]
                # Actual revealed open targets are shared across both matched views.
                pending.append((x, g, op["visible"], False))
        if (i + 1) % 32 == 0:
            print("features", i + 1, flush=True)
    pack = stack_fit(paired[0], "cuda")
    # Only x/g differ between views. Retain one padded target and saliency for each physical layout.
    hx = (
        pad_sequence([v[0].transpose(0, 1) for v in paired[1]], batch_first=True)
        .transpose(1, 2)
        .contiguous()
        .cuda()
    )
    hg = torch.stack([v[1] for v in paired[1]]).cuda()
    weight = pad_sequence(weights, batch_first=True).cuda()
    if (
        weight.shape != pack["mask"].shape
        or not torch.equal(weight > 0, pack["mask"])
        or not torch.allclose(
            weight.sum(1), torch.ones(len(weight), device=weight.device)
        )
    ):
        raise ValueError("Patch weights do not match encoder tokens")
    fit = {k: pack[k] for k in ("x", "g", "target")}
    fit.update(hx=hx, hg=hg, weight=weight)
    del paired, pack
    return fit


def prepare(data, m, models, anchor):
    fit = prepare_fit(data, m, models, anchor)
    rows = m["fit"]
    test = {light: [] for light in ("lit", "unshadowed")}
    for i, row in enumerate(m["ordinary"]):
        p = data / "ordinary" / row["file"]
        if row["seed"] // 1_000_000 != 74 or sha(p) != row["sha256"]:
            raise ValueError("Ordinary held-out movie identity")
        with np.load(p) as z:
            for light in test:
                test[light].append(encode(z, light, models, anchor))
        if (i + 1) % 32 == 0:
            print("features", len(rows) + i + 1, flush=True)
    if len(m["ordinary"]) != 256 or len({r["seed"] for r in m["ordinary"]}) != 256:
        raise ValueError("Ordinary held-out inventory")
    return fit, test


def evaluate(test, located, rest):
    result = {phase: {} for phase in ("early", "late")}
    for light, samples in test.items():
        ds = [scores(d, located, rest) for d in samples]
        for phase in result:
            result[phase][light] = {
                name: [d[source] for d in ds]
                for name, source in (
                    ("visible", "visible"),
                    ("movie", phase),
                    ("still", "still_" + phase),
                    ("pre", "pre"),
                )
            }
    return result


def draws(n, steps, device):
    sample = torch.randint(
        n, (steps, 8), generator=torch.Generator().manual_seed(731013)
    ).to(device)
    ordered = torch.tensor(list(itertools.permutations(range(3))), device=device)
    choice = torch.randint(
        6, (steps, 8), generator=torch.Generator().manual_seed(731019)
    ).to(device)
    return sample, ordered[choice]


def target_batch(y, perm):
    hidden = (
        y if perm is None else y[torch.arange(len(y), device=y.device)[:, None], perm]
    )
    return torch.cat((y, hidden))


def train(data, refs, out, arm):
    mp = data / "manifest.json"
    m = read(mp)
    stamp = identity(mp, arm)
    models, anchor, located, start = load_models(data, refs, m, arm)
    fit, test = prepare(data, m, models, anchor)
    del models
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("high")
    idx, perms = draws(len(fit["target"]), STEPS, "cuda")
    if not (out / "original.json").exists():
        atomic_json(
            out / "original.json",
            dict(stamp=stamp, scenes=evaluate(test, located, start)),
        )
    for index, method in enumerate(("permuted", "intact")):
        head = MotionForecast(anchor.dim, anchor).cuda()
        head.load_state_dict(start.state_dict())
        opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.01)
        resume = out / f"resume-{method}.pt"
        begin = 0
        if resume.exists():
            saved = torch.load(resume, map_location="cuda")
            if saved["stamp"] != stamp:
                raise ValueError("Resume identity")
            begin = saved["step"]
            head.load_state_dict(saved["head"])
            opt.load_state_dict(saved["optimizer"])
        for k in range(begin + 1, STEPS + 1):
            ix = idx[k - 1]
            x = torch.cat((fit["x"][ix], fit["hx"][ix]))
            g = torch.cat((fit["g"][ix], fit["hg"][ix]))
            y = target_batch(
                fit["target"][ix], perms[k - 1] if method == "permuted" else None
            )
            w = fit["weight"][ix].repeat(2, 1)
            for group in opt.param_groups:
                group["lr"] = (
                    0.00003
                    + 0.00027 * (1 + math.cos(math.pi * (k - 1) / (STEPS - 1))) / 2
                )
            opt.zero_grad(set_to_none=True)
            value = grouped_loss(head(x, g), y, w)
            value.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            if k in MILESTONES:
                atomic_json(
                    out / f"{method}-{k:06}.json",
                    dict(
                        stamp=stamp,
                        step=k,
                        treatment=method,
                        scenes=evaluate(test, located, head),
                    ),
                )
                save(
                    out / f"head-{method}-{k:06}.pt",
                    dict(
                        stamp=stamp,
                        step=k,
                        treatment=method,
                        parent=arm,
                        head=head.state_dict(),
                    ),
                )
            if k % 1000 == 0:
                if not torch.isfinite(value):
                    raise FloatingPointError(method, k)
                save(
                    resume,
                    dict(
                        stamp=stamp,
                        step=k,
                        head=head.state_dict(),
                        optimizer=opt.state_dict(),
                    ),
                )
                print(
                    "updates",
                    index * STEPS + k,
                    "loss",
                    float(value.detach()),
                    flush=True,
                )
    certificates = {
        name: {
            part: sha(out / filename)
            for part, filename in (
                ("scores", f"{name}-100000.json"),
                ("head", f"head-{name}-100000.pt"),
            )
        }
        for name in ("permuted", "intact")
    }
    atomic_json(
        out / "certificates.json",
        dict(stamp=stamp, parent=arm, step=STEPS, methods=certificates),
    )
    atomic_json(out / "complete.json", dict(stamp=stamp, steps=STEPS, parent=arm))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("arm", choices=("plain0", "plain1"))
    a = p.parse_args()
    train(a.data, a.refs, a.out, a.arm)
