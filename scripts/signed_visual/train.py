"""Fit matched intact and shuffled future assignments on signed transfers."""

import argparse
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from mixed_motion_train import grouped_loss
from paired_future_train import atomic_json, save
from parent_crosscheck import sha
from payload_history_cache import read
from signed_visual.forecast import (
    VisualUpdate,
    network_files,
    canonical,
    physical_inputs,
    endings,
)

MILESTONES = (5000, 30000, 100000)


def draws(population=1024):
    rows = torch.randint(
        population, (100000, 8), generator=torch.Generator().manual_seed(971013)
    )
    flips = torch.randint(
        2, (100000, 8, 2), generator=torch.Generator().manual_seed(971019)
    ).bool()
    return rows, flips


def cache(data, refs, m, parent):
    if sha(data / "fit.tar") != m["fit_archive"]:
        raise ValueError("Fit archive changed")
    nets = network_files(data, refs, m, parent)
    rows = []
    for i, r in enumerate(m["fit"]):
        p = data / r["file"]
        if sha(p) != r["sha256"]:
            raise ValueError("Changed fit observation")
        with np.load(p) as z:
            if set(z.files) != {"queries", "box", "hopper", "ring"}:
                raise ValueError("Fit must contain actual movie and masks only")
            q, fill = canonical(z["queries"], z["hopper"], z["ring"])
            tok = np.flatnonzero(z["box"])
            v = physical_inputs(q, tok, nets)
            v["target"] = endings(q[:, -4:], tok, nets)
            v["weights"] = torch.full((len(tok),), 1 / len(tok))
            rows.append(v)
        if (i + 1) % 32 == 0:
            print("layouts_cached", i + 1, flush=True)
    return dict(
        base=pad_sequence([r["base"] for r in rows], batch_first=True).cuda(),
        tokens=pad_sequence([r["tokens"] for r in rows], batch_first=True).cuda(),
        observed=torch.stack([r["observed"] for r in rows]).cuda(),
        still=torch.stack([r["still"] for r in rows]).cuda(),
        weights=pad_sequence([r["weights"] for r in rows], batch_first=True).cuda(),
        target=pad_sequence(
            [r["target"].transpose(0, 1) for r in rows], batch_first=True
        )
        .transpose(1, 2)
        .contiguous()
        .cuda(),
    )


def loss_fn(model, table, indices, flip=None):
    b = len(indices)
    pred = model(*(table[k][indices] for k in ("base", "tokens", "observed", "still")))
    p, dim = pred.shape[-2:]
    target = table["target"][indices].reshape(b, 2, 2, p, dim)
    if flip is not None:
        target = torch.where(flip[..., None, None, None], target.flip(2), target)
    mask = table["weights"][indices].repeat_interleave(2, dim=0)
    return grouped_loss(pred.reshape(b * 2, 2, p, dim), target.flatten(0, 1), mask)


def run(data, refs, out, parent, *, expanded=False):
    manifest = data / "manifest.json"
    m = read(manifest)
    directory = Path(__file__).resolve().parent
    population = 4096 if expanded else 1024
    families = [97] * 1024 + ([111] * 3072 if expanded else [])
    study = (
        "2026-11-29-signed-layout-scale.md"
        if expanded
        else "2026-11-29-signed-visual-learning.md"
    )
    registration = directory.parent / "signed_scale" if expanded else directory
    pin = read(registration / "fit-identity.json")
    if (
        sha(manifest) != pin["manifest"]
        or len(m["fit"]) != population
        or len({r["seed"] for r in m["fit"]}) != population
        or [r["seed"] // 1000000 for r in m["fit"]] != families
    ):
        raise ValueError("Unregistered fit set")
    if sha(Path(__file__).resolve().parents[2] / "docs" / study) != m["protocol"]:
        raise ValueError("Wrong protocol")
    rows, flips = draws(population)
    if [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in (rows, flips)] != m[
        "draws"
    ]:
        raise ValueError("Fit permutations changed")
    rows, flips = rows.cuda(), flips.cuda()
    table = cache(data, refs, m, parent)
    torch.set_float32_matmul_precision("high")
    stamp = hashlib.sha256((pin["manifest"] + parent).encode()).hexdigest()
    out.mkdir(exist_ok=True, parents=True)
    result = {}
    init_digest = None
    for i, arm in enumerate(("true", "swapped")):
        torch.manual_seed(970451)
        model = VisualUpdate().cuda()
        initial = hashlib.sha256(
            b"".join(
                v.detach().cpu().numpy().tobytes() for v in model.state_dict().values()
            )
        ).hexdigest()
        if init_digest is not None and init_digest != initial:
            raise ValueError("Different initialization between arms")
        init_digest = initial
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0003, weight_decay=0.01, fused=True
        )
        begin = 0
        curve = []
        resume = out / f"resume-{arm}.pt"
        if resume.exists():
            st = torch.load(resume, map_location="cuda", weights_only=True)
            if (st["stamp"], st["arm"]) != (stamp, arm):
                raise ValueError("Wrong resumed arm")
            begin = st["step"]
            curve = st["curve"]
            model.load_state_dict(st["head"])
            optimizer.load_state_dict(st["optimizer"])
        hist = torch.empty(1000, device="cuda")
        for k in range(begin + 1, 100001):
            lr = 0.00003 + 0.00027 * (1 + math.cos(math.pi * (k - 1) / 99999)) / 2
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, table, rows[k - 1], flips[k - 1] if i else None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            hist[(k - 1) % 1000] = loss.detach()
            if k in MILESTONES:
                save(
                    out / f"head-{arm}-{k:06d}.pt",
                    dict(
                        head=model.state_dict(),
                        arm=arm,
                        step=k,
                        stamp=stamp,
                        parent=parent,
                    ),
                )
            if k % 1000 == 0:
                if not torch.isfinite(hist).all():
                    raise FloatingPointError(arm, k)
                curve.append(float(hist.mean().item()))
                save(
                    resume,
                    dict(
                        head=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        stamp=stamp,
                        arm=arm,
                        step=k,
                        curve=curve,
                    ),
                )
                print("updates", 100000 * i + k, "loss", curve[-1], flush=True)
        paths = {str(k): sha(out / f"head-{arm}-{k:06d}.pt") for k in MILESTONES}
        atomic_json(
            out / f"curve-{arm}.json", dict(mean_loss_per_1000=curve, stamp=stamp)
        )
        result[arm] = dict(
            checkpoints=paths, curve=sha(out / f"curve-{arm}.json"), initial=initial
        )
    atomic_json(
        out / "complete.json",
        dict(arms=result, parent=parent, stamp=stamp, manifest=pin["manifest"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "refs", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("parent", choices=("plain0", "plain1"))
    a = p.parse_args()
    run(a.data, a.refs, a.out, a.parent)
