"""Fit true and pathwise-swapped payload history on two designated training panels."""

import argparse
import hashlib
import math
from pathlib import Path

import torch
from mixed_motion_train import grouped_loss
from paired_future_train import atomic_json, save
from parent_crosscheck import sha
from payload_history import HistoryCorrection, corrected_forecast
from payload_history_cache import cache_all, read
from spatial_motion import MILESTONES, STEPS

ARMS = ("true", "swapped")
INIT = 810451


def draws(steps=STEPS):
    def generate(seed, high, size):
        return torch.randint(
            high, (steps, *size), generator=torch.Generator().manual_seed(seed)
        )

    rows = (
        generate(811013, 1024, (8,)),
        generate(731013, 1024, (4,)),
        generate(811019, 2, (8, 2)).bool(),
    )
    digests = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in rows]
    return rows, digests


def apply_swaps(target, swaps):
    """[layout,path,grasp,token,channel] with a fresh fair swap per layout occurrence and path."""
    return torch.where(swaps[..., None, None, None], target.flip(2), target)


def predict(model, table, draw):
    return corrected_forecast(
        table["base"][draw],
        table["moving"][draw],
        table["grids"][draw],
        table["tokens"][draw],
        model,
    )


def fit_loss(model, sets, payload_idx, rehearsal_idx, swaps, treatment):
    fit, op, sc = sets

    def by_path(t):
        return t.reshape(len(t), 2, 2, *t.shape[2:]).transpose(1, 2)

    pred = by_path(predict(model, fit, payload_idx))
    target = by_path(fit["target"][payload_idx])
    if treatment == "swapped":
        target = apply_swaps(target, swaps)
    payload = grouped_loss(
        pred.flatten(0, 1),
        target.flatten(0, 1),
        fit["path_weights"][payload_idx].flatten(0, 1),
    )
    rehearsal_pred = torch.cat(
        [predict(model, table, rehearsal_idx) for table in (op, sc)]
    )
    y = op["target"][rehearsal_idx].repeat(2, 1, 1, 1)
    w = op["weights"][rehearsal_idx].repeat(2, 1)
    return (payload + grouped_loss(rehearsal_pred, y, w)) / 2


def run(data, refs, out, parent):
    m = read(data / "manifest.json")
    if m["study"] != "81M-history-and-73M-rehearsal" or m["rest_family"] not in (
        "intact",
        "varied",
    ):
        raise ValueError("Wrong study identity")
    for name, expected in m["files"].items():
        if sha(data / name) != expected:
            raise ValueError(f"Training input checksum: {name}")
    ordered, digests = draws()
    if m["draws"] != digests:
        raise ValueError("Changed matched draws")
    ordered = [a.cuda() for a in ordered]
    stamp = hashlib.sha256((sha(data / "manifest.json") + parent).encode()).hexdigest()
    dim, sets, counts = cache_all(data, refs, m, parent)
    torch.set_float32_matmul_precision("high")
    methods = {}
    out.mkdir(parents=True, exist_ok=True)
    for i, arm in enumerate(ARMS):
        torch.manual_seed(INIT)
        model = HistoryCorrection(dim).cuda().to(memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0003, weight_decay=0.01, fused=True
        )
        resume = out / f"resume-{arm}.pt"
        begin, curve = 0, []
        if resume.exists():
            state = torch.load(resume, map_location="cuda", weights_only=True)
            if (state["stamp"], state["arm"], state["parent"]) != (stamp, arm, parent):
                raise ValueError("Wrong resume identity")
            begin, curve = state["step"], state["curve"]
            model.load_state_dict(state["head"])
            optimizer.load_state_dict(state["optimizer"])
        history = torch.empty(1000, device="cuda")
        for k in range(begin + 1, STEPS + 1):
            lr = 0.00003 + 0.00027 * (1 + math.cos(math.pi * (k - 1) / (STEPS - 1))) / 2
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = fit_loss(model, sets, *(t[k - 1] for t in ordered), arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            history[(k - 1) % 1000] = loss.detach()
            if k in MILESTONES:
                save(
                    out / f"head-{arm}-{k:06d}.pt",
                    dict(
                        stamp=stamp,
                        parent=parent,
                        arm=arm,
                        step=k,
                        head=model.state_dict(),
                    ),
                )
            if k % 1000 == 0:
                if not torch.isfinite(history).all():
                    raise FloatingPointError(arm, k)
                curve.append(
                    dict(
                        step=k,
                        lr=lr,
                        mean_loss=history.mean().item(),
                        last_loss=history[-1].item(),
                    )
                )
                save(
                    resume,
                    dict(
                        stamp=stamp,
                        parent=parent,
                        arm=arm,
                        step=k,
                        head=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        curve=curve,
                    ),
                )
                atomic_json(
                    out / f"curve-{arm}.json",
                    dict(stamp=stamp, parent=parent, arm=arm, curve=curve),
                )
                print(
                    "updates", i * STEPS + k, "loss", curve[-1]["mean_loss"], flush=True
                )
        if [v["step"] for v in curve] != list(range(1000, STEPS + 1, 1000)):
            raise ValueError("Incomplete training curve")
        methods[arm] = dict(
            heads={str(k): sha(out / f"head-{arm}-{k:06d}.pt") for k in MILESTONES},
            curve_sha256=sha(out / f"curve-{arm}.json"),
        )
    cert = dict(
        study=m["study"],
        parent=parent,
        step=STEPS,
        stamp=stamp,
        manifest_sha256=sha(data / "manifest.json"),
        rest_family=m["rest_family"],
        models={k: m[k][parent] for k in ("parents", "anchors", "located", "rest")},
        files=m["files"],
        draws=digests,
        inventory=counts,
        methods=methods,
    )
    atomic_json(out / "certificate.json", cert)
    atomic_json(
        out / "complete.json",
        dict(
            stamp=stamp,
            steps=STEPS,
            parent=parent,
            certificate_sha256=sha(out / "certificate.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "refs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("parent", choices=("plain0", "plain1"))
    a = p.parse_args()
    run(a.data, a.refs, a.out, a.parent)
