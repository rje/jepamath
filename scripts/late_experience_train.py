"""Training-only matched 73M screen experience. No confirmation data or behavioral evaluator."""

import argparse
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from mixed_motion_train import MotionForecast, grouped_loss
from paired_future_train import STEPS, MILESTONES, atomic_json, save
from parent_crosscheck import sha
from screen_experience import (
    prepare_fit,
    load_models,
    identity,
    read,
    draws,
    target_batch,
)


def freeze_draws(n, steps):
    idx, perm = draws(n, steps, "cpu")
    digests = dict(
        indices_sha256=hashlib.sha256(
            idx.numpy().astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        permutations_sha256=hashlib.sha256(
            perm.numpy().astype("u1").tobytes()
        ).hexdigest(),
    )
    return idx, perm, digests


def run(data, refs, out, arm):
    manifest = data / "manifest.json"
    m = read(manifest)
    stamp = identity(manifest, arm)
    allowed = {
        "study",
        "fit",
        "fit_archive_sha256",
        "fit_weights_sha256",
        "fit_qualification_sha256",
        "protocol_sha256",
        "outcome_protocol",
        "parents",
        "anchors",
        "located",
        "varied",
        "draws",
    }
    if (
        set(m) != allowed
        or m["study"] != "73M-fit-only-for-80M"
        or {r["seed"] // 1_000_000 for r in m["fit"]} != {73}
    ):
        raise ValueError("Wrong training-only inventory")
    if sha(data / "fit.tar") != m["fit_archive_sha256"]:
        raise ValueError("Fit archive identity")
    idx, perms, digest = freeze_draws(len(m["fit"]), STEPS)
    if digest != m["draws"]:
        raise ValueError("Randomization schedule changed")
    idx, perms = idx.cuda(), perms.cuda()
    models, anchor, located, start = load_models(data, refs, m, arm)
    fit = prepare_fit(data, m, models, anchor)
    del models, located
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("high")
    methods = {}
    for index, method in enumerate(("permuted", "intact")):
        head = MotionForecast(anchor.dim, anchor).cuda()
        head.load_state_dict(start.state_dict())
        opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.01)
        resume = out / f"resume-{method}.pt"
        begin = 0
        curve = []
        if resume.exists():
            state = torch.load(resume, map_location="cuda")
            if (state["stamp"], state["treatment"], state["parent"]) != (
                stamp,
                method,
                arm,
            ):
                raise ValueError("Wrong fit-only resume")
            begin = state["step"]
            curve = state["curve"]
            head.load_state_dict(state["head"])
            opt.load_state_dict(state["optimizer"])
        losses = torch.empty(1000, device="cuda")
        for k in range(begin + 1, STEPS + 1):
            draw = idx[k - 1]
            x = torch.cat((fit["x"][draw], fit["hx"][draw]))
            g = torch.cat((fit["g"][draw], fit["hg"][draw]))
            target = target_batch(
                fit["target"][draw], perms[k - 1] if method == "permuted" else None
            )
            w = fit["weight"][draw].repeat(2, 1)
            for pg in opt.param_groups:
                pg["lr"] = (
                    0.00003
                    + 0.00027 * (1 + math.cos(math.pi * (k - 1) / (STEPS - 1))) / 2
                )
            opt.zero_grad(set_to_none=True)
            loss = grouped_loss(head(x, g), target, w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            losses[(k - 1) % 1000] = loss.detach()
            if k in MILESTONES:
                save(
                    out / f"head-{method}-{k:06d}.pt",
                    dict(
                        stamp=stamp,
                        step=k,
                        parent=arm,
                        treatment=method,
                        head=head.state_dict(),
                    ),
                )
            if k % 1000 == 0:
                if not torch.isfinite(losses).all():
                    raise FloatingPointError(method, k)
                curve.append(
                    dict(
                        step=k,
                        mean_loss=losses.mean().item(),
                        last_loss=losses[-1].item(),
                        lr=opt.param_groups[0]["lr"],
                    )
                )
                save(
                    resume,
                    dict(
                        stamp=stamp,
                        step=k,
                        parent=arm,
                        treatment=method,
                        head=head.state_dict(),
                        optimizer=opt.state_dict(),
                        curve=curve,
                    ),
                )
                atomic_json(
                    out / f"curve-{method}.json",
                    dict(stamp=stamp, parent=arm, treatment=method, curve=curve),
                )
                print(
                    "updates",
                    index * STEPS + k,
                    "loss",
                    curve[-1]["mean_loss"],
                    flush=True,
                )
        if len(curve) != 100 or [v["step"] for v in curve] != list(
            range(1000, 100001, 1000)
        ):
            raise ValueError("Incomplete training history")
        methods[method] = {
            "heads": {
                str(k): sha(out / f"head-{method}-{k:06d}.pt") for k in MILESTONES
            },
            "curve_sha256": sha(out / f"curve-{method}.json"),
        }
    cert = dict(
        study=m["study"],
        parent=arm,
        step=STEPS,
        stamp=stamp,
        manifest_sha256=sha(manifest),
        fit_archive_sha256=m["fit_archive_sha256"],
        fit_weights_sha256=m["fit_weights_sha256"],
        fit_qualification_sha256=m["fit_qualification_sha256"],
        protocol_sha256=m["protocol_sha256"],
        outcome_protocol=m["outcome_protocol"],
        draws=digest,
        parent_files=m["parents"][arm],
        frozen_models={key: m[key][arm] for key in ("anchors", "located", "varied")},
        methods=methods,
    )
    atomic_json(out / "certificate.json", cert)
    atomic_json(
        out / "complete.json",
        dict(
            stamp=stamp,
            steps=STEPS,
            parent=arm,
            certificate_sha256=sha(out / "certificate.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("arm", choices=("plain0", "plain1"))
    a = p.parse_args()
    run(a.data, a.refs, a.out, a.arm)
