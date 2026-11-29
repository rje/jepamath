"""Learn a distance from actual or within-layout shuffled movie endpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from paired_future_train import atomic_json, save
from parent_crosscheck import sha
from jepatrain.reeval import load_run
from rearrangement.features import Comparison, endpoints, symmetric_loss

MILESTONES = (5000, 30000, 100000)


def bound(data, split):
    m = json.loads((data / "manifest.json").read_text())
    pin = json.loads(Path(__file__).with_name(f"{split}-identity.json").read_text())[
        "manifest"
    ]
    if sha(data / "manifest.json") != pin or m["protocol"] != sha(
        Path(__file__).resolve().parents[2]
        / "docs/2026-11-29-rearrangement-learning.md"
    ):
        raise ValueError("Inputs differ from registered population")
    return m, pin


def encoder(refs, m, parent):
    parents = m["parents"]
    if parent in ("object0", "object1"):
        reg_dir = Path(__file__).resolve().parents[1] / "object_pretraining"
        registered = json.loads((reg_dir / "parents.json").read_text())
        if registered["protocol"] != sha(
            reg_dir.parents[1] / "docs/2026-11-29-object-pretraining.md"
        ):
            raise ValueError("Changed object-parent registration")
        parents = registered["parents"]
    for k, v in parents[parent].items():
        if sha(refs / k) != v:
            raise ValueError("Parent changed")
    _, tgt, _, step = load_run(str(refs), "weights_100000.pt", device="cuda")
    if step != 100000:
        raise ValueError("Unexpected pretrained step")
    return tgt.eval()


def load_features(data, m, target):
    items = []
    for i, r in enumerate(m["rows"]):
        f = data / r["file"]
        if sha(f) != r["sha256"]:
            raise ValueError("Changed movie")
        with np.load(f) as z:
            items.append(endpoints(z, target).transpose(0, 1).cpu())
        if (i + 1) % 32 == 0:
            print("layouts_cached", i + 1, flush=True)
    x = pad_sequence(items, batch_first=True).transpose(1, 2).contiguous()
    lengths = torch.tensor([len(t) for t in items])
    weights = (torch.arange(x.shape[-2])[None, :] < lengths[:, None]).float() / lengths[
        :, None
    ]
    return x.cuda(), weights[:, None, :, None].cuda()


def schedule(parent):
    rows = torch.randint(
        1024,
        (100000, 32),
        generator=torch.Generator().manual_seed(10560 + int(parent[-1])),
    )
    g = torch.Generator().manual_seed(10541)
    swap = torch.zeros(4, 256, dtype=torch.bool)
    for cell in range(4):
        swap[cell, torch.randperm(256, generator=g)[:128]] = True
    return rows, swap.flatten()


def run(data, refs, out, parent):
    m, pin = bound(data, "train")
    if (
        m["split"] != "train"
        or len(m["rows"]) != 1024
        or sha(data / "movies.tar") != m["archive"]
    ):
        raise ValueError("Incorrect training panel")
    target = encoder(refs, m, parent)
    x, w = load_features(data, m, target)
    del target
    torch.set_float32_matmul_precision("high")
    rows, flips = schedule(parent)
    draws = hashlib.sha256(rows.numpy().tobytes() + flips.numpy().tobytes()).hexdigest()
    rows, flips = rows.cuda(), flips.cuda()
    out.mkdir(exist_ok=True, parents=True)
    arms = {}
    for i, arm in enumerate(("true", "shuffled")):
        torch.manual_seed(10560 + int(parent[-1]))
        model = Comparison().cuda()
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0003, weight_decay=0.01, fused=True
        )
        stamp = [pin, parent, arm, draws]
        initial = hashlib.sha256(
            b"".join(
                t.detach().cpu().numpy().tobytes() for t in model.state_dict().values()
            )
        ).hexdigest()
        resume = out / f"resume-{arm}.pt"
        step0 = 0
        curve = []
        if resume.exists():
            st = torch.load(resume, weights_only=True, map_location="cuda")
            if st["stamp"] != stamp:
                raise ValueError("Invalid training checkpoint")
            model.load_state_dict(st["head"])
            opt.load_state_dict(st["optimizer"])
            step0, curve = st["step"], st["curve"]
        assign = flips if i else torch.zeros_like(flips)
        hist = torch.empty(1000, device="cuda")
        for step in range(step0 + 1, 100001):
            idx = rows[step - 1]
            opt.zero_grad(set_to_none=True)
            loss = symmetric_loss(model(x[idx], w[idx]), assign[idx])
            loss.backward()
            opt.step()
            hist[(step - 1) % 1000] = loss.detach()
            if step in MILESTONES:
                save(
                    out / f"head-{arm}-{step:06}.pt",
                    dict(stamp=stamp, step=step, head=model.state_dict()),
                )
            if step % 1000 == 0:
                mean = hist.mean().item()
                if not np.isfinite(mean):
                    raise FloatingPointError(step)
                curve.append(mean)
                save(
                    resume,
                    dict(
                        stamp=stamp,
                        step=step,
                        head=model.state_dict(),
                        optimizer=opt.state_dict(),
                        curve=curve,
                    ),
                )
                print("updates", 100000 * i + step, "loss", mean, flush=True)
        atomic_json(
            out / f"curve-{arm}.json", dict(mean_loss_per_1000=curve, stamp=stamp)
        )
        arms[arm] = dict(
            checkpoints={
                str(k): sha(out / f"head-{arm}-{k:06}.pt") for k in MILESTONES
            },
            curve=sha(out / f"curve-{arm}.json"),
            initial=initial,
        )
    if arms["true"]["initial"] != arms["shuffled"]["initial"]:
        raise ValueError("Unmatched initial heads")
    atomic_json(
        out / "complete.json", dict(manifest=pin, parent=parent, draws=draws, arms=arms)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("parent", choices=("plain0", "plain1", "object0", "object1"))
    a = p.parse_args()
    run(a.data, a.refs, a.out, a.parent)
