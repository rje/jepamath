"""Train matched small residuals on future video embeddings and compare native ending distances."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from destination_timing import digest
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run

STEPS = 100000
MILESTONES = (5000, 30000, STEPS)
ARMS = ("regression", "contrast")


def windows(q, full, reference_features=False):
    ix = np.arange(-3, 17)
    movie = q[:, np.where(ix < 0, ix % 4, ix)]
    yield "movie", movie
    if full or reference_features:
        yield "still", np.repeat(movie[:, -1:], 20, axis=1)
        yield "preaction", q[:, np.arange(20) % 4]
    if full:
        yield "descent", q[:, :20]
        if reference_features:
            yield "still_descent", np.repeat(q[:, 19:20], 20, axis=1)


@torch.inference_mode()
def extract_scene(z, prefix, models, full, reference_features=False):
    # The original evaluator constructs the native normalized target and predictor embeddings.
    result = {}
    it = iter(
        ["visible", "movie"]
        + (["still", "preaction"] if full or reference_features else [])
        + (["descent"] if full else [])
        + (["still_descent"] if full and reference_features else [])
    )

    def collect(x, bank):
        key = next(it)
        result[key] = x.detach().cpu()
        if key == "visible" and full:
            result["bank"] = bank.detach().cpu()
        return []

    data = z
    if not full:
        data = {k: z[k] for k in ("box", "hopper", "ring", "queries")}
        data["alternatives"] = np.empty((0, 4, 128, 128, 3), dtype=np.uint8)
    scene(
        data,
        prefix,
        *models,
        False,
        windows=lambda q: windows(q, full, reference_features),
        compare_candidates=collect,
    )
    return result


def stack(rows, device):
    lengths = torch.tensor([row["visible"].shape[1] for row in rows], device=device)
    data = {
        k: pad_sequence([r[k].transpose(0, 1) for r in rows], batch_first=True)
        .transpose(1, 2)
        .contiguous()
        .to(device)
        for k in rows[0]
    }
    data["mask"] = (
        torch.arange(data["movie"].shape[2], device=device)[None] < lengths[:, None]
    )
    return data


def cache_dataset(data, references, manifest, device, reference_features=False):
    parent = manifest.get("parent", "plain0")
    root = references / parent
    for file, sha in manifest[parent].items():
        if digest(root / file) != sha:
            raise ValueError("checkpoint identity mismatch")
    enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device=device)
    if step != 100000:
        raise ValueError("wrong checkpoint")
    models = tuple(m.eval() for m in (enc, tgt, pred))
    sets = {"fit": [], "lit": [], "unshadowed": []}
    for i, row in enumerate(manifest["rows"]):
        path = data / "scenes" / row["file"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"scene changed {row['seed']}")
        with np.load(path) as z:
            if row["split"] == "fit":
                sets["fit"].append(
                    extract_scene(z, "", models, False, reference_features)
                )
            else:
                for key in ("lit", "unshadowed"):
                    sets[key].append(
                        extract_scene(z, key + "_", models, True, reference_features)
                    )
        if (i + 1) % 64 == 0:
            print("features", i + 1, flush=True)
    del models, enc, tgt, pred
    return {k: stack(v, device) for k, v in sets.items()}


class Residual(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.correction = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 32), nn.GELU(), nn.Linear(32, dim)
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x):
        return x + self.correction(x)


def distances(x, bank, mask):
    # Layout, movie, candidate, patch, channel. Padding never contributes.
    d = (x[:, :, None] - bank[:, None]).abs().mean(-1)
    return (d * mask[:, None, None]).sum(-1) / mask.sum(-1)[:, None, None]


def loss(head, x, target, mask, contrast):
    pred = head(x)
    if not contrast:
        return (
            ((pred - target).abs().mean(-1) * mask[:, None]).sum(-1)
            / mask.sum(-1)[:, None]
        ).mean()
    d = distances(pred, target, mask)
    pos = d.diagonal(dim1=1, dim2=2)
    delta = pos.unsqueeze(-1) - d
    negatives = ~torch.eye(3, dtype=torch.bool, device=x.device)
    return pos.mean() + 0.20 * F.softplus(delta[:, negatives] / 0.03).mean()


@torch.inference_mode()
def score(head, data):
    out = {k: [] for k in ("movie", "still", "preaction", "descent", "visible")}
    for i in range(0, len(data["movie"]), 8):
        sl = slice(i, i + 8)
        for k in out:
            x = data[k][sl]
            if k != "visible" and head is not None:
                x = head(x)
            d = distances(x, data["bank"][sl], data["mask"][sl])
            out[k].extend(d.reshape(len(x), 3, 3, 4).mean(-1).cpu().tolist())
    return out


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.inference_mode()
def fit_report(head, data):
    stats = []
    for i in range(0, len(data["movie"]), 16):
        sl = slice(i, i + 16)
        p = head(data["movie"][sl])
        d = distances(p, data["visible"][sl], data["mask"][sl])
        stats.append(
            (d.diagonal(dim1=1, dim2=2)[:, :, None] < d).float().sum(-1).cpu().numpy()
            / 2
        )
    return np.concatenate(stats).mean(0).tolist()


def train_arm(
    arm,
    arm_index,
    sets,
    schedule,
    out,
    stamp,
    *,
    head_factory=Residual,
    contrast_loss=None,
    report_fit=None,
):
    fit = sets["fit"]
    torch.manual_seed(830451)
    head = head_factory(fit["visible"].shape[-1]).to(fit["movie"].device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.01)
    checkpoint = out / f"resume-{arm}.pt"
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=fit["movie"].device)
        if saved["stamp"] != stamp:
            raise ValueError("resume input mismatch")
        head.load_state_dict(saved["head"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["step"]
    # Publish evaluations before the matching resume marker to make retries complete.
    for step in range(start + 1, STEPS + 1):
        phase = (step - 1) / (STEPS - 1)
        lr = 0.00003 + 0.00027 * (1 + math.cos(math.pi * phase)) / 2
        for group in opt.param_groups:
            group["lr"] = lr
        ix = schedule[step - 1]
        value = loss(
            head,
            fit["movie"][ix],
            fit["visible"][ix],
            fit["mask"][ix],
            (arm == "contrast") if contrast_loss is None else contrast_loss,
        )
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if step in MILESTONES:
            if not torch.isfinite(value):
                raise FloatingPointError(f"{arm}: nonfinite loss")
            scenes = {k: score(head, sets[k]) for k in ("lit", "unshadowed")}
            atomic_json(
                out / f"{arm}-{step:06}.json",
                dict(
                    stamp=stamp,
                    fit_win=fit_report(head, fit if report_fit is None else report_fit),
                    scenes=scenes,
                    exact_test={
                        k: fit_report(head, sets[k]) for k in ("lit", "unshadowed")
                    },
                ),
            )
            save(
                out / f"head-{arm}-{step:06}.pt",
                dict(stamp=stamp, step=step, head=head.state_dict()),
            )
        if step % 1000 == 0:
            if not torch.isfinite(value):
                raise FloatingPointError(f"{arm}: nonfinite loss")
            save(
                checkpoint,
                dict(
                    stamp=stamp,
                    step=step,
                    head=head.state_dict(),
                    optimizer=opt.state_dict(),
                ),
            )
            print(
                "updates",
                arm_index * STEPS + step,
                "loss",
                float(value.detach()),
                flush=True,
            )


def main(data, reference, out, device):
    path = data / "manifest.json"
    manifest = json.loads(path.read_text())
    stamp = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = manifest["rows"]
    if (
        len(set(r["seed"] for r in rows)) != 640
        or sum(r["split"] == "fit" for r in rows) != 512
    ):
        raise ValueError("incomplete or overlapping splits")
    sets = cache_dataset(data, reference, manifest, device)
    # Use identically scheduled layouts and exact float features for both arms.
    gen = torch.Generator().manual_seed(910251)
    schedule = torch.randint(512, (STEPS, 16), generator=gen).to(device)
    atomic_json(
        out / "untouched.json",
        dict(
            stamp=stamp, scenes={k: score(None, sets[k]) for k in ("lit", "unshadowed")}
        ),
    )
    if str(device).startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    for i, arm in enumerate(ARMS):
        train_arm(arm, i, sets, schedule, out, stamp)
    atomic_json(out / "complete.json", dict(stamp=stamp, steps=STEPS, arms=ARMS))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "reference", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    main(a.data, a.reference, a.out, a.device)
