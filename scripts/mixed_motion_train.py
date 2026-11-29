"""Continue a local and global forecast with correct or balanced-swapped paired future targets."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from context_future_train import ContextResidual, pack
from direction_pair_score import windows as exact_windows
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from paired_future_train import MILESTONES, STEPS, atomic_json, distances, save
from parent_crosscheck import sha, windows as ordinary_windows


FIT_COUNTS = {"ordinary": 2048, "exact": 256, "crossed": 512}
TEST_COUNTS = {"ordinary": 256, "exact": 128, "crossed": 128}
FAMILIES = ("ordinary", "exact", "crossed")


class MotionForecast(nn.Module):
    def __init__(self, dim, original):
        super().__init__()
        self.local = ContextResidual(dim)
        self.local.load_state_dict(original.state_dict())
        self.global_motion = nn.Sequential(
            nn.Linear(dim, 32, bias=False), nn.GELU(), nn.Linear(32, dim, bias=False)
        )
        nn.init.zeros_(self.global_motion[-1].weight)

    def forward(self, x, g):
        return self.local(x) + self.global_motion(g).unsqueeze(-2)


def inputs(reps, original, mode):
    x = reps[mode]
    ref = x if mode in ("still", "pre") else reps["still"]
    features = pack(x, ref, reps["pre"], True)
    if mode == "movie":
        base_still = original(pack(ref, ref, reps["pre"], True))
        difference = (original(features) - base_still).mean(-2)
        g = F.layer_norm(difference, (difference.shape[-1],))
    else:
        g = x.new_zeros((len(x), x.shape[-1]))
    return features.cpu(), g.cpu()


@torch.no_grad()
def extract(z, row, light, models, original, fit):
    prefix = light + "_" if light else ""
    data = {k: z[prefix + k] for k in ("queries", "box", "ring", "hopper")}
    if fit and row["family"] == "crossed":
        data["queries"] = data["queries"][:4]
    data["alternatives"] = (
        np.empty((0, 4, 128, 128, 3), dtype=np.uint8)
        if fit
        else z[prefix + "alternatives"]
    )
    order = iter(("visible", "movie", "still", "pre"))
    reps = {}

    def collect(x, bank):
        reps[next(order)] = x
        reps["bank"] = bank
        return []

    window = ordinary_windows if row["family"] == "ordinary" else exact_windows
    scene(data, "", *models, False, windows=window, compare_candidates=collect)
    # Parent embeddings use their original highest precision, adapter features the original high setting.
    old = torch.get_float32_matmul_precision()
    try:
        if reps["movie"].is_cuda:
            torch.set_float32_matmul_precision("high")
        result = {
            "inputs": {
                mode: inputs(reps, original, mode)
                for mode in (("movie",) if fit else ("movie", "still", "pre"))
            },
            "visible": reps["visible"].cpu(),
        }
    finally:
        torch.set_float32_matmul_precision(old)
    if not fit:
        result["bank"] = reps["bank"].cpu()
    return result


def stack_fit(rows, device):
    """Pad only the patch axis; each entry is one complete two- or three-movie group."""
    lengths = torch.tensor([len(v[0][0]) for v in rows], device=device)

    def padded(i):
        return (
            pad_sequence([r[i].transpose(0, 1) for r in rows], batch_first=True)
            .transpose(1, 2)
            .contiguous()
            .to(device)
        )

    x = padded(0)
    return dict(
        x=x,
        g=torch.stack([r[1] for r in rows]).to(device),
        target=padded(2),
        mask=torch.arange(x.shape[2], device=device)[None] < lengths[:, None],
        swap=torch.tensor([r[3] for r in rows], device=device, dtype=torch.bool),
    )


def grouped_loss(pred, target, mask):
    d = distances(pred, target, mask)
    pos = d.diagonal(dim1=1, dim2=2)
    neg = ~torch.eye(d.shape[1], dtype=torch.bool, device=d.device)
    return pos.mean() + 0.20 * F.softplus((pos.unsqueeze(-1) - d)[:, neg] / 0.03).mean()


def shuffled_target(target, swap):
    return torch.where(swap[:, None, None, None], target.flip(1), target)


def validate(m):
    ids = [r["seed"] for r in m["rows"]]
    if len(ids) != len(set(ids)):
        raise ValueError("overlapping layouts")
    for split, counts in (("fit", FIT_COUNTS), ("confirm", TEST_COUNTS)):
        for family, n in counts.items():
            rows = [
                r for r in m["rows"] if r["split"] == split and r["family"] == family
            ]
            if len(rows) != n:
                raise ValueError((split, family, len(rows)))
            for cell in range(4):
                subset = [r for r in rows if r["cell"] == cell]
                if len(subset) != n // 4:
                    raise ValueError("cell imbalance")
                if split == "fit" and family != "ordinary":
                    for l in ("lit", "unshadowed"):
                        subset_light = [r for r in subset if r["light"] == l]
                        if len(subset_light) != n // 8:
                            raise ValueError("lighting imbalance")
                        for p in range(1 if family == "exact" else 2):
                            if sum(r["swaps"][p] for r in subset_light) != n // 16:
                                raise ValueError("swap imbalance")


def prepare(data, m, models, original):
    train = {}
    test = {f: {l: [] for l in ("lit", "unshadowed")} for f in FAMILIES}
    processed = 0
    for family in FAMILIES:
        pending = []
        for row in m["rows"]:
            if row["family"] != family:
                continue
            p = data / row["file"]
            if sha(p) != row["sha256"]:
                raise ValueError("scene hash")
            with np.load(p) as z:
                if row["split"] == "fit":
                    d = extract(z, row, row["light"], models, original, True)
                    x, g = d["inputs"]["movie"]
                    count = 2 if family == "crossed" else 1
                    width = len(x) // count
                    if width != (3 if family == "ordinary" else 2):
                        raise ValueError("wrong group width")
                    for j in range(count):
                        sl = slice(j * width, (j + 1) * width)
                        pending.append(
                            (x[sl], g[sl], d["visible"][sl], row["swaps"][j])
                        )
                else:
                    for light in ("lit", "unshadowed"):
                        test[family][light].append(
                            extract(z, row, light, models, original, False)
                        )
            processed += 1
            if processed % 32 == 0:
                print("features", processed, flush=True)
        train[family] = stack_fit(pending, "cuda")
        del pending
    return train, test


@torch.no_grad()
def evaluate(head, test):
    head.eval()
    results = {}
    for family, lighting in test.items():
        results[family] = {}
        for light, rows in lighting.items():
            out = {k: [] for k in ("visible", "movie", "still", "pre")}
            for d in rows:
                bank = d["bank"].cuda()
                for mode in out:
                    if mode == "visible":
                        pred = d["visible"].cuda()
                    else:
                        x, g = d["inputs"][mode]
                        pred = head(x.cuda(), g.cuda())
                    dist = (pred[:, None] - bank[None]).abs().mean(-1).mean(-1)
                    out[mode].append(
                        dist.reshape(len(pred), len(bank) // 4, 4)
                        .mean(-1)
                        .cpu()
                        .tolist()
                    )
            results[family][light] = out
    head.train()
    return results


def fit(data, refs, out, arm, focus=None):
    manifest = (data if focus is None else focus) / "manifest.json"
    m = json.loads(manifest.read_text())
    validate(m)
    if focus is not None:
        from patch_focus import archived, attach_weights, validate_fit

        validate_fit(data, m, focus)
    stamp = hashlib.sha256((sha(manifest) + arm).encode()).hexdigest()
    root = refs / arm
    for k, v in m["parents"][arm].items():
        if sha(root / k) != v:
            raise ValueError("parent checkpoint identity")
    enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
    models = tuple(v.eval() for v in (enc, tgt, pred))
    hp = data / f"{arm}-head.pt"
    if sha(hp) != m["heads"][arm]["sha256"]:
        raise ValueError("original adapter identity")
    state = torch.load(hp, map_location="cuda")
    if (
        state["step"] != 100000
        or step != 100000
        or state["stamp"] != m["heads"][arm]["stamp"]
    ):
        raise ValueError("original training identity")
    dim = json.loads((root / "args.json").read_text())["dim"]
    original = ContextResidual(dim).cuda().eval()
    original.load_state_dict(state["head"])
    train, test = prepare(data, m, models, original)
    del models, enc, tgt, pred
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("high")
    if focus is not None:
        attach_weights(focus, m, train)
        archived(focus, m, out, arm, dim, original, test, stamp)
    schedule = {}
    for fam in FAMILIES:
        gen = torch.Generator().manual_seed(741911 + FAMILIES.index(fam))
        schedule[fam] = torch.randint(
            len(train[fam]["x"]), (STEPS, 16), generator=gen
        ).cuda()
    # Each four-update block has 32 ordinary, 16 exact and 16 crossed group draws.
    blocks = np.tile([0, 0, 1, 2], (STEPS // 4, 1))
    families = np.take_along_axis(
        blocks, np.random.default_rng(741911).random(blocks.shape).argsort(1), axis=1
    ).ravel()
    treatments = ("shuffled", "intact") if focus is None else ("permuted", "located")
    for index, treatment in enumerate(treatments):
        weight_key = "mask" if focus is None else treatment
        torch.manual_seed(830451)
        head = MotionForecast(dim, original).cuda()
        opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.01)
        resume = out / f"resume-{treatment}.pt"
        start = 0
        if resume.exists():
            saved = torch.load(resume, map_location="cuda")
            if saved["stamp"] != stamp:
                raise ValueError("resume stamp")
            start = saved["step"]
            head.load_state_dict(saved["head"])
            opt.load_state_dict(saved["optimizer"])
        if index == 0 and not (out / "original.json").exists():
            atomic_json(
                out / "original.json", dict(stamp=stamp, scenes=evaluate(head, test))
            )
        for k in range(start + 1, STEPS + 1):
            fam = FAMILIES[families[k - 1]]
            v = train[fam]
            ix = schedule[fam][k - 1]
            target = v["target"][ix]
            if treatment == "shuffled" and fam != "ordinary":
                target = shuffled_target(target, v["swap"][ix])
            for group in opt.param_groups:
                group["lr"] = (
                    0.00003
                    + 0.00027 * (1 + math.cos(math.pi * (k - 1) / (STEPS - 1))) / 2
                )
            opt.zero_grad(set_to_none=True)
            value = grouped_loss(
                head(v["x"][ix], v["g"][ix]), target, v[weight_key][ix]
            )
            value.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            if k in MILESTONES:
                atomic_json(
                    out / f"{treatment}-{k:06d}.json",
                    dict(stamp=stamp, scenes=evaluate(head, test)),
                )
                save(
                    out / f"head-{treatment}-{k:06d}.pt",
                    dict(stamp=stamp, step=k, head=head.state_dict()),
                )
            if k % 1000 == 0:
                if not torch.isfinite(value):
                    raise FloatingPointError((treatment, k))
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
    atomic_json(out / "complete.json", dict(stamp=stamp, steps=STEPS, parent=arm))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("arm", choices=("plain0", "plain1"))
    p.add_argument(
        "--patch-focus",
        type=Path,
        help="Fresh panels, fit-only weights, and archived uniform heads",
    )
    a = p.parse_args()
    fit(a.data, a.refs, a.out, a.arm, a.patch_focus)
