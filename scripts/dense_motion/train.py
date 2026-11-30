"""Fit matched ordinary-spacing and mixed-spacing detectors with video-derived labels."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from dense_motion.model import DenseMotion, loss


def run(data, out, thin=False, paint=False, background=False, local=False, trays=False):
    out.mkdir(parents=True, exist_ok=True)
    arms = ("compact", "thin") if thin else ("wide", "supp")
    lock = "thin-fit-lock.json" if thin else "fit-lock.json"
    if paint:
        arms = ("replay", "paint")
        lock = "paint-fit-lock.json"
    if background:
        arms = ("window_wide", "window_close", "full_wide", "full_close")
        lock = "background-fit-lock.json"
    if local:
        arms = ("local_close",)
        lock = "background-fit-lock.json"
    if trays:
        arms = ("original", "repaint")
        lock = "tray-paint-lock.json"
    finetune = paint or background or local or trays
    book = json.loads(Path(__file__).with_name(lock).read_text())
    sets = {}
    for arm in ("wide", "close") if background else ("close",) if local else arms:
        arrays = {k: [] for k in ("im", "label", "keep")}
        for fn, sha in sorted(book.items()):
            path = data / fn
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
            if path.suffix == ".pt":
                continue
            with np.load(path) as z:
                ix = z[arm]
                for k in arrays:
                    arrays[k].append(z[k][ix])
        sets[arm] = [
            torch.from_numpy(np.concatenate(a)).cuda() for a in arrays.values()
        ]
    total = 0
    for s in (0, 1):
        for arm in arms:
            torch.manual_seed(367119 + s)
            rng = np.random.default_rng(367211 + s)
            net = DenseMotion(local=local).cuda().to(memory_format=torch.channels_last)
            if finetune:
                net.load_state_dict(
                    torch.load(
                        data / f"start-{s}.pt", weights_only=True, map_location="cpu"
                    )
                )
            opt = torch.optim.AdamW(net.parameters(), lr=0.0003 if finetune else 0.001)
            dataset = arm.split("_", 1)[1] if background or local else arm
            im, lab, keep = sets[dataset]
            if arm.startswith("full_") or local:
                keep = torch.ones_like(keep)
            for step in range(1500 if finetune else 2000):
                ids = torch.from_numpy(rng.integers(len(im), size=16)).cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = net(im[ids])
                objective = loss(y, lab[ids], keep[ids])
                objective.backward()
                opt.step()
                total += 1
                if total % 100 == 0:
                    print(
                        "dense_step",
                        total,
                        "seed",
                        s,
                        "arm",
                        arm,
                        "loss",
                        objective.item(),
                        flush=True,
                    )
            assert torch.isfinite(objective)
            path = out / f"{arm}-{s}.pt"
            tmp = path.with_suffix(".tmp")
            weights = net.cpu().state_dict()
            torch.save(
                {"pixel_group_norm": True, "weights": weights} if local else weights,
                tmp,
            )
            tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--thin", action="store_true")
    mode.add_argument("--paint", action="store_true")
    mode.add_argument("--background", action="store_true")
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--trays", action="store_true")
    run(**vars(p.parse_args()))
