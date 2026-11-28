"""Frozen forecasts on two histories made from the same pictures in different orders."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from context_future_train import ContextResidual, pack
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from paired_future_train import atomic_json
from parent_crosscheck import sha

STEPS = (5000, 30000, 100000)


def windows(q, penultimate=False):
    yield "movie", q[:, 1:21]
    yield "still", np.repeat(q[:, 20:21], 20, axis=1)
    yield "pre", q[:, np.arange(20) % 4]
    if penultimate:
        yield "penultimate", np.repeat(q[:, 19:20], 20, axis=1)


@torch.inference_mode()
def score_one(z, light, models, heads, penultimate=False):
    reps = {}
    modes = ("visible", "movie", "still", "pre") + (
        ("penultimate",) if penultimate else ()
    )
    keys = iter(modes)

    def capture(x, bank):
        reps[next(keys)] = x
        reps["bank"] = bank
        return []

    scene(
        z,
        light + "_",
        *models,
        False,
        windows=lambda q: windows(q, penultimate),
        compare_candidates=capture,
    )
    old = torch.get_float32_matmul_precision()
    try:
        if reps["movie"].is_cuda:
            torch.set_float32_matmul_precision("high")
        stages = {}
        for name, head in heads.items():
            scores = {}
            for k in (mode for mode in modes if mode != "pre"):
                x = reps[k]
                if head is not None and k != "visible":
                    last = x if k == "penultimate" else reps["still"]
                    x = head(pack(x, last, reps["pre"], True))
                d = (x[:, None] - reps["bank"][None]).abs().mean(-1).mean(-1)
                scores[k] = d.reshape(len(x), 2, 4).mean(-1).cpu().tolist()
            stages[name] = scores
        return stages
    finally:
        torch.set_float32_matmul_precision(old)


def run(data, refs, out, expected_layouts=128, penultimate=False):
    manifest = json.loads((data / "manifest.json").read_text())
    stamp = sha(data / "manifest.json")
    rows = manifest["rows"]
    if (
        len(rows) != expected_layouts
        or len({r["seed"] for r in rows}) != expected_layouts
    ):
        raise ValueError("incomplete panel")
    for i in (0, 1):
        arm = f"plain{i}"
        root = refs / arm
        for fname, v in manifest["parents"][arm].items():
            if sha(root / fname) != v:
                raise ValueError("parent hash")
        enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
        if step != 100000:
            raise ValueError("parent training step")
        models = tuple(m.eval() for m in (enc, tgt, pred))
        heads = {"untouched": None}
        for k in STEPS:
            fname = f"{arm}-{k}.pt"
            if sha(data / fname) != manifest["heads"][fname]["sha256"]:
                raise ValueError("head hash")
            state = torch.load(data / fname, map_location="cuda")
            if (
                state["step"] != k
                or state["stamp"] != manifest["heads"][fname]["stamp"]
            ):
                raise ValueError("adapter training identity")
            head = (
                ContextResidual(json.loads((root / "args.json").read_text())["dim"])
                .cuda()
                .eval()
            )
            head.load_state_dict(state["head"])
            heads[str(k)] = head
        for begin in range(0, len(rows), 16):
            chunk = rows[begin : begin + 16]
            f = out / f"{arm}-{begin:03}.json"
            if f.exists():
                cached = json.loads(f.read_text())
                if cached["stamp"] != stamp or [s["seed"] for s in cached["rows"]] != [
                    r["seed"] for r in chunk
                ]:
                    raise ValueError("resume mismatch")
            else:
                result = []
                for r in chunk:
                    p = data / "scenes" / r["file"]
                    if sha(p) != r["sha256"]:
                        raise ValueError("scene hash")
                    with np.load(p) as z:
                        result.append(
                            dict(
                                seed=r["seed"],
                                **{
                                    l: score_one(z, l, models, heads, penultimate)
                                    for l in ("lit", "unshadowed")
                                },
                            )
                        )
                atomic_json(f, dict(stamp=stamp, rows=result))
            print("scenes_done", i * len(rows) + begin + len(chunk), flush=True)
    atomic_json(out / "complete.json", dict(stamp=stamp, rows=len(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--panel-size", type=int, default=128)
    p.add_argument("--penultimate", action="store_true")
    a = p.parse_args()
    run(a.data, a.refs, a.out, a.panel_size, a.penultimate)
