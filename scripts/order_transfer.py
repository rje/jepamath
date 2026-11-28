"""Forward-only transfer of the exact-order fits to the fixed six-route position panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from context_future_train import ContextResidual, pack
from direction_pair_score import windows as order_windows
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from order_learning import predict
from paired_future_train import atomic_json
from parent_crosscheck import sha

PANEL_STAMP = "09d78d6fd6b4116baac1e28144d2036badb54c4ffe8a4febfb4d762051c6f9ff"
FIT_STAMP = "fbf114f26e105931bc2aa39b707ec9a4e722f591c8f68327143eef2fb42ec393"
ARMS = ("original", "paired", "shuffled", "paired_retain", "shuffled_retain")


def windows(q):
    yield from order_windows(q)
    yield "penultimate", np.repeat(q[:, 19:20], 20, axis=1)


def distances(pred, bank):
    d = (pred[:, None] - bank[None]).abs().mean((-1, -2))
    return d.reshape(6, 2, 4).mean(-1).cpu().tolist()


@torch.inference_mode()
def score_one(z, light, models, head, solution):
    rep = {}
    names = iter(("visible", "movie", "still", "pre", "penultimate"))

    def collect(x, bank):
        rep[next(names)] = x
        rep["bank"] = bank
        return []

    scene(z, light + "_", *models, False, windows=windows, compare_candidates=collect)
    out = {"visible": distances(rep["visible"], rep["bank"])}
    native_still = head(pack(rep["still"], rep["still"], rep["pre"], True))
    for mode in ("movie", "still", "penultimate"):
        reference = rep["penultimate"] if mode == "penultimate" else rep["still"]
        base = (
            head(pack(rep[mode], reference, rep["pre"], True))
            if mode != "still"
            else native_still
        )
        delta = base - native_still if mode == "movie" else torch.zeros_like(base)
        feature = torch.cat(
            [base, delta, delta.mean(1, keepdim=True).expand_as(delta)], dim=-1
        )
        preds = predict(dict(baseline=base, x=feature), solution, "movie")
        out[mode] = {arm: distances(pred, rep["bank"]) for arm, pred in preds.items()}
    return out


def run(panel, refs, weights, out):
    if sha(panel / "manifest.json") != PANEL_STAMP:
        raise ValueError("evaluation panel changed")
    manifest = json.loads((panel / "manifest.json").read_text())
    info = json.loads((weights / "transfer.json").read_text())
    if info["fit_stamp"] != FIT_STAMP or info["panel_stamp"] != PANEL_STAMP:
        raise ValueError("fit or evaluation identity")
    stamp = sha(weights / "transfer.json")
    rows = manifest["rows"]
    if len({r["seed"] for r in rows}) != len(rows) or len(rows) != 96:
        raise ValueError("panel size or duplicates")
    for i in (0, 1):
        arm = f"plain{i}"
        root = refs / arm
        for fname, hash_ in manifest["parents"][arm].items():
            if sha(root / fname) != hash_:
                raise ValueError("base hash")
        enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
        models = tuple(m.eval() for m in (enc, tgt, pred))
        f = panel / f"{arm}-100000.pt"
        data = manifest["heads"][f.name]
        if sha(f) != data["sha256"]:
            raise ValueError("original head hash")
        state = torch.load(f, map_location="cuda")
        if state["stamp"] != data["stamp"] or step != state["step"] or step != 100000:
            raise ValueError("original head identity")
        head = (
            ContextResidual(json.loads((root / "args.json").read_text())["dim"])
            .cuda()
            .eval()
        )
        head.load_state_dict(state["head"])
        f = weights / f"linear-{arm}.pt"
        if sha(f) != info["solutions"][arm]:
            raise ValueError("fitted corrections changed")
        solution = torch.load(f, map_location="cuda")
        if set(solution["fits"]) != set(ARMS[1:]):
            raise ValueError("wrong intervention arms")
        for b in range(0, 96, 8):
            dest = out / f"{arm}-{b:03}.json"
            part = rows[b : b + 8]
            if dest.exists():
                cached = json.loads(dest.read_text())
                if cached["stamp"] != stamp or [r["seed"] for r in cached["rows"]] != [
                    r["seed"] for r in part
                ]:
                    raise ValueError("resume identity")
            else:
                saved = []
                for row in part:
                    f = panel / "scenes" / row["file"]
                    if sha(f) != row["sha256"]:
                        raise ValueError("scene hash mismatch")
                    with np.load(f) as z:
                        saved.append(
                            dict(
                                seed=row["seed"],
                                **{
                                    l: score_one(z, l, models, head, solution)
                                    for l in ("lit", "unshadowed")
                                },
                            )
                        )
                atomic_json(dest, dict(stamp=stamp, rows=saved))
            print("scenes_done", i * 96 + b + len(part), flush=True)
    atomic_json(out / "complete.json", dict(stamp=stamp, scenes=96))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "refs", "weights", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        run(a.panel, a.refs, a.weights, a.out)
