"""Score two frozen parents and adapters on the union of their original held-out panels."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from context_future_train import ContextResidual, pack
from jepatrain.reeval import load_run
from jepatrain.placement_eval import scene


def windows(q):
    ix = np.arange(-3, 17)
    yield "movie", q[:, np.where(ix < 0, ix % 4, ix)]
    yield "still", np.repeat(q[:, 16:17], 20, axis=1)
    yield "pre", q[:, np.arange(20) % 4]


@torch.inference_mode()
def score_one(z, lighting, models, head):
    reps = {}
    names = iter(("visible", "movie", "still", "pre"))

    def collect(x, bank):
        reps[next(names)] = x
        reps["bank"] = bank
        return []

    scene(
        z, lighting + "_", *models, False, windows=windows, compare_candidates=collect
    )
    previous = torch.get_float32_matmul_precision()
    if reps["movie"].is_cuda:
        torch.set_float32_matmul_precision("high")
    out = {}
    try:
        for k in ("movie", "still"):
            x = head(pack(reps[k], reps["still"], reps["pre"], True))
            d = (x[:, None] - reps["bank"][None]).abs().mean(-1).mean(-1)
            out[k] = d.reshape(3, 3, 4).mean(-1).cpu().tolist()
    finally:
        torch.set_float32_matmul_precision(previous)
    return out


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(data, references, out):
    manifest = json.loads((data / "manifest.json").read_text())
    rows = manifest["rows"]
    if len(rows) != 512 or len({r["seed"] for r in rows}) != 512:
        raise ValueError("expected two disjoint 256-layout panels")
    stamp = sha(data / "manifest.json")
    for i, arm in enumerate(("plain0", "plain1")):
        for k, v in manifest["parents"][arm].items():
            if sha(references / arm / k) != v:
                raise ValueError("parent hash")
        f = data / f"{arm}-head.pt"
        if sha(f) != manifest["heads"][arm]["sha256"]:
            raise ValueError("head hash")
        state = torch.load(f, map_location="cuda")
        if state["step"] != 100000 or state["stamp"] != manifest["heads"][arm]["stamp"]:
            raise ValueError("checkpoint mismatch")
        root = references / arm
        enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
        if step != 100000:
            raise ValueError("parent step")
        models = tuple(m.eval() for m in (enc, tgt, pred))
        head = (
            ContextResidual(json.loads((root / "args.json").read_text())["dim"])
            .cuda()
            .eval()
        )
        head.load_state_dict(state["head"])
        for begin in range(0, len(rows), 16):
            part = rows[begin : begin + 16]
            f = out / f"{arm}-{begin:03}.json"
            if f.exists():
                saved = json.loads(f.read_text())
                if saved["stamp"] != stamp or [r["seed"] for r in saved["rows"]] != [
                    r["seed"] for r in part
                ]:
                    raise ValueError("resume inputs")
            else:
                result = []
                for r in part:
                    p = data / "scenes" / r["file"]
                    if sha(p) != r["sha256"]:
                        raise ValueError("input hash")
                    with np.load(p) as z:
                        result.append(
                            dict(
                                seed=r["seed"],
                                **{
                                    l: score_one(z, l, models, head)
                                    for l in ("lit", "unshadowed")
                                },
                            )
                        )
                temp = f.with_suffix(".tmp")
                temp.write_text(
                    json.dumps(dict(stamp=stamp, rows=result), allow_nan=False)
                )
                temp.replace(f)
            print("scenes_done", i * len(rows) + begin + len(part), flush=True)
    (out / "complete.json").write_text(json.dumps(dict(stamp=stamp, rows=len(rows))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "references", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.data, a.references, a.out)
