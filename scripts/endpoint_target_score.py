"""Compare each frozen mixed-motion forecast to realized and independent candidate futures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from context_future_train import ContextResidual
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast, extract
from paired_future_train import atomic_json
from parent_crosscheck import sha


@torch.inference_mode()
def paired_scores(data, heads, device):
    visible, bank = (data[k].to(device) for k in ("visible", "bank"))
    scored = {}
    for name, head in heads.items():
        result = {}
        for mode in ("visible", "movie", "still"):
            if mode == "visible":
                q = visible
            else:
                x, g = data["inputs"][mode]
                q = head(x.to(device), g.to(device))

            def distance(ref):
                return (q[:, None] - ref[None]).abs().mean(-1).mean(-1)

            realized = distance(visible)
            individual = distance(bank).reshape(len(q), -1, 4)
            jittered = individual.mean(-1)
            result[mode] = dict(
                actual=realized.cpu().tolist(), jittered=jittered.cpu().tolist()
            )
            if len(q) == 2:
                result[mode]["individual_jitters"] = individual.cpu().tolist()
        scored[name] = result
    return scored


def verify(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Hash mismatch for {path}")


def run(data, refs, out):
    manifest = data / "manifest.json"
    m = json.loads(manifest.read_text())
    stamp = sha(manifest)
    rows = m["rows"]
    if len({r["seed"] for r in rows}) != 512:
        raise ValueError("Expected 512 unique layouts")
    for i, arm in enumerate(("plain0", "plain1")):
        root = refs / arm
        for f, h in m["parents"][arm].items():
            verify(root / f, h)
        dim = json.loads((root / "args.json").read_text())["dim"]
        enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
        assert step == 100000
        models = tuple(v.eval() for v in (enc, tgt, pred))
        heads = {}
        for name in ("original", "intact", "shuffled"):
            meta = m["heads"][arm][name]
            p = data / meta["file"]
            verify(p, meta["sha256"])
            state = torch.load(p, map_location="cuda")
            assert state["step"] == 100000 and state["stamp"] == meta["stamp"]
            if name == "original":
                original = ContextResidual(dim).cuda().eval()
                original.load_state_dict(state["head"])
            head = MotionForecast(dim, original).cuda().eval()
            if name != "original":
                head.load_state_dict(state["head"])
            heads[name] = head
        for start in range(0, len(rows), 16):
            part = rows[start : start + 16]
            dest = out / f"{arm}-{start:03}.json"
            ids = [r["seed"] for r in part]
            if dest.exists():
                block = json.loads(dest.read_text())
                if block["stamp"] != stamp or [r["seed"] for r in block["rows"]] != ids:
                    raise ValueError("Incompatible partial result")
            else:
                scored = []
                for row in part:
                    p = data / row["file"]
                    verify(p, row["sha256"])
                    r = dict(seed=row["seed"], family=row["family"])
                    with np.load(p) as z:
                        for light in ("lit", "unshadowed"):
                            torch.set_float32_matmul_precision("highest")
                            d = extract(z, row, light, models, original, False)
                            torch.set_float32_matmul_precision("high")
                            r[light] = paired_scores(d, heads, "cuda")
                    scored.append(r)
                atomic_json(dest, dict(stamp=stamp, rows=scored))
            print("scenes_done", i * len(rows) + start + len(part), flush=True)
    atomic_json(out / "complete.json", dict(stamp=stamp, rows=len(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        parser.add_argument(k, type=Path)
    opts = parser.parse_args()
    run(opts.data, opts.refs, opts.out)
