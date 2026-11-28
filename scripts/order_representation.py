"""Extract paired movie order information from three frozen network stages."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from context_future_train import ContextResidual, pack
from direction_pair_score import windows
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from paired_future_train import atomic_json
from parent_crosscheck import sha

LIGHTS = ("lit", "unshadowed")
MODES = ("movie", "still")
STAGES = ("context", "prediction", "corrected")


@torch.inference_mode()
def extract(z, lighting, models, head):
    context = {}
    predicted = {}
    keys = iter(("visible", "movie", "still", "pre"))
    g = models[0].grid ** 2

    def collect_context(name, encoded):
        if name in MODES:
            context[name] = encoded[:, -g:].mean(1)

    def collect_prediction(x, bank):
        predicted[next(keys)] = x
        return []

    scene(
        z,
        lighting + "_",
        *models,
        False,
        collect_features=collect_context,
        windows=windows,
        compare_candidates=collect_prediction,
    )
    features = []
    old = torch.get_float32_matmul_precision()
    try:
        if context["movie"].is_cuda:
            torch.set_float32_matmul_precision("high")
        for mode in MODES:
            x = predicted[mode]
            refined = head(pack(x, predicted["still"], predicted["pre"], True))
            pooled = torch.stack([context[mode], x.mean(1), refined.mean(1)])
            features.append((pooled[:, 1] - pooled[:, 0]).cpu().numpy())
    finally:
        torch.set_float32_matmul_precision(old)
    result = np.stack(features)
    if not np.isfinite(result).all() or np.count_nonzero(result[1]):
        raise ValueError("nonfinite features or static differences")
    return result


def run(data, refs, out):
    manifest = json.loads((data / "manifest.json").read_text())
    stamp = sha(data / "manifest.json")
    rows = manifest["rows"]
    if len(rows) != 128 or len({r["seed"] for r in rows}) != 128:
        raise ValueError("panel size")
    for i in (0, 1):
        arm = f"plain{i}"
        root = refs / arm
        for fname, digest in manifest["parents"][arm].items():
            if sha(root / fname) != digest:
                raise ValueError("parent mismatch")
        enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
        fname = f"{arm}-100000.pt"
        if step != 100000 or sha(data / fname) != manifest["heads"][fname]["sha256"]:
            raise ValueError("wrong weights")
        state = torch.load(data / fname, map_location="cuda")
        if (
            state["step"] != 100000
            or state["stamp"] != manifest["heads"][fname]["stamp"]
        ):
            raise ValueError("wrong adapter training run")
        models = tuple(m.eval() for m in (enc, tgt, pred))
        head = ContextResidual(enc.dim).cuda().eval()
        head.load_state_dict(state["head"])
        for begin in range(0, len(rows), 16):
            chunk = rows[begin : begin + 16]
            seeds = [r["seed"] for r in chunk]
            path = out / f"{arm}-{begin:03}.npz"
            if path.exists():
                with np.load(path) as d:
                    if list(d["seeds"]) != seeds or d["stamp"].item() != stamp:
                        raise ValueError("resume mismatch")
            else:
                features = []
                for row in chunk:
                    source = data / "scenes" / row["file"]
                    if sha(source) != row["sha256"]:
                        raise ValueError("input mismatch")
                    with np.load(source) as z:
                        features.append([extract(z, l, models, head) for l in LIGHTS])
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, x=features, seeds=seeds, stamp=stamp)
                tmp.replace(path)
            print("scenes_done", i * len(rows) + begin + len(chunk), flush=True)
    atomic_json(out / "complete.json", {"stamp": stamp, "layouts": len(rows)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "references", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.data, a.references, a.out)
