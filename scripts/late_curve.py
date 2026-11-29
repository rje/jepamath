"""Score original 80M layouts with the exact 73M head at each archived update count."""

import argparse
from pathlib import Path
import numpy as np
import torch
from postlanding_score import read, head, load_run
from postlanding_rules import identity, verify_rows, verify_block
from context_future_train import ContextResidual
from mixed_motion_train import MotionForecast
from parent_crosscheck import sha
from paired_future_train import atomic_json
from hidden_one_score import score_scene

WINDOWS = ("late", "still_late")


def run(data, out):
    weights = data / "models"
    earlier = data / "curve"
    spec = read(weights / "weights.json")
    m = read(earlier / "manifest.json")
    if sha(weights / "weights.json") != m["registered_weights_sha256"]:
        raise ValueError("Different registered model set")
    progress = 0
    stamps = {}
    for arm in ("plain0", "plain1"):
        ref = data / "reference" / arm
        if any(sha(ref / k) != v for k, v in spec["parents"][arm].items()):
            raise ValueError("Parent identity")
        enc, tgt, pred, step = load_run(str(ref), "weights_100000.pt", device="cuda")
        if step != 100000:
            raise ValueError("Parent step")
        model = tuple(mod.eval() for mod in (enc, tgt, pred))
        dim = read(ref / "args.json")["dim"]
        anchor = head(
            weights, f"{arm}-anchor.pt", spec["anchors"][arm], ContextResidual(dim), arm
        )
        located = head(
            weights,
            f"{arm}-located.pt",
            spec["located"][arm],
            MotionForecast(dim, anchor),
            arm,
        )
        rests = {
            "starting": head(
                weights,
                f"{arm}-varied.pt",
                spec["varied"][arm],
                MotionForecast(dim, anchor),
                arm,
            )
        }
        for method in ("intact", "permuted"):
            for k in (5000, 30000, 100000):
                entry = m["parents"][arm]
                f = (
                    weights / f"{arm}-{method}.pt"
                    if k == 100000
                    else earlier / f"{arm}-{method}-{k}.pt"
                )
                if sha(f) != entry["heads"][f"{method}-{k}"]:
                    raise ValueError("Head hash")
                ck = torch.load(f, weights_only=True, map_location="cpu")
                if (ck["stamp"], ck["parent"], ck["step"], ck["treatment"]) != (
                    entry["stamp"],
                    arm,
                    k,
                    method,
                ):
                    raise ValueError("Head parent, step or treatment")
                network = MotionForecast(dim, anchor)
                network.load_state_dict(ck["head"], strict=True)
                rests[f"{method}-{k}"] = network.cuda().eval()
        for stage in ("opaque", "open"):
            folder = data / stage
            if sha(folder / "manifest.json") != spec["panel_manifests"][stage]:
                raise ValueError("Panel mismatch")
            meta = read(folder / "manifest.json")
            ids = verify_rows(meta["rows"])
            proof = identity(
                dict(
                    arm=arm,
                    stage=stage,
                    spec=identity(spec),
                    curve=identity(m),
                    panel=identity(meta),
                )
            )
            stamps[f"{arm}-{stage}"] = proof
            for offset in range(0, len(ids), 16):
                blockfile = out / f"{arm}-{stage}-{offset:03}.json"
                if not blockfile.exists():
                    part = []
                    for rec in meta["rows"][offset : offset + 16]:
                        f = folder / rec["file"]
                        if sha(f) != rec["sha256"]:
                            raise ValueError("Layout identity")
                        with np.load(f) as z:
                            raw = score_scene(
                                z,
                                "hidden" if stage == "opaque" else "open",
                                model,
                                located,
                                anchor,
                                rest_heads=rests,
                            )
                        part.append(
                            dict(
                                seed=rec["seed"],
                                scores={
                                    key: {win: raw[key][win] for win in WINDOWS}
                                    for key in rests
                                },
                            )
                        )
                    atomic_json(
                        blockfile, dict(proof=proof, parent=arm, stage=stage, rows=part)
                    )
                verify_block(
                    read(blockfile), proof, arm, stage, ids[offset : offset + 16]
                )
                progress += 16
                print("scenes_done", progress, flush=True)
    atomic_json(
        out / "complete.json",
        dict(curve=identity(m), models=identity(spec), stamps=stamps, scenes=progress),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    run(args.data, args.out)
