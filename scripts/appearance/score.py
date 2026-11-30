"""Run archived broader-trained detectors on the same scene at three chroma levels."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from instance_discovery.detect import (
    Detector,
    GroupingHead,
    RADIUS,
    frame_grid,
    predict,
    point_hits,
    match,
)
from inventory_static.model import load_nets, sha


@torch.inference_mode()
def run(data, models, refs, heads, out, device):
    out.mkdir(exist_ok=True, parents=True)
    lock = json.loads(Path(__file__).with_name("lock.json").read_text())
    a = torch.arange(-RADIUS, RADIUS + 1, device=device)
    yy, xx = torch.meshgrid(a, a, indexing="ij")
    off = torch.stack([xx.flatten(), yy.flatten()], -1)
    for seed in (0, 1):
        parent = f"plain{seed}"
        enc, _ = load_nets(refs, models, parent, device)
        group = GroupingHead().to(device).eval()
        gfile = heads / f"{parent}-spatial.pt"
        assert sha(gfile) == lock[gfile.name]
        group.load_state_dict(
            torch.load(gfile, map_location=device, weights_only=True)["head"]
        )
        dfile = data / f"{parent}-broader-detector.pt"
        assert sha(dfile) == lock[dfile.name]
        state = torch.load(dfile, map_location=device, weights_only=True)
        detector = Detector().to(device).eval()
        detector.load_state_dict(state["detector"])
        outputs = {}
        for k in ("box", "cylinder"):
            folder = data / k
            assert sha(folder / "manifest.json") == lock[k]
            ids = []
            rows = []
            for name, digest in json.loads((folder / "manifest.json").read_text()):
                file = folder / name
                assert sha(file) == digest
                with np.load(file) as z:
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    truth = np.split(z["reference"], np.cumsum(np.arange(7))[:-1])
                    assert [len(t) for t in truth] == list(range(7))
                    conditions = []
                    for condition in ("color", "half", "gray"):
                        grids = frame_grid(view(z["frames"], condition), z, enc)
                        result = []
                        for grid, t in zip(grids, truth, strict=True):
                            pts, m, c = predict(
                                grid, keep, detector, group, state["cut"], off
                            )
                            result.append(
                                [
                                    len(t),
                                    len(pts),
                                    point_hits(pts, t),
                                    match(m, t),
                                    len(c),
                                    match(c, t),
                                ]
                            )
                        conditions.append(result)
                    rows.append(conditions)
                    ids.append(int(file.stem))
                    if len(ids) % 32 == 0:
                        print(
                            "appearance_step",
                            seed * 256 + (0 if k == "box" else 128) + len(ids),
                            flush=True,
                        )
            assert len(set(ids)) == 128
            outputs[k] = np.array(rows)
            outputs[k + "_ids"] = ids
        np.savez_compressed(out / f"{parent}.npz", **outputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("data", "models", "refs", "heads", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
