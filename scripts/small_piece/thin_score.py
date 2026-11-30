"""Run the frozen detector on every geometric start, including those without clean motion."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read, sha
from palette_transfer.components import masks


@torch.inference_mode()
def run(root, weights):
    rows = []
    manifests = sorted(root.glob("cell-*/manifest.json"))
    assert len(manifests) == 4
    for f in manifests:
        rows.extend((f.parent, r) for r in read(f)["rows"])
    out = dict(layouts=len(rows), paths=sum("motion" in r for _, r in rows), seeds={})
    lock = read(Path("scripts/perimeter_edit/lock.json"))
    for s in (0, 1):
        enc = patch_encoder(weights, s, lock, "cpu")
        det = Detector().eval()
        n = f"plain{s}-wide.pt"
        assert sha(weights / n) == lock[n]
        det.load_state_dict(
            torch.load(weights / n, map_location="cpu", weights_only=True)["detector"]
        )
        hits = []
        for folder, r in rows:
            with np.load(folder / f"{r['seed']}.npz") as z:
                x = frame_grid(view(z["images"], "gray"), z, enc)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                prob = det(x).sigmoid()[:, 0].numpy()
                h = [
                    match(masks((p >= 0.5) & keep, True), m[None])
                    for p, m in zip(prob, z["ref"], strict=True)
                ]
                hits.append(
                    dict(
                        seed=r["seed"],
                        near=r["near"],
                        path="motion" in r,
                        area=r["area"],
                        large=h[0],
                        small=h[1],
                    )
                )
        out["seeds"][s] = hits
        for tag, subset in [
            ("all", hits),
            ("path", [v for v in hits if v["path"]]),
            ("no path", [v for v in hits if not v["path"]]),
        ]:
            print(
                s,
                tag,
                len(subset),
                *[sum(v[k] for v in subset) for k in ("large", "small")],
            )
    (root / "score.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    run(**vars(p.parse_args()))
