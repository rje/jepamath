"""Re-render each tiny test addition in place after removing its five companions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from appearance.frames import luma, view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_material.exact import render_stocks, scene
from inventory_static.model import read, sha
from palette_transfer.components import masks


@torch.inference_mode()
def run(root):
    data = root / "trace-input"
    rows = sorted(read(data / "rows.json"))
    book = {
        row["seed"]: (int(f.parent.name.split("-")[1]), row)
        for f in sorted((root / "qualified").glob("cell-*/manifest.json"))
        for row in read(f)["rows"]
    }
    lock = read(Path("scripts/perimeter_edit/lock.json"))
    nets = []
    for s in (0, 1):
        enc = patch_encoder(data, s, lock, "cpu")
        name = f"plain{s}-wide.pt"
        assert sha(data / name) == lock[name]
        det = Detector().eval()
        det.load_state_dict(
            torch.load(data / name, map_location="cpu", weights_only=True)["detector"]
        )
        nets.append((enc, det))
    records = []
    with np.load(root / "region-swap.npz") as archived:
        assert np.array_equal(archived["ids"], [r[-1] for r in rows])
        for i, (*_, sid) in enumerate(rows):
            cell, entry = book[sid]
            with np.load(data / f"{sid}.npz") as z:
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                for trial in entry["trials"]:
                    if trial["area_px"] >= 30:
                        continue
                    role = trial["role"]
                    imgs = z["query"][role]
                    target = (
                        abs(imgs[2].astype(np.int16) - imgs[0]).max(-1) > 10
                    ) & keep
                    base = scene(sid, cell)
                    p = (
                        np.asarray(trial["added_center"]),
                        np.asarray(trial["new_dims"]),
                    )
                    rgb, seg = render_stocks(base, 0.018, [[p]])
                    isolated = rgb[0]
                    stride = seg.shape[1] // 128
                    core = (seg[0, ::stride, ::stride] == 1) & keep
                    contrast = abs(luma(isolated).astype(np.int16) - luma(z["empty"]))[
                        target
                    ]
                    actual = (
                        abs(isolated.astype(np.int16) - z["empty"]).max(-1) > 10
                    ) & keep
                    assert np.array_equal(actual, target) and np.array_equal(
                        isolated[target], imgs[2][target]
                    )
                    scores = []
                    for s, (enc, det) in enumerate(nets):
                        features = frame_grid(
                            view(np.stack((imgs[2], isolated)), "gray"), z, enc
                        )
                        probs = det(features).sigmoid()[:, 0].numpy()
                        pair = [
                            match(masks((prob >= 0.5) & keep, True), target[None])
                            for prob in probs
                        ]
                        assert pair[0] == archived[f"{s}_edit_matches"][i, role, 1, 0]
                        scores.append(pair)
                    records.append(
                        dict(
                            seed=sid,
                            role=role,
                            cell=cell,
                            area=trial["area_px"],
                            scores=scores,
                            core=int(core.sum()),
                            gray_pixels=int((contrast > 10).sum()),
                            gray_contrast=float(np.median(contrast)),
                            center=p[0].tolist(),
                        )
                    )
    assert len(records) == 109
    a = np.asarray([r["scores"] for r in records])
    print(
        "full and isolated",
        a.sum(0).tolist(),
        "gains",
        ((a[:, :, 0] == 0) & (a[:, :, 1] == 1)).sum(0).tolist(),
        "losses",
        ((a[:, :, 0] == 1) & (a[:, :, 1] == 0)).sum(0).tolist(),
        flush=True,
    )
    (root / "remove-context.json").write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
