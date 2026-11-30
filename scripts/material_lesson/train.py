"""Train an equal-footage material curriculum and test it on two disjoint palettes."""

import argparse, json
from functools import partial
from pathlib import Path
import numpy as np
import torch
from jepatrain.model import Encoder
from cylinder_spacing.score import patch_encoder, Detector, score as spacing_score
from instance_discovery.detect import frame_grid
from palette_transfer.score import palette_scores
from palette_transfer.components import masks
from small_piece.train import train_pair, PANELS as STANDARD_PANELS
from layer_readout.train import score as ordinary_score
from inventory_static.model import read, sha

ARMS = ("fixed", "varied")
PANELS = ("repeat_box", "repeat_cylinder", "fresh_box", "fresh_cylinder", "spacing")


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))

    def encoder(seed):
        return patch_encoder(data, seed, lock, device)

    train_pair(data, out, device, lock, ARMS, encoder)
    files = {}
    for k in PANELS:
        m = data / k / "manifest.json"
        assert sha(m) == lock[k]
        rows = read(m)
        assert len({row[0] for row in rows}) == len(rows) == 128
        assert all(sha(m.parent / v[0]) == v[1] for v in rows)
        files[k] = rows
    assert len({v[0] for rows in files.values() for v in rows}) == 640
    for seed in (0, 1):
        for i, arm in enumerate((*ARMS, "random")):
            if arm == "random":
                torch.manual_seed(196811 + seed)
                enc = Encoder(dim=384, depth=0, heads=6).to(device).eval()
                ck = data / f"plain{seed}-random.pt"
                assert sha(ck) == lock[ck.name]
            else:
                enc = encoder(seed)
                ck = out / f"plain{seed}-{arm}.pt"
            det = Detector().to(device).eval()
            state = torch.load(ck, map_location=device, weights_only=True)
            det.load_state_dict(state["detector"])
            if arm == "random":
                standard = {}
                for k in STANDARD_PANELS:
                    rows = read(data / k / "manifest.json")
                    standard[k] = np.asarray(
                        [ordinary_score(data / k / v[0], k, enc, det) for v in rows]
                    )
                    standard[k + "_ids"] = [int(Path(v[0]).stem) for v in rows]
                np.savez_compressed(out / f"plain{seed}-random.npz", **standard)
            if arm == "fixed":
                file = data / f"plain{seed}-wide.pt"
                assert sha(file) == lock[file.name]
                previous = Detector().to(device).eval()
                previous.load_state_dict(
                    torch.load(file, map_location=device, weights_only=True)["detector"]
                )
                # Use a training input to check replay before scoring the held-out panels.
                name = read(data / "fixed/manifest.json")[0][0]
                with np.load(data / "fixed" / name) as z, torch.inference_mode():
                    grid = frame_grid(z["clips"][:, 0], z, enc)
                    diff = abs(det(grid).sigmoid() - previous(grid).sigmoid())
                    (out / f"plain{seed}-replay.json").write_text(
                        json.dumps(
                            dict(maximum=diff.max().item(), mean=diff.mean().item())
                        )
                    )
            vals = {}
            done = 0
            for k, rows in files.items():
                arr = []
                cores = []
                for row in rows:
                    file = data / k / row[0]
                    if k == "spacing":
                        arr.append(spacing_score(file, row[2], enc, det))
                        cores.append(
                            spacing_score(
                                file,
                                row[2],
                                enc,
                                det,
                                mask_readout=partial(masks, split=True),
                            )
                        )
                    else:
                        arr.append(palette_scores(file, enc, det))
                    done += 1
                    if done % 32 == 0:
                        print(
                            "small_step",
                            20000 + (3 * seed + i) * 640 + done,
                            flush=True,
                        )
                vals[k] = np.asarray(arr)
                vals[k + "_ids"] = [int(Path(v[0]).stem) for v in rows]
                if cores:
                    vals["spacing_cores"] = np.asarray(cores)
            np.savez_compressed(out / f"plain{seed}-{arm}-appearance.npz", **vals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
