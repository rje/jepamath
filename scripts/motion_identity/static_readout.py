"""Check frozen foreground detections at start, separation and return in matched videos."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import load_nets


@torch.inference_mode()
def run(data, models, refs, ck, seed, layer, out):
    encoder, _ = load_nets(refs, models, f"plain{seed}", "cpu")
    if layer == "early":
        assert len(encoder.blocks) == 8
        encoder.blocks = torch.nn.ModuleList()
    det = Detector().eval()
    det.load_state_dict(
        torch.load(ck, map_location="cpu", weights_only=True)["detector"]
    )
    results = []
    for manifest in sorted(data.glob("cell-*/manifest.json")):
        for row in json.loads(manifest.read_text())["rows"]:
            with np.load(manifest.parent / f'{row["seed"]}.npz') as z:
                seq = z["frames"]
                assert np.array_equal(seq[0, 0], seq[1, 0]) and np.array_equal(
                    seq[0, -1], seq[1, -1]
                )
                ims = seq[:, [0, 4, -1]].reshape(-1, 128, 128, 3)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                fg = det(frame_grid(ims, z, encoder)).sigmoid()[:, 0].numpy() >= 0.5
                rows = []
                for j, (im, pred) in enumerate(zip(ims, fg, strict=True)):
                    cc, n = label(pred & keep, np.ones((3, 3)))
                    masks = np.asarray(
                        [cc == v for v in range(1, n + 1) if (cc == v).sum() >= 8], bool
                    )
                    r, parts = label(
                        (abs(im.astype(np.int16) - z["empty"]).max(-1) > 10) & keep,
                        np.ones((3, 3)),
                    )
                    truth = np.array([r == v for v in range(1, parts + 1)])
                    if j % 3 == 1:
                        assert parts == 1 + j // 3
                    rows.append([len(masks), match(masks, truth), parts])
                assert rows[0] == rows[3] and rows[2] == rows[5]
                results.append(dict(seed=row["seed"], rows=rows))
    x = np.asarray([r["rows"] for r in results]).reshape(-1, 2, 3, 3)
    assert len(x) == 32 and len({r["seed"] for r in results}) == 32
    q = np.arange(1, 3)[None, :, None]
    exact = x[..., 0] == q
    out.write_text(
        json.dumps(
            dict(
                layer=layer,
                seed=seed,
                layouts=len(x),
                stages=["start", "separated", "return"],
                exact=exact.mean((0, 1)).tolist(),
                both_clips_exact=exact.all(1).mean(0).tolist(),
                separated_both_masks=float(
                    ((x[:, :, 1, 1] == q[:, :, 0]) & exact[:, :, 1]).all(1).mean()
                ),
                records=results,
            ),
            indent=2,
        )
    )
    print(seed, layer, exact.mean((0, 1)), exact.all(1).mean(0), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "models", "refs", "ck", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--layer", choices=["final", "early"], required=True)
    run(**vars(p.parse_args()))
