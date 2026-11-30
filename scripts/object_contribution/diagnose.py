"""Replace every object's learned contribution by a single training-only prototype."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from quantity_lesson.score import compare
from quantity_lesson.analyze import summarize
from set_comparison.train import Comparator, objects, bank_margins


@torch.inference_mode()
def run(root, weights, out):
    lock = read(Path("scripts/quantity_lesson/score-lock.json"))
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    rng = np.random.default_rng(246823)
    draw = np.concatenate(
        [rng.integers(32 * c, 32 * (c + 1), (10000, 32)) for c in range(4)], 1
    )
    for seed in (0, 1):
        enc = patch_encoder(weights, seed, lock, "cpu")
        det = Detector().eval()
        n = f"plain{seed}-wide.pt"
        assert sha(weights / n) == lock[n]
        det.load_state_dict(
            torch.load(weights / n, map_location="cpu", weights_only=True)["detector"]
        )
        pieces = []
        for manifest in sorted((root / "fit").glob("cell-*/manifest.json")):
            for row in read(manifest)["rows"][:4]:
                with np.load(manifest.parent / "varied" / f"{row['seed']}.npz") as z:
                    frames = z["frames"][:, [0, 2]].reshape(-1, 128, 128, 3)
                    pieces.extend(objects(frames, z, enc, det))
        assert len(pieces) == 256
        features = torch.cat(pieces)
        results[seed] = {}
        for arm in ("initial", "varied"):
            torch.manual_seed(218939 + seed)
            head = Comparator("sum").eval()
            if arm == "varied":
                n = f"plain{seed}-varied.pt"
                assert sha(root / "results" / n) == lock[n]
                head.load_state_dict(
                    torch.load(
                        root / "results" / n, map_location="cpu", weights_only=True
                    )
                )
            unit = head.object_net(features).mean(0)
            result = dict(prototype_regions=len(features), panels={})
            np.save(out / f"{seed}-{arm}-prototype.npy", unit.numpy())
            for panel, offsets in (("primary", (0, 1, 2)), ("six", (2, 3))):
                with np.load(root / "scores" / f"{panel}-{seed}.npz") as z:
                    left, right = [
                        torch.as_tensor(z[k + "_counts"]) for k in ("left", "right")
                    ]
                    peak = max(int(left.max()), int(right.max()))
                    count = torch.arange(peak + 1)
                    # One vector per region gives the downstream head only the detected cardinality.
                    codes = F.normalize(
                        head.set_net(count[:, None] * unit), dim=-1
                    ).double()
                    codes = F.normalize(codes, dim=-1)
                    scores = {}
                    for i, key in enumerate(("detected", "reference")):
                        margins = compare(
                            codes[left[..., i]],
                            codes[right[..., i]],
                            offsets,
                            bank_margins,
                        )
                        for pair, m in margins.items():
                            scores[key + "_" + pair] = m
                    old, oldstats = summarize(z, offsets, draw, "varied_detected")
                    tally, tstats = summarize(z, offsets, draw, "tally")
                    values, stats = summarize(scores, offsets, draw, "detected")
                    _, ref = summarize(scores, offsets, draw, "reference")
                    assert abs(ref["measures"]["cross"][0] - 1) < 1e-8
                    result["panels"][panel] = dict(
                        unit=stats,
                        reference=ref,
                        observed=oldstats["measures"]["cross"],
                        tally=tstats["measures"]["cross"],
                        unit_minus_observed=describe(
                            values["cross"] - old["cross"], draw
                        ),
                        unit_minus_tally=describe(
                            values["cross"] - tally["cross"], draw
                        ),
                        adjacent_embedding_distances=(codes[1:] - codes[:-1])
                        .norm(dim=-1)
                        .tolist(),
                    )
            results[seed][arm] = result
            print(
                seed,
                arm,
                [
                    (
                        p,
                        round(v["unit"]["measures"]["cross"][0], 3),
                        round(v["observed"][0], 3),
                    )
                    for p, v in result["panels"].items()
                ],
                flush=True,
            )
    (out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "weights", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
