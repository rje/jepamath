"""Score the developmental intervention pilot against the original independent five/six banks."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read
from set_comparison.train import Comparator, objects


@torch.inference_mode()
def run(root, trained, weights, out):
    books = sorted(root.glob("cell-*/manifest.json"))
    assert len(books) == 4 and all(len(read(m)["rows"]) == 4 for m in books)
    summaries = {}
    for seed in (0, 1):
        enc = patch_encoder(
            weights, seed, read(Path("scripts/quantity_lesson/lock.json")), "cpu"
        )
        det = Detector().eval()
        det.load_state_dict(
            torch.load(weights / f"plain{seed}-wide.pt", weights_only=True)["detector"]
        )
        h = Comparator("sum").eval()
        h.load_state_dict(
            torch.load(
                trained / "results" / f"plain{seed}-varied.pt", weights_only=True
            )
        )
        records = []
        with np.load(trained / "scores" / f"primary-{seed}.npz") as banks:
            for m in books:
                for rec in read(m)["rows"]:
                    side = "left" if rec["family"] == "dominant" else "right"
                    bank = "right" if side == "left" else "left"
                    idx = int(
                        np.flatnonzero(banks[side + "_ids"] == rec["seed"]).item()
                    )
                    refs = torch.tensor(
                        banks["varied_detected_" + bank + "_embedding"][idx, 2]
                    )
                    with np.load(m.parent / f"{rec['seed']}.npz") as z:
                        obj = objects(z["frames"].reshape(-1, 128, 128, 3), z, enc, det)
                    pad = pad_sequence(obj, batch_first=True)
                    n = torch.tensor([len(x) for x in obj])
                    pred = h(
                        pad, torch.arange(pad.shape[1])[None] < n[:, None]
                    ).reshape(2, 3, -1)
                    distances = (1 - torch.einsum("rtd,jcd->rtjc", pred, refs)).mean(2)
                    margins = (distances[..., 1] - distances[..., 0]).numpy()
                    for role, row in enumerate(rec["trials"]):
                        assert row["role"] == role
                        # Verify the starting scene and bank produce the archived starting margin.
                        expected = banks[f"varied_detected_{2-role}_2"][
                            idx, int(side == "right"), row["index"], role
                        ]
                        records.append(
                            dict(
                                seed=rec["seed"],
                                role=role,
                                margins=margins[role].tolist(),
                                tallies=n.reshape(2, 3)[role].tolist(),
                                archived_start=float(expected),
                                start_disagrees=bool(
                                    (margins[role, 0] > 0) != (expected > 0)
                                ),
                            )
                        )
        v = np.array([r["margins"] for r in records])
        base, grown, added = v.T
        summaries[seed] = dict(
            triplets=len(v),
            adding_beats_growing=float(
                ((grown > added) + 0.5 * (grown == added)).mean()
            ),
            grew_kept_five=float((grown > 0).mean()),
            added_chose_six=float((added < 0).mean()),
            both_endpoints_correct=float(((grown > 0) & (added < 0)).mean()),
            original_chose_five=float((base > 0).mean()),
            records=records,
        )
        print(
            seed,
            {k: v for k, v in summaries[seed].items() if k != "records"},
            flush=True,
        )
    out.write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "trained", "weights", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
