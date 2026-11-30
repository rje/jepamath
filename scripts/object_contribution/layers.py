"""Trace object appearance, post-pooling nonlinearity, and normalization on the same groups."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read
from set_comparison.train import objects, Comparator


def margins(q, b):
    # Group candidates are five samples from each of two quantities.
    u = q.shape
    d = (
        torch.cdist(q.flatten(1, 2), b.flatten(1, 2))
        .square()
        .reshape(*u[:3], 5, 2)
        .mean(-2)
    )
    return d[..., 1] - d[..., 0]


@torch.inference_mode()
def run(root, six, weights, out):
    lock = read(Path("scripts/quantity_lesson/score-lock.json"))
    report = {}
    for seed in (0, 1):
        enc = patch_encoder(weights, seed, lock, "cpu")
        det = Detector().eval()
        det.load_state_dict(
            torch.load(
                weights / f"plain{seed}-wide.pt", weights_only=True, map_location="cpu"
            )["detector"]
        )
        h = Comparator("sum").eval()
        h.load_state_dict(
            torch.load(
                root / "results" / f"plain{seed}-varied.pt",
                weights_only=True,
                map_location="cpu",
            )
        )
        unit = torch.tensor(np.load(out / f"{seed}-varied-prototype.npy"))
        report[seed] = {}
        for name, offsets, source in (
            ("primary", (0, 1, 2), root),
            ("six", (2, 3), six),
        ):
            banks = []
            ids = []
            for fam in ("dominant", "dispersed"):
                inputs = []
                panel_ids = []
                for m in sorted((source / "test" / fam).glob("cell-*/manifest.json")):
                    for rec in read(m)["rows"][:8]:
                        panel_ids.append(rec["seed"])
                        with np.load(m.parent / f"{rec['seed']}.npz") as z:
                            f = z["frames"][list(offsets)].reshape(-1, 128, 128, 3)
                            inputs.extend(objects(f, z, enc, det))
                pad = pad_sequence(inputs, batch_first=True)
                counts = torch.tensor([len(x) for x in inputs])
                keep = torch.arange(pad.shape[1]) < counts[:, None]
                summed = (h.object_net(pad) * keep[..., None]).sum(1)
                methods = {}
                for ratio, label in ((0, "visual"), (0.5, "half"), (1, "unit")):
                    pooled = (1 - ratio) * summed + ratio * counts[:, None] * unit
                    mapped = h.set_net(pooled)
                    for layer, x in (
                        ("pool", pooled),
                        ("post", mapped),
                        ("normalized", F.normalize(mapped)),
                    ):
                        methods[label + "_" + layer] = x.double().reshape(
                            32, len(offsets), 5, 2, -1
                        )
                ids.append(panel_ids)
                banks.append(methods)
            systems = {}
            with np.load(root / "scores" / f"{name}-{seed}.npz") as old:
                where = np.array(
                    [
                        int(np.flatnonzero(old["left_ids"] == sid).item())
                        for sid in ids[0]
                    ]
                )
                assert np.array_equal(old["right_ids"][where], ids[1])
                oldhits = []
                for label in banks[0]:
                    hits = []
                    changed = 0
                    trials = 0
                    for ia, a in enumerate(offsets):
                        for ib, b in enumerate(offsets):
                            if abs(a - b) != 1:
                                continue
                            role = int(b > a)
                            polarity = 2 * role - 1
                            for dr in (0, 1):
                                q = banks[dr][label][:, ia]
                                bank = banks[1 - dr][label][:, ib]
                                m = margins(q, bank)[..., role].numpy() * polarity
                                hit = (m > 0) + 0.5 * (m == 0)
                                hits.append(hit.mean(1))
                                if label == "visual_normalized":
                                    baseline = (
                                        old[f"varied_detected_{a}_{b}"][
                                            where, dr, :, role
                                        ]
                                        * polarity
                                    )
                                    oldhit = (baseline > 0) + 0.5 * (baseline == 0)
                                    oldhits.append(oldhit.mean(1))
                                    changed += int((hit != oldhit).sum())
                                    trials += hit.size
                    per = np.mean(hits, axis=0)
                    systems[label] = dict(
                        accuracy=float(per.mean()), per_layout=per.tolist()
                    )
                    if label == "visual_normalized":
                        systems[label].update(changed=changed, trials=trials)
                systems["archived"] = float(np.mean(oldhits))
            report[seed][name] = systems
            print(
                seed,
                name,
                [
                    (k, round(v["accuracy"], 3))
                    for k, v in systems.items()
                    if k != "archived"
                ],
                flush=True,
            )
    (out / "layers.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "six", "weights", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
