"""Frozen bank choices after adding a piece or the same physical and visible material."""

import argparse
from pathlib import Path
import torch, numpy as np
from torch.nn.utils.rnn import pad_sequence
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from set_comparison.train import Comparator, objects


def margins(query, bank):
    if query.ndim == 3:
        dist = (
            (query[..., None, None] - bank[:, None, None, :, :]).abs().float().mean(-2)
        )
    else:
        dist = (1 - torch.einsum("lrtf,ljcf->lrtjc", query, bank)).mean(-2)
    return (dist[..., 1] - dist[..., 0]).cpu().numpy()


@torch.inference_mode()
def run(data, out, device, perimeter=False, trace_length=False, reservoir_heads=None):
    scripts = Path(__file__).resolve().parent.parent
    lock_path = (
        scripts / ("perimeter_edit" if perimeter else "quantity_material") / "lock.json"
    )
    arms = ("initial", "narrow", "varied")
    if reservoir_heads is not None:
        lock_path = scripts / "visible_reservoir/edit-lock.json"
        arms += ("side", "sequence", "shuffled")
    lock = read(lock_path)
    assert all(sha(data / n) == h for n, h in lock.items())
    rows = sorted(read(data / "rows.json"))
    assert len(rows) == 128 and all(
        rows[i][:2] == rows[i ^ 1][:2] and rows[i][2] != rows[i ^ 1][2]
        for i in range(128)
    )
    swap = np.arange(128) ^ 1
    out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, device)
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(
                data / f"plain{seed}-wide.pt", weights_only=True, map_location=device
            )["detector"]
        )
        report = dict(ids=[v[3] for v in rows])
        for index, reference in enumerate((False, True)):
            seq = []
            for _, _, _, sid in rows:
                with np.load(data / f"{sid}.npz") as z:
                    frames = np.concatenate(
                        [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
                    )
                    seq.extend(objects(frames, z, enc, det, reference=reference))
            cnt = torch.tensor([len(x) for x in seq], device=device)
            x = pad_sequence(seq, batch_first=True)
            mask = torch.arange(x.shape[1], device=device)[None] < cnt[:, None]

            def split(v):
                v = v.reshape(128, 16, *v.shape[1:])
                return v[:, :6].reshape(128, 2, 3, *v.shape[2:]), v[swap, 6:].reshape(
                    128, 5, 2, *v.shape[2:]
                )

            q, b = split(cnt)
            tag = "reference" if reference else "detected"
            if reference:
                assert torch.all(
                    q == torch.tensor([5, 5, 6], device=device)
                ) and torch.all(b == torch.tensor([5, 6], device=device))
            report["tally_" + tag] = margins(q, b)
            for arm in arms:
                torch.manual_seed(218939 + seed)
                h = Comparator("sum").to(device).eval()
                if arm != "initial":
                    directory = data if arm in ("narrow", "varied") else reservoir_heads
                    h.load_state_dict(
                        torch.load(
                            directory / f"plain{seed}-{arm}.pt",
                            weights_only=True,
                            map_location=device,
                        )
                    )
                em = torch.cat(
                    [
                        h(a, b)
                        for a, b in zip(x.split(128), mask.split(128), strict=True)
                    ]
                )
                query, bank = split(em)
                score = margins(query, bank)
                report[arm + "_" + tag] = score
                if trace_length:
                    from metric_geometry.score import squared_margin, vectors

                    raw_query, raw_bank = split(vectors(h, (x, mask)))
                    report[arm + "_raw_" + tag] = (
                        squared_margin(raw_query, raw_bank).cpu().numpy()
                    )
                if arm == "varied":
                    norm2 = bank.double().mean(1).square().sum(-1)
                    shift = ((norm2[:, 1] - norm2[:, 0]) / 2).cpu().numpy()
                    report["centroid_" + tag] = (
                        score.astype(np.float64) + shift[:, None, None]
                    )
            print("material_step", seed * 2 + index + 1, flush=True)
        np.savez_compressed(out / f"plain{seed}.npz", **report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--perimeter", action="store_true")
    p.add_argument("--trace-length", action="store_true")
    p.add_argument("--reservoir-heads", type=Path)
    run(**vars(p.parse_args()))
