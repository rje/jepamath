"""Measure side-derived correspondence on qualified movies withheld from head fitting."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from set_comparison.train import Comparator, embed
from visible_reservoir.train import cache
from quantity_material.cues import describe as geometry


@torch.inference_mode()
def run(root, weights):
    fit_root = root / "fit"
    fit_ids = {
        v["seed"]
        for f in fit_root.glob("cell-*/manifest.json")
        for v in read(f)["rows"]
    }
    panel = root / "balanced-confirm"
    rows = [
        (f.parent, v)
        for f in sorted(panel.glob("cell-*/manifest.json"))
        for v in read(f)["rows"]
    ]
    ids = [v["seed"] for f, v in rows]
    assert (
        len(fit_ids) == 2048 and len(set(ids)) == 128 and not fit_ids.intersection(ids)
    )
    names = [str((f / f"{v['seed']}.npz").resolve()) for f, v in rows]
    lock = read(Path("scripts/visible_reservoir/lock.json"))
    rng = np.random.default_rng(266885)
    draws = np.concatenate(
        [rng.integers(c * 32, c * 32 + 32, (10000, 32)) for c in range(4)], axis=1
    )
    outline_margins = []
    for (_, row), name in zip(rows, names, strict=True):
        with np.load(name) as movie:
            flags = abs(movie["frames"].astype(np.int16) - movie["empty"]).max(-1) > 10
            main = movie["box"].repeat(8, 0).repeat(8, 1) & ~movie["hopper"]
            outlines = geometry(flags & main)[:, 1]
        scores = -abs(outlines[:2, None] - outlines[None, 2:])
        direction = 1 if row["side_order"][0] == row["side_order"][2] else -1
        outline_margins.append((scores[:, 0] - scores[:, 1]) * [direction, -direction])
    margins = np.array(outline_margins)
    strata = {"agrees": margins > 0, "opposes": margins < 0, "ties": margins == 0}
    conflict = {}
    for label, selected in strata.items():
        conflict[label] = dict(
            anchors=int(selected.sum()), movies=int(selected.any(1).sum()), heads={}
        )
    report = {}
    for s in (0, 1):
        enc = patch_encoder(weights, s, lock, "cpu")
        det = Detector().eval()
        name = f"plain{s}-wide.pt"
        assert sha(weights / name) == lock[name]
        det.load_state_dict(
            torch.load(weights / name, map_location="cpu", weights_only=True)[
                "detector"
            ]
        )
        x, v, side = cache(panel, names, enc, det)
        assert np.array_equal(
            side.numpy(), [r["side_order"][0] != r["side_order"][2] for _, r in rows]
        )
        direction = (1 - 2 * side.long())[:, None] * torch.tensor([[1, -1]])
        by = {}
        values = {}
        for arm in ("side", "sequence", "shuffled", "varied"):
            h = Comparator("sum").eval()
            f = (
                weights if arm == "varied" else root / "results"
            ) / f"plain{s}-{arm}.pt"
            h.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            unit = embed(h, (x, v))
            raw = h.set_net((h.object_net(x) * v[..., None]).sum(-2)).double()
            for label, score in [
                ("unit", unit[:, :2] @ unit[:, 2:].transpose(1, 2)),
                ("raw", -(raw[:, :2, None] - raw[:, None, 2:]).square().sum(-1)),
            ]:
                margin = (score[:, :, 0] - score[:, :, 1]) * direction
                credit = ((margin > 0).float() + 0.5 * (margin == 0)).numpy()
                hits = credit.mean(1)
                for stratum, selected in strata.items():
                    if selected.any():
                        numerator = (credit * selected).sum(1)
                        denominator = selected.sum(1)
                        n = denominator[draws].sum(1)
                        boot = numerator[draws].sum(1)[n > 0] / n[n > 0]
                        conflict[stratum]["heads"][f"{s}_{arm}_{label}"] = [
                            float(numerator.sum() / denominator.sum()),
                            *np.quantile(boot, [0.025, 0.975]).tolist(),
                        ]
                k = f"{arm}_{label}"
                values[k] = hits
                by[k] = describe(hits, draws)
        for label in ("unit", "raw"):
            for arm in ("sequence", "shuffled", "varied"):
                k = f"{label}_vs_{arm}"
                by[k] = describe(
                    values[f"side_{label}"] - values[f"{arm}_{label}"], draws
                )
        report[s] = by
        print(s, by["side_unit"], by["side_raw"], flush=True)
    (root / "outline-conflict.json").write_text(json.dumps(conflict, indent=2) + "\n")
    (root / "movie-transfer.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    run(**vars(p.parse_args()))
