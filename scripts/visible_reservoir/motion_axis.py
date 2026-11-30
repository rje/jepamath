"""Estimate the signed direction of one visible side-to-main transfer on fitting movies."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from metric_geometry.score import squared_margin, vectors
from motion_grouping.analyze import describe
from quantity_material.analyze import outcomes
from set_comparison.train import Comparator, objects
from visible_reservoir.train import cache


def select(folder, fit):
    names = []
    occupancy = []
    for c, m in enumerate(sorted(folder.glob("cell-*/manifest.json"))):
        rows = read(m)["rows"]
        ids = (
            np.sort(
                np.random.default_rng(303801 + c).choice(len(rows), 64, replace=False)
            )
            if fit
            else np.arange(len(rows))
        )
        for i in ids:
            p = m.parent / f"{rows[i]['seed']}.npz"
            with np.load(p) as z:
                obs = (abs(z["frames"].astype(np.int16) - z["empty"]).max(-1) > 10)[
                    :, z["hopper"]
                ].sum(1) >= 8
                assert (
                    obs.tolist() == rows[i]["side_order"]
                    and obs[:2].sum() == obs[2:].sum() == 1
                )
            names.append(str(p.resolve()))
            occupancy.append(obs)
    assert len(set(names)) == len(names) == (256 if fit else 128)
    return names, np.asarray(occupancy)


@torch.inference_mode()
def run(root, out, s):
    study = root / "visible-reservoir"
    data = root / "conservation-confirm/trace-input"
    lock = read(Path("scripts/visible_reservoir/edit-lock.json"))
    assert all(sha(data / n) == h for n, h in lock.items())
    enc = patch_encoder(data, s, lock, "cpu")
    det = Detector().eval()
    det.load_state_dict(
        torch.load(data / f"plain{s}-wide.pt", weights_only=True, map_location="cpu")[
            "detector"
        ]
    )
    head = Comparator("sum").eval()
    f = study / "results" / f"plain{s}-side.pt"
    assert sha(f) == read(study / "results/weights.json")[f.name]
    head.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    names, occupied = select(study / "fit", True)
    val, occ = select(study / "balanced-confirm", False)
    assert not {Path(p).name for p in names} & {Path(p).name for p in val}
    v = []
    for group in (names, val):
        x, ok, _ = cache(study, group, enc, det)
        v.append(vectors(head, (x, ok)).numpy())
    fit, test = v
    dif = (fit * np.where(occupied, -0.5, 0.5)[..., None]).sum(1)
    norm = lambda d: d / np.linalg.norm(d, axis=-1, keepdims=True).clip(min=1e-12)
    axis = norm(dif.mean(0))
    _, singular, vt = np.linalg.svd(dif, full_matrices=False)
    lead = vt[0] * np.sign(vt[0] @ axis)
    rng = np.random.default_rng(303883)
    random = norm(rng.choice((-1, 1), size=(64, len(fit))) @ dif)
    assert np.allclose(np.linalg.norm(random, axis=1), 1)
    # Each comparison uses a positive endpoint from one half, a negative from the other.
    order = np.argsort(occ.reshape(128, 2, 2), axis=-1)
    pairs = np.take_along_axis(test.reshape(128, 2, 2, -1), order[..., None], axis=2)
    valdiff = pairs[:, :, 0] - pairs[:, ::-1, 1]
    draws = np.concatenate(
        [rng.integers(c * 32, (c + 1) * 32, (10000, 32)) for c in range(4)], axis=1
    )
    rates = lambda projected: (projected > 0) + 0.5 * (projected == 0)
    held = describe(rates(valdiff @ axis).mean(1), draws)
    angular = describe((norm(valdiff) @ axis).mean(1), draws)
    chance = rates(valdiff @ random.T).mean((0, 1))
    leadtest = describe(rates(valdiff @ lead).mean(1), draws)
    rows = sorted(read(data / "rows.json"))
    emb = []
    for *_, sid in rows:
        with np.load(data / f"{sid}.npz") as z:
            ims = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            sets = objects(ims, z, enc, det)
            x = pad_sequence(sets, batch_first=True)
            valid = (
                torch.arange(x.shape[1]) < torch.tensor([len(v) for v in sets])[:, None]
            )
            emb.append(vectors(head, (x, valid)))
    a = torch.stack(emb)
    dd = np.concatenate(
        [rng.integers(c * 16, (c + 1) * 16, (10000, 16)) for c in range(4)], axis=1
    )
    stat = lambda x: describe(np.asarray(x).reshape(64, -1).mean(1), dd)
    scores = {}
    raw = {}
    for k, em in (
        ("full", a),
        ("transfer_axis", (a @ torch.tensor(axis))[..., None]),
        ("leading_axis", (a @ torch.tensor(lead))[..., None]),
    ):
        q = em[:, :6].reshape(128, 2, 3, -1)
        b = em[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, -1)
        margin = squared_margin(q, b).numpy()
        raw[k] = outcomes(margin)
        if k == "full":
            with np.load(study / "results/edits" / f"plain{s}.npz") as z:
                disagreement = np.sign(margin) != np.sign(z["side_raw_detected"])
                print(
                    "archive discrepancies",
                    int(disagreement.sum()),
                    "of",
                    disagreement.size,
                    flush=True,
                )
            with np.load(
                root / "detector-count-transfer" / f"baseline-{s}.npz"
            ) as baseline:
                assert np.array_equal(np.sign(margin), np.sign(baseline["replay"]))
        scores[k] = {
            m: stat(raw[k][m]) for m in ("both", "order", "enlarged_five", "added_six")
        }
    for k in ("transfer_axis", "leading_axis"):
        scores[k]["joint_gain"] = stat(raw[k]["both"] - raw["full"]["both"])
    res = dict(
        archive_disagreements=int(disagreement.sum()),
        held_order=held,
        held_cosine=angular,
        unsigned_order=leadtest,
        permutation_order_quantiles=np.quantile(chance, [0.025, 0.5, 0.975]).tolist(),
        axis_cosine_with_unsigned=float(axis @ lead),
        leading_energy=float(singular[0] ** 2 / (singular**2).sum()),
        edits=scores,
        fit_ids=[Path(n).stem for n in names],
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / f"seed-{s}.json").write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )
    print(s, held, scores["transfer_axis"]["joint_gain"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("s", type=int)
    run(**vars(p.parse_args()))
