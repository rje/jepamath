"""Independent confirmation of frozen single-image judgments on two, one and zero."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta
from torch.nn.utils.rnn import pad_sequence

from appearance.frames import view
from instance_discovery.detect import frame_grid, match
from inventory_static.model import read
from learned_contributions.departures import footprints
from learned_contributions.evaluate import draws
from learned_contributions.model import Contributions
from learned_contributions.terminal_score import scores
from motion_affinity.data import label_map
from motion_affinity.graph import group
from motion_affinity.model import Affinity
from motion_grouping.analyze import describe
from pixel_detail.completion_data import load_detectors
from pixel_detail.completion_eval import load_head
from pixel_detail.transfer_sets import scene_partitions
from set_comparison.train import region_features


def audit(root):
    home = root.parent
    assert read(root / "screen.json")["eligible"]
    seen = set()
    for split in ("fit", "validation"):
        for book in sorted(
            (home / "paired-emptying" / split).glob("cell-*/manifest.json")
        ):
            seen.update(r["seed"] for r in read(book)["rows"])
    for split in ("fit", "held"):
        for c in range(4):
            seen.update(
                r["seed"] for r in read(home / "motion-affinity" / split / f"{c}.json")
            )
    seen.update(
        r[-1] for r in read(home / "conservation-confirm/trace-input/rows.json")
    )
    fresh = set()
    total = 0
    for c in range(4):
        folder = root / "movies" / f"cell-{c}"
        rows = read(folder / "manifest.json")["rows"]
        assert [r["initial"] for r in rows] == list(range(2, 6)) * 32
        for r in rows:
            sid = r["seed"]
            assert sid not in fresh and sid not in seen and sid // 1000000 == 364
            fresh.add(sid)
            with np.load(folder / f"{sid}.npz") as z:
                frames = z["frames"]
                f = footprints(frames)
                assert len(f) == r["initial"] and np.array_equal(frames[-1], z["empty"])
                settled = frames[::9][-3:]
                fg = np.abs(settled.astype(np.int16) - settled[-1]).max(-1) > 10
                assert np.array_equal(fg[0], f[-2:].any(0)) and np.array_equal(
                    fg[1], f[-1]
                )
            total += r["initial"] > 2
    assert total == 384
    (root / "audit.json").write_text(
        json.dumps(dict(layouts=len(fresh), scored=total, prior_ids_checked=len(seen)))
        + "\n"
    )


class FrozenModels:
    def __init__(self, home):
        self.nets = [load_detectors(home, s) for s in (0, 1)]
        self.det = [
            load_head(home / "mask-completion/results", s, "appearance") for s in (0, 1)
        ]
        self.gates = [{}, {}]
        self.heads = []
        for s in (0, 1):
            for a in ("structure", "shuffled", "visual"):
                h = Affinity()
                h.load_state_dict(
                    torch.load(
                        home / "motion-affinity/results" / f"{a}-{s}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                self.gates[s][a] = h
            h = Contributions("linear1")
            h.load_state_dict(
                torch.load(
                    home / "grounded-fit/results" / f"linear1-supported-{s}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            self.heads.append(h)

    @torch.inference_mode()
    def encode(self, ims, z, own, truth):
        g, regs = scene_partitions(ims, z, self.nets[own], self.det[own])
        alt = frame_grid(view(ims, "gray"), z, self.nets[1 - own][0])
        parts = [
            dict(original=p, **group(im, label_map(p), self.gates[own]))
            for im, p in zip(ims, regs, strict=True)
        ]
        data = {}
        for arm in parts[0]:
            ms = [p[arm] for p in parts]
            data["tally_" + arm] = np.array([len(p) for p in ms])
            data["complete_" + arm] = np.array(
                [
                    int(len(p) == len(t) and match(p, t) == len(t))
                    for p, t in zip(ms, truth, strict=True)
                ]
            )
            for s, grid in ((own, g), (1 - own, alt)):
                v = region_features(grid, ms)
                x = pad_sequence(v, batch_first=True)
                valid = (
                    torch.arange(x.shape[1])
                    < torch.tensor([len(y) for y in v])[:, None]
                )
                data[f"{s}_{arm}"] = self.heads[s](x, valid)[:, 0].double().numpy()
        return data


def cache(root, c):
    home = root.parent
    assert read(root / "audit.json")["scored"] == 384
    for f, sha in read(root / "weights.json").items():
        assert hashlib.sha256((home / f).read_bytes()).hexdigest() == sha
    models = FrozenModels(home)
    data = {}
    ids = []
    folder = root / "movies" / f"cell-{c}"
    for i, r in enumerate(read(folder / "manifest.json")["rows"]):
        if r["initial"] <= 2:
            continue
        sid = r["seed"]
        ids.append(sid)
        with np.load(folder / f"{sid}.npz") as z:
            frames = z["frames"]
            ims = frames[::9][-3:]
            f = footprints(frames)
            truth = [f[-2:], f[-1:], f[:0]]
            own = (c + i // 4) % 2
            result = models.encode(ims, z, own, truth)
            if len(ids) == 1:
                rev = models.encode(ims[::-1].copy(), z, own, truth[::-1])
                for k, v in result.items():
                    np.testing.assert_allclose(v, rev[k][::-1], atol=1e-6, rtol=1e-5)
            for k, v in result.items():
                data.setdefault(k, []).append(v)
    np.savez_compressed(root / f"out-{c}.npz", ids=ids, **data)


def rate(emb):
    n = len(emb) // 4
    idx = np.arange(len(emb))
    states = np.array([2, 1, 0])
    donors = ((idx // n + 1) % 4 * n)[:, None] + (idx[:, None] % n + np.arange(5)) % n
    vals = {}
    for k, dist in [
        ("absolute", (emb[:, :, None] - states[None, None, :]) ** 2),
        ("bank", ((emb[:, :, None, None] - emb[donors][:, None, :, :]) ** 2).mean(2)),
    ]:
        near = dist == dist.min(-1, keepdims=True)
        vals[k] = (near[:, np.arange(3), np.arange(3)] / near.sum(-1)).prod(1)
    return vals


def run(root):
    a = {}
    for c in range(4):
        with np.load(root / f"out-{c}.npz") as z:
            for k in z.files:
                a.setdefault(k, []).append(z[k])
    a = {k: np.concatenate(v) for k, v in a.items()}
    assert len(set(a["ids"])) == 384
    rd = draws(4, 96, 364911)
    cal = read(root / "screen.json")["units"]
    data = {}
    passed = []
    for s in ("0", "1"):
        result = data[s] = {}
        raw = {}
        for arm in (
            "original",
            "membership",
            "structure",
            "shuffled",
            "visual",
            "tally_original",
            "tally_visual",
        ):
            v = a[arm] if arm.startswith("tally") else a[f"{s}_{arm}"] / cal[s]
            result[arm] = sc = scores(v, rd)
            raw[arm] = rate(v)
            hits = int(np.sum(raw[arm]["absolute"] == 1))
            sc["hard_successes"] = hits
            sc["exact_binomial_lower"] = (
                float(beta.ppf(0.025, hits, len(v) - hits + 1)) if hits else 0.0
            )
            for k, t in raw[arm].items():
                assert np.isclose(sc[k]["sequence"][0], t.mean())
        result["effects"] = {
            ctrl: {
                k: describe(raw["visual"][k] - raw[ctrl][k], rd)
                for k in ("absolute", "bank")
            }
            for ctrl in ("original", "structure", "tally_visual")
        }
        passed.append(
            all(result["visual"][k]["sequence"][1] > 0.9 for k in ("absolute", "bank"))
        )
    out = dict(
        systems=data,
        reliable=all(passed),
        visual_gain=all(
            r["effects"]["structure"]["absolute"][1] > 0
            and r["effects"]["structure"]["bank"][1] > 0
            for r in data.values()
        ),
    )
    (root / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(
        out["reliable"],
        [
            (s, r["visual"]["absolute"]["sequence"], r["visual"]["bank"]["sequence"])
            for s, r in data.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--cell", type=int)
    a = p.parse_args()
    if a.audit:
        audit(a.root)
    elif a.cell is not None:
        cache(a.root, a.cell)
    else:
        run(a.root)
