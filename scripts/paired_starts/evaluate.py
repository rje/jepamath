"""Compare correctly paired and scrambled lessons under every registered starting head."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from cross_movie.evaluate import encode
from cross_movie.lesson import load_data, net_from
from metric_geometry.score import squared_margin
from motion_grouping.analyze import describe
from paired_starts.train import STARTS, initial
from quantity_material.analyze import outcomes


@torch.inference_mode()
def run(root):
    home = root.parent
    common = home / "paired-common"
    erng = np.random.default_rng(302761)
    edraw = np.concatenate(
        [erng.integers(c * 16, (c + 1) * 16, (10000, 16)) for c in range(4)], 1
    )
    hrng = np.random.default_rng(321117)
    hdraw = np.concatenate(
        [hrng.integers(c * 64, (c + 1) * 64, (10000, 64)) for c in range(4)], 1
    )
    stat = lambda x: describe(x.reshape(64, -1).mean(1), edraw)
    with np.load(home / "paired-emptying/validation/trials.npz") as z:
        ix = z["indices"]
        hi = z["ids"]
    primary = ("both", "enlarged_five", "added_six")
    arms = {}
    summary = {}
    archive = {}
    triggers = []
    for s in (0, 1):
        x, v, _, hids = load_data(common / "validation", s, "cpu")
        ex, ev, _, ids = load_data(common / "edit", s, "cpu")
        assert np.array_equal(hi, hids)
        summary[s] = {}
        for name in STARTS:
            for mode in ("initial", "paired", "shuffled"):
                h = (
                    initial(root / "upload", s, name, "cpu")
                    if mode == "initial"
                    else net_from(root / "results" / f"{name}-{mode}-{s}.pt", "cpu")
                )
                he = encode(h, x, v).numpy()[:, 0]
                q, pos, neg = he[ix].transpose(1, 0, 2)
                hm = ((q - neg) ** 2).sum(-1) - ((q - pos) ** 2).sum(-1)
                held = ((hm > 0) + 0.5 * (hm == 0)).reshape(256, 64).mean(1)
                e = encode(h, ex, ev)
                m = squared_margin(
                    e[:, :6].reshape(128, 2, 3, 32),
                    e[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, 32),
                ).numpy()
                if name == "warm" and mode == "initial":
                    with np.load(common / "transport-choices.npz") as z:
                        assert np.array_equal(
                            np.sign(m), np.sign(z[f"{s}_side_native"])
                        )
                scores = outcomes(m)
                arms[s, name, mode] = scores
                key = name + "_" + mode
                archive[f"{s}_{key}"] = m
                summary[s][key] = dict(
                    held=describe(held, hdraw),
                    **{j: stat(scores[j]) for j in (*primary, "order")},
                )
        for name in STARTS:
            entry = summary[s][name + "_paired"]
            g = arms[s, name, "paired"]
            effects = {}
            for key, ctrl in (
                ("shuffled", arms[s, name, "shuffled"]),
                ("frozen", arms[s, "warm", "initial"]),
                ("trained_warm", arms[s, "warm", "paired"]),
            ):
                effects[key] = {j: stat(g[j] - ctrl[j]) for j in primary}
            entry["effects"] = effects
            if name != "warm":
                triggers.append(
                    entry["held"][0] >= 0.75
                    and all(
                        effects[k]["both"][0] >= 0.05 and effects[k]["both"][1] > 0
                        for k in ("shuffled", "frozen")
                    )
                    and all(effects["frozen"][j][1] > -0.05 for j in primary[1:])
                    and effects["trained_warm"]["both"][0] >= 0.05
                )
    gaps = {
        a: arms[0, a, "paired"]["both"] - arms[1, a, "paired"]["both"] for a in STARTS
    }
    mean_cold = (gaps[STARTS[1]] + gaps[STARTS[2]]) / 2
    result = dict(
        systems=summary,
        receiver_gaps={a: stat(g) for a, g in gaps.items()},
        average_cold_gap=stat(mean_cold),
        gap_reduction=stat(gaps["warm"] - mean_cold),
        cold_gap_below_half=bool(
            abs(mean_cold.mean()) < 0.5 * abs(gaps["warm"].mean())
        ),
        confirm=all(triggers),
    )
    (root / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(root / "choices.npz", ids=ids, **archive)
    print(
        {
            s: [(k, round(v["both"][0], 3)) for k, v in a.items()]
            for s, a in summary.items()
        },
        result["confirm"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
