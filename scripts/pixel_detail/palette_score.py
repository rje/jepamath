"""Whole-layout intervals for complete six-piece recovery across new paints and backgrounds."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, match
from inventory_static.model import read, sha
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.train import Refiner, inputs
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels


def analyze(root, local_detail=False):
    rng = np.random.default_rng(301321)
    draws = np.concatenate(
        [rng.integers(c * 32, (c + 1) * 32, (10000, 32)) for c in range(4)], axis=1
    )
    summary = {}
    for s in (0, 1):
        with np.load(root / f"choices-{s}.npz") as z:
            m = {}
            values = {}
            for arm in (
                ("native", "mixed", "neutral", "luma", "rgb", "rgb_gray")
                if local_detail
                else ("native", "low", "high", "mixed")
            ):
                a = z[arm]
                assert a.shape == (128, 2, 2, 4, 2)
                value = {}
                for tr, t in enumerate(("original", "changed")):
                    for i, sz in enumerate(("large", "thin")):
                        for j, name in enumerate(
                            ("orange", "green", "lavender", "pink")
                        ):
                            for f, metric in enumerate(("focal", "complete")):
                                value[f"{t}_{sz}_{name}_{metric}"] = a[:, tr, i, j, f]
                        for j, name in enumerate(("familiar", "novel")):
                            for f, metric in enumerate(("focal", "complete")):
                                value[f"{t}_{sz}_{name}_{metric}"] = a[
                                    :, tr, i, j * 2 : j * 2 + 2, f
                                ].mean(1)
                    value[t + "_blank"] = z[arm + "_blank"][:, tr]
                values[arm] = value
            for k in values["mixed"]:
                raw = {arm: v[k] for arm, v in values.items()}
                if local_detail:
                    for arm, baseline in (
                        ("luma", "neutral"),
                        ("rgb", "luma"),
                        ("rgb", "neutral"),
                        ("rgb", "rgb_gray"),
                        ("neutral", "mixed"),
                    ):
                        raw[arm + "_minus_" + baseline] = raw[arm] - raw[baseline]
                else:
                    raw["mixed_minus_high"] = raw["mixed"] - raw["high"]
                raw["mixed_minus_native"] = raw["mixed"] - raw["native"]
                m[k] = {name: describe(arr, draws) for name, arr in raw.items()}
            if local_detail:
                gates = {}
                for arm, baseline in (("luma", "neutral"), ("rgb", "luma")):
                    effect = m["original_thin_orange_focal"][arm + "_minus_" + baseline]
                    retained = all(
                        m[t + "_" + k][arm + "_minus_neutral"][1] > -0.05
                        for t in ("original", "changed")
                        for k in (
                            "large_orange_complete",
                            "large_green_complete",
                            "thin_green_focal",
                            "blank",
                        )
                    )
                    absolute = all(
                        m[t + "_thin_" + h + "_complete"][arm][1] > 0.75
                        for t in ("original", "changed")
                        for h in ("lavender", "pink")
                    )
                    gates[arm] = dict(
                        primary=effect[0] >= 0.10 and effect[1] > 0,
                        retention=retained,
                        absolute=absolute,
                    )
                summary[s] = dict(metrics=m, gates=gates)
                print(s, m["original_thin_orange_focal"], gates, flush=True)
            else:
                summary[s] = dict(
                    metrics=m,
                    absolute=m["changed_thin_novel_complete"]["mixed"][1] > 0.75,
                    retention=m["changed_blank"]["mixed_minus_high"][1] > -0.05,
                )
                print(s, m["changed_thin_novel_complete"], flush=True)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


@torch.inference_mode()
def score(root, weights, parents, native, paint, s, local_detail=False):
    lock = read(Path("scripts/pixel_detail/lock.json"))
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    fit = read(Path("scripts/pixel_detail/paint-lock.json"))
    files = [
        f.parent / f"{row['seed']}.npz"
        for f in sorted((root / "scenes").glob("cell-*/manifest.json"))
        for row in read(f)
    ]
    assert len(set(files)) == 128
    if local_detail:
        assert {f.name: sha(f) for f in files} == read(
            Path(__file__).with_name("local-test-lock.json")
        )
    enc = patch_encoder(weights, s, prior, "cpu")
    det = Detector().eval()
    f = parents / f"plain{s}-small.pt"
    assert sha(f) == lock[f.name]
    det.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True)["detector"]
    )
    heads = {}
    for mode in (
        ("native", "mixed", "neutral", "luma", "rgb")
        if local_detail
        else ("native", "low", "high", "mixed")
    ):
        intervention = mode in ("neutral", "luma", "rgb")
        directory = (
            root / "results"
            if intervention
            else (native if mode == "native" else paint)
        )
        f = directory / f"plain{s}-{mode}.pt"
        ck = torch.load(f, weights_only=True, map_location="cpu")
        assert ck["seed"] == s and ck["lock"] == lock and ck["mode"] == mode
        if mode != "native":
            assert ck["paint_lock"] == fit
        h = (ContrastRefiner() if intervention else Refiner()).eval()
        h.load_state_dict(ck["refiner"])
        heads[mode] = h
    if local_detail:
        heads["rgb_gray"] = heads["rgb"]
    records = {k: [] for k in heads}
    records.update({k + "_blank": [] for k in heads})
    for f in files:
        with np.load(f) as z:
            imgs = np.concatenate((z["frames"].reshape(-1, 128, 128, 3), z["blanks"]))
            base, im = inputs(view(imgs, "gray"), z, enc, det, "cpu")
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            truth = z["objects"]
            if local_detail:
                channels = contrast_channels(imgs, z, "cpu")
            for k, h in heads.items():
                if k == "rgb_gray":
                    grayscale = torch.cat((channels[:, :2], channels[:, 1:2]), 1)
                    logits = h(base, grayscale, "rgb")
                elif k in ("neutral", "luma", "rgb"):
                    logits = h(base, channels, k)
                else:
                    logits = h(base, im)
                probs = logits.sigmoid()[:, 0].numpy()
                rows = []
                for j, fg in enumerate(probs[:16]):
                    ix = (j // 4) % 2
                    pred = masks((fg >= 0.5) & keep, True)
                    rows.append(
                        [
                            match(pred, truth[ix, -1:]),
                            int(len(pred) == 6 and match(pred, truth[ix]) == 6),
                        ]
                    )
                records[k].append(np.array(rows).reshape(2, 2, 4, 2))
                records[k + "_blank"].append(
                    [int(not len(masks((u >= 0.5) & keep, True))) for u in probs[16:]]
                )
    np.savez_compressed(
        root / f"choices-{s}.npz", ids=[f.stem for f in files], **records
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    for k in ("weights", "parents", "native", "paint"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--local-detail", action="store_true")
    p.add_argument("--seed", type=int)
    args = vars(p.parse_args())
    s = args.pop("seed")
    if s is None:
        analyze(args["root"], args["local_detail"])
    else:
        score(**args, s=s)
