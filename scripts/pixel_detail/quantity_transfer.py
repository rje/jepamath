"""Change only the detector supplying regions to the fixed side-tray quantity comparator."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from appearance.frames import view
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, frame_grid, match
from inventory_static.model import read, sha
from metric_geometry.score import squared_margin, vectors
from motion_grouping.analyze import describe
from palette_transfer.components import masks
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels
from pixel_detail.train import Refiner, luminance
from pixel_detail.small_proposals import add_regions
from pixel_detail.completion_eval import load_head
from pixel_detail.completion_six import completed_regions
from quantity_material.analyze import outcomes
from set_comparison.train import Comparator, region_features


@torch.inference_mode()
def extract(home, out, s, supplement=False, completion=False):
    supplement = supplement or completion
    out.mkdir(exist_ok=True, parents=True)
    data = home / "conservation-confirm/trace-input"
    archive = home / "visible-reservoir/results"
    lock = read(Path("scripts/visible_reservoir/edit-lock.json"))
    assert all(sha(data / n) == h for n, h in lock.items())
    sides = read(archive / "weights.json")
    rows = sorted(read(data / "rows.json"))
    assert len(rows) == 128 and all(
        rows[j][:2] == rows[j ^ 1][:2] and rows[j][2] != rows[j ^ 1][2]
        for j in range(128)
    )
    enc = patch_encoder(data, s, lock, "cpu")
    wide = Detector().eval()
    parent = Detector().eval()
    wide.load_state_dict(
        torch.load(data / f"plain{s}-wide.pt", map_location="cpu", weights_only=True)[
            "detector"
        ]
    )
    pix = read(Path("scripts/pixel_detail/lock.json"))
    f = home / "tiny-piece/results" / f"plain{s}-small.pt"
    assert sha(f) == pix[f.name]
    parent.load_state_dict(
        torch.load(f, map_location="cpu", weights_only=True)["detector"]
    )
    q = Comparator("sum").eval()
    f = archive / f"plain{s}-side.pt"
    assert sha(f) == sides[f.name]
    q.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    heads = {}
    for k, folder in (
        ("native", "detail-refinement"),
        ("mixed", "paint-motion"),
        ("neutral", "local-detail"),
        ("luma", "local-detail"),
        ("rgb", "local-detail"),
    ):
        f = home / folder / "results" / f"plain{s}-{k}.pt"
        ck = torch.load(f, map_location="cpu", weights_only=True)
        assert ck["mode"] == k and ck["seed"] == s and ck["lock"] == pix
        if k != "native":
            assert ck["paint_lock"] == read(
                Path("scripts/pixel_detail/paint-lock.json")
            )
        h = Refiner() if k in ("native", "mixed") else ContrastRefiner()
        h.load_state_dict(ck["refiner"])
        heads[k] = h.eval()
    embed = {k: [] for k in ("wide", *heads)}
    if supplement:
        embed["small_addition"] = []
    if completion:
        final_head = load_head(home / "mask-completion/results", s, "appearance")
        embed["completion"] = []
    matches = {k: [] for k in embed}
    for _, _, _, sid in rows:
        with np.load(data / f"{sid}.npz") as z:
            frames = np.concatenate(
                [z[k].reshape(-1, 128, 128, 3) for k in ("query", "bank")]
            )
            gray = view(frames, "gray")
            grid = frame_grid(gray, z, enc)
            keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
            base = parent(grid)
            ch = contrast_channels(frames, z, "cpu")
            gray_ch = luminance(gray, z, "cpu")
            assert torch.equal(gray_ch[:, :, ~z["hopper"]], ch[:, :1, ~z["hopper"]])
            maps = {"wide": wide(grid)}
            for k, h in heads.items():
                maps[k] = (
                    h(base, gray_ch) if k in ("native", "mixed") else h(base, ch, k)
                )
            refs = [
                masks(plane, False)
                for plane in (
                    (abs(frames.astype(np.int16) - z["empty"]).max(-1) > 10) & keep
                )
            ]
            assert [len(v) for v in refs] == [5, 5, 6] * 2 + [5, 6] * 5
            partitions = {
                k: [
                    masks(plane, True)
                    for plane in ((pred.sigmoid()[:, 0].numpy() >= 0.5) & keep)
                ]
                for k, pred in maps.items()
            }
            if supplement:
                partitions["small_addition"] = [
                    add_regions(n, r, 21)
                    for n, r in zip(
                        partitions["neutral"], partitions["rgb"], strict=True
                    )
                ]
            if completion:
                prob = maps["rgb"].sigmoid()[:, 0].numpy()
                refined = [
                    completed_regions(im, keep, p, n, r, {"appearance": final_head})
                    for im, p, n, r in zip(
                        frames,
                        prob,
                        partitions["neutral"],
                        partitions["rgb"],
                        strict=True,
                    )
                ]
                assert all(
                    np.array_equal(v["frozen"], old)
                    for v, old in zip(
                        refined, partitions["small_addition"], strict=True
                    )
                )
                partitions["completion"] = [v["appearance"] for v in refined]
            for k, masks_out in partitions.items():
                matches[k].append(
                    [
                        (len(p), match(p, r))
                        for p, r in zip(masks_out, refs, strict=True)
                    ]
                )
                embed[k].extend(region_features(grid, masks_out))
    raw = {"ids": [r[3] for r in rows]}
    for k, sets in embed.items():
        x = pad_sequence(sets, batch_first=True)
        valid = torch.arange(x.shape[1]) < torch.tensor([len(a) for a in sets])[:, None]
        a = vectors(q, (x, valid)).reshape(128, 16, -1)
        query = a[:, :6].reshape(128, 2, 3, -1)
        bank = a[np.arange(128) ^ 1, 6:].reshape(128, 5, 2, -1)
        raw[k] = squared_margin(query, bank).numpy()
        raw[k + "_masks"] = np.asarray(matches[k])
    with np.load(archive / "edits" / f"plain{s}.npz") as z:
        assert np.array_equal(z["ids"], raw["ids"])
        archived = z["side_raw_detected"]
        flips = np.sign(archived) != np.sign(raw["wide"])
        print(
            "archive",
            int(flips.sum()),
            "max_abs_delta",
            abs(archived - raw["wide"]).max(),
            flush=True,
        )
        np.savez_compressed(
            out / f"baseline-{s}.npz", archive=archived, replay=raw["wide"]
        )
        raw["archived_wide"] = archived
        raw["archive_disagreements"] = flips
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / f"seed-{s}.npz", **raw)
    print(s, "CPU replay complete", flush=True)


def analyze(out):
    rng = np.random.default_rng(302761)
    draws = np.concatenate(
        [rng.integers(c * 16, (c + 1) * 16, (10000, 16)) for c in range(4)], axis=1
    )
    stat = lambda x: describe(np.asarray(x).reshape(64, -1).mean(1), draws)
    report = {}
    for s in (0, 1):
        with np.load(out / f"seed-{s}.npz") as z:
            base = outcomes(z["native"])["both"]
            by = {}
            modes = ["wide", "native", "mixed", "neutral", "luma", "rgb"]
            if "small_addition" in z.files:
                modes.append("small_addition")
            if "completion" in z.files:
                modes.append("completion")
            for k in modes:
                v = outcomes(z[k])
                p = z[k + "_masks"][:, :6].reshape(128, 2, 3, 2)
                complete = (p == np.array([5, 5, 6])[None, None, :, None]).all(-1)
                both = complete[:, :, 1] & complete[:, :, 2]
                n = int(both.sum())
                by[k] = {
                    m: stat(v[m])
                    for m in ("both", "enlarged_five", "added_six", "order")
                }
                by[k].update(
                    change_vs_native=stat(v["both"] - base),
                    enlarged_complete=stat(complete[:, :, 1]),
                    added_complete=stat(complete[:, :, 2]),
                    perfect_query_pairs=n,
                    correct_given_perfect=float(v["both"][both].mean()) if n else None,
                )
            if "completion" in z.files:
                incumbent = outcomes(z["small_addition"])
                new = outcomes(z["completion"])
                by["completion"]["change_vs_supplement"] = {
                    m: stat(new[m] - incumbent[m])
                    for m in ("both", "enlarged_five", "added_six")
                }
            disagreement = z["archive_disagreements"]
            assert disagreement.shape == (128, 2, 3)
            wrong = np.flatnonzero(disagreement.reshape(64, -1).any(1))
            keep = np.ones(64, bool)
            keep[wrong] = False
            for mode in modes:
                change = (outcomes(z[mode])["both"] - base).reshape(64, -1).mean(1)
                by[mode]["joint_gain_without_discordant_blocks"] = float(
                    change[keep].mean()
                )
            by["archive_check"] = dict(
                disagreements=int(disagreement.sum()),
                choices=int(disagreement.size),
                discordant_blocks=wrong.tolist(),
                archived_joint=stat(outcomes(z["archived_wide"])["both"]),
            )
            report[s] = by
            print(s, {k: v["both"] for k, v in by.items() if "both" in v}, flush=True)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("home", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--supplement", action="store_true")
    p.add_argument("--completion", action="store_true")
    args = p.parse_args()
    if args.seed is None:
        analyze(args.out)
    else:
        extract(args.home, args.out, args.seed, args.supplement, args.completion)
