import argparse, json
from pathlib import Path
import numpy as np
from appearance.frames import view, luma, visibility
from geometry_lesson.pixel_baseline import reference, predict, calibrate
from instance_discovery.detect import match
from scipy.ndimage import label


def brightness_fit(folder):
    hist = np.zeros((2, 64), int)
    for f in sorted(folder.glob("cell-*/manifest.json")):
        for row in json.loads(f.read_text())["rows"]:
            with np.load(f.parent / f"{row['seed']}.npz") as z:
                clips = z["clips"].astype(np.int16)
                start = clips[:, 0]
                fg = (
                    (abs(start - clips[:, 4]).max(-1) > 10)
                    & (abs(start - clips[:, 8]).max(-1) > 10)
                ).any(0)
                keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                bins = luma(start[0]) // 4
                for j, sel in enumerate((~fg, fg)):
                    hist[j] += np.bincount(bins[sel & keep], minlength=64)
    freq = hist[1] / np.maximum(hist.sum(0), 1)
    order = np.argsort(-freq, kind="stable")
    ious = hist[1, order].cumsum() / (hist[1].sum() + hist[0, order].cumsum())
    selected = np.zeros(64, bool)
    selected[order[: ious.argmax() + 1]] = True
    return selected, float(ious.max())


def run(root, train=None):
    train = train or root.parent / "grouping/fit"
    if not any(train.glob("cell-*/manifest.json")):
        raise FileNotFoundError(f"No motion training manifests in {train}")
    cut, _ = calibrate(train)
    bins, iou = brightness_fit(train)
    stats = {}
    for k in ("box", "cylinder"):
        rows = []
        ids = []
        for f in sorted((root / k).glob("cell-*/manifest.json")):
            for rec in json.loads(f.read_text())["rows"]:
                rows0 = []
                with np.load(f.parent / f"{rec['seed']}.npz") as z:
                    frames = z["frames"]
                    keep = z["box"].repeat(8, 0).repeat(8, 1) & ~z["hopper"]
                    for key in ("color", "half", "gray"):
                        assert (
                            np.max(
                                abs(luma(view(frames, key)).astype(int) - luma(frames))
                            )
                            <= 1
                        )
                    for j, im in enumerate(frames):
                        truth = reference(z, k, j, im, keep)
                        ref, hits, clean = visibility(im, z["empty"], truth, keep)
                        cc, n = label(bins[luma(im) // 4] & keep, np.ones((3, 3)))
                        dark = np.array(
                            [cc == i for i in range(1, n + 1) if (cc == i).sum() >= 8],
                            bool,
                        ).reshape(-1, 128, 128)
                        row = [j, ref, hits, clean, len(dark), match(dark, truth)]
                        for key in ("color", "half", "gray"):
                            preds = predict(view(im, key), keep, cut)
                            row.extend((len(preds), match(preds, truth)))
                        rows0.append(row)
                rows.append(rows0)
                ids.append(rec["seed"])
        assert len(set(ids)) == 128
        a = np.array(rows)
        np.savez_compressed(root / f"{k}-inputs.npz", layouts=ids, scores=a)
        q, n, h, c, g = a[..., :5].transpose(2, 0, 1)
        stats[k] = dict(
            objects=int(q.sum()),
            fraction_objects_visible=h.sum() / q.sum(),
            all_resolved_nonempty=float(c[:, 1:].mean()),
            reference_exact=float((n == q).mean()),
            gray_histogram_exact=float((g == q).mean()),
            chroma_exact={
                key: float((a[:, :, i] == q).mean())
                for key, i in zip(("color", "half", "gray"), (6, 8, 10), strict=True)
            },
        )
    (root / "input-report.json").write_text(
        json.dumps(
            dict(
                chroma_cut=cut,
                luma_bins=np.flatnonzero(bins).tolist(),
                luma_fit_iou=iou,
                shapes=stats,
            ),
            allow_nan=False,
            indent=2,
        )
    )
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--train", type=Path)
    run(**vars(p.parse_args()))
