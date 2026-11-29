"""Native corresponding-patch and pooled target distances for unseen three/four displays."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD
from jepatrain.reeval import load_run
from jepatrain.placement_eval import intervals
from paired_future_train import atomic_json
from parent_crosscheck import sha
from site_choice_score import wins


@torch.inference_mode()
def distances(z, target):
    imgs = z["images"][1:].copy()
    if imgs.shape != (2, 2, 2, 5, 4, 128, 128, 3):
        raise ValueError("Unexpected three/four display order")
    fill = np.median(z["empty"][0][z["ring"]], axis=0).astype(np.uint8)
    imgs[..., z["hopper"], :] = fill
    ids = torch.as_tensor(7 * 256 + np.flatnonzero(z["box"]), device="cuda")
    features = []
    # Independent examples; each has a four-frame observed ending and the other slots black.
    for frames in np.array_split(imgs.reshape(40, 4, 128, 128, 3), 2):
        taken = torch.from_numpy(frames).cuda().permute(0, 4, 1, 2, 3)
        batch = torch.zeros((len(taken), 3, 32, 128, 128), device="cuda")
        batch[:, :, -4:] = taken.float() / 255.0
        x = (
            batch - batch.new_tensor(IMAGENET_MEAN)[None, :, None, None, None]
        ) / batch.new_tensor(IMAGENET_STD)[None, :, None, None, None]
        features.append(F.layer_norm(target(x, ids.expand(len(x), -1)).float(), (384,)))
    a = torch.cat(features).view(2, 4, 5, len(ids), 384)
    out = {}
    for name, f in (("corresponding", a), ("pooled", a.mean(-2, keepdim=True))):
        q = f[:, :, 0]
        banks = f[:, :, 1:]
        # Low/high query, query setting, low/high bank, bank setting, four independent candidates.
        out[name] = (
            (q[:, :, None, None, None] - banks[None, None])
            .abs()
            .mean((-1, -2))
            .cpu()
            .tolist()
        )
    return out


def hit(d):
    a = np.asarray(d)
    if a.shape != (256, 2, 4, 2, 4, 4) or not np.isfinite(a).all():
        raise ValueError("Bad per-exemplar distances")
    m = a.mean(-1)
    delta = m[:, :, :, 1, None, :] - m[:, :, :, 0, :, None]
    return wins(delta * np.array([1, -1])[None, :, None, None, None])


def summary(rows, w):
    scores = {k: hit([r[k] for r in rows]) for k in ("corresponding", "pooled")}
    result = {}
    gates = {}
    weighted = {}
    for name, v in scores.items():
        weighted[name] = (v * w).sum((-3, -2, -1))
        raw = v.mean((-3, -2, -1))
        stats = {}
        for label, x in (("balanced_controls", weighted[name]), ("unweighted", raw)):
            stats[label] = {str(k + 3): intervals(x[:, k]) for k in (0, 1)}
            stats[label]["balanced"] = intervals(x.mean(1))
        result[name] = stats
        gates[name] = all(stats["balanced_controls"][str(k)][1] > 0.75 for k in (3, 4))
    delta = weighted["pooled"] - weighted["corresponding"]
    return dict(
        methods=result,
        gates=gates,
        pooled_minus_corresponding={str(k + 3): intervals(delta[:, k]) for k in (0, 1)},
    )


def run(action, data, refs, out):
    here = Path(__file__).resolve().parent
    m = json.loads((data / "manifest.json").read_text())
    mp = sha(data / "manifest.json")
    if (
        json.loads((here / "input-identity.json").read_text())
        != dict(manifest=mp, qualified=True)
        or m["protocol"]
        != sha(here.parents[1] / "docs/2026-11-29-factorial-visible.md")
        or sha(data / "weights.npz") != m["weights"]
    ):
        raise ValueError("Unqualified source")
    ids = [r["seed"] for r in m["rows"]]
    with np.load(data / "weights.npz") as zz:
        w = zz["weights"]
        if ids != zz["seeds"].tolist() or w.shape != (256, 2, 4, 4, 4):
            raise ValueError("Wrong weights or frozen layout order")
    out.mkdir(exist_ok=True, parents=True)
    gates = {}
    for i, parent in enumerate(("plain0", "plain1")):
        ref = refs / parent
        if action == "score":
            if any(sha(ref / k) != v for k, v in m["parents"][parent].items()):
                raise ValueError("Changed encoder")
            enc, tgt, pred, step = load_run(
                str(ref), "weights_100000.pt", device="cuda"
            )
            if step != 100000:
                raise ValueError("Wrong parent step")
            tgt.eval()
            del enc, pred
        rows = []
        for start in range(0, 256, 16):
            path = out / f"{parent}-{start:03}.json"
            if action == "score" and not path.exists():
                part = []
                for r in m["rows"][start : start + 16]:
                    f = data / r["file"]
                    if sha(f) != r["sha256"]:
                        raise ValueError("Changed display")
                    with np.load(f) as z:
                        part.append(dict(seed=r["seed"], **distances(z, tgt)))
                atomic_json(path, dict(panel=mp, parent=parent, rows=part))
            block = json.loads(path.read_text())
            if (block["panel"], block["parent"]) != (mp, parent) or [
                r["seed"] for r in block["rows"]
            ] != ids[start : start + 16]:
                raise ValueError("Mismatched scores")
            rows.extend(block["rows"])
            if action == "score":
                print("scenes_done", 256 * i + len(rows), flush=True)
        s = summary(rows, w)
        p = out / f"{parent}-summary.json"
        if action == "score":
            atomic_json(p, s)
        elif json.loads(p.read_text()) != s:
            raise ValueError("Inconsistent replay")
        gates[parent] = s["gates"]
    done = dict(
        panel=mp,
        parents=gates,
        both={
            k: all(v[k] for v in gates.values()) for k in ("pooled", "corresponding")
        },
    )
    if action == "score":
        atomic_json(out / "complete.json", done)
    elif json.loads((out / "complete.json").read_text()) != done:
        raise ValueError("Incorrect joint gate")
    print(done, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("score", "audit"))
    for k in ("data", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.action, a.data, a.refs, a.out)
