"""Fit a candidate-independent paired-future linear correction on frozen video predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from context_future_train import ContextResidual, pack
from direction_pair_score import windows as crossed_windows
from jepatrain.placement_eval import scene
from jepatrain.reeval import load_run
from paired_future_train import atomic_json
from parent_crosscheck import sha, windows as ordinary_windows


@torch.inference_mode()
def extract(z, light, models, head, ordinary):
    rep = {}
    keys = iter(("visible", "movie", "still", "pre"))

    def capture(x, bank):
        rep[next(keys)] = x
        rep["bank"] = bank
        return []

    scene(
        z,
        light + "_" if light else "",
        *models,
        False,
        windows=ordinary_windows if ordinary else crossed_windows,
        compare_candidates=capture,
    )
    native = {}
    for k in ("movie", "still"):
        native[k] = head(pack(rep[k], rep["still"], rep["pre"], True))

    def features(k):
        delta = native[k] - native["still"]
        return torch.cat(
            [native[k], delta, delta.mean(1, keepdim=True).expand_as(delta)], dim=-1
        )

    return dict(
        x=features("movie"),
        baseline=native["movie"],
        still_x=features("still"),
        still=native["still"],
        target=rep["visible"],
        bank=rep["bank"],
    )


def solve(train, rehearsal):
    # Weight each patch equation by the inverse patch count for that layout.
    mean_x, delta_x, mean_y, delta_y, base_delta, signs, weights = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for d, swapped in train:
        x, base, target = (d[k].double() for k in ("x", "baseline", "target"))
        mean_x.append(x.mean(0))
        delta_x.append((x[1] - x[0]) / 2)
        mean_y.append((target - base).mean(0))
        delta_y.append((target[1] - target[0]) / 2)
        base_delta.append((base[1] - base[0]) / 2)
        signs.append(x.new_full((x.shape[1], 1), -1 if swapped else 1))
        weights.append(x.new_full((x.shape[1], 1), 1 / (len(train) * x.shape[1])))
    xm, xd, ym, yd, bd, sgn, w = map(
        torch.cat, (mean_x, delta_x, mean_y, delta_y, base_delta, signs, weights)
    )
    center = (w * xm).sum(0)
    bias = (w * ym).sum(0)
    xm = xm - center
    ym = ym - bias
    e_mean = (w * xm.square()).sum()
    e_delta = (w * xd.square()).sum()
    if min(e_mean, e_delta) <= 0:
        raise ValueError("degenerate training features")
    weight_delta = e_mean / e_delta
    scale = (
        ((w * xm.square()).sum(0) + weight_delta * (w * xd.square()).sum(0))
        .sqrt()
        .clamp_min(1e-8)
    )
    xm = xm / scale
    xd = xd / scale
    lhs = xm.T @ (w * xm) + weight_delta * (xd.T @ (w * xd))
    lhs.diagonal().add_(0.01)
    chol = torch.linalg.cholesky(lhs)
    # Enforce zero residual on old ordinary forecasts as a secondary retention control.
    replay = [(x.reshape(-1, x.shape[-1]).double() - center) / scale for x in rehearsal]
    rw = torch.cat(
        [z.new_full((len(z), 1), 1 / (len(replay) * len(z))) for z in replay]
    )
    rx = torch.cat(replay)
    replay_chol = torch.linalg.cholesky(lhs + rx.T @ (rw * rx))
    replay_rhs = -(rx.T @ rw) @ bias[None, :]
    common = xm.T @ (w * ym)
    fits = {}
    for arm, targets in (("paired", yd), ("shuffled", sgn * yd)):
        rhs = common + weight_delta * (xd.T @ (w * (targets - bd)))
        fits[arm] = torch.cholesky_solve(rhs, chol).float()
        fits[arm + "_retain"] = torch.cholesky_solve(
            rhs + replay_rhs, replay_chol
        ).float()
    return dict(
        center=center.float(),
        bias=bias.float(),
        scale=scale.float(),
        fits=fits,
        weight_delta=float(weight_delta),
    )


def predict(d, solution, mode):
    base = d["baseline"] if mode == "movie" else d["still"]
    x = d["x"] if mode == "movie" else d["still_x"]
    z = (x - solution["center"]) / solution["scale"]
    return {
        "original": base,
        **{
            arm: base + solution["bias"] + z @ coef
            for arm, coef in solution["fits"].items()
        },
    }


def score(pred, bank, n):
    d = (pred[:, None] - bank[None]).abs().mean((-1, -2))
    return d.reshape(n, n, 4).mean(-1).cpu().tolist()


def run(data, refs, out):
    m = json.loads((data / "manifest.json").read_text())
    stamp = sha(data / "manifest.json")
    rows = m["rows"]
    if len(set(r["seed"] for r in rows)) != 448:
        raise ValueError("overlap or wrong inventory")
    if [sum(r["set"] == k for r in rows) for k in ("fit", "test", "ordinary")] != [
        256,
        96,
        96,
    ]:
        raise ValueError("split sizes")
    for i in (0, 1):
        arm = f"plain{i}"
        dest = out / f"{arm}.json"
        if dest.exists() and json.loads(dest.read_text())["stamp"] == stamp:
            continue
        root = refs / arm
        for f, v in m["parents"][arm].items():
            if sha(root / f) != v:
                raise ValueError("parent mismatch")
        enc, tgt, pred, step = load_run(str(root), "weights_100000.pt", device="cuda")
        models = tuple(m.eval() for m in (enc, tgt, pred))
        f = data / f"{arm}-head.pt"
        if sha(f) != m["heads"][arm]["sha256"]:
            raise ValueError("incorrect adapter hash")
        saved = torch.load(f, map_location="cuda")
        if (
            saved["stamp"] != m["heads"][arm]["stamp"]
            or saved["step"] != step
            or step != 100000
        ):
            raise ValueError("checkpoint mismatch")
        head = (
            ContextResidual(json.loads((root / "args.json").read_text())["dim"])
            .cuda()
            .eval()
        )
        head.load_state_dict(saved["head"])
        rehearsal = []
        if len(m["rehearsal"]) != 128 or set(r["seed"] for r in rows) & {
            r["seed"] for r in m["rehearsal"]
        }:
            raise ValueError("invalid ordinary rehearsal split")
        for r in m["rehearsal"]:
            path = data / r["file"]
            if sha(path) != r["sha256"]:
                raise ValueError("rehearsal hash")
            with np.load(path) as z:
                data_row = {k: z[k] for k in ("box", "hopper", "ring", "queries")}
                data_row["alternatives"] = np.empty((0, 4, 128, 128, 3), dtype=np.uint8)
                rehearsal.append(extract(data_row, "", models, head, True)["x"])
        embeddings = {
            k: []
            for k in (
                "fit_seed",
                "fit_movie",
                "fit_still",
                "test_seed",
                "test_movie",
                "test_still",
            )
        }
        train = []
        result = []
        for j, r in enumerate(rows):
            p = data / r["file"]
            if sha(p) != r["sha256"]:
                raise ValueError("scene hash")
            if r["set"] == "fit":
                with np.load(p) as z:
                    features = extract(z, r["light"], models, head, False)
                embeddings["fit_seed"].append(r["seed"])
                for k, a in (("movie", "baseline"), ("still", "still")):
                    embeddings["fit_" + k].append(features[a].mean(1).cpu().numpy())
                train.append(
                    ({k: features[k] for k in ("x", "baseline", "target")}, r["swap"])
                )
                if len(train) == 256:
                    solution = solve(train, rehearsal)
                    torch.save(solution, out / f"linear-{arm}.pt")
                    del train, rehearsal
            else:
                record = dict(seed=r["seed"], split=r["set"])
                ordinary = r["set"] == "ordinary"
                n = 3 if ordinary else 2
                if not ordinary:
                    embeddings["test_seed"].append(r["seed"])
                    for k in ("movie", "still"):
                        embeddings["test_" + k].append([])
                with np.load(p) as z:
                    for light in ("lit", "unshadowed"):
                        d = extract(z, light, models, head, ordinary)
                        if not ordinary:
                            for k, a in (("movie", "baseline"), ("still", "still")):
                                embeddings["test_" + k][-1].append(
                                    d[a].mean(1).cpu().numpy()
                                )
                        scores = {}
                        for mode in ("movie", "still"):
                            scores[mode] = {
                                k: score(v, d["bank"], n)
                                for k, v in predict(d, solution, mode).items()
                            }
                        record[light] = scores
                result.append(record)
            if (j + 1) % 32 == 0:
                print("scenes_done", i * len(rows) + j + 1, flush=True)
        np.savez_compressed(
            out / f"one-movie-{arm}.npz",
            stamp=stamp,
            **{k: np.asarray(v) for k, v in embeddings.items()},
        )
        atomic_json(
            dest, dict(stamp=stamp, rows=result, weight_delta=solution["weight_delta"])
        )
    atomic_json(out / "complete.json", dict(stamp=stamp, scenes=len(rows)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    with torch.inference_mode():
        run(a.data, a.refs, a.out)
