"""Fit the registered C8 ridge once per checkpoint, then score C9 and C10 on CPU.

The result stores every held-out prediction by scene so paired comparisons do
not require another model pass. Existing C8 fits are reusable by the fresh test.
"""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from c6_score import actual_finals, load_model, mask_hopper
from c9_score import bootstrap, final_objects
from c10_score import edges as c10_edges, scene_info
from p1_count_probe import edges as c9_edges, ridge_cv
from p2_controls import model_feats


def read_set(root, study):
    if study == "c10":
        directory = root / "c10/src"
        selected = None
    else:
        manifest = json.loads((root / f"{study}_v1/manifest.json").read_text())
        directory = Path(manifest["sources_dir"])
        selected = [p["source"] for p in manifest.get("blocks", manifest.get("pairs", []))]
    records = [json.loads(line) for line in (directory / "items.jsonl").open()]
    if selected is not None:
        indexed = {r["seed"]: r for r in records}
        records = [indexed[i] for i in selected]
    return directory, records


def pooled(directory, r, enc, pred):
    with np.load(directory / f"source_{r['seed']:09d}.npz") as z:
        masked = mask_hopper(z["frames"], z["hopper_px"], z["hopper_ring"], r["ctx"])
        return model_feats(masked, r["ctx"], r["first_post_slot"], z["box_tokens"].astype(bool), enc, pred)[2]


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, allow_nan=False))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/mnt/data/jepamath"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("Use CUDA_VISIBLE_DEVICES= for CPU scoring")
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        evaluate(a)


def evaluate(a):
    enc, _, pred, step = load_model(str(a.run), a.weights)
    enc.eval()
    pred.eval()
    fit = a.out / "c8_fit.npz"
    if not fit.exists():
        directory, records = read_set(a.root, "c8")
        X, y, groups = [], [], []
        for i, rec in enumerate(records, 1):
            X.append(pooled(directory, rec, enc, pred))
            y.extend(actual_finals(rec))
            groups.extend([rec["seed"]] * len(rec["names"]))
            if i % 40 == 0:
                print("C8", i, "/", len(records), flush=True)
        tmp = fit.with_name("c8_fit.tmp.npz")
        np.savez(
            tmp,
            X=np.concatenate(X),
            y=np.array(y, dtype=float),
            g=groups,
            run=str(a.run.resolve()),
            weights=a.weights,
        )
        tmp.replace(fit)
    with np.load(fit) as z:
        if str(z["run"]) != str(a.run.resolve()) or str(z["weights"]) != a.weights:
            raise ValueError("C8 cache belongs to another checkpoint")
        probe, info = ridge_cv(z["X"], z["y"], z["g"])
    for study in ("c9", "c10"):
        target = a.out / f"{study}.json"
        if target.is_file():
            continue
        directory, records = read_set(a.root, study)
        rows, raw, strata = [], [], []
        for i, r in enumerate(records, 1):
            estimates = dict(zip(r["names"], map(float, probe.predict(pooled(directory, r, enc, pred)))))
            truth = {n: len(final_objects(r, n)) for n in r["names"]}
            if study == "c9":
                endpoints = c9_edges(estimates)
                shape = r["episodes"][r["names"][0]]["objects"][0]["shape"]
            else:
                endpoints = {
                    k: v for k, v in c10_edges(scene_info(r), estimates).items() if not k.startswith("_")
                }
                shape = r["meta"][r["names"][0]]["shape"]
            rows.append(endpoints)
            strata.append(shape)
            raw.append(dict(seed=r["seed"], shape=shape, prediction=estimates, truth=truth))
            if i % 40 == 0:
                print(study, i, "/", len(records), flush=True)
        if study == "c9":
            summary = bootstrap({"model": rows}, np.array(strata), 10000, [])["model"]
        else:
            from c10_score import bootstrap as c10_bootstrap

            summary = c10_bootstrap({"model": rows}, np.array(strata), 10000, [])["model"]
        save(
            target,
            dict(
                run=str(a.run.resolve()), weights=a.weights, step=step, fit=info, summary=summary, scenes=raw
            ),
        )
        print(study, summary, flush=True)


if __name__ == "__main__":
    main()
