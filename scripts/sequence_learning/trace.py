"""Trace frozen encoders and memory states. Only diagnostic linear readouts are fitted."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
import torch
from scipy.linalg import solve

from parent_crosscheck import sha
from payload_history import masked_images
from sequence_learning.evaluate import load_heads
from sequence_learning.forecast import blocks, canonical, observations, reference
from signed_visual.forecast import endings, network_files

BITS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
LABELS = np.column_stack((BITS, np.eye(3)[BITS.sum(1)]))
HERE = Path(__file__).parent


def read(path):
    return json.loads(path.read_text())


def pinned(path, identity):
    if sha(path) != read(HERE / identity)["manifest"]:
        raise ValueError(f"Wrong {path}")
    return read(path)


def quadrants(state, ids):
    y, x = ids // 16, ids % 16
    quadrant = (
        2 * (2 * y > y.min() + y.max()).long() + (2 * x > x.min() + x.max()).long()
    )
    if any(not (quadrant == i).any() for i in range(4)):
        raise ValueError("Empty box quadrant")
    return torch.cat([state[:, quadrant == i].mean(1) for i in range(4)], dim=-1)


@torch.inference_mode()
def trace_layout(scene, models, head, test):
    full, fill = canonical(scene["queries"], scene["hopper"], scene["ring"])
    q = full[:, :51]
    tok = np.flatnonzero(scene["box"])
    device = next(head.parameters()).device
    ref = reference(q, tok, models)
    base, ids, still = [ref[k][None].to(device) for k in ("base", "tokens", "still")]
    grids = observations(q, models[0]).to(device)
    increments = []
    hook = head.output.register_forward_hook(
        lambda _, inputs, output: increments.append(output)
    )
    prior = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        final = head(base, ids, grids[None], still)[0]
    finally:
        torch.set_float32_matmul_precision(prior)
        hook.remove()
    state = base.expand(4, -1, -1)
    features = {"initial": quadrants(state, ids[0])}
    for t, inc in enumerate(increments):
        state = state + inc[0]
        features[f"state{t+1}"] = quadrants(state, ids[0])
        features[f"change{t+1}"] = quadrants(state - base, ids[0])
        grid = grids[:, t].reshape(4, 5, 2, 2, 2, 2, 384)
        features[f"visual{t+1}"] = grid.mean((1, 3, 5)).reshape(4, -1)
    if len(increments) != 3 or not torch.equal(state, final):
        raise ValueError("Trace does not replay the original memory")
    visibility = np.empty((3, 2), bool)
    windows = blocks(q)
    for i in range(3):
        for j, bit in enumerate((2, 1)):
            visibility[i, j] = np.any(windows[:, i] != windows[np.arange(4) ^ bit, i])
    native = None
    if test:
        alts = masked_images(scene["alternatives"], scene["hopper"], fill)
        bank = endings(np.concatenate([full[:, -4:], alts]), tok, models).to(device)[4:]
        native = (
            (final[:, None] - bank[None])
            .abs()
            .mean(-1)
            .mean(-1)
            .reshape(4, 4, 4)
            .mean(-1)
            .cpu()
            .numpy()
        )
    return {k: v.cpu().numpy() for k, v in features.items()}, visibility, native


def fit_readout(values, labels):
    x = values.reshape(-1, values.shape[-1]).astype(np.float64)
    center, scale = x.mean(0), x.std(0).clip(1e-6)
    x -= center
    x /= scale
    intercept = labels.mean(0)
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += 0.1 * len(x)
    weights = solve(gram, x.T @ (labels - intercept), assume_a="pos")
    return center, scale, intercept, weights


def predict(probe, x):
    center, scale, intercept, weights = probe
    return ((x - center) / scale) @ weights + intercept


def run(data, out):
    fit = pinned(data / "fit/manifest.json", "fit-identity.json")["fit"]
    test = pinned(data / "diagnostic/manifest.json", "test-identity.json")["rows"]
    models = pinned(data / "models/models.json", "models-identity.json")
    combined = fit + test
    if (
        len(fit) != 1024
        or len(test) != 256
        or len({r["seed"] for r in combined}) != 1280
    ):
        raise ValueError("Unexpected panels")
    labels = np.tile(LABELS, (len(fit), 1))
    rng = np.random.default_rng(117118)
    shuffled = np.concatenate([LABELS[rng.permutation(4)] for _ in fit])
    for pi, parent in enumerate(("plain0", "plain1")):
        path = out / f"{parent}.npz"
        if path.exists():
            continue
        nets = network_files(data / "models", data / "reference", models, parent)
        head = load_heads(data / "models", models, parent, "cuda")["true"]
        features, visibility, native = {}, [], []
        for i, row in enumerate(combined):
            heldout = i >= len(fit)
            src = data / ("diagnostic" if heldout else "fit") / row["file"]
            if sha(src) != row["sha256"]:
                raise ValueError("Movie changed")
            with np.load(src) as z:
                xs, visible, distances = trace_layout(z, nets, head, heldout)
            for k, v in xs.items():
                features.setdefault(k, []).append(v)
            if heldout:
                visibility.append(visible)
                native.append(distances)
            if (i + 1) % 32 == 0:
                print("scenes_done", pi * 1280 + i + 1, flush=True)
        saved = dict(
            seeds=[r["seed"] for r in test],
            train_seeds=[r["seed"] for r in fit],
            visible_pixels=visibility,
            native=native,
        )
        first = {}
        for k, values in features.items():
            train = np.stack(values[: len(fit)])
            held = np.stack(values[len(fit) :])
            probe = fit_readout(train, labels)
            saved[k] = predict(probe, held)
            if k in ("state1", "change1"):
                first[k[:-1]] = probe
            if k in ("state2", "state3", "change2", "change3"):
                saved["transfer_" + k] = predict(first[k[:-1]], held)
            if k == "change3":
                saved["shuffled"] = predict(fit_readout(train, shuffled), held)
        if not all(np.isfinite(v).all() for v in saved.values()):
            raise ValueError("Nonfinite trace")
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **saved)
        tmp.replace(path)
        print("Saved", parent, sha(path), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.data, a.out)
