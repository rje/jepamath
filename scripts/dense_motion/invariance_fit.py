"""Fit a quantity direction constrained by stock persistence and one reference unit."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def solve(dif, ref, prior):
    width = prior.numel()
    h_ref = ref.T @ ref / len(ref)
    h_movie = dif.T @ dif / len(dif)
    ridge = torch.trace(h_ref + h_movie) / width * 1e-6
    h_ref = h_ref + ridge * torch.eye(width, device=ref.device, dtype=ref.dtype)
    matrix = h_ref + h_movie
    rhs = h_ref @ prior
    anchor = ref.mean(0)
    unbound = torch.linalg.solve(matrix, rhs)
    normal = torch.linalg.solve(matrix, anchor)
    multiplier = (1 - anchor @ unbound) / (anchor @ normal)
    weight = unbound + multiplier * normal
    torch.testing.assert_close(
        anchor @ weight,
        torch.ones((), device=weight.device, dtype=weight.dtype),
        rtol=1e-8,
        atol=1e-8,
    )
    torch.testing.assert_close(
        matrix @ weight, rhs + multiplier * anchor, rtol=1e-7, atol=1e-10
    )
    return weight


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    book = json.loads(Path(__file__).with_name("invariance-lock.json").read_text())
    data = {}
    for name, expected in sorted(book.items()):
        p = root / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
        with np.load(p) as z:
            for k, v in z.items():
                data.setdefault(k, []).append(v)
    weights = {}
    diags = {}
    for s in (0, 1):
        device = "cuda"
        ref = torch.as_tensor(np.concatenate(data[f"ref{s}"]), device=device)
        movies = torch.as_tensor(
            np.concatenate(data[f"movies{s}"]).reshape(-1, 3, 48), device=device
        )
        pieces = data[f"prior{s}"]
        assert all(np.array_equal(pieces[0], p) for p in pieces)
        prior = torch.as_tensor(pieces[0], device=device)
        assert abs((ref @ prior).mean().item() - 1) < 1e-6
        weights[f"prior{s}"] = prior.cpu().numpy()
        for j, arm in enumerate(("move", "resize"), 1):
            dif = movies[:, j] - movies[:, 0]
            w = solve(dif, ref, prior)
            weights[f"{arm}{s}"] = w.cpu().numpy()
            diags[f"{arm}{s}"] = dict(
                reference_mean=float((ref @ w).mean()),
                before_drift=float((dif @ prior).square().mean().sqrt()),
                after_drift=float((dif @ w).square().mean().sqrt()),
                reference_change=float((ref @ (w - prior)).square().mean().sqrt()),
            )
            print("unit_step", 2 * s + j, flush=True)
    np.savez(out / "directions.npz", **weights)
    (out / "diagnostics.json").write_text(json.dumps(diags, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
