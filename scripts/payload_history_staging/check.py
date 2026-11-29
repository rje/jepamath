"""Independent pixel arithmetic, preserved frozen behavior, swap identity, and update timing."""

from pathlib import Path
import argparse
import time
import io
import tarfile

import numpy as np
import torch
from payload_history import (
    HistoryCorrection,
    corrected_forecast,
    history_grids,
    masked_images,
    canonical_fill,
)
from payload_history_train import apply_swaps, fit_loss
from phase_routing import moving


def pixel_checks():
    r = Path("/mnt/data/jepamath/payload-fit-81m")
    with tarfile.open(r / "fit.tar") as f:
        item = next(m for m in f if m.isfile())
        with np.load(io.BytesIO(f.extractfile(item).read())) as z:
            movies = z["queries"].reshape(4, 32, 128, 128, 3)
            fill, hopper = z["fill_rgb"], z["hopper"]
            assert np.array_equal(fill, canonical_fill(movies, z["ring"]))
            clean = masked_images(movies, hopper, fill)
            assert (clean[:, :, hopper] == fill).all() and np.array_equal(
                movies[:, :, ~hopper], clean[:, :, ~hopper]
            )
            frames = clean[:, 7:27]
            grid = history_grids(frames)
            assert grid.shape == (4, 8, 16, 16)
            for n in range(4):
                for b in range(4):
                    first, previous = [], []
                    for t in range(5 * b, 5 * b + 5):
                        cur = frames[n, t].astype("i2")
                        for target, ref in (
                            (first, frames[n, 0]),
                            (previous, frames[n, max(t - 1, 0)]),
                        ):
                            mask = np.max(np.abs(cur - ref.astype("i2")), axis=-1) > 10
                            target.append(mask.reshape(16, 8, 16, 8).sum((1, 3)))
                    for k, acc in enumerate((first, previous)):
                        np.testing.assert_array_equal(
                            (np.sum(acc, axis=0) / (5 * 64)).astype("f4"),
                            grid[n, 2 * b + k].numpy(),
                        )
            assert not moving(frames, hopper).any()
            assert grid.ne(0).flatten(1).any(1).all()
            for subset in (
                np.repeat(frames[:, -1:], 20, axis=1),
                clean[:, np.arange(20) % 4],
            ):
                assert history_grids(subset).count_nonzero() == 0
            altered = movies.copy()
            altered[:, :, hopper] = 255 - movies[:, :, hopper]
            assert torch.equal(
                grid, history_grids(masked_images(altered, hopper, fill)[:, 7:27])
            )
    model = HistoryCorrection(16)
    with torch.no_grad():
        model.output.bias.fill_(1)
    base = torch.randn(1, 4, 3, 16)
    flag = torch.tensor([[False, True, False, True]])
    g = grid[None].clone()
    g[:, 0] = 0
    result = corrected_forecast(base, flag, g, torch.tensor([[3, 4, 7]]), model)
    assert torch.equal(base[:, [0, 1, 3]], result[:, [0, 1, 3]]) and torch.allclose(
        base[:, 2] + 1, result[:, 2]
    )
    y = torch.arange(8).reshape(2, 2, 2, 1, 1)
    swaps = torch.tensor([[False, True], [True, False]])
    assert apply_swaps(y, swaps).flatten().tolist() == [0, 1, 3, 2, 5, 4, 6, 7]
    print(
        "RGB mask, four chronological bins, natural late signal, zero pre and still, branch preservation, fixed path swaps passed.",
        flush=True,
    )


def timing():
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    layouts, patches, dim = 16, 40, 384

    def table(n):
        data = dict(
            base=torch.randn(layouts, n, patches, dim, device="cuda"),
            target=torch.randn(layouts, n, patches, dim, device="cuda"),
            grids=torch.rand(layouts, n, 8, 16, 16, device="cuda"),
            moving=torch.zeros(layouts, n, device="cuda", dtype=torch.bool),
            tokens=torch.randint(256, (layouts, patches), device="cuda"),
            weights=torch.full((layouts, patches), 1 / patches, device="cuda"),
        )
        return data

    sets = [table(n) for n in (4, 3, 3)]
    sets[0]["path_weights"] = sets[0]["weights"][:, None].expand(-1, 2, -1)
    h = HistoryCorrection(dim).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(h.parameters(), lr=0.0003, weight_decay=0.01, fused=True)
    for arm in ("true", "swapped"):
        for k in range(120):
            if k == 20:
                torch.cuda.synchronize()
                tic = time.monotonic()
            p = torch.randint(layouts, (8,), device="cuda")
            r = torch.randint(layouts, (4,), device="cuda")
            sw = torch.rand(8, 2, device="cuda") > 0.5
            opt.zero_grad(set_to_none=True)
            loss = fit_loss(h, sets, p, r, sw, arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(h.parameters(), 1)
            opt.step()
        torch.cuda.synchronize()
        sec = (time.monotonic() - tic) / 100
        print(
            arm,
            torch.cuda.get_device_name(),
            round(sec, 6),
            "s/update",
            round(sec * 100000 / 60, 2),
            "synthetic-minutes/100k",
            bool(loss.isfinite()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", action="store_true")
    a = p.parse_args()
    pixel_checks()
    if a.benchmark:
        timing()
