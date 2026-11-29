"""Time the actual update function on synthetic full-size groups."""

import time
import torch
from spatial_motion import SpatialCorrection, update


def benchmark():
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    batch = 16
    n = 3
    d = 384
    width = 43
    layouts = 192
    device = "cuda"
    generator = torch.Generator().manual_seed(741911)
    data = dict(
        base=torch.randn(layouts, n, width, d, device=device),
        target=torch.randn(layouts, n, width, d, device=device),
        grids=torch.rand(layouts, n, 6, 16, 16, device=device),
        moving=torch.ones(layouts, n, dtype=torch.bool, device=device),
        tokens=torch.randint(256, (layouts, width), device=device),
        weights=torch.full((layouts, width), 1 / width, device=device),
    )
    for pooled in (False, True):
        head = SpatialCorrection(d).cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(
            head.parameters(), lr=0.0003, weight_decay=0.01, fused=True
        )
        draws = torch.randint(layouts, (180, batch), generator=generator).cuda()
        for i in range(180):
            if i == 30:
                torch.cuda.synchronize()
                start = time.monotonic()
            loss = update(head, opt, data, draws[i], i + 1, pooled)
        torch.cuda.synchronize()
        sec = (time.monotonic() - start) / 150
        print(
            "pooled",
            pooled,
            "seconds_per_update",
            sec,
            "100k_min",
            sec * 100000 / 60,
            "finite",
            loss.isfinite().item(),
            flush=True,
        )


if __name__ == "__main__":
    benchmark()
