"""Compare high, low and alternating focal paint with matched motion exposures."""

import argparse
from pathlib import Path
import numpy as np
import torch
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector, detector_loss
from inventory_static.model import read, sha
from pixel_detail.train import Refiner, cache, files_for
from pixel_detail.local_contrast import ContrastRefiner, contrast_channels


def run(data, extra, paint, out, device, local_contrast=False):
    prior = read(Path("scripts/small_piece/thin-lock.json"))
    lock = read(Path("scripts/pixel_detail/lock.json"))
    paired = read(Path(__file__).with_name("paint-lock.json"))
    shared = [p for k in ("base", "broader", "wide") for p in files_for(data, k, prior)]
    low, high = (files_for(paint, k, paired) for k in ("low", "high"))
    assert (
        len(shared) == 768
        and [p.name for p in low] == [p.name for p in high]
        and len({p.name for p in shared + low}) == 1024
    )
    out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        enc = patch_encoder(data, s, prior, device)
        det = Detector().to(device).eval()
        f = extra / f"plain{s}-small.pt"
        assert sha(f) == lock[f.name]
        det.load_state_dict(
            torch.load(f, map_location=device, weights_only=True)["detector"]
        )
        logits, channels, target = cache(
            shared + low + high,
            enc,
            det,
            device,
            detail_maps=contrast_channels if local_contrast else None,
        )
        cams = torch.randint(
            3,
            (4000, 24),
            device=device,
            generator=torch.Generator(device=device).manual_seed(168911 + s),
        )
        # Repeated 24-element draws match the previous native training schedule.
        rng = torch.Generator(device=device).manual_seed(151698 + s)
        ids = torch.stack(
            [
                torch.randint(1024, (24,), device=device, generator=rng)
                for _ in range(4000)
            ]
        )
        flat = ids.cpu().numpy().ravel()
        high_visits = np.zeros(flat.shape, bool)
        for j in range(768, 1024):
            visits = np.flatnonzero(flat == j)
            high_visits[visits[(j + s) % 2 :: 2]] = True
        switch = torch.as_tensor(high_visits.reshape(4000, 24), device=device)
        for a, mode in enumerate(
            ("neutral", "luma", "rgb") if local_contrast else ("high", "low", "mixed")
        ):
            src = ids
            if mode == "high":
                src = ids + (ids >= 768).long() * 256
            elif mode == "mixed" or local_contrast:
                src = ids + switch.long() * 256
            torch.manual_seed(286442 + s)
            head = (ContrastRefiner() if local_contrast else Refiner()).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
            for step, (ix, cam) in enumerate(zip(src, cams, strict=True), 1):
                parent, maps = logits[cam, ix], channels[cam, ix]
                prediction = (
                    head(parent, maps, mode) if local_contrast else head(parent, maps)
                )
                loss = detector_loss(prediction, target[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step % 500 == 0:
                    print(
                        "paint_step",
                        (s * 3 + a) * 4000 + step,
                        float(loss.detach()),
                        flush=True,
                    )
            torch.save(
                dict(
                    seed=s,
                    mode=mode,
                    refiner=head.state_dict(),
                    lock=lock,
                    paint_lock=paired,
                ),
                out / f"plain{s}-{mode}.pt",
            )
        del logits, channels, target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "extra", "paint", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--local-contrast", action="store_true")
    run(**vars(p.parse_args()))
