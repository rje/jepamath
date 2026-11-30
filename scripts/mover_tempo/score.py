"""Independent normal- and short-span evaluation of the archived moving-piece heads."""

import argparse
from pathlib import Path
import numpy as np
import torch
from inventory_static.model import read, sha
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from jepatrain.model import Encoder
from mover_identity.train import Mover, ARMS, evaluate


def run(data, out, device, *, arms=ARMS, lock_path=None):
    lock = read(lock_path or Path(__file__).with_name("lock.json"))
    assert sha(data / "test.json") == lock["test.json"]
    rows = read(data / "test.json")
    assert len({r[0] for r in rows}) == len(rows) == 128
    assert all(sha(data / n) == h for n, h, _ in rows)
    out.mkdir(exist_ok=True, parents=True)
    for s in (0, 1):
        fgenc = patch_encoder(data, s, lock, device)
        fghead = Detector().to(device).eval()
        name = f"plain{s}-wide.pt"
        assert sha(data / name) == lock[name]
        fghead.load_state_dict(
            torch.load(data / name, map_location=device, weights_only=True)["detector"]
        )
        for i, arm in enumerate(arms):
            enc = fgenc
            if arm == "random":
                torch.manual_seed(196811 + s)
                enc = Encoder(dim=384, depth=0, heads=6).to(device).eval()
            name = f"plain{s}-{arm}.pt"
            assert sha(data / name) == lock[name]
            head = Mover().to(device).eval()
            head.load_state_dict(
                torch.load(data / name, map_location=device, weights_only=True)
            )
            vals = []
            for n, _, neighbor in rows:
                with np.load(data / n) as z:
                    d = {
                        k: z[k]
                        for k in ("frames", "reference", "box", "hopper", "ring")
                    }
                    full = evaluate(
                        d,
                        neighbor,
                        enc,
                        head,
                        fgenc,
                        fghead,
                        arm == "static",
                        short_difference=True,
                    )
                    d["frames"][:, 5:8] = z["slow"]
                    short = evaluate(
                        d,
                        neighbor,
                        enc,
                        head,
                        fgenc,
                        fghead,
                        arm == "static",
                        short_difference=True,
                    )
                    assert np.array_equal(full[:, 1:4], short[:, 1:4])
                    vals.append([full, short])
                if len(vals) % 16 == 0:
                    print(
                        "tempo_step", (len(arms) * s + i) * 128 + len(vals), flush=True
                    )
            np.savez_compressed(
                out / f"plain{s}-{arm}.npz",
                scores=vals,
                ids=[int(Path(n).stem) for n, _, _ in rows],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
