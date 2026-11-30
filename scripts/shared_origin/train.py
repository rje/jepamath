"""Learn individual branch correspondence or compatibility between two futures of one tray."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from cylinder_spacing.score import patch_encoder
from instance_discovery.detect import Detector
from inventory_static.model import read, sha
from resize_lesson.fit import schedule
from set_comparison.train import Comparator, objects, embed
from shared_origin.audit import grouping


def cache(data, rows, enc, det, *, ordered_origins=False):
    seq = []
    origins = []
    for n in rows:
        rng = np.random.default_rng([int(Path(n).stem), 239839])
        with np.load(data / n) as z:
            f = z["frames"]
            if not ordered_origins:
                f = f[rng.permutation(8)]
            g = grouping(f[:, 0])
            nstock = 16 if ordered_origins else 8
            assert f.shape[:2] == (nstock, 3)
            assert sorted(np.bincount(g)) == [4] * (nstock // 4)
            origins.append(g)
            seq.extend(objects(f[:, 1:].reshape(-1, 128, 128, 3), z, enc, det))
    cnt = torch.tensor([len(q) for q in seq], device=seq[0].device)
    x = pad_sequence(seq, batch_first=True)
    v = torch.arange(x.shape[1], device=x.device) < cnt[:, None]
    return (
        x.reshape(len(rows), nstock, 2, *x.shape[-2:]),
        v.reshape(len(rows), nstock, 2, v.shape[-1]),
        torch.as_tensor(np.array(origins), device=x.device),
    )


def loss(views, compatible):
    start, end = views[:, :, 0], views[:, :, 1]
    logits = (start @ end.transpose(1, 2)) / 0.07

    def side(m):
        logp = F.log_softmax(m, -1)
        exact = -logp.diagonal(dim1=1, dim2=2).mean(1)
        any_end = -logp.mean((1, 2))
        return torch.where(compatible, any_end, exact).mean()

    return (side(logits) + side(logits.transpose(1, 2))) / 2


@torch.no_grad()
def fit_choices(h, x, v, origin):
    em = embed(h, (x, v))
    sim = em[:, :, 0] @ em[:, :, 1].transpose(1, 2)
    margin = sim.diagonal(dim1=1, dim2=2)[:, :, None] - sim
    within = origin[:, :, None] == origin[:, None, :]
    diag = torch.eye(origin.size(1), device=x.device, dtype=torch.bool)
    scores = (margin > 0).float() + 0.5 * (margin == 0).float()
    return [float(scores[within & ~diag].mean()), float(scores[~within].mean())]


def fit_head(seed, x, v, lays, stocks, compatible, offset, progress="origin_step"):
    torch.manual_seed(218939 + seed)
    h = Comparator("sum").to(x.device)
    opt = torch.optim.AdamW(h.parameters(), lr=0.00005, weight_decay=0.01)
    for step, (l, s, ok) in enumerate(zip(lays, stocks, compatible, strict=True), 1):
        z = h(x[l[:, None], s], v[l[:, None], s])
        value = loss(z, ok)
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
        if step % 1000 == 0:
            print(progress, offset + step, float(value.detach()), flush=True)
    return h


def run(data, out, device):
    lock = read(Path(__file__).with_name("lock.json"))
    assert all(sha(data / n) == h for n, h in lock.items())
    rows = read(data / "rows.json")
    assert len(set(rows)) == len(rows) == 256
    out.mkdir(exist_ok=True, parents=True)
    for seed in (0, 1):
        enc = patch_encoder(data, seed, lock, device)
        det = Detector().to(device).eval()
        det.load_state_dict(
            torch.load(
                data / f"plain{seed}-wide.pt", map_location=device, weights_only=True
            )["detector"]
        )
        x, v, g = cache(data, rows, enc, det)
        lays, stocks = schedule(10000, 128643 + seed, device)
        compatible = g[lays, stocks[:, :, 0]] == g[lays, stocks[:, :, 1]]
        report = dict(
            sampled_same_origin=float(compatible.float().mean()),
            ids=[Path(n).stem for n in rows],
        )
        for idx, arm in enumerate(("branch", "shared")):
            h = fit_head(
                seed,
                x,
                v,
                lays,
                stocks,
                compatible if idx else torch.zeros_like(compatible),
                (seed * 2 + idx) * 10000,
            )
            report[arm] = fit_choices(h, x, v, g)
            torch.save(h.state_dict(), out / f"plain{seed}-{arm}.pt")
        np.savez_compressed(out / f"fit-{seed}.npz", **report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", default="cuda")
    run(**vars(p.parse_args()))
