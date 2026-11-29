"""Fit the two visual orderings, then bind arbitrary sign IDs using demonstrations."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib, json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from jepatrain.model import Encoder
from scenes import START, CORRECT, PANELS, scene, specs

ROOT = Path(__file__).parent
SHOTS = (1, 4, 16, 32)


def encoded(enc, arr, device):
    x = torch.from_numpy(arr).to(device).permute(0, 4, 1, 2, 3).float() / 255
    x = (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None, None]
    y = enc(x).reshape(len(x), -1, 2, 8, 2, 8, 384).mean((1, 3, 5))
    return y.reshape(len(x), -1).cpu()


@torch.no_grad()
def features(enc, pi, device):
    stacks = {}
    digest = hashlib.sha256()
    for j, (split, index, seed, style, k) in enumerate(specs()):
        cards, masks, movies = scene(seed, style, k, index, split != "demo")
        block = stacks.setdefault(split, {"cards": [], "movies": []})
        block["cards"].append(
            encoded(enc, np.repeat(cards[:, None], 4, axis=1), device)
        )
        if movies is not None:
            if split == "fit":
                digest.update(movies.tobytes())
            block["movies"].append(
                encoded(enc, movies.reshape(8, 12, 128, 128, 3), device).reshape(
                    2, 4, -1
                )
            )
        digest.update(cards.tobytes())
        if (j + 1) % 32 == 0:
            print("scenes_done", pi * 832 + j + 1, flush=True)
    identity = json.loads((ROOT / "identity.json").read_text())
    if digest.hexdigest() != identity["input_digest"]:
        raise ValueError("Rendered scenes changed")
    return {
        p: {k: torch.stack(v).to(device) for k, v in group.items() if v}
        for p, group in stacks.items()
    }


def relations(cards):
    a = cards[:, START, None].expand(-1, -1, 2, -1)
    b = cards[:, None, 3:].expand(-1, 4, -1, -1)
    return torch.cat((a, b, b - a), dim=-1)


class Heads(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.movie = nn.Sequential(nn.Linear(d, 96), nn.GELU(), nn.Linear(96, 32))
        self.pair = nn.Sequential(nn.Linear(3 * d, 96), nn.GELU(), nn.Linear(96, 32))

    def forward(self, movie, pair):
        a = F.normalize(self.movie(movie), dim=-1)
        b = F.normalize(self.pair(pair), dim=-1)
        return (a.unsqueeze(-2) * b).sum(-1) * 8


def batches():
    rng = np.random.default_rng(121)
    base = [
        (mode, rng.choice(256, size=32, replace=False))
        for mode in (0, 1)
        for _ in range(512)
    ]
    return base, [base[i] for i in rng.permutation(len(base))]


def teach(data, ordering, device):
    torch.manual_seed(12142)
    net = Heads(data["fit"]["cards"].shape[-1]).to(device)
    if ordering is None:
        return net.eval()
    fit = data["fit"]
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    target = torch.tensor(CORRECT, device=device).repeat(32)
    for mode, idx in ordering:
        scores = net(fit["movies"][idx, mode], fit["relations"][idx])
        loss = F.cross_entropy(scores.reshape(-1, 2), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def support():
    draws = []
    for rep in range(16):
        rng = np.random.default_rng(9331 + rep)
        # Each entry is a new demonstration layout per sign; ending directions balanced at 4,16,32.
        index = np.stack([rng.permutation(64)[:32] for _ in range(2)])
        first = rng.integers(2, size=(2, 1))
        hist = 2 * np.arange(2)[:, None] + (np.arange(32)[None] + first) % 2
        draws.append((index, hist))
    return draws


@torch.no_grad()
def assess(net, data):
    ar = torch.arange(4, device=next(net.parameters()).device)
    pairs = {
        p: F.normalize(net.pair(d["relations"]), dim=-1)
        for p, d in data.items()
        if p != "fit"
    }
    demo = pairs["demo"][:, ar, CORRECT]
    proto = []
    for idx, hist in support():
        sample = demo[idx, hist]
        proto.append(
            torch.stack([F.normalize(sample[:, :k].mean(1), dim=-1) for k in SHOTS])
        )
    proto = torch.stack(proto)
    results = {}
    for pan in PANELS:
        # axes: draw, shots, layout, trial, candidate, hypothetical sign
        scores = torch.einsum("dsgh,nqch->dsnqcg", proto, pairs[pan])
        results["sign_" + pan] = (scores[..., 1, :] - scores[..., 0, :]).cpu().numpy()
        v = data[pan]
        scores = net(v["movies"], v["relations"][:, None])
        results["visual_" + pan] = (scores[..., 1] - scores[..., 0]).cpu().numpy()
    return results


def run(data, out):
    device = "cuda"
    identity = json.loads((ROOT / "identity.json").read_text())
    for pi, parent in enumerate(("plain0", "plain1")):
        file = out / f"{parent}.npz"
        if file.exists():
            continue
        ref = data / parent / "weights_100000.pt"
        if hashlib.sha256(ref.read_bytes()).hexdigest() != identity["weights"][parent]:
            raise ValueError("Incorrect encoder")
        ck = torch.load(ref, map_location="cpu", weights_only=True)
        enc = Encoder(dim=384, depth=8, heads=6).to(device).eval()
        enc.load_state_dict(ck["enc"])
        del ck
        d = features(enc, pi, device)
        # One shared normalization fitted only on the visual training layout inventory cards.
        train = d["fit"]["cards"].flatten(0, 1)
        mean, sd = train.mean(0), train.std(0).clamp_min(0.01)
        for v in d.values():
            v["cards"] = (v["cards"] - mean) / sd
            v["relations"] = relations(v["cards"])
            if "movies" in v:
                v["movies"] = (v["movies"] - mean) / sd
        staged, mixed = batches()
        results = {}
        for name, order in [("initial", None), ("staged", staged), ("mixed", mixed)]:
            model = teach(d, order, device)
            results.update({name + "_" + k: v for k, v in assess(model, d).items()})
        if not all(np.isfinite(v).all() for v in results.values()):
            raise ValueError("Invalid score")
        tmp = file.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **results)
        tmp.replace(file)
        print("Completed", parent, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.data, args.out)
