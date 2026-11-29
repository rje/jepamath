"""Frozen native video prediction and historical payload probe; no head is fitted here."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from controls import bank_area, observed, rule_hits
from scenes import HERE, PANELS, sample
from torch.nn import functional as F

from jepatrain.model import Encoder, Predictor


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(ref, device):
    weights = ref / "weights_100000.pt"
    if sha(weights) != read(HERE / "locks.json")["parents"][ref.name]:
        raise ValueError("Parent changed")
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    args = read(ref / "args.json")
    assert ck["step"] == 100000 and args["loss"] == "l2"

    def encoder(key):
        m = Encoder(dim=384, depth=8, heads=6)
        m.load_state_dict(ck[key])
        return m.to(device).eval()

    enc = encoder("enc")
    tgt = encoder("tgt")
    pred = Predictor(enc, args["pred_dim"], args["pred_depth"], args["pred_dim"] // 32)
    pred.load_state_dict(ck["pred"])
    return enc, tgt, pred.to(device).eval()


def normalized(rgb, device):
    x = torch.from_numpy(rgb).to(device).permute(0, 4, 1, 2, 3).float() / 255
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None, None]


@torch.inference_mode()
def score(sampled, nets, dev, probe, targets_only=False):
    q, bank, roi, L = sampled
    enc, tgt, pred = nets
    futures = np.concatenate((q[:, 20:24], bank.reshape(8, 4, 128, 128, 3)))
    # Encode the entire four-frame future at its native absolute temporal position (slot 5).
    # The target receives no observed query prefix; every allowed attention token is in that future.
    x = normalized(futures, dev)
    z = tgt.embed(x).flatten(2).transpose(1, 2) + tgt.pos[1280:1536]
    for layer in tgt.blocks:
        z = layer(z)
    z = F.layer_norm(tgt.norm(z).float(), (384,))[:, roi]

    def margin(v):
        d = (v[:, None] - z[None, 2:]).square().mean((-2, -1)).reshape(2, 4, 2).mean(1)
        return (d[:, 0] - d[:, 1]).cpu().numpy()

    positive = margin(z[:2])
    if targets_only:
        return positive
    obs = q[:, :20]
    static = np.repeat(obs[:, -1:], 20, axis=1)
    pre = np.repeat(q[:1, :1], 20, axis=1)
    h = enc(normalized(np.concatenate([obs, static, pre]), dev))
    ids = torch.arange(1280, device=dev).expand(3, -1)
    target_ids = torch.arange(1280, 2048, device=dev).expand(3, -1)
    forecasts = pred(h[[0, 1, 4]], ids, target_ids).float()[:, :256][:, roi]
    pooled = h[:4].reshape(4, 5, 2, 8, 2, 8, 384).mean((3, 5))
    feat = (pooled[:2] - pooled[2:]).reshape(2, -1).cpu().numpy()
    return dict(
        native=margin(forecasts[:2]),
        revealed=positive,
        pre=margin(forecasts[2:].expand(2, -1, -1)),
        probe=feat @ probe[0] + probe[1],
    )


def run(refs, out):
    dev = "cuda"
    proof = read(HERE / "locks.json")
    if any(sha(HERE / f) != d for f, d in proof["files"].items()):
        raise ValueError("Changed frozen materials")
    out.mkdir(parents=True, exist_ok=True)
    for pi, p in enumerate(("plain0", "plain1")):
        f = out / (p + ".npz")
        if f.exists():
            continue
        nets = load(refs / p, dev)
        with np.load(HERE / "archived-probe.npz") as a:
            probe = (a[p], a[p + "_bias"])
        arrays = {}
        for panel, name in enumerate(PANELS):
            scores = {}
            digest = hashlib.sha256()
            cfg = proof["panels"][name]
            for i in range(256):
                s = sample("test", panel, i)
                for item in s[:3]:
                    digest.update(item.tobytes())
                row = score(s, nets, dev, probe)
                hits = rule_hits([observed(s[0], s[3])], cfg["rules"])[0]
                row["shortcuts"] = np.column_stack((hits, bank_area(*s[:3])))
                for k, v in row.items():
                    scores.setdefault(k, []).append(v)
                if (i + 1) % 32 == 0:
                    print("scenes_done", pi * 768 + panel * 256 + i + 1, flush=True)
            if digest.hexdigest() != cfg["digest"]:
                raise ValueError("Model inputs differ from qualified heldout")
            arrays.update({name + "_" + k: np.array(v) for k, v in scores.items()})
        with f.with_suffix(".part").open("wb") as fd:
            np.savez_compressed(fd, **arrays)
        f.with_suffix(".part").replace(f)
        print("saved", p, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("refs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.refs, a.out)
