"""Extract observed history features independently of candidate images and labels."""

import argparse
from pathlib import Path
import numpy as np
import torch
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD
from jepatrain.model import Encoder
from parent_crosscheck import sha
from postlanding_score import read
from paired_future_train import atomic_json


def encoder(parent, index, ref, m):
    args = read(ref / "args.json")
    if (args["res"], args["patch"], args["dim"], args["depth"]) != (128, 8, 384, 8):
        raise ValueError("Unexpected parent architecture")
    for file, expected in m["parents"][f"plain{index}"].items():
        if sha(ref / file) != expected:
            raise ValueError("Changed parent input")
    torch.manual_seed(98001 + index)
    enc = Encoder(img=128, patch=8, dim=384, depth=8, heads=6)
    if parent.startswith("plain"):
        weights = torch.load(
            ref / "weights_100000.pt", weights_only=True, map_location="cpu"
        )
        if weights["step"] != 100000:
            raise ValueError("Different training milestone")
        enc.load_state_dict(weights["enc"], strict=True)
    return enc.cuda().eval()


@torch.inference_mode()
def feature(enc, obs):
    if (
        obs.shape != (4, 20, 128, 128, 3)
        or obs.dtype != np.uint8
        or (obs[:, -1] != obs[0, -1]).any()
    ):
        raise ValueError("Unexpected observation or distinct final picture")
    static = np.repeat(obs[:1, -1:], 20, axis=1)
    x = (
        torch.from_numpy(np.concatenate((obs, static)))
        .cuda()
        .permute(0, 4, 1, 2, 3)
        .float()
        / 255.0
    )
    x = (x - x.new_tensor(IMAGENET_MEAN)[None, :, None, None, None]) / x.new_tensor(
        IMAGENET_STD
    )[None, :, None, None, None]
    token = enc(x).float().view(5, 5, 2, 8, 2, 8, 384)
    pooled = token.mean((3, 5))
    return (pooled[:4] - pooled[4:]).reshape(4, -1).cpu().numpy()


def run(data, refs, out):
    m = read(data / "manifest.json")
    here = Path(__file__).resolve().parents[2]
    if (
        sha(data / "manifest.json")
        != read(Path(__file__).with_name("input-identity.json"))["manifest"]
        or sha(here / "docs/2026-11-29-payload-representation.md")
        != m["protocol_sha256"]
        or sha(data / "observations.tar") != m["archive_sha256"]
    ):
        raise ValueError("Wrong experiment bundle or protocol")
    out.mkdir(parents=True, exist_ok=True)
    progress = 0
    files = {}
    for name in ("plain0", "plain1", "random0", "random1"):
        idx = int(name[-1])
        enc = encoder(name, idx, refs / f"plain{idx}", m)
        for panel, rows in m["panels"].items():
            vectors = []
            for r in rows:
                with np.load(data / f'{r["seed"]}.npz') as z:
                    if z.files != ["observations"]:
                        raise ValueError("Unexpected model input")
                    vectors.append(feature(enc, z["observations"]))
                progress += 1
                if progress % 32 == 0:
                    print("scenes_done", progress, flush=True)
            f = out / f"{name}-{panel}.npz"
            np.savez_compressed(
                f, features=np.stack(vectors), seeds=[r["seed"] for r in rows]
            )
            files[f.name] = sha(f)
        del enc
    atomic_json(
        out / "features.json", dict(files=files, manifest=sha(data / "manifest.json"))
    )
    print("features complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "refs", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    run(a.data, a.refs, a.out)
