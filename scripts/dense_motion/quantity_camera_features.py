"""Extract fixed spatial descriptors for the cross-camera transfer experiment."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from dense_motion.quantity_sink_pretrained import build


@torch.inference_mode()
def extract(model, batches, projection):
    for images in batches:
        inputs = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255
        inputs = F.interpolate(inputs, (256, 256), mode="bilinear", antialias=True, align_corners=False)
        mean = inputs.new_tensor([.485, .456, .406])[None, :, None, None]
        std = inputs.new_tensor([.229, .224, .225])[None, :, None, None]
        clips = ((inputs - mean) / std).unsqueeze(2).expand(-1, -1, 4, -1, -1)
        with torch.autocast("cuda", dtype=torch.float16):
            tokens = model(clips)
        assert tokens.shape == (len(images), 512, 1024)
        spatial = tokens.float().reshape(len(images), 2, 256, 1024).mean(1)
        values = F.normalize((spatial - spatial.mean(1, keepdim=True)) @ projection, dim=-1)
        assert torch.isfinite(values).all()
        yield values.half().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("code", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    images = np.load(args.data / "tiles.npz")["tiles"]
    rng = np.random.default_rng(1994)
    projection = torch.from_numpy(rng.standard_normal((1024, 128)).astype(np.float32)).cuda()
    args.out.mkdir(parents=True, exist_ok=True)
    step = 0
    for name, seed, weights in [("pretrained", 0, args.data / "context-half.pt"),
                                ("random0", 0, None), ("random1", 1, None)]:
        model = build(seed, weights).cuda()
        batches = (images[j:j + 4] for j in range(0, len(images), 4))
        features = []
        for block in extract(model, batches, projection):
            features.append(block)
            step += 1
            if step % 16 == 0:
                print("operator_step", step, flush=True)
        np.save(args.out / (name + ".npy"), np.concatenate(features))
        del model
    print("operator_step", step, flush=True)


if __name__ == "__main__":
    main()
