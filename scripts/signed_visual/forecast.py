"""Predict the change from a static box forecast using frozen context-encoder tokens."""

from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_future_train import ContextResidual
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD
from jepatrain.model import sincos_3d
from jepatrain.reeval import load_run
from mixed_motion_train import MotionForecast, inputs
from parent_crosscheck import sha
from payload_history import masked_images
from phase_routing import restore


class VisualUpdate(nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.query = nn.Linear(dim + 2, 64)
        self.key = nn.Linear(dim, 64)
        self.value = nn.Linear(dim, 64)
        self.output = nn.Linear(64, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.register_buffer("position", sincos_3d(5, 4, 4, 64), persistent=False)

    def forward(self, base, tokens, observed, still):
        # B layout contexts share a base and a repeated movie. N observed movies per layout.
        b, n = observed.shape[:2]
        p = base.shape[1]
        xy = torch.stack((tokens // 16, tokens % 16), -1).to(base.dtype) / 7.5 - 1
        q = self.query(torch.cat((base, xy), -1)).view(b, 1, p, 4, 16).transpose(2, 3)
        all_views = torch.cat((observed, still[:, None]), dim=1)
        keys = (
            (self.key(all_views) + self.position)
            .view(b, n + 1, 80, 4, 16)
            .transpose(2, 3)
        )
        values = self.value(all_views).view(b, n + 1, 80, 4, 16).transpose(2, 3)
        # Same operation for every history, including the reference; no learned change on repeats.
        attn = (q @ keys.transpose(-2, -1)) * 0.25
        pooled = (attn.softmax(-1) @ values).transpose(2, 3).reshape(b, n + 1, p, 64)
        return base[:, None] + self.output(pooled[:, :n] - pooled[:, n:])


def network_files(data, refs, manifest, parent):
    ref = refs / parent
    for key, expected in manifest["parents"][parent].items():
        if sha(ref / key) != expected:
            raise ValueError("Incorrect 100k parent identity")
    enc, tgt, pred, step = load_run(str(ref), "weights_100000.pt", device="cuda")
    if step != 100000:
        raise ValueError("Incorrect backbone milestone")
    anchor = restore(
        ContextResidual(384), data / f"{parent}-anchor.pt", manifest["anchors"][parent]
    )
    rest = restore(
        MotionForecast(384, anchor),
        data / f"{parent}-rest.pt",
        manifest["rest"][parent],
    )
    return tuple(m.eval() for m in (enc, tgt, pred, anchor, rest))


def image_tensor(x, device):
    v = torch.as_tensor(x, device=device).permute(0, 4, 1, 2, 3).float() / 255
    return (v - v.new_tensor(IMAGENET_MEAN)[None, :, None, None, None]) / v.new_tensor(
        IMAGENET_STD
    )[None, :, None, None, None]


def canonical(q, hopper, ring):
    if (
        q.shape != (4, 32, 128, 128, 3)
        or ring.shape != (128, 128)
        or (ring & hopper).any()
        or not ring.any()
    ):
        raise ValueError("Expected the matched signed camera arrangement")
    fill = np.median(q[:, 0][:, ring], axis=1).astype(np.uint8)
    if (fill != fill[0]).any():
        raise ValueError("Outcome-specific hopper fill")
    return masked_images(q, hopper, fill[0]), fill[0]


@torch.inference_mode()
def context(pre, observed, tokens, models):
    """The forecast input has zero access to teacher images and candidate endings."""
    enc, _, pred, anchor, rest = models
    device = next(enc.parameters()).device
    if (
        pre.shape != (1, 20, 128, 128, 3)
        or observed.shape != (4, 20, 128, 128, 3)
        or (observed[:, -1] != observed[0, -1]).any()
    ):
        raise ValueError("Different initial or final visible contexts")
    still = np.repeat(observed[:1, -1:], 20, axis=1)
    h = enc(image_tensor(np.concatenate((pre, still, observed)), device))
    if h.shape != (6, 1280, 384):
        raise ValueError("Unexpected context encoder dimensions")
    pos = torch.arange(1280, device=device).expand(2, -1)
    target = torch.as_tensor(tokens, device=device) + 7 * 256
    # Existing 73M head takes native predictions with all three future token slots present.
    forecast = pred(h[:2], pos, torch.arange(1280, 2048, device=device).expand(2, -1))
    native = forecast[:, target - 1280].float()
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        x, g = inputs(dict(pre=native[:1], still=native[1:]), anchor, "still")
        base = rest(x.to(device), g.to(device))[0]
    finally:
        torch.set_float32_matmul_precision(previous)
    grid = h[1:].float().reshape(5, 5, 4, 4, 4, 4, 384).mean((3, 5)).reshape(5, 80, 384)
    return dict(
        base=base.cpu(),
        tokens=torch.as_tensor(tokens),
        observed=grid[1:].cpu(),
        still=grid[0].cpu(),
    )


@torch.inference_mode()
def endings(frames, tokens, models):
    tgt = models[1]
    device = next(tgt.parameters()).device
    padded = np.zeros((len(frames), 32, 128, 128, 3), dtype=np.uint8)
    padded[:, -4:] = frames
    ids = torch.as_tensor(tokens + 7 * 256, device=device).expand(len(frames), -1)
    return F.layer_norm(tgt(image_tensor(padded, device), ids).float(), (384,)).cpu()


def physical_inputs(q, tokens, models):
    if (q[:, :4] != q[:1, :4]).any() or (q[:, 24:27] != q[:1, 24:27]).any():
        raise ValueError("Signed matched contexts differ")
    return context(q[:1, np.arange(20) % 4], q[:, 7:27], tokens, models)
