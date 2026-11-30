"""Native-resolution foreground and local instance membership from a single picture."""

import torch
from torch import nn
from torch.nn import functional as F

OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))


class PixelGroupNorm(nn.GroupNorm):
    def forward(self, x):
        b, channels, h, w = x.shape
        group_width = channels // self.num_groups
        grouped = x.permute(0, 2, 3, 1).reshape(b, h, w, self.num_groups, group_width)
        normalized = F.layer_norm(grouped, (group_width,), eps=self.eps)
        y = normalized.reshape(b, h, w, channels)
        return (y * self.weight + self.bias).permute(0, 3, 1, 2)


def block(inputs, outputs, norm):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        norm(4, outputs),
        nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        norm(4, outputs),
        nn.SiLU(),
    )


class DenseMotion(nn.Module):
    def __init__(self, *, local=False):
        super().__init__()
        norm = PixelGroupNorm if local else nn.GroupNorm
        self.fine = block(3, 12, norm)
        self.mid = block(12, 20, norm)
        self.deep = block(20, 32, norm)
        self.decode = block(52, 20, norm)
        self.finish = block(32, 12, norm)
        self.output = nn.Conv2d(12, 5, 1)

    def forward(self, im):
        fine = self.fine(im.permute(0, 3, 1, 2).float() / 127.5 - 1)
        mid = self.mid(F.avg_pool2d(fine, 2))
        deep = self.deep(F.avg_pool2d(mid, 2))
        up = self.decode(
            torch.cat((mid, F.interpolate(deep, scale_factor=2, mode="nearest")), 1)
        )
        return self.output(
            self.finish(
                torch.cat((fine, F.interpolate(up, scale_factor=2, mode="nearest")), 1)
            )
        )


class FixedNorm(nn.Module):
    def __init__(self, original, mean, var):
        super().__init__()
        n = original.num_channels // original.num_groups
        inv = (var + original.eps).rsqrt().repeat_interleave(n)
        mu = mean.repeat_interleave(n)
        mul = original.weight.detach() * inv
        self.register_buffer("scale", mul[None, :, None, None])
        self.register_buffer(
            "offset", (original.bias.detach() - mul * mu)[None, :, None, None]
        )

    def forward(self, x):
        return x * self.scale + self.offset


def apply_moments(net, moments):
    for name, (mean, var) in moments.items():
        parent, attr = name.rsplit(".", 1)
        block = net.get_submodule(parent)
        orig = getattr(block, attr)
        assert isinstance(orig, nn.GroupNorm)
        setattr(block, attr, FixedNorm(orig, mean, var))
    return net


def slices(dy, dx):
    return (slice(0, -dy or None), slice(max(-dx, 0), -max(dx, 0) or None)), (
        slice(dy, None),
        slice(max(dx, 0), -max(-dx, 0) or None),
    )


def loss(logits, lab, keep):
    fg = lab > 0
    logit = logits[:, 0].float()
    prob = logit.sigmoid() * keep
    bce = (
        F.binary_cross_entropy_with_logits(logit, fg.float(), reduction="none") * keep
    ).sum() / keep.sum()
    dice = 1 - (2 * (prob * fg).sum() + 1) / (prob.sum() + fg.sum() + 1)
    # Average the three pair types separately so inter-object boundaries stay visible in the loss.
    numer = logit.new_zeros(3)
    denom = logit.new_zeros(3)
    for i, (dy, dx) in enumerate(OFFSETS, 1):
        aa, bb = slices(dy, dx)
        a, b = lab[(slice(None), *aa)], lab[(slice(None), *bb)]
        p = logits[(slice(None), i, *aa)].float()
        same = (a == b) & (a != 0)
        diff = (a != b) & (a != 0) & (b != 0)
        rim = (a != 0) ^ (b != 0)
        ce = F.binary_cross_entropy_with_logits(p, same.float(), reduction="none")
        masks = torch.stack((same, diff, rim), 0)
        numer = numer + (masks * ce).sum((1, 2, 3))
        denom = denom + masks.sum((1, 2, 3))
    return (
        bce + dice + (numer / denom.clamp_min(1)).sum() / (denom > 0).sum().clamp_min(1)
    )
