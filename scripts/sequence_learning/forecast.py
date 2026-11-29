"""Shared state update across consecutive pieces of the observed RGB movie."""

import numpy as np
import torch

from mixed_motion_train import inputs
from payload_history import masked_images
from signed_visual.forecast import VisualUpdate, image_tensor


def canonical(q, hopper, ring):
    if q.dtype != np.uint8 or q.shape != (4, 56, 128, 128, 3):
        raise ValueError("Expected four two-trip movies")
    if ring.shape != hopper.shape or not ring.any() or (ring & hopper).any():
        raise ValueError("Invalid hopper reference region")
    fill = np.median(q[:, 0][:, ring], axis=1).astype(np.uint8)
    if not np.array_equal(fill, np.repeat(fill[:1], 4, axis=0)):
        raise ValueError("Different hopper fill across outcomes")
    return masked_images(q, hopper, fill[0]), fill[0]


def view(q, name):
    # Bound the observation before any operation involving the reveal.
    if q.shape != (4, 51, 128, 128, 3):
        raise ValueError("Only the observed prefix may enter forecasting")
    still = q[:1, -1:]
    if not np.array_equal(q[:, -1:], np.repeat(still, 4, axis=0)):
        raise ValueError("The static observation depends on the hidden outcome")
    if name == "late":
        return q
    if name == "pre":
        return q[:, np.arange(51) % 4]
    if name == "still":
        return np.broadcast_to(still, q.shape)
    result = q.copy()
    if name == "first_only":
        result[:, 26:] = still
    elif name == "second_only":
        result[:, :26] = still
    else:
        raise ValueError(name)
    return result


def blocks(frames):
    if frames.shape != (4, 51, 128, 128, 3):
        raise ValueError("Expected 51 observed frames")
    padded = np.concatenate([frames, np.repeat(frames[:, -1:], 9, axis=1)], axis=1)
    return padded.reshape(4, 3, 20, 128, 128, 3)


def pooled(encoded):
    return (
        encoded.float()
        .reshape(-1, 5, 4, 4, 4, 4, 384)
        .mean((3, 5))
        .reshape(-1, 80, 384)
    )


@torch.inference_mode()
def reference(q, tokens, models):
    enc, _, predictor, anchor, rest = models
    if q.shape != (4, 51, 128, 128, 3) or not np.array_equal(
        q[:, :4], np.repeat(q[:1, :4], 4, axis=0)
    ):
        raise ValueError("Different starting scenes")
    still = view(q, "still")[:1, :20]
    fixed = np.concatenate([q[:1, np.arange(20) % 4], still])
    device = next(enc.parameters()).device
    h = enc(image_tensor(fixed, device))
    pos = torch.arange(1280, device=device).expand(2, -1)
    pred = predictor(h, pos, torch.arange(1280, 2048, device=device).expand(2, -1))
    native = pred[:, torch.as_tensor(tokens, device=device) + 512].float()
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        x, g = inputs(dict(pre=native[:1], still=native[1:]), anchor, "still")
        base = rest(x.to(device), g.to(device))[0]
    finally:
        torch.set_float32_matmul_precision(previous)
    return dict(
        base=base.cpu(), tokens=torch.as_tensor(tokens), still=pooled(h[1:])[0].cpu()
    )


@torch.inference_mode()
def observations(frames, enc):
    windows = blocks(frames)
    device = next(enc.parameters()).device
    return torch.stack(
        [pooled(enc(image_tensor(windows[:, i], device))).cpu() for i in range(3)],
        dim=1,
    )


def physical_inputs(q, tokens, models):
    q = q[:, :51]
    values = reference(q, tokens, models)
    values["observed"] = observations(q, models[0])
    return values


class SequenceUpdate(VisualUpdate):
    def forward(self, base, tokens, observed, still):
        b, histories, steps, points, channels = observed.shape
        if (steps, points, channels) != (3, 80, 384):
            raise ValueError("Invalid observed grid")
        patches = base.shape[1]
        # Project each observed block and the common still once. The query
        # changes with each event, so attention stays inside the recurrence.
        streams = torch.cat((observed.flatten(1, 2), still[:, None]), dim=1)
        keys = (
            (self.key(streams) + self.position)
            .reshape(b, histories * steps + 1, points, 4, 16)
            .transpose(2, 3)
        )
        values = self.value(streams).reshape_as(keys.transpose(2, 3)).transpose(2, 3)
        event_keys = keys[:, :-1].reshape(b, histories, steps, 4, points, 16)
        event_values = values[:, :-1].reshape_as(event_keys)
        xy = torch.stack((tokens // 16, tokens % 16), -1).to(base.dtype) / 7.5 - 1
        xy = xy[:, None].expand(-1, histories, -1, -1)
        state = base[:, None].expand(-1, histories, -1, -1)
        for k, v in zip(event_keys.unbind(2), event_values.unbind(2), strict=True):
            query = self.query(torch.cat((state, xy), -1))
            query = query.reshape(b, histories, patches, 4, 16).transpose(2, 3)
            evidence = ((query @ k.transpose(-2, -1)) * 0.25).softmax(-1) @ v
            baseline = ((query @ keys[:, -1:].transpose(-2, -1)) * 0.25).softmax(
                -1
            ) @ values[:, -1:]
            diff = (
                (evidence - baseline).transpose(2, 3).reshape(b, histories, patches, 64)
            )
            state = state + self.output(diff)
        return state
