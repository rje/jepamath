"""Fixed, candidate-independent at-rest history correction and canonical RGB masking."""

import numpy as np
import torch

from spatial_motion import SpatialCorrection


def canonical_fill(queries, ring):
    if ring.shape != (128, 128) or ring.dtype != np.bool_ or not ring.any():
        raise ValueError("Expected a nonempty 128px ring")
    first = queries.reshape(-1, 32, 128, 128, 3)[0, 0]
    return np.median(first[ring], axis=0).astype(np.uint8)


def masked_images(images, hopper, fill):
    if (
        images.dtype != np.uint8
        or images.shape[-3:] != (128, 128, 3)
        or hopper.dtype != np.bool_
        or hopper.shape != (128, 128)
        or fill.dtype != np.uint8
        or fill.shape != (3,)
    ):
        raise ValueError("Unexpected RGB, spatial mask, or fill")
    out = images.copy()
    out[..., hopper, :] = fill
    return out


def history_grids(frames):
    """Return [movie,8,16,16], channels first-reference, previous-reference per 5-frame bin."""
    if frames.dtype != np.uint8 or frames.shape[1:] != (20, 128, 128, 3):
        raise ValueError("Expected 20 canonical-masked observed RGB frames")
    frames = frames.astype(np.int16)
    before = np.concatenate((frames[:, :1], frames[:, :-1]), axis=1)
    channels = []
    for reference in (frames[:, :1], before):
        changed = (np.abs(frames - reference) > 10).any(axis=-1)
        cells = changed.reshape(len(frames), 4, 5, 16, 8, 16, 8)
        channels.append(cells.mean(axis=(2, 4, 6), dtype=np.float32))
    return torch.from_numpy(np.stack(channels, axis=2).reshape(-1, 8, 16, 16))


class HistoryCorrection(SpatialCorrection):
    def __init__(self, dim):
        super().__init__(dim, input_channels=8)

    def forward(self, grids, box_tokens):
        correction = super().forward(grids, box_tokens, pooled=False)
        active = grids.abs().amax(dim=(-3, -2, -1)) > 0
        return correction.masked_fill(~active[..., None, None], 0)


def corrected_forecast(base, moving, grids, tokens, head):
    """B layouts × N movies × P patches. Nonmoving observations can carry earlier history."""
    correction = head(grids, tokens)
    return torch.where(moving[..., None, None], base, base + correction)


def patch_weights(teachers, box):
    """Pooled scene change across canonical true teachers only. Shared by both treatments."""
    if teachers.dtype != np.uint8 or teachers.shape[1:] != (4, 128, 128, 3):
        raise ValueError("Need 4 revealed RGB frames per physical movie")
    means = teachers.astype(np.float32).mean(axis=1)
    contrast = (
        np.ptp(means, axis=0).mean(axis=-1).reshape(16, 8, 16, 8).mean(axis=(1, 3))
    )
    signal = contrast[box]
    if not len(signal) or signal.sum() <= 0:
        raise ValueError("No visible box-patch contrast for true futures")
    return torch.from_numpy(
        (0.5 / len(signal) + 0.5 * signal / signal.sum()).astype(np.float32)
    )
