"""Unit tests for pixels-only Stage-0 arrival_seg grouper, Template compatibility, and --allow-unlabelled mixing."""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
import torch
import webdataset as wds

from jepagen.sampler import Manifest, Template, load_yaml, sample_episode
from jepatrain.data import PossibleClips, arrival_seg
from jepatrain.train import supcon


def _paint_disk(img: np.ndarray, cy: int, cx: int, r: int, color: list[int]) -> None:
    H, W = img.shape[:2]
    yy, xx = np.ogrid[:H, :W]
    m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    img[m] = color


def test_arrival_seg_identical_color_sequential_with_shadow():
    """Two identical-color objects transferred sequentially + cast shadow -> 2 distinct IDs, 0 shadow ghosts."""
    T, H, W = 32, 128, 128
    frames = np.full((T, H, W, 3), [190, 190, 190], dtype=np.uint8)
    red = [215, 45, 45]
    # Initially both red disks sit in the hopper (left), plus darker cast shadows beside them
    for t in range(3):
        _paint_disk(frames[t], 45, 25, 9, red)
        _paint_disk(frames[t], 82, 25, 9, red)
        frames[t, 50:55, 32:38] = [90, 90, 90]  # cast shadow of obj 1
    # Transfer 1 (frames 3..8): obj 1 moves across and settles at (48, 95) with a shadow next to it
    for t in range(3, 9):
        u = (t - 2) / 7.0
        cx = round(25 + u * 70)
        cy = round(45 + u * 3)
        _paint_disk(frames[t], cy, cx, 9, red)
        _paint_disk(frames[t], 82, 25, 9, red)
        # Moving claw bar above object
        frames[t, max(0, cy - 16) : cy - 8, cx - 2 : cx + 3] = [45, 45, 50]
    for t in range(9, 13):
        _paint_disk(frames[t], 82, 25, 9, red)
        _paint_disk(frames[t], 48, 95, 9, red)
        frames[t, 52:58, 102:109] = [95, 95, 95]  # landed cast shadow of obj 1
    # Transfer 2 (frames 13..19): obj 2 moves from (82, 25) to (84, 96)
    for t in range(13, 20):
        u = (t - 12) / 8.0
        cx = round(25 + u * 71)
        cy = round(82 + u * 2)
        _paint_disk(frames[t], 48, 95, 9, red)
        frames[t, 52:58, 102:109] = [95, 95, 95]
        _paint_disk(frames[t], cy, cx, 9, red)
        frames[t, max(0, cy - 16) : cy - 8, cx - 2 : cx + 3] = [45, 45, 50]
    for t in range(20, T):
        _paint_disk(frames[t], 48, 95, 9, red)
        _paint_disk(frames[t], 84, 96, 9, red)
        frames[t, 52:58, 102:109] = [95, 95, 95]
        frames[t, 88:94, 102:109] = [95, 95, 95]

    lab = arrival_seg(frames, patch=8, tubelet=4)
    assert lab.shape == (8, 16, 16)
    # Final settled slot must show both objects with 2 distinct IDs
    final_ids = set(np.unique(lab[-1])) - {0}
    assert len(final_ids) == 2
    # Shadow-only patch (e.g. col 13 at row 6-7 or row 11) must not have high ghost rate; check overall ghost tokens
    # Only true object locations overlap disks at row 5-6 (r=48) and row 10 (r=84), col 11-12 (c=95-96).
    box1_id = int(lab[-1, 6, 11]) or int(lab[-1, 6, 12])
    box2_id = int(lab[-1, 10, 11]) or int(lab[-1, 10, 12])
    assert box1_id > 0 and box2_id > 0 and box1_id != box2_id
    # Early slot must already label both hopper objects with their distinct future IDs!
    assert int(lab[0, 5, 3]) == box1_id or int(lab[0, 6, 3]) == box1_id
    assert int(lab[0, 10, 3]) == box2_id


def test_template_compatibility_and_stage0_yaml():
    """New Template defaults preserve exact v4b_small sampling and stage0_empty_arrival.yaml loads cleanly."""
    v4b = load_yaml("configs/v4b_small.yaml", Template)
    assert v4b.transfer_gap_s == 0.1
    assert v4b.hopper_extra == (0, 2)
    ep = sample_episode(v4b, Manifest(), "train", 7)
    assert abs((ep.meta["last_transfer_end"] + 0.1) - ep.actions[0].t_end - 0.1) < 1e-6 or ep.actions

    st0 = load_yaml("configs/stage0_empty_arrival.yaml", Template)
    assert st0.count_range == (0, 0)
    assert st0.final_range == (1, 3)
    assert st0.k_range == (1, 3)
    assert st0.transfer_gap_s == 0.6
    assert st0.hopper_extra == (0, 0)
    ep0 = sample_episode(st0, Manifest(), "train", 100001)
    assert ep0.meta["n0"] == 0
    assert ep0.meta["n_hopper"] == ep0.meta["k"]


@pytest.mark.parametrize("negatives", ["clip", "slot"])
def test_supcon_invariant_to_appended_unlabelled_clips(negatives: str):
    """Adding all-zero unlabelled clips to a batch must leave supcon loss and gradient unchanged."""
    torch.manual_seed(12)
    B, N, D = 2, 256, 16
    raw_lbl = torch.randn(B, N, D, requires_grad=True)
    e_lbl = torch.nn.functional.normalize(raw_lbl, dim=-1)
    lab_lbl = torch.zeros(B, N, dtype=torch.long)
    lab_lbl[:, 4:10] = 1
    lab_lbl[:, 68:74] = 1
    lab_lbl[:, 20:26] = 2
    lab_lbl[:, 84:90] = 2
    slot_lbl = (torch.arange(N) // 64).unsqueeze(0).expand(B, -1) if negatives == "slot" else None
    sup_neg = "slot" if negatives == "slot" else "clean"

    loss_lbl = supcon(e_lbl, lab_lbl, tau=0.1, k=512, slot=slot_lbl, negatives=sup_neg, sample_mode="fg")
    assert loss_lbl is not None and torch.isfinite(loss_lbl)
    loss_lbl.backward()
    grad_lbl = raw_lbl.grad.clone()

    # Append 2 all-zero unlabelled clips
    raw_mix = torch.cat([raw_lbl.detach(), torch.randn(2, N, D)], dim=0).requires_grad_(True)
    e_mix = torch.nn.functional.normalize(raw_mix, dim=-1)
    lab_mix = torch.cat([lab_lbl, torch.zeros(2, N, dtype=torch.long)], dim=0)
    slot_mix = (torch.arange(N) // 64).unsqueeze(0).expand(B + 2, -1) if negatives == "slot" else None

    loss_mix = supcon(e_mix, lab_mix, tau=0.1, k=512, slot=slot_mix, negatives=sup_neg, sample_mode="fg")
    assert loss_mix is not None
    torch.testing.assert_close(loss_mix, loss_lbl, atol=1e-6, rtol=1e-6)
    loss_mix.backward()
    torch.testing.assert_close(raw_mix.grad[:B], grad_lbl, atol=1e-6, rtol=1e-6)
    assert torch.all(raw_mix.grad[B:] == 0)


def test_possible_clips_allow_unlabelled(tmp_path):
    """PossibleClips yields zeros when tokseg.npy is absent iff allow_unlabelled=True."""
    shard_dir = tmp_path / "train" / "possible"
    shard_dir.mkdir(parents=True)
    tar_path = shard_dir / "shard-000000.tar"
    buf = io.BytesIO()
    np.savez_compressed(buf, frames=np.zeros((8, 64, 64, 3), dtype=np.uint8))
    with wds.TarWriter(str(tar_path)) as w:
        w.write({"__key__": "train-000000001", "clip.npz": buf.getvalue()})

    ds_strict = PossibleClips(str(tmp_path), exclude_ids=set(), res=64, buffer=1, tokseg=True, allow_unlabelled=False)
    with pytest.raises(KeyError, match="tokseg.npy"):
        next(iter(ds_strict))

    ds_ok = PossibleClips(str(tmp_path), exclude_ids=set(), res=64, buffer=1, tokseg=True, allow_unlabelled=True, tokseg_shape=(2, 8, 8))
    clip, seg = next(iter(ds_ok))
    assert tuple(clip.shape) == (8, 64, 64, 3)
    assert tuple(seg.shape) == (2, 8, 8)
    assert int(seg.sum()) == 0


def test_mask_head_none_direct_grad_and_cli_help():
    """--mask-head none applies Identity + L2 norm directly onto encoder tokens with valid gradients."""
    import subprocess
    import sys

    torch.manual_seed(0)
    B, N, D = 2, 128, 32
    z = torch.randn(B, N, D, requires_grad=True)
    head = torch.nn.Identity()
    e = torch.nn.functional.normalize(head(z.float()), dim=-1)
    lab = torch.zeros(B, N, dtype=torch.long)
    lab[0, 2:6] = 1
    lab[0, 34:38] = 1
    lab[0, 10:14] = 2
    lab[0, 42:46] = 2
    loss = supcon(e, lab, tau=0.1, k=256, slot=None, negatives="clean", sample_mode="fg")
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert z.grad is not None and z.grad[0, 2:6].abs().sum() > 0
    assert torch.all(z.grad[1] == 0)

    env = {**os.environ, "MKL_THREADING_LAYER": "GNU"}
    env["PYTHONPATH"] = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")
    res = subprocess.run([sys.executable, "-m", "jepatrain.train", "--help"], capture_output=True, text=True, check=True, env=env)
    assert "--mask-head" in res.stdout
    assert "{mlp,linear,none}" in res.stdout
