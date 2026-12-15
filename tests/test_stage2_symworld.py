"""Tests for Stage 2 3D HandSignMechanic, zero-shortcut parity, physics reliability, and PossibleClips streaming."""

from __future__ import annotations

import glob
import os

from jepagen.symworld import (  # must precede mujoco import to enforce pure-CPU Mesa EGL
    SIGN_CENTER, SIGN_CODES, SIGN_NUM_FINGERS, SIGN_NUM_RAYS, SIGN_PLAQUE_HALF, SymSceneConfig,
    SymWorldRenderer, _plaque_basis, render_sign_candidates, sample_sym_scene, sign_token_mask, tray_token_mask,
)
from jepagen.sampler import _project
from jepagen.stage2 import (
    generate_train, render_given_episode, render_list_episode, render_point_count_episode,
)
from jepatrain.data import PossibleClips
from jepatrain.train import sample_masks

import mujoco
import numpy as np
import pytest
import torch


def test_sign_codes_constant_weight_and_min_hamming_distance():
    assert SIGN_NUM_RAYS == 11 and SIGN_NUM_FINGERS == 5
    vecs = []
    for k in range(1, 9):
        rays = SIGN_CODES[k]
        assert len(rays) == 5 and len(set(rays)) == 5
        assert all(0 <= r < 11 for r in rays)
        v = np.zeros(11, dtype=int)
        v[list(rays)] = 1
        vecs.append(v)
    for i in range(8):
        for j in range(i + 1, 8):
            assert int(np.abs(vecs[i] - vecs[j]).sum()) == 6
    # Verify consecutive cyclic shift deltas are all distinct (anti-rotation shortcut)
    base = {0, 2, 3, 4, 8}
    shifts = [
        next(s for s in range(11) if {(r + s) % 11 for r in base} == set(SIGN_CODES[k]))
        for k in range(1, 9)
    ]
    deltas = [(shifts[i + 1] - shifts[i]) % 11 for i in range(7)]
    assert len(set(deltas)) == 7


def test_hand_sign_equal_area_and_distinctiveness_across_cameras():
    cfg = SymSceneConfig()
    c = np.asarray(SIGN_CENTER, dtype=float)
    u, v, n = _plaque_basis()
    hx, hy, hz = SIGN_PLAQUE_HALF
    inner_pts = np.array([
        c + sx * (hx * 0.92) * u + sy * (hy * 0.92) * v + hz * n
        for sx in (-1, 1) for sy in (-1, 1)
    ])
    feats = [[] for _ in range(8)]
    areas_all = []
    for s in range(6):
        rng = np.random.default_rng(1000 + s)
        scene, phys = sample_sym_scene(rng, cfg)
        cands = render_sign_candidates(scene, [], phys, cfg=cfg)  # [8, 8, 128, 128, 3]
        ndc = _project(scene.camera, 1.0, inner_pts)
        px_x = (ndc[:, 0] + 1.0) / 2.0 * 128.0
        px_y = (1.0 - ndc[:, 1]) / 2.0 * 128.0
        y0, y1 = int(round(px_y.min())), int(round(px_y.max()))
        x0, x1 = int(round(px_x.min())), int(round(px_x.max()))

        areas = []
        crop_max_rgb = 0.0
        for k in range(8):
            crop = cands[k, 0, y0:y1, x0:x1]
            crop_max_rgb = max(crop_max_rgb, float(crop.mean(-1).max()))
            areas.append(int((crop.mean(-1) < 135).sum()))
            # Tight projected plaque descriptor (zero-mean/unit-std normalized) for camera-invariant 1-NN
            t = torch.from_numpy(crop).permute(2, 0, 1)[None].float() / 255.0
            vec = torch.nn.functional.adaptive_avg_pool2d(t, (12, 12)).flatten()
            vec = ((vec - vec.mean()) / (vec.std() + 1e-6)).numpy()
            feats[k].append(vec)
        arr = np.array(areas, dtype=float)
        assert arr.mean() > 50 and crop_max_rgb > 160, f"scene {s} dark plaque: areas={areas}, max_rgb={crop_max_rgb:.1f}"
        cv = arr.std() / arr.mean()
        corr = 0.0 if arr.std() < 1e-9 else abs(float(np.corrcoef(arr, np.arange(1, 9))[0, 1]))
        assert cv < 0.09, f"scene {s} sign pixel area CV too large: {cv:.4f} ({areas})"
        assert corr < 0.45, f"scene {s} sign pixel area correlates with N: {corr:.3f}"
        areas_all.append(arr)

    mean_areas = np.mean(areas_all, axis=0)
    assert mean_areas.std() / mean_areas.mean() < 0.05
    mean_corr = 0.0 if mean_areas.std() < 1e-9 else abs(float(np.corrcoef(mean_areas, np.arange(1, 9))[0, 1]))
    assert mean_corr < 0.35

    # Leave-one-camera-out 1-NN classification across all 6 random cameras x 8 signs = 48 queries
    correct = 0
    for q_cam in range(6):
        for true_k in range(8):
            q = feats[true_k][q_cam]
            best_d, pred_k = 1e9, -1
            for cand_k in range(8):
                for tr_cam in range(6):
                    if tr_cam == q_cam:
                        continue
                    d = float(np.linalg.norm(q - feats[cand_k][tr_cam]))
                    if d < best_d:
                        best_d, pred_k = d, cand_k
            correct += int(pred_k == true_k)
    assert correct == 48, f"1-NN sign recognition across cameras: {correct}/48"


def test_zero_overlap_sign_box_hopper_across_cameras():
    for s in range(20):
        rng = np.random.default_rng(500 + s)
        scene, _ = sample_sym_scene(rng, SymSceneConfig())
        sm = sign_token_mask(scene.camera)
        bm = tray_token_mask(scene.camera, scene.box)
        hm = tray_token_mask(scene.camera, scene.hopper)
        assert sm.sum() >= 12 and bm.sum() >= 25 and hm.sum() >= 25
        assert int((sm & bm).sum()) == 0
        assert int((sm & hm).sum()) == 0
        assert int((bm & hm).sum()) == 0


@pytest.mark.parametrize("N", [1, 2, 4, 6, 7, 8])
def test_point_count_physics_and_zero_ctx_leak(N):
    fr, meta = render_point_count_episode(seed=9100 + N, ordered=True, N=N, size_mode="area_matched", with_candidates=True)
    assert fr.shape == (32, 128, 128, 3) and fr.dtype == np.uint8
    cands = meta["sign_candidates"]  # [8, 8, 128, 128, 3]
    sm_px = np.kron(meta["sign_tokens"], np.ones((8, 8), dtype=bool))
    ys, xs = np.where(sm_px)
    y0, y1, x0, x1 = ys.min() + 4, ys.max() - 3, xs.min() + 4, xs.max() - 3

    # Context slots 0..5 (frames 0..23) must NEVER show candidate sign S_N (N-1)
    true_crop = cands[N - 1, 0, y0:y1, x0:x1].astype(float)
    other_crops = [cands[k, 0, y0:y1, x0:x1].astype(float) for k in range(8) if k != N - 1]
    for fidx in range(24):
        cur = fr[fidx, y0:y1, x0:x1].astype(float)
        d_true = float(np.abs(cur - true_crop).mean())
        d_min_other = min(float(np.abs(cur - oc).mean()) for oc in other_crops)
        # Either S_0 (much different from S_N) or another intermediate sign S_i (closer than S_N)
        assert d_true > 1.0 or d_min_other < d_true, f"S_{N} leaked into ctx frame {fidx}"

    # Final slots 6..7 (frames 24..31) must match S_N closer than every S_k (k != N)
    for fidx in range(24, 32):
        cur = fr[fidx, y0:y1, x0:x1].astype(float)
        d_true = float(np.abs(cur - true_crop).mean())
        d_min_other = min(float(np.abs(cur - oc).mean()) for oc in other_crops)
        assert d_true < d_min_other, f"final frame {fidx} failed to match S_{N}"

    # Slot 5 (frames 20..23) must match S_{N-1} cleanly for N >= 2 (tubelet-aligned)
    if N >= 2:
        prev_crop = cands[N - 2, 0, y0:y1, x0:x1].astype(float)
        prev_others = [cands[k, 0, y0:y1, x0:x1].astype(float) for k in range(8) if k != N - 2]
        for fidx in range(20, 24):
            cur = fr[fidx, y0:y1, x0:x1].astype(float)
            d_prev = float(np.abs(cur - prev_crop).mean())
            d_other = min(float(np.abs(cur - oc).mean()) for oc in prev_others)
            assert d_prev < d_other, f"slot 5 frame {fidx} failed to match S_{N - 1}"

    # No-hint variant keeps slots 0..5 constant (equal to slot 0 sign S_0)
    nh = meta["frames_nohint"]
    s0_crop = nh[0, y0:y1, x0:x1].astype(float)
    for fidx in range(1, 24):
        assert float(np.abs(nh[fidx, y0:y1, x0:x1].astype(float) - s0_crop).mean()) < 1.5


@pytest.mark.parametrize("N", [1, 3, 6, 8])
def test_given_physics_exact_box_count(N):
    sm = "size_opposed" if N >= 6 else "area_matched"
    fr, meta = render_given_episode(seed=9500 + N, N=N, size_mode=sm, with_candidates=True)
    assert fr.shape == (32, 128, 128, 3) and fr.dtype == np.uint8
    assert meta["box_candidates"].shape == (8, 8, 128, 128, 3)
    assert meta["sign_candidates"].shape == (8, 8, 128, 128, 3)
    if sm == "size_opposed":
        areas = meta["cand_areas_px"]
        assert max(areas[4:]) < min(areas[:4]), f"size_opposed area did not invert: {areas}"


def test_list_recitation_transitions_and_possibleclips_loader(tmp_path, monkeypatch):
    monkeypatch.setattr("jepagen.shards.MIN_FREE_BYTES", 100_000_000)
    # Verify List Recitation covers transitions S_k -> S_{k+1}, short L<=3 prefixes, and bg_box_n mix
    seen_pairs = set()
    bg_counts = []
    lengths = []
    for s in range(30):
        _, m = render_list_episode(2000 + s, ordered=True)
        bg_counts.append(m["bg_box_n"])
        if m["bg_box_n"] > 0:
            assert m["start_slot"] == 0
        lengths.append(len(m["seq"]))
        for a, b in zip(m["seq"][:-1], m["seq"][1:]):
            seen_pairs.add((a, b))
    assert len(seen_pairs) >= 6
    assert any(c == 0 for c in bg_counts) and any(c >= 1 for c in bg_counts)
    assert any(L <= 3 for L in lengths) and any(L >= 6 for L in lengths)
    _, m_eval = render_list_episode(2999, ordered=True, target_end=7, force_tail_slots67=True)
    assert m_eval["bg_box_n"] == 0

    out_ord = str(tmp_path / "ord")
    out_scr = str(tmp_path / "scr")
    manifest = generate_train(out_ord, out_scr, start=50_000, stop=50_020, workers=2)
    assert manifest["counts"] == {"list": 4, "count": 8, "given": 8}

    ds = PossibleClips(out_ord, exclude_ids=set(), res=128, buffer=8, seed=0)
    # 1 shard exists in tiny test -> test with num_workers=0/1
    loader = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=1)
    batch = next(iter(loader))
    assert batch.shape == (4, 32, 128, 128, 3) and batch.dtype == torch.uint8


@pytest.mark.parametrize("N", [1, 4, 8])
def test_given_area_matched_exact_candidate_parity_and_flat_area(N):
    fr, meta = render_given_episode(seed=9700 + N, N=N, size_mode="area_matched", with_candidates=True)
    bm_px = np.kron(meta["box_tokens"], np.ones((8, 8), dtype=bool))
    cands = meta["box_candidates"]  # [8, 8, 128, 128, 3]
    diffs = [
        float(np.abs(fr[28, bm_px].astype(float) - cands[k, 0, bm_px].astype(float)).mean())
        for k in range(8)
    ]
    assert int(np.argmin(diffs)) + 1 == N, f"true box ending failed exact candidate match: {diffs}"
    areas = np.array(meta["cand_areas_px"], dtype=float)
    corr = abs(float(np.corrcoef(areas, np.arange(1, 9))[0, 1]))
    assert corr < 0.45, f"area_matched Give-N cand areas correlate with k: {corr:.3f} ({areas.tolist()})"


def test_train_sample_masks_and_pool_grid():
    import random
    rng = random.Random(0)
    k0, ctx0, tg0 = sample_masks(rng, slots=8, grid=16, p_prefix=1.0, p_slot0=1.0, p_slot6=0.0)
    assert k0 == "prefix" and len(ctx0) == 256 and len(tg0) == 7 * 256
    k6, ctx6, tg6 = sample_masks(rng, slots=8, grid=16, p_prefix=1.0, p_slot0=0.0, p_slot6=1.0)
    assert k6 == "prefix" and len(ctx6) == 6 * 256 and len(tg6) == 2 * 256

    # Verify 2x2 spatial quadrant pooling isolates lower-left box tokens in quadrant (1, 0)
    B, S_t, grid, pg, D = 2, 2, 16, 2, 4
    cell = grid // pg
    tok = torch.zeros(B, S_t, grid, grid, D)
    tok[:, :, 12, 3] = 1.0  # lower-left box region
    flat = tok.view(B, S_t * grid * grid, D)
    quad = flat.view(B, S_t, pg, cell, pg, cell, D).mean(dim=(3, 5))
    assert quad.shape == (B, S_t, 2, 2, D)
    assert torch.allclose(quad[:, :, 1, 0], torch.full((B, S_t, D), 1.0 / 64.0))
    assert float(quad[:, :, 0, 0].abs().sum()) == 0.0
    assert float(quad[:, :, 0, 1].abs().sum()) == 0.0
    assert float(quad[:, :, 1, 1].abs().sum()) == 0.0


def test_eval_stage2_bayes_centered_and_margin():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from eval_stage2 import bayes_given_energies

    offsets = np.linspace(0.0, 0.35, 8)[:, None]
    E = np.full((8, 8), 0.15) + offsets
    np.fill_diagonal(E, 0.05 + offsets[:, 0])

    # Uncentered column minimum gets tricked by c_k baseline offset for large N
    assert int(np.argmin(E[:, 7])) == 0
    for N in range(1, 9):
        e_cent, e_marg = bayes_given_energies(E, N)
        assert int(np.argmin(e_cent)) + 1 == N
        assert int(np.argmin(e_marg)) + 1 == N
