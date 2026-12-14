"""Pair-level audit of SupCon labels (S3 design, no training): what the contrastive loss is told about pairs of
tokens, scored against the renderer's per-token object labels (token_seg).

SupCon (jepatrain.train.supcon) takes every labelled token as an anchor; tokens with its label are positives and
every other token of the clip, labelled or not, is a negative. For anchors whose true object is o:
  fn_share  : of the anchor's same-object tokens, the share it is told are negatives (split / unrecalled tokens)
  fp_share  : of the anchor's positives, the share that are not its object (merges, ghosts)
  anchors   : labelled tokens, as a share of all object tokens
  fn_share_ignore_unlabelled : fn_share when unlabelled tokens of the clip are not used as negatives (only
              same-object tokens under another label remain: track id switches, split objects)
  fn_share_clean : also only same-slot tokens as same-clip negatives (positives still span the clip), so a track
              id switch across time no longer marks the object's earlier tokens as negatives
  fn_share_slot : negatives are every other-label or unlabelled token of the anchor's own slot (supcon
              negatives="slot"); the contrast stays inside the clip
fp_share does not count pairs of two background tokens inside one group (a ghost with itself).
Pairs are counted over all tokens of a clip (SupCon samples tokens uniformly, which leaves these shares unchanged).
Label sources: render (token_seg), render+flip30, render+merge (jepatrain.train.corrupt_labels, the S0 tolerance
runs), motion (motion_seg), track (track_seg), render@track (renderer ids on track's labelled tokens).

    python scripts/pair_audit.py --data /mnt/data/jepamath/v4b --n 300 --out OUT.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import webdataset as wds

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from jepagen.shards import load_sample  # noqa: E402
from jepatrain.data import arrival_seg, downsample, motion_seg, token_seg, track_seg, track_seg_v3  # noqa: E402
from jepatrain.train import corrupt_labels  # noqa: E402


def fn_same_slot(g: np.ndarray, t: np.ndarray, unlabelled: bool = False) -> float:
    """Same-object negatives when only tokens of the anchor's own slot are negatives (g, t [S, G, G]): labelled
    tokens only (supcon negatives="clean", within the clip), or unlabelled ones too (negatives="slot")."""
    out = 0
    for gs, ts in zip(g.astype(np.int64), t.astype(np.int64)):
        C = np.zeros((max(g.max(), 1) + 1, max(t.max(), 1) + 1), dtype=np.int64)
        np.add.at(C, (gs.ravel(), ts.ravel()), 1)
        obj = C[1:, 1:]
        tot = C[:, 1:].sum(0) if unlabelled else obj.sum(0)
        out += (obj * (tot[None] - obj)).sum()
    return float(out)


def pair_counts(g: np.ndarray, t: np.ndarray) -> np.ndarray:
    """[tp, fn, fp, anchors_on_objects, object_tokens] pair counts for labels g against truth t (flat, 0 = none).
    Anchors are labelled tokens; a pair (anchor, other) is positive iff they share a label."""
    g_sh, t_sh = g, t
    g, t = g.astype(np.int64).ravel(), t.astype(np.int64).ravel()
    C = np.zeros((g.max() + 1, t.max() + 1), dtype=np.int64)
    np.add.at(C, (g, t), 1)
    Cg, Ct = C[1:], C[1:, :]                    # labelled groups only (anchors)
    T = C.sum(0)                                # tokens per true object (all labels)
    Gk = C.sum(1)[1:]                           # tokens per group
    obj = Cg[:, 1:]                             # anchors on true objects
    tp = (obj * (obj - 1)).sum()
    fn = (obj * (T[None, 1:] - obj)).sum()
    fp = (Cg * (Gk[:, None] - Cg)).sum()        # every anchor's positives that are a different true label
    fn_lab = (obj * (obj.sum(0)[None] - obj)).sum()   # same-object negatives among labelled tokens only
    bg_ghost = ((g > 0) & (t == 0)).sum()             # labelled tokens on true background (invisible to fp_share if isolated)
    fg_tot = (g > 0).sum()
    return np.array([tp, fn, fp, obj.sum(), T[1:].sum(), fn_lab, fn_same_slot(g_sh, t_sh),
                     fn_same_slot(g_sh, t_sh, unlabelled=True), bg_ghost, fg_tot], dtype=float)


def fg_sample_counts(g: np.ndarray, t: np.ndarray, k: int = 384, seed: int = 0) -> tuple[float, float]:
    """Post-sampling cross-time genuine positive pairs vs same-slot pairs under sample_mode='fg'."""
    S, G, _ = g.shape
    N = S * G * G
    slot = np.repeat(np.arange(S), G * G)
    gf, tf = g.ravel().astype(np.int64), t.ravel().astype(np.int64)
    rng = np.random.default_rng(seed)
    fg_i = np.flatnonzero(gf > 0)
    bg_i = np.flatnonzero(gf == 0)
    max_fg = k // 2
    if len(fg_i) > max_fg:
        fg_i = rng.choice(fg_i, max_fg, replace=False)
    n_bg = k - len(fg_i)
    if len(bg_i) >= n_bg:
        bg_i = rng.choice(bg_i, n_bg, replace=False)
    else:
        bg_i = np.concatenate([bg_i, rng.choice(N, n_bg - len(bg_i), replace=False)])
    idx = np.concatenate([fg_i, bg_i])
    gs, ts, ss = gf[idx], tf[idx], slot[idx]
    same_g = (gs[:, None] == gs[None, :]) & (gs[:, None] > 0)
    eye = np.eye(len(idx), dtype=bool)
    pos = same_g & ~eye
    genuine_cross_time = pos & (ts[:, None] == ts[None, :]) & (ts[:, None] > 0) & (ss[:, None] != ss[None, :])
    return float(genuine_cross_time.sum()), float(pos.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--res", type=int, default=128); ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--tubelet", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default="all", help="comma-separated subset of sources or 'all'")
    a = ap.parse_args()
    shards = sorted(glob.glob(os.path.join(a.data, "train", "possible", "*.tar")))
    if not shards:
        raise FileNotFoundError(f"no shards under {a.data}/train/possible")
    want = None if a.sources == "all" else {s.strip() for s in a.sources.split(",") if s.strip()}
    tot: dict[str, np.ndarray] = {}
    fg_tot_yield: dict[str, list[float]] = {}
    n = 0
    for s in wds.WebDataset(shards, shardshuffle=False, empty_check=False):
        ep, frames, seg, state = load_sample(s)
        fr = downsample(frames, a.res)
        t = token_seg(seg, a.res, a.patch, a.tubelet)
        tl = torch.from_numpy(t.reshape(1, -1).astype(np.int64))
        src = {"render": t,
               "render+flip30": corrupt_labels(tl, 0.3, False).numpy().reshape(t.shape),
               "render+merge": corrupt_labels(tl, 0.0, True).numpy().reshape(t.shape),
               "motion": motion_seg(fr, a.patch, a.tubelet),
               "track": track_seg(fr, a.patch, a.tubelet),
               "trackv3": track_seg_v3(fr, a.patch, a.tubelet),
               "arrival": arrival_seg(fr, a.patch, a.tubelet)}
        src["render@track"] = np.where(src["track"] > 0, t, 0).astype(t.dtype)   # S3-recall control labels
        if want is not None:
            src = {k: v for k, v in src.items() if k in want}
        for k, g in src.items():
            tot[k] = tot.get(k, 0) + pair_counts(g, t)
            gc, pt = fg_sample_counts(g, t, seed=n)
            prev = fg_tot_yield.get(k, [0.0, 0.0])
            fg_tot_yield[k] = [prev[0] + gc, prev[1] + pt]
        n += 1
        if n == a.n:
            break
    if n < a.n:
        raise ValueError(f"only {n} clips, need {a.n}")
    res = {"data": a.data, "n": n}
    for k, (tp, fn, fp, anc, objt, fn_lab, fn_slot, fn_slot_all, bg_ghost, fg_tot) in tot.items():
        fp_share = fp / (tp + fp) if tp + fp else None
        gc, pt = fg_tot_yield[k]
        res[k] = {"coverage": anc / objt if objt else None,
                  "purity": 1.0 - fp_share if fp_share is not None else None,
                  "fn_share": fn / (tp + fn) if tp + fn else None,
                  "fp_share": fp_share,
                  "anchors": anc / objt if objt else None,
                  "bg_ghost_share": bg_ghost / fg_tot if fg_tot else None,
                  "fn_share_ignore_unlabelled": fn_lab / (tp + fn_lab) if tp + fn_lab else None,
                  "fn_share_clean": fn_slot / (tp + fn_slot) if tp + fn_slot else None,
                  "fn_share_slot": fn_slot_all / (tp + fn_slot_all) if tp + fn_slot_all else None,
                  "fg_cross_time_pairs_per_clip": gc / n,
                  "fg_pos_pairs_per_clip": pt / n}
        r = res[k]
        print(f"{k:14s} cov {r['coverage']:.3f}  pur {r['purity']:.3f}  fn {r['fn_share']:.3f}  "
              f"bg_ghost {r['bg_ghost_share']:.3f}  fn_slot {r['fn_share_slot']:.3f}  "
              f"fg_xtime/clip {r['fg_cross_time_pairs_per_clip']:.1f}")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
