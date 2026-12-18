"""Training clips (possible only) and the held-out evaluation set for Track B."""

from __future__ import annotations

import glob
import io
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import webdataset as wds

FRAME_KEYS = ("possible", "impossible", "control")


def downsample(frames: np.ndarray, res: int) -> np.ndarray:
    """uint8 [T, H, W, 3] -> uint8 [T, res, res, 3], antialiased bilinear (as jepaeval preprocess does)."""
    if frames.shape[1] == res and frames.shape[2] == res:
        return frames
    if frames.shape[1] != frames.shape[2]:
        raise ValueError(f"non-square frames {frames.shape}")
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
    return x.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def pack(frames: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, frames=frames)
    return buf.getvalue()


class PackedTriple(dict):
    """A held-out triple whose clips are stored as compressed npz bytes and decoded on each access.
    2,000 triples at 256 px are ~90 GB raw, too much to hold in RAM; the flat renders compress well."""

    def __getitem__(self, k):
        v = super().__getitem__(k)
        return np.load(io.BytesIO(v))["frames"] if k in FRAME_KEYS else v


def heldout_res(triples: list[dict]) -> int:
    h, w = triples[0]["possible"].shape[1:3]
    if h != w:
        raise ValueError(f"non-square held-out frames {h}x{w}")
    return int(h)


def build_heldout(data: str, out: str, n: int, res: int, split: str = "train") -> None:
    """First n twin triples (the same seeds jepaeval's reveal eval uses), at `res` px, clips compressed
    (PackedTriple), saved for reuse. Their seeds are excluded from training."""
    from jepaeval.twins import load_triples
    if PackedTriple.__module__ != "jepatrain.data":
        raise RuntimeError(f"PackedTriple would pickle as {PackedTriple.__module__}.PackedTriple; "
                           "call jepatrain.data.build_heldout from the imported module")
    triples = [PackedTriple(t) for t in load_triples(data, split, n, transform=lambda f: pack(downsample(f, res)))]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(triples, out)
    with open(out + ".ids.json", "w") as f:
        json.dump([t["seed_id"] for t in triples], f)


def token_seg(seg: np.ndarray, res: int, patch: int, tubelet: int, min_frac: float = 0.125) -> np.ndarray:
    """Per-token object labels for the mask branch: seg [T, H, W] (0 = background, 1..250 = object id + 1,
    253/254 = screen/claw) -> uint8 [T // tubelet, G, G], G = res // patch, slot-major like the encoder's tokens.
    A token's label is the object covering the most of its tubelet volume, if objects cover at least min_frac
    of it; else 0 (no object)."""
    T, H, W = seg.shape
    G = res // patch
    if H != W or H % G or T % tubelet:
        raise ValueError(f"seg {seg.shape} does not tile into {T // tubelet} x {G} x {G} tokens")
    b = H // G
    blk = seg.reshape(T // tubelet, tubelet, G, b, G, b).transpose(0, 2, 4, 1, 3, 5).reshape(T // tubelet, G, G, -1)
    obj = (blk >= 1) & (blk <= 250)
    ids = np.unique(blk[obj])
    out = np.zeros((T // tubelet, G, G), dtype=np.uint8)
    if len(ids):
        counts = np.stack([(blk == k).sum(-1) for k in ids])            # [K, S, G, G]
        best = counts.argmax(0)
        enough = obj.sum(-1) >= min_frac * blk.shape[-1]
        out[enough] = ids[best][enough]
    return out


def motion_seg(frames: np.ndarray, patch: int, tubelet: int, thresh: float = 0.06, min_area: int = 12,
               link_iou: float = 0.2, min_frac: float = 0.125, cue: str = "chroma") -> np.ndarray:
    """Label-free object groups from motion (common fate), in the layout of token_seg: frames uint8 [T, H, W, 3]
    -> uint8 [T // tubelet, G, G], G = H // patch, 0 = no group. Uses pixels only, no renderer labels:
    background = per-pixel temporal median; foreground = pixels differing from it by > thresh, cleaned by a 3x3
    opening. cue "chroma" compares brightness-normalised colour (r, g, b) / (r + g + b), so moving shadows (a
    brightness change) are not foreground; cue "rgb" compares raw values / 255 (max over channels); groups = connected foreground blobs of >= min_area pixels in each
    tubelet's middle frame, linked across tubelets by mask IoU >= link_iou (greedy, so a group keeps one id
    over time). A token takes the group covering most of its patch if groups cover >= min_frac of it.
    Known errors, kept on purpose (they are what a real grouper gets): objects that never move are not
    grouped; touching objects (and an object with the claw carrying it) merge; an object resting at one
    place for most of the clip joins the background, so its other positions show up as ghost blobs."""
    from scipy import ndimage
    T, H, W, _ = frames.shape
    G = H // patch
    if H != W or H % patch or T % tubelet:
        raise ValueError(f"frames {frames.shape} do not tile into {T // tubelet} x {G} x {G} tokens")
    if cue == "chroma":
        x = frames.astype(np.float32)
        x = x / (x.sum(-1, keepdims=True) + 30.0)      # + 30: dark pixels have no reliable chroma
    elif cue == "rgb":
        x = frames.astype(np.float32) / 255.0
    else:
        raise ValueError(f"unknown cue {cue!r}")
    bg = np.median(x, axis=0)
    out = np.zeros((T // tubelet, G, G), dtype=np.uint8)
    prev: list[tuple[int, np.ndarray]] = []           # (group id, mask) in the previous tubelet
    next_id = 1
    for s in range(T // tubelet):
        fg = np.abs(x[s * tubelet + tubelet // 2] - bg).max(-1) > thresh
        fg = ndimage.binary_opening(fg, structure=np.ones((3, 3), bool))
        lab, n = ndimage.label(fg)
        cur: list[tuple[int, np.ndarray]] = []
        taken: set[int] = set()
        for c in range(1, n + 1):
            m = lab == c
            if m.sum() < min_area:
                continue
            best, best_iou = None, link_iou
            for gid, pm in prev:
                if gid in taken:
                    continue
                iou = (m & pm).sum() / (m | pm).sum()
                if iou >= best_iou:
                    best, best_iou = gid, iou
            if best is None:
                if next_id > 255:
                    raise ValueError("motion_seg: more than 255 groups in one clip")
                best, next_id = next_id, next_id + 1
            taken.add(best)
            cur.append((best, m))
        grid = np.zeros((H, W), dtype=np.int32)
        for gid, m in cur:
            grid[m] = gid
        blk = grid.reshape(G, patch, G, patch).transpose(0, 2, 1, 3).reshape(G, G, -1)
        for gid, _m in cur:
            cnt = (blk == gid).sum(-1)
            sel = (cnt >= min_frac * blk.shape[-1]) & (cnt > ((blk > 0) & (blk != gid)).sum(-1))
            out[s][sel] = gid
        prev = cur
    return out


def track_seg(frames: np.ndarray, patch: int, tubelet: int, thresh: float = 0.06, min_area: int = 12,
              link_iou: float = 0.2, min_frac: float = 0.125, app_tol: float = 0.5, reid_dist: float = 0.25,
              ring: int = 3, max_area: float | None = 450, max_elong: float | None = 3.0) -> np.ndarray:
    """Label-free object groups from motion plus persistence (S2 tracking grouper), same layout and cue as
    motion_seg (chroma, temporal-median background, blobs linked by mask IoU). Pixels only. Three additions, each
    the infant principle it stands for:
      ghosts      : a blob whose mean colour matches the ring of pixels around it (within app_tol * thresh, max
                    over channels) is background showing through where an object rested, not an object: dropped.
      persistence : a track with no blob this tubelet keeps its last mask and id if the pixels there still match
                    its appearance (mean colour within app_tol * thresh) and still stand out from their ring. So an
                    object that stops, and is absorbed into the median background, stays one group with one id.
      re-identity : a track that is lost (occluded, or gone) is remembered; a blob with no IoU link (reappearing,
                    or moved further than its own width since the last tubelet) takes the id of the nearest lost or
                    active track whose appearance matches, within reid_dist * H of where it was last seen.
      hand-sized  : a blob larger than max_area px (at 128 px; scaled by (H / 128)^2) or with a bounding box more
                    than max_elong times longer than wide is a surface, not a graspable object: dropped. In v5 this
                    is mostly the moving occluder screen, 45% of motion_seg's grouped tokens (thresholds read off
                    renderer statistics on 150 clips, 25 Nov: objects reach 380 px at the 99th percentile)
    Kept errors, as in motion_seg: objects that never move are not grouped; touching objects merge."""
    from scipy import ndimage
    T, H, W, _ = frames.shape
    G = H // patch
    if H != W or H % patch or T % tubelet:
        raise ValueError(f"frames {frames.shape} do not tile into {T // tubelet} x {G} x {G} tokens")
    x = frames.astype(np.float32)
    x = x / (x.sum(-1, keepdims=True) + 30.0)
    bg = np.median(x, axis=0)
    tol = app_tol * thresh
    out = np.zeros((T // tubelet, G, G), dtype=np.uint8)
    ring_k = np.ones((2 * ring + 1, 2 * ring + 1), bool)

    def contrast(f, m, fg):
        """max-channel |mean colour inside - mean colour of the surrounding ring| (ring excludes other foreground);
        None if the ring is too small to judge."""
        r = ndimage.binary_dilation(m, ring_k) & ~ndimage.binary_dilation(m) & ~fg
        if r.sum() < min_area:
            return None
        return float(np.abs(f[m].mean(0) - f[r].mean(0)).max())

    def centroid(m):
        return np.argwhere(m).mean(0)

    active: dict[int, tuple[np.ndarray, np.ndarray]] = {}    # id -> (mask, mean colour), seen last tubelet
    lost: dict[int, tuple[np.ndarray, np.ndarray]] = {}      # id -> (centroid, mean colour)
    next_id = 1
    for s in range(T // tubelet):
        f = x[s * tubelet + tubelet // 2]
        fg = np.abs(f - bg).max(-1) > thresh
        fg = ndimage.binary_opening(fg, structure=np.ones((3, 3), bool))
        lab, n = ndimage.label(fg)
        cur: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for c in range(1, n + 1):
            m = lab == c
            if m.sum() < min_area:
                continue
            if max_area is not None and m.sum() > max_area * (H / 128) ** 2:
                continue
            if max_elong is not None:
                ys, xs = np.nonzero(m)
                h, w = np.ptp(ys) + 1, np.ptp(xs) + 1
                if max(h, w) > max_elong * min(h, w):
                    continue
            col = f[m].mean(0)
            k = contrast(f, m, fg)
            if k is not None and k < tol:
                continue                                       # ghost: looks like its surroundings
            best, best_iou = None, link_iou
            for gid, (pm, _c) in active.items():
                if gid in cur:
                    continue
                iou = (m & pm).sum() / (m | pm).sum()
                if iou >= best_iou:
                    best, best_iou = gid, iou
            if best is None:                                   # no overlap (lost, or moved past its own width):
                cm, bd = centroid(m), reid_dist * H            # the nearest track that looks the same
                cands = {**lost, **{gid: (centroid(pm), pc) for gid, (pm, pc) in active.items()}}
                for gid, (lc, lcol) in cands.items():
                    d = float(np.linalg.norm(cm - lc))
                    if gid not in cur and np.abs(col - lcol).max() < tol and d < bd:
                        best, bd = gid, d
            if best is None:
                if next_id > 255:
                    raise ValueError("track_seg: more than 255 groups in one clip")
                best, next_id = next_id, next_id + 1
            lost.pop(best, None)
            cur[best] = (m, col)
        taken = np.zeros((H, W), bool)
        for m, _c in cur.values():
            taken |= m
        for gid, (pm, pcol) in active.items():                 # unlinked tracks: at rest, or lost
            if gid in cur:
                continue
            m = pm & ~taken
            if m.sum() >= min_area and np.abs(f[m].mean(0) - pcol).max() < tol:
                k = contrast(f, m, fg | taken)
                if k is None or k >= tol:
                    cur[gid] = (m, pcol)
                    taken |= m
                    continue
            lost[gid] = (centroid(pm), pcol)
        grid = np.zeros((H, W), dtype=np.int32)
        for gid, (m, _c) in cur.items():
            grid[m] = gid
        blk = grid.reshape(G, patch, G, patch).transpose(0, 2, 1, 3).reshape(G, G, -1)
        for gid in cur:
            cnt = (blk == gid).sum(-1)
            sel = (cnt >= min_frac * blk.shape[-1]) & (cnt > ((blk > 0) & (blk != gid)).sum(-1))
            out[s][sel] = gid
        active = cur
    return out


def track_seg_v3(
    frames: np.ndarray,
    patch: int,
    tubelet: int,
    thresh_mot: float = 0.055,
    thresh_stat: float = 0.045,
    min_area: int = 10,
    max_area: float = 420.0,
    max_elong: float = 2.8,
    min_solid: float = 0.40,
    enclosure_min: float = 0.72,
    grad_ch: float = 0.025,
    link_iou: float = 0.18,
    reid_dist: float = 0.25,
    min_frac: float = 0.20,
    ring: int = 3,
    kmed: int = 21,
) -> np.ndarray:
    """Label-free object groups from pixels only (Gate G1 v3: static chromatic islands + motion persistence).

    Fixes track_seg's 18% coverage bottleneck (stationary objects absorbed into temporal median) and 45% FP rate:
      1. Center-surround chromatic island detection (kmed x kmed local median erases compact objects while preserving
         table/wall/box surfaces) catches stationary objects from frame 0 alongside temporal-median motion blobs.
      2. Chromatic-edge splitting separates touching objects of different colors without slicing 3D shading gradients.
      3. Gestalt enclosure (fraction of surrounding ring pixels differing from blob chroma >= enclosure_min) +
         solidity + internal chroma coherence reject box rims, wall corners, shadows, and claw arms.
      4. Two-pass linking (IoU for stationary/slow objects first, then size- and chroma-consistent re-id) + 1px
         same-color rim recovery before patch projection.
    """
    import cv2
    from scipy import ndimage

    T, H, W, _ = frames.shape
    G = H // patch
    if H != W or H % patch or T % tubelet:
        raise ValueError(f"frames {frames.shape} do not tile into {T // tubelet} x {G} x {G} tokens")
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    x = frames.astype(np.float32)
    ch = x / (x.sum(-1, keepdims=True) + 30.0)
    t_bg = np.median(ch, axis=0)
    out = np.zeros((T // tubelet, G, G), dtype=np.uint8)
    ring_k = np.ones((2 * ring + 1, 2 * ring + 1), bool)
    tol_c = 0.5 * thresh_mot
    km = max(13, int(round(kmed * H / 128)) | 1)
    max_a = max_area * (H / 128.0) ** 2

    def split_by_chroma(fg: np.ndarray, f: np.ndarray):
        gx = np.zeros_like(fg, dtype=np.float32)
        gy = np.zeros_like(fg, dtype=np.float32)
        gx[:, :-1] = np.abs(f[:, 1:] - f[:, :-1]).max(-1)
        gy[:-1, :] = np.abs(f[1:, :] - f[:-1, :]).max(-1)
        edge = np.zeros_like(fg)
        edge[:, :-1] |= (gx[:, :-1] > grad_ch) & fg[:, :-1] & fg[:, 1:]
        edge[:-1, :] |= (gy[:-1, :] > grad_ch) & fg[:-1, :] & fg[1:, :]
        return ndimage.label(fg & ~edge)

    def enclosure(f: np.ndarray, m: np.ndarray, fg: np.ndarray, col: np.ndarray) -> tuple[float, float]:
        r = ndimage.binary_dilation(m, ring_k) & ~ndimage.binary_dilation(m) & ~fg
        if r.sum() < 8:
            return 1.0, 1.0
        diffs = np.abs(f[r] - col).max(-1)
        return float((diffs > tol_c).mean()), float(np.abs(col - f[r].mean(0)).max())

    def centroid(m: np.ndarray) -> np.ndarray:
        return np.argwhere(m).mean(0)

    active: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    lost: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    next_id = 1
    for s in range(T // tubelet):
        f = ch[s * tubelet + tubelet // 2]
        fg_mot = np.abs(f - t_bg).max(-1) > thresh_mot
        s_bg = cv2.medianBlur(np.clip(f * 255.0, 0, 255).astype(np.uint8), km).astype(np.float32) / 255.0
        fg_stat = np.abs(f - s_bg).max(-1) > thresh_stat
        fg = ndimage.binary_opening(fg_mot | fg_stat, structure=cross)
        lab, n = split_by_chroma(fg, f)

        blobs = []
        for c in range(1, n + 1):
            m = lab == c
            area = int(m.sum())
            if area < min_area or area > max_a:
                continue
            ys, xs = np.nonzero(m)
            bh, bw = int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1
            if max(bh, bw) > max_elong * min(bh, bw) or area / (bh * bw) < min_solid:
                continue
            col = f[m].mean(0)
            if float(f[m].std(0).max()) > 0.042:
                continue
            enc, k = enclosure(f, m, fg, col)
            if enc < enclosure_min or k < tol_c:
                continue
            m_grow = m | (ndimage.binary_dilation(m, cross) & (np.abs(f - col).max(-1) < tol_c))
            blobs.append((m_grow, col, int(m_grow.sum()), centroid(m_grow)))

        cur: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        unmatched = []
        for m, col, area, cm in blobs:
            best, best_iou = None, link_iou
            for gid, (pm, pc, pa) in active.items():
                if gid in cur:
                    continue
                iou = (m & pm).sum() / (m | pm).sum()
                if iou >= best_iou and np.abs(col - pc).max() < tol_c * 1.4 and 0.45 <= area / pa <= 2.2:
                    best, best_iou = gid, iou
            if best is not None:
                lost.pop(best, None)
                cur[best] = (m, col, area)
            else:
                unmatched.append((m, col, area, cm))

        for m, col, area, cm in unmatched:
            best, bd = None, reid_dist * H
            cands = {**lost, **{gid: (centroid(pm), pc, pa) for gid, (pm, pc, pa) in active.items() if gid not in cur}}
            for gid, (lc, lcol, la) in cands.items():
                if gid in cur:
                    continue
                d = float(np.linalg.norm(cm - lc))
                if np.abs(col - lcol).max() < tol_c and 0.5 <= area / la <= 2.0 and d < bd:
                    best, bd = gid, d
            if best is None:
                if next_id > 255:
                    continue
                best, next_id = next_id, next_id + 1
            lost.pop(best, None)
            cur[best] = (m, col, area)

        taken = np.zeros((H, W), bool)
        for m, *_ in cur.values():
            taken |= m
        for gid, (pm, pc, pa) in active.items():
            if gid in cur:
                continue
            m = pm & ~taken
            if m.sum() >= min_area and np.abs(f[m].mean(0) - pc).max() < tol_c:
                enc, k = enclosure(f, m, fg | taken, pc)
                if enc >= enclosure_min and k >= tol_c:
                    cur[gid] = (m, pc, int(m.sum()))
                    taken |= m
                    continue
            lost[gid] = (centroid(pm), pc, pa)

        grid = np.zeros((H, W), dtype=np.int32)
        for gid, (m, *_) in cur.items():
            grid[m] = gid
        blk = grid.reshape(G, patch, G, patch).transpose(0, 2, 1, 3).reshape(G, G, -1)
        for gid in cur:
            cnt = (blk == gid).sum(-1)
            sel = (cnt >= min_frac * blk.shape[-1]) & (cnt > ((blk > 0) & (blk != gid)).sum(-1))
            out[s][sel] = gid
        active = cur
    return out


def _find_settled_frames(rgb: np.ndarray, mot_thresh: float = 0.05) -> list[int]:
    """Identify quiescent transition boundaries solely from inter-frame pixel motion peaks and valleys."""
    from scipy.signal import find_peaks

    T = len(rgb)
    if T < 3:
        return [0, T - 1]
    d = np.array([(np.abs(rgb[t + 1] - rgb[t]).max(-1) > mot_thresh).mean() for t in range(T - 1)], dtype=np.float32)
    m = np.zeros(T, dtype=np.float32)
    m[0], m[-1] = d[0], d[-1]
    m[1:-1] = 0.5 * (d[:-1] + d[1:])
    dist = max(3, round(5 * T / 32))
    peaks, _ = find_peaks(m, height=0.014, prominence=0.007, distance=dist)
    if len(peaks) == 0:
        return []
    settled = [0]
    for p1, p2 in zip(peaks[:-1], peaks[1:]):
        settled.append(p1 + int(np.argmin(m[p1:p2 + 1])))
    settled.append(T - 1)
    return settled


def arrival_seg(
    frames: np.ndarray,
    patch: int,
    tubelet: int,
    mot_thresh: float = 0.05,
    ch_thresh: float = 0.045,
    rgb_thresh: float = 0.045,
    min_area: int = 12,
    sat_min: float = 0.16,
    col_tol: float = 0.075,
    min_frac: float = 0.125,
) -> np.ndarray:
    """Label-free object groups from pixels only on Stage-0 sequential-arrival clips (empty box -> 1..k objects).

    Zero renderer labels, metadata, or pretrained models: finds quiescent inter-transfer frames from inter-frame
    pixel motion valleys, separates newly appearing vs disappearing foreground blobs by shadow-invariant chroma
    ring contrast, pairs source->destination blobs by shadow-trimmed core chroma, updates nudged objects,
    propagates masks temporally across settled and in-flight frames, and pools with token_seg majority rule.
    """
    from scipy import ndimage

    T, H, W, _ = frames.shape
    G = H // patch
    if H != W or H % patch or T % tubelet:
        raise ValueError(f"frames {frames.shape} do not tile into {T // tubelet} x {G} x {G} tokens")
    rgb = frames.astype(np.float32) / 255.0
    # Small denominator (+0.03) suppresses cast-shadow chroma shifts on bright floors.
    ch = rgb / (rgb.sum(-1, keepdims=True) + 0.03)
    cmax = rgb.max(-1)
    sat = (cmax - rgb.min(-1)) / (cmax + 1e-4)

    settled = _find_settled_frames(rgb, mot_thresh=mot_thresh)
    if len(settled) < 2:
        return np.zeros((T // tubelet, G, G), dtype=np.uint8)

    scale = (H / 128.0) ** 2
    min_a = max(6, round(min_area * scale))
    r_px = max(2, round(2 * H / 128.0))
    ring_k = np.ones((2 * r_px + 1, 2 * r_px + 1), bool)
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    pix_gid = np.zeros((T, H, W), dtype=np.int32)
    obj_info: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    next_id = 1

    def ring_contrast(img_ch: np.ndarray, mask: np.ndarray, bg_exclude: np.ndarray) -> float:
        ring = ndimage.binary_dilation(mask, ring_k) & ~mask & ~bg_exclude
        if ring.sum() < 8:
            ring = ndimage.binary_dilation(mask, ring_k) & ~mask
        if ring.sum() == 0:
            return 0.0
        return float(np.abs(np.median(img_ch[mask], axis=0) - np.median(img_ch[ring], axis=0)).max())

    def core_mask_and_col(img_ch: np.ndarray, ref_ch: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diffs = np.abs(img_ch[mask] - ref_ch[mask]).max(-1)
        thr = max(ch_thresh * 0.85, 0.5 * float(np.percentile(diffs, 80)))
        sub_px = diffs >= thr
        if sub_px.sum() >= max(min_a // 2, 6):
            cols = img_ch[mask][sub_px]
            core = np.zeros_like(mask)
            ys, xs = np.nonzero(mask)
            core[ys[sub_px], xs[sub_px]] = True
            return core, np.median(cols, axis=0)
        return mask, np.median(img_ch[mask], axis=0)

    def dist_to_seg(pt: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> float:
        v = p1 - p0
        l2 = float((v * v).sum())
        if l2 < 1e-6:
            return float(np.linalg.norm(pt - p0))
        u = float(np.clip(((pt - p0) * v).sum() / l2, 0.0, 1.0))
        return float(np.linalg.norm(pt - (p0 + u * v)))

    for j in range(len(settled) - 1):
        a, b = settled[j], settled[j + 1]
        chg = (np.abs(ch[b] - ch[a]).max(-1) > ch_thresh) & (np.abs(rgb[b] - rgb[a]).max(-1) > rgb_thresh)
        chg = ndimage.binary_opening(chg, structure=cross)
        lab, n = ndimage.label(chg)
        appeared, disappeared = [], []
        for c in range(1, n + 1):
            mask = lab == c
            if int(mask.sum()) < min_a:
                continue
            ca, cb = ring_contrast(ch[a], mask, chg), ring_contrast(ch[b], mask, chg)
            cm = np.argwhere(mask).mean(0)
            if cb > ca + 0.015:
                cmask, ccol = core_mask_and_col(ch[b], ch[a], mask)
                if float(sat[b][cmask].mean()) < sat_min:
                    continue
                appeared.append((cmask, ccol, int(cmask.sum()), cm))
            elif ca > cb + 0.015:
                cmask, ccol = core_mask_and_col(ch[a], ch[b], mask)
                if float(sat[a][cmask].mean()) < sat_min:
                    continue
                disappeared.append((cmask, ccol, int(cmask.sum()), cm))
        if not appeared:
            continue

        used_app: set[int] = set()
        used_dis: set[int] = set()
        for di, (dmask, _dcol, darea, dcm) in enumerate(disappeared):
            prev_ids = pix_gid[a][dmask]
            nz = prev_ids[prev_ids > 0]
            if len(nz) > 0.25 * darea:
                gid_nudge = int(np.bincount(nz).argmax())
                best_ai, best_d = None, 1e9
                for ai, (_amask, acol, _aarea, acm) in enumerate(appeared):
                    if ai in used_app:
                        continue
                    if np.abs(acol - obj_info[gid_nudge][1]).max() < col_tol:
                        dist = float(np.linalg.norm(acm - dcm))
                        if dist < best_d:
                            best_ai, best_d = ai, dist
                if best_ai is not None and best_d < 0.35 * H:
                    amask, acol, aarea, _acm = appeared[best_ai]
                    used_dis.add(di)
                    used_app.add(best_ai)
                    pix_gid[a:, :][pix_gid[a:, :] == gid_nudge] = 0
                    for t in range(b, T):
                        keep = amask & (np.abs(ch[t] - ch[b]).max(-1) < 0.06) & (np.abs(rgb[t] - rgb[b]).max(-1) < 0.08)
                        pix_gid[t][keep] = gid_nudge
                    obj_info[gid_nudge] = (amask, acol, aarea)

        rem_app = sorted((i for i in range(len(appeared)) if i not in used_app), key=lambda i: appeared[i][2], reverse=True)
        for idx_r, ai in enumerate(rem_app):
            amask, acol, aarea, acm = appeared[ai]
            rem_dis = [i for i in range(len(disappeared)) if i not in used_dis]
            src_mask, src_col, src_cm, src_area = None, acol, None, aarea
            if rem_dis:
                best_di, best_score = None, 1e9
                for di in rem_dis:
                    dmask, dcol, darea, dcm = disappeared[di]
                    cd = float(np.abs(dcol - acol).max())
                    if cd < col_tol:
                        score = cd + 0.001 * abs(darea - aarea) / max(aarea, 1)
                        if score < best_score:
                            best_di, best_score = di, score
                if best_di is not None:
                    used_dis.add(best_di)
                    src_mask, src_col, src_area, src_cm = disappeared[best_di]
            if idx_r > 0 and src_mask is None:
                continue
            if next_id > 255:
                break
            gid, next_id = next_id, next_id + 1
            obj_info[gid] = (amask, acol, aarea)
            if src_mask is not None:
                for t in range(0, a + 1):
                    keep = src_mask & (np.abs(ch[t] - ch[a]).max(-1) < 0.06) & (np.abs(rgb[t] - rgb[a]).max(-1) < 0.08)
                    pix_gid[t][keep] = gid
            for t in range(b, T):
                keep = amask & (np.abs(ch[t] - ch[b]).max(-1) < 0.06) & (np.abs(rgb[t] - rgb[b]).max(-1) < 0.08)
                pix_gid[t][keep] = gid
            p0 = src_cm if src_cm is not None else acm
            p1 = acm
            max_a = 2.5 * max(aarea, src_area)
            ref_col = 0.5 * (acol + src_col)
            for t in range(a + 1, b):
                diff_a = (np.abs(ch[t] - ch[a]).max(-1) > ch_thresh * 0.75) & (np.abs(ch[t] - ref_col).max(-1) < col_tol * 1.15)
                diff_a = ndimage.binary_opening(diff_a, structure=cross)
                flab, fn = ndimage.label(diff_a)
                best_m, best_sc = None, 1e9
                for fc in range(1, fn + 1):
                    fm = flab == fc
                    fa = int(fm.sum())
                    if fa < min_a or fa > max_a:
                        continue
                    sc = dist_to_seg(np.argwhere(fm).mean(0), p0, p1)
                    if sc < best_sc:
                        best_m, best_sc = fm, sc
                if best_m is not None:
                    pix_gid[t][best_m] = gid

    S = T // tubelet
    b_sz = H // G
    blk = pix_gid.reshape(S, tubelet, G, b_sz, G, b_sz).transpose(0, 2, 4, 1, 3, 5).reshape(S, G, G, -1)
    obj = blk > 0
    ids = np.unique(blk[obj])
    out = np.zeros((S, G, G), dtype=np.uint8)
    if len(ids):
        counts = np.stack([(blk == k).sum(-1) for k in ids])
        best = counts.argmax(0)
        enough = obj.sum(-1) >= min_frac * blk.shape[-1]
        out[enough] = ids[best][enough]
    return out


def parse_mix_specs(mix_data: str | list[str] | tuple[str, ...] | None,
                    mix_frac: float | str | list[float] | tuple[float, ...]) -> list[tuple[str, float]]:
    """Parse --mix-data / --mix-frac into [(dir, frac), ...]; supports single values or comma-separated lists."""
    if isinstance(mix_data, (list, tuple)):
        dirs = [str(d).strip() for d in mix_data if str(d).strip()]
    elif isinstance(mix_data, str):
        dirs = [d.strip() for d in mix_data.split(",") if d.strip()]
    elif mix_data is None:
        dirs = []
    else:
        raise ValueError(f"unsupported mix_data type: {type(mix_data)}")

    if isinstance(mix_frac, (int, float)):
        fracs = [float(mix_frac)]
    elif isinstance(mix_frac, str):
        parts = [p.strip() for p in mix_frac.split(",") if p.strip()]
        fracs = [float(p) for p in parts] if parts else [0.0]
    else:
        fracs = [float(x) for x in mix_frac]

    if not dirs:
        if any(f != 0.0 for f in fracs):
            raise ValueError("mix_data and 0 < mix_frac < 1 go together")
        return []
    if len(dirs) != len(fracs):
        raise ValueError(f"mix_data ({len(dirs)}) and mix_frac ({len(fracs)}) must have the same length")
    if any(not 0.0 < f < 1.0 for f in fracs) or sum(fracs) >= 1.0:
        raise ValueError("mix_frac values must satisfy 0 < f < 1 and sum(mix_frac) < 1")
    return list(zip(dirs, fracs))


def clip_action_id(meta: dict) -> int:
    """Map clip metadata to discrete action ID: 0=passive/neutral, 1=step +1, 2=step -1."""
    kind = meta.get("kind")
    if kind in ("list_fwd", "list", "count"):
        return 1
    if kind == "list_bwd":
        return 2
    if kind in ("phys_arith", "sym_arith", "dualreg_roll", "dualreg_hold", "dualreg_init"):
        op = meta.get("op")
        if op == "+":
            return 1
        if op == "-":
            return 2
    return 0


def clip_is_seq(meta: dict) -> int:
    """Return 2 for dual-register roll/hold clips, 1 for uniform 1-step sequential clips, else 0."""
    kind = meta.get("kind")
    if kind in ("dualreg_roll", "dualreg_hold"):
        return 2
    if kind in ("list_fwd", "list_bwd", "list"):
        return 1
    return 0


class PossibleClips(torch.utils.data.IterableDataset):
    """Endless stream of possible clips (uint8 [T, res, res, 3]) from v2 shards, minus held-out seeds.
    Shards are split across workers and reshuffled every pass; a buffer shuffles clips within a worker."""

    def __init__(self, data: str, exclude_ids: set[str], res: int, split: str = "train", buffer: int = 256,
                 seed: int = 0, tokseg: bool = False, mix_data: str | list[str] | tuple[str, ...] | None = None,
                 mix_frac: float | str | list[float] | tuple[float, ...] = 0.0,
                 allow_unlabelled: bool = False, tokseg_shape: tuple[int, int, int] | None = None,
                 return_action: bool = False, return_seq: bool = False,
                 return_motor: bool = False, motor_shape: tuple[int, int] | None = None):
        self.shards = sorted(glob.glob(os.path.join(data, split, "possible", "*.tar")))
        if not self.shards:
            raise FileNotFoundError(f"no possible shards under {data}/{split}")
        if allow_unlabelled and tokseg and tokseg_shape is None:
            raise ValueError("allow_unlabelled with tokseg=True requires tokseg_shape")
        if allow_unlabelled and return_motor and motor_shape is None:
            raise ValueError("allow_unlabelled with return_motor=True requires motor_shape")
        self.exclude, self.buffer, self.seed, self.res = exclude_ids, buffer, seed, res
        self.tokseg = tokseg  # also yield per-token object labels (shards from prep_cloud --tokseg)
        self.allow_unlabelled = allow_unlabelled
        self.tokseg_shape = tokseg_shape
        self.return_action = return_action
        self.return_seq = return_seq
        self.return_motor = return_motor
        self.motor_shape = motor_shape
        # mixing: each sample comes from mix_data[i] with probability mix_frac[i]. Every worker reads ALL mix
        # shards (the mix sets are small), so batches mix at the sample level rather than shard by shard.
        specs = parse_mix_specs(mix_data, mix_frac)
        self.mix_specs: list[tuple[list[str], float]] = []
        for md, mf in specs:
            mshards = sorted(glob.glob(os.path.join(md, split, "possible", "*.tar")))
            if not mshards:
                raise FileNotFoundError(f"no possible shards under {md}/{split}")
            self.mix_specs.append((mshards, mf))
        self.mix_shards = self.mix_specs[0][0] if len(self.mix_specs) == 1 else []
        self.mix_frac = mix_frac

    def _stream(self, shards: list[str], rng: random.Random, wid: int):
        """Endless decoded clips from `shards`, reshuffled each pass, held-out ids skipped."""
        shards = list(shards)
        while True:
            rng.shuffle(shards)
            seen = 0
            # this class already splits shards across workers; WebDataset's own worker split would split again
            for s in wds.WebDataset(shards, shardshuffle=False, empty_check=False, workersplitter=lambda src: src):
                seen += 1
                if s["__key__"] in self.exclude:
                    continue
                frames = np.load(io.BytesIO(s["clip.npz"]))["frames"]
                clip = torch.from_numpy(downsample(frames, self.res))
                parts: list[torch.Tensor] = [clip]
                if self.tokseg:
                    if "tokseg.npy" in s:
                        seg_t = torch.from_numpy(np.load(io.BytesIO(s["tokseg.npy"])))
                    elif self.allow_unlabelled:
                        seg_t = torch.zeros(self.tokseg_shape, dtype=torch.uint8)
                    else:
                        raise KeyError(f"{s['__key__']}: no tokseg.npy (prepare shards with prep_cloud --tokseg)")
                    parts.append(seg_t)
                if self.return_action or self.return_seq:
                    raw_meta = s.get("meta.json")
                    meta = json.loads(raw_meta) if raw_meta is not None else {}
                    if self.return_action:
                        parts.append(torch.tensor(clip_action_id(meta), dtype=torch.long))
                    if self.return_seq:
                        parts.append(torch.tensor(clip_is_seq(meta), dtype=torch.long))
                if self.return_motor:
                    if "motor.npy" in s:
                        mot_t = torch.from_numpy(np.load(io.BytesIO(s["motor.npy"]))).float()
                    elif self.allow_unlabelled:
                        mot_t = torch.zeros(self.motor_shape, dtype=torch.float32)
                    else:
                        raise KeyError(f"{s['__key__']}: no motor.npy in shard")
                    parts.append(mot_t)
                yield parts[0] if len(parts) == 1 else tuple(parts)
            if seen == 0:
                raise RuntimeError(f"worker {wid}: a full pass over {shards} yielded no samples")

    def __iter__(self):
        torch.set_num_threads(1)
        wi = torch.utils.data.get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        mine = self.shards[wid::nw]
        if not mine:
            raise RuntimeError(f"worker {wid} has no shards ({len(self.shards)} shards, {nw} workers)")
        main = self._stream(mine, rng, wid)
        mix_iters = [
            (self._stream(sh, random.Random(self.seed * 1000 + wid + 500 * (i + 1)), wid), fr)
            for i, (sh, fr) in enumerate(self.mix_specs)
        ]
        buf = []
        while True:
            src = main
            if mix_iters:
                u = rng.random()
                cum = 0.0
                for it_m, fr in mix_iters:
                    cum += fr
                    if u < cum:
                        src = it_m
                        break
            buf.append(next(src))
            if len(buf) >= self.buffer:
                yield buf.pop(rng.randrange(len(buf)))


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="jepatrain.data", description="build the held-out triple set")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--res", type=int, required=True)
    a = ap.parse_args()
    # run as `python -m jepatrain.data` this file is __main__; build through the importable module so the
    # pickle names jepatrain.data.PackedTriple, which any other process can load
    from jepatrain.data import build_heldout as build
    build(a.data, a.out, a.n, a.res)


if __name__ == "__main__":
    main()
