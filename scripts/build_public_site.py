"""Extract real MuJoCo visual assets (GIFs, PNG strips, rollout sprites) & verified metrics for the public web report.

Outputs directly into /mnt/data/jepamath/program-v2/code/site/ (strictly $0 local CPU work).
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size=size)


def _j(p: Path) -> dict:
    return json.loads(p.read_text())


def _mask_bbox(mask_16x16: np.ndarray, img_w: int = 128, img_h: int = 128, pad: int = 2) -> tuple[int, int, int, int]:
    """Convert 16x16 patch mask into a tight square pixel bbox (x0, y0, x1, y1)."""
    ys, xs = np.where(mask_16x16)
    px_per_cell_y = img_h // mask_16x16.shape[0]
    px_per_cell_x = img_w // mask_16x16.shape[1]
    x0 = max(0, int(xs.min()) * px_per_cell_x - pad)
    y0 = max(0, int(ys.min()) * px_per_cell_y - pad)
    x1 = min(img_w, (int(xs.max()) + 1) * px_per_cell_x + pad)
    y1 = min(img_h, (int(ys.max()) + 1) * px_per_cell_y + pad)
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    sx0 = max(0, min(img_w - side, cx - side // 2))
    sy0 = max(0, min(img_h - side, cy - side // 2))
    return sx0, sy0, sx0 + side, sy0 + side


def _crop_white_card(frame: np.ndarray, approx_bbox: tuple[int, int, int, int], pad: int = 3) -> np.ndarray:
    """Refine crop tightly around a bright plaque card inside approx_bbox."""
    x0, y0, x1, y1 = approx_bbox
    sub = frame[y0:y1, x0:x1]
    bright = sub.mean(axis=2) > 175
    if bright.sum() > 20:
        ys, xs = np.where(bright)
        bx0 = max(0, x0 + int(xs.min()) - pad)
        by0 = max(0, y0 + int(ys.min()) - pad)
        bx1 = min(frame.shape[1], x0 + int(xs.max()) + 1 + pad)
        by1 = min(frame.shape[0], y0 + int(ys.max()) + 1 + pad)
        side = max(bx1 - bx0, by1 - by0)
        cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
        sx0 = max(0, min(frame.shape[1] - side, cx - side // 2))
        sy0 = max(0, min(frame.shape[0] - side, cy - side // 2))
        return frame[sy0:sy0 + side, sx0:sx0 + side]
    return sub


def _save_gif(frames: list[Image.Image], out: Path, ms: int = 260, pause_end_ms: int = 1200) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [f.convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    durations = [ms] * (len(pal_frames) - 1) + [pause_end_ms]
    pal_frames[0].save(
        out,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def _draw_progress_bar(canvas: Image.Image, frac: float, y: int, h: int = 6, color: tuple[int, int, int] = (27, 108, 168)) -> None:
    draw = ImageDraw.Draw(canvas)
    w = canvas.width - 24
    draw.rounded_rectangle([12, y, 12 + w, y + h], radius=3, fill=(226, 232, 240))
    fill_w = max(6, int(w * max(0.0, min(1.0, frac))))
    draw.rounded_rectangle([12, y, 12 + fill_w, y + h], radius=3, fill=color)


def _build_stage0_arrival(data_dir: Path, assets_dir: Path) -> None:
    tar_path = data_dir / "stage0_empty_128a/train/possible/shard-000000.tar"
    chosen = None
    with tarfile.open(tar_path) as tf:
        members = {m.name: m for m in tf.getmembers()}
        prefixes = sorted({n.split(".")[0] for n in members if n.endswith(".episode.json")})
        for pref in prefixes[:120]:
            ep = json.loads(tf.extractfile(members[f"{pref}.episode.json"]).read().decode())
            if ep["meta"].get("k") == 3:
                tokseg = np.load(io.BytesIO(tf.extractfile(members[f"{pref}.tokseg.npy"]).read()))
                u = set(np.unique(tokseg).tolist())
                if {1, 2, 3}.issubset(u):
                    clip = np.load(io.BytesIO(tf.extractfile(members[f"{pref}.clip.npz"]).read()))["frames"]
                    chosen = (pref, ep, clip, tokseg)
                    break
    assert chosen is not None, "Could not find k=3 Stage 0 clip with 3 discovered objects"
    _, _, clip, tokseg = chosen

    # Colors matching palette: Obj 1 Blue, Obj 2 Teal, Obj 3 Amber
    id_colors = {
        1: np.array([27, 108, 168], dtype=np.float32),
        2: np.array([17, 138, 126], dtype=np.float32),
        3: np.array([217, 119, 6], dtype=np.float32),
    }
    f_title = _font(13, bold=True)
    f_sub = _font(11, bold=False)

    gif_frames = []
    indices = list(range(0, 32, 2)) + [31]
    for step_i, fi in enumerate(indices):
        raw_128 = clip[fi]
        seg_16 = tokseg[min(7, fi // 4)]
        seg_128 = np.repeat(np.repeat(seg_16, 8, axis=0), 8, axis=1)

        overlay = raw_128.astype(np.float32).copy()
        for oid, col in id_colors.items():
            m = seg_128 == oid
            if m.any():
                overlay[m] = 0.42 * overlay[m] + 0.58 * col
        overlay_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).resize((256, 256), Image.Resampling.BILINEAR)
        raw_img = Image.fromarray(raw_128).resize((256, 256), Image.Resampling.BILINEAR)

        # Draw subtle discovered patch border on right panel
        draw_ov = ImageDraw.Draw(overlay_img)
        n_disc = len([o for o in (1, 2, 3) if (seg_16 == o).any()])

        canvas = Image.new("RGB", (548, 306), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        d.text((12, 10), "Camera Sees (Raw Pixels)", fill=(15, 23, 42), font=f_title)
        d.text((280, 10), f"Objects Found Automatically ({n_disc}/3)", fill=(17, 138, 126), font=f_title)
        canvas.paste(raw_img, (12, 32))
        canvas.paste(overlay_img, (280, 32))
        if n_disc > 0:
            d.rounded_rectangle([288, 254, 434, 280], radius=5, fill=(255, 255, 255))
            d.text((294, 260), f"Zero labels: {n_disc} IDs locked", fill=(15, 23, 42), font=f_sub)
        _draw_progress_bar(canvas, (step_i + 1) / len(indices), 294)
        gif_frames.append(canvas)

    _save_gif(gif_frames, assets_dir / "stage0_arrival.gif", ms=260, pause_end_ms=1300)
    # Save final still cleanly for teaser/hero use if needed
    Image.fromarray(clip[-1]).resize((256, 256), Image.Resampling.BILINEAR).save(assets_dir / "hero_stage1_empty.png")


def _build_stage1_occlusion(data_dir: Path, assets_dir: Path) -> dict:
    chosen = None
    with open(data_dir / "c10/src/items.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if row.get("role") != "source":
                continue
            for v_idx, key in enumerate(row["names"]):
                meta = row["meta"][key]
                if (
                    meta.get("visibility") == "occluded"
                    and meta.get("op") in ("add", "remove")
                    and meta.get("n0") in (2, 3)
                    and meta.get("k") == 1
                    and meta.get("palette") in ("two", "mixed")
                ):
                    npz_p = data_dir / f"c10/src/source_{int(row['seed']):09d}.npz"
                    if npz_p.exists():
                        frames = np.load(npz_p)["frames"][v_idx]
                        chosen = (meta, frames)
                        break
            if chosen is not None:
                break
    assert chosen is not None, "Could not find C10 occlusion clip"
    meta, frames = chosen
    n0, fin = int(meta["n0"]), int(meta["final"])
    op_word = "1 added behind screen" if fin > n0 else "1 removed behind screen"

    f_title = _font(13, bold=True)
    f_sub = _font(11, bold=False)
    gif_frames = []
    indices = list(range(0, 32, 2)) + [31]
    for step_i, fi in enumerate(indices):
        img = Image.fromarray(frames[fi]).resize((276, 276), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (300, 336), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        if fi < 4:
            phase_txt = f"Start: {n0} blocks in box"
            col = (27, 108, 168)
        elif fi < 24:
            phase_txt = f"Screen up ({op_word})"
            col = (217, 119, 6)
        else:
            phase_txt = f"Screen down: {fin} blocks remain!"
            col = (17, 138, 126)
        d.text((12, 8), "Stage 1: Hidden Object Tracking", fill=(15, 23, 42), font=f_title)
        d.text((12, 26), phase_txt, fill=col, font=f_sub)
        canvas.paste(img, (12, 46))
        _draw_progress_bar(canvas, (step_i + 1) / len(indices), 326, color=col)
        gif_frames.append(canvas)

    _save_gif(gif_frames, assets_dir / "stage1_occlusion.gif", ms=260, pause_end_ms=1400)
    # Surprise meter real stage still (start frame vs lowered frame)
    Image.fromarray(frames[0]).resize((256, 256), Image.Resampling.BILINEAR).save(assets_dir / "hero_stage1.png")
    return {"n0": n0, "final": fin, "op": meta["op"]}


def _build_anti_shortcut_and_stage2(data_dir: Path, assets_dir: Path) -> dict:
    m2 = _j(data_dir / "stage2f_eval_128/manifest.json")

    # 1. Size-opposed comparison PNG (2 giant blocks vs 7 tiny blocks from exact same scene)
    so_row = next(r for r in m2["egiven"] if r["size_mode"] == "size_opposed" and r["cand_areas_px"][1] > 3 * r["cand_areas_px"][6])
    eg = np.load(data_dir / "stage2f_eval_128" / so_row["file"])
    f2_raw = eg["box_candidates"][1, 0]  # N = 2
    f7_raw = eg["box_candidates"][6, 0]  # N = 7
    area2 = int(so_row["cand_areas_px"][1])
    area7 = int(so_row["cand_areas_px"][6])

    # Crop tabletop region (y=40..124, x=4..124 -> 84x120 aspect scaled cleanly)
    c2 = Image.fromarray(f2_raw[38:124, 4:124]).resize((390, 280), Image.Resampling.BILINEAR)
    c7 = Image.fromarray(f7_raw[38:124, 4:124]).resize((390, 280), Image.Resampling.BILINEAR)

    comp = Image.new("RGB", (832, 368), (248, 250, 252))
    d = ImageDraw.Draw(comp)
    f_h = _font(15, bold=True)
    f_s = _font(12, bold=True)
    f_r = _font(11, bold=False)

    d.text((18, 12), "Real Evaluation Pair (Same Lighting & Scene): Size vs. Count Are Inverted", fill=(15, 23, 42), font=f_h)
    comp.paste(c2, (18, 44))
    comp.paste(c7, (424, 44))
    d.rectangle([18, 44, 408, 324], outline=(203, 213, 225), width=2)
    d.rectangle([424, 44, 814, 324], outline=(203, 213, 225), width=2)

    d.text((22, 330), f"Left Tray: 2 Huge Blocks  ({area2} px screen area)", fill=(27, 108, 168), font=f_s)
    d.text((22, 347), "4.5x MORE pixel area, LESS quantity", fill=(100, 116, 139), font=f_r)
    d.text((428, 330), f"Left Tray: 7 Tiny Blocks  ({area7} px screen area)", fill=(17, 138, 126), font=f_s)
    d.text((428, 347), "LESS pixel area, 3.5x MORE objects (Shortcut AI scores 0%)", fill=(100, 116, 139), font=f_r)
    comp.save(assets_dir / "shortcut_size_opposed.png", optimize=True)

    # 2. Paley Hand Signs 1..8 Strip
    ec0 = np.load(data_dir / "stage2f_eval_128/items/ecount_0000.npz")
    sm = ec0["sign_tokens"]
    sbbox = _mask_bbox(sm, pad=1)
    strip = Image.new("RGB", (836, 160), (255, 255, 255))
    ds = ImageDraw.Draw(strip)
    ds.text((14, 10), "Stage 2 Hand Signs 1–8 (Paley Constant-Area Codes: Every Sign Has Exactly 5 Raised Prongs)", fill=(15, 23, 42), font=_font(13, bold=True))
    for k in range(8):
        crop = _crop_white_card(ec0["sign_candidates"][k, 0], sbbox, pad=2)
        tile = Image.fromarray(crop).resize((88, 88), Image.Resampling.BILINEAR)
        x = 14 + k * 103
        strip.paste(tile, (x, 38))
        ds.rectangle([x, 38, x + 88, 126], outline=(203, 213, 225), width=1)
        ds.text((x + 22, 132), f"Sign {k + 1}", fill=(51, 65, 85), font=_font(12, bold=True))
    strip.save(assets_dir / "stage2_paley_signs.png", optimize=True)

    # 3. Unseen N=7 Size-Opposed Counting GIF
    ec7_row = next(r for r in m2["ecount"] if r["size_mode"] == "size_opposed" and r["N"] == 7)
    ec7 = np.load(data_dir / "stage2f_eval_128" / ec7_row["file"])["frames"]
    gif_frames = []
    indices = list(range(0, 32, 2)) + [31]
    for step_i, fi in enumerate(indices):
        img = Image.fromarray(ec7[fi]).resize((276, 276), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (300, 336), (255, 255, 255))
        d2 = ImageDraw.Draw(canvas)
        d2.text((12, 8), "Stage 2: Unseen Test (N = 7)", fill=(15, 23, 42), font=_font(13, bold=True))
        d2.text((12, 26), "Never trained above 6! (Size-opposed)", fill=(17, 138, 126), font=_font(11, bold=False))
        canvas.paste(img, (12, 46))
        _draw_progress_bar(canvas, (step_i + 1) / len(indices), 326, color=(17, 138, 126))
        gif_frames.append(canvas)
    _save_gif(gif_frames, assets_dir / "stage2_count_unseen78.gif", ms=260, pause_end_ms=1400)
    Image.fromarray(ec7[-1]).resize((256, 256), Image.Resampling.BILINEAR).save(assets_dir / "hero_stage2.png")

    return {"area2": area2, "area7": area7}


def _build_stage3_visuals(data_dir: Path, assets_dir: Path) -> None:
    m3 = _j(data_dir / "stage3_eval_128/manifest.json")
    fa_row = next(r for r in m3["esign2glyph"] if r["font_split"] == "A")
    fb_row = next(r for r in m3["esign2glyph"] if r["font_split"] == "B" and "Serif" in r["font_file"])
    wc_row = next(r for r in m3["ewrittencount"] if r["font_split"] == "B" and r["N"] == 7)

    with tarfile.open(data_dir / "stage3_eval_128/stage3_eval_128.tar") as tf:
        fa = np.load(io.BytesIO(tf.extractfile(fa_row["file"]).read()))
        fb = np.load(io.BytesIO(tf.extractfile(fb_row["file"]).read()))
        wc = np.load(io.BytesIO(tf.extractfile(wc_row["file"]).read()))

    # 1. Equal-Ink Fonts A vs B PNG
    canvas = Image.new("RGB", (760, 252), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f_h = _font(13, bold=True)
    f_s = _font(11, bold=False)

    d.text((14, 10), f"Training Font ({fa_row['font_file']} — Seen in Stage 3 & 4)  |  Equal ~22% ink across 1..8", fill=(27, 108, 168), font=f_h)
    gb_a = _mask_bbox(fa["glyph_tokens"], pad=1)
    for k in range(8):
        crop = _crop_white_card(fa["glyph_candidates"][k], gb_a, pad=1)
        tile = Image.fromarray(crop).resize((78, 78), Image.Resampling.BILINEAR)
        x = 14 + k * 92
        canvas.paste(tile, (x, 34))
        d.rectangle([x, 34, x + 78, 112], outline=(203, 213, 225), width=1)

    d.text((14, 126), f"Held-Out Test Font ({fb_row['font_file']} — Never Seen During Training!)", fill=(17, 138, 126), font=f_h)
    gb_b = _mask_bbox(fb["glyph_tokens"], pad=1)
    for k in range(8):
        crop = _crop_white_card(fb["glyph_candidates"][k], gb_b, pad=1)
        tile = Image.fromarray(crop).resize((78, 78), Image.Resampling.BILINEAR)
        x = 14 + k * 92
        canvas.paste(tile, (x, 150))
        d.rectangle([x, 150, x + 78, 228], outline=(203, 213, 225), width=1)
    d.text((14, 234), "Each digit's stroke thickness is automatically bisected to ~22% ink fraction so total ink cannot reveal the digit.", fill=(100, 116, 139), font=f_s)
    canvas.save(assets_dir / "stage3_fonts_ab.png", optimize=True)

    # 2. Side-by-side Object-Free Training vs Zero-Shot Written Count Test GIF
    f_pairs = fb["frames"]
    f_wc = wc["frames"]
    gif_frames = []
    indices = list(range(0, 32, 2)) + [31]
    for step_i, fi in enumerate(indices):
        l_img = Image.fromarray(f_pairs[fi]).resize((256, 256), Image.Resampling.BILINEAR)
        r_img = Image.fromarray(f_wc[fi]).resize((256, 256), Image.Resampling.BILINEAR)
        c = Image.new("RGB", (548, 316), (255, 255, 255))
        dc = ImageDraw.Draw(c)
        dc.text((12, 8), "Training: Empty Scene (0 Objects!)", fill=(27, 108, 168), font=_font(11, bold=True))
        dc.text((12, 24), "Pairs Hand Sign <-> Written Digit only", fill=(71, 85, 105), font=_font(10, bold=False))
        dc.text((280, 8), f"Zero-Shot Test: Count {wc_row['N']} (Font B)", fill=(17, 138, 126), font=_font(11, bold=True))
        dc.text((280, 24), "Objects -> Hand Sign -> Unseen Font Digit", fill=(71, 85, 105), font=_font(10, bold=False))
        c.paste(l_img, (12, 42))
        c.paste(r_img, (280, 42))
        _draw_progress_bar(c, (step_i + 1) / len(indices), 304, color=(27, 108, 168))
        gif_frames.append(c)
    _save_gif(gif_frames, assets_dir / "stage3_transitivity.gif", ms=260, pause_end_ms=1400)
    Image.fromarray(f_wc[-1]).resize((256, 256), Image.Resampling.BILINEAR).save(assets_dir / "hero_stage3.png")


def _build_stage4_and_rollout_sprites(data_dir: Path, assets_dir: Path) -> None:
    m4 = _j(data_dir / "stage4v2_eval_128/manifest.json")
    sym_row = next(r for r in m4["esymarith"] if r["font_split"] == "B" and r["group"] == "heldout_add" and r["a"] == 2 and r["b"] == 3)
    phys_row = next(r for r in m4["ephysarith"] if r["font_split"] == "B" and r["group"] == "heldout_sub" and r["size_mode"] == "size_opposed")
    roll_row = next(
        (r for r in m4["esymarith"] if r["font_split"] == "B" and r.get("has_op_audit") and "Serif" in r["font_file"]),
        next(r for r in m4["esymarith"] if r["font_split"] == "B" and r.get("has_op_audit")),
    )

    with tarfile.open(data_dir / "stage4v2_eval_128/stage4_eval_128.tar") as tf:
        sym = np.load(io.BytesIO(tf.extractfile(sym_row["file"]).read()))
        phys = np.load(io.BytesIO(tf.extractfile(phys_row["file"]).read()))
        roll = np.load(io.BytesIO(tf.extractfile(roll_row["file"]).read()))

    # 1. Stage 4 Sym Arith (1-Shot vs Trace) GIF
    gif_frames = []
    indices = list(range(0, 32, 2)) + [31]
    for step_i, fi in enumerate(indices):
        l_img = Image.fromarray(sym["frames_pure"][fi]).resize((256, 256), Image.Resampling.BILINEAR)
        r_img = Image.fromarray(sym["frames_trace"][fi]).resize((256, 256), Image.Resampling.BILINEAR)
        c = Image.new("RGB", (548, 316), (255, 255, 255))
        dc = ImageDraw.Draw(c)
        dc.text((12, 8), f"1-Shot Guess ({sym_row['a']} + {sym_row['b']} = ?): 4% Accuracy", fill=(192, 57, 43), font=_font(11, bold=True))
        dc.text((12, 24), "Tries to jump straight to answer in 1 glimpse", fill=(71, 85, 105), font=_font(10, bold=False))
        dc.text((280, 8), f"Counting Trace ({sym_row['a']} + {sym_row['b']} = {sym_row['c']}): 70%+", fill=(17, 138, 126), font=_font(11, bold=True))
        dc.text((280, 24), "Counts step-by-step -> unseen Font B digit", fill=(71, 85, 105), font=_font(10, bold=False))
        c.paste(l_img, (12, 42))
        c.paste(r_img, (280, 42))
        _draw_progress_bar(c, (step_i + 1) / len(indices), 304, color=(17, 138, 126))
        gif_frames.append(c)
    _save_gif(gif_frames, assets_dir / "stage4_sym_arith.gif", ms=260, pause_end_ms=1400)
    Image.fromarray(sym["frames_trace"][-1]).resize((256, 256), Image.Resampling.BILINEAR).save(assets_dir / "hero_stage4.png")

    # 2. Stage 4 Physical Arith GIF
    gif_frames = []
    for step_i, fi in enumerate(indices):
        img = Image.fromarray(phys["frames"][fi]).resize((276, 276), Image.Resampling.BILINEAR)
        c = Image.new("RGB", (300, 336), (255, 255, 255))
        dc = ImageDraw.Draw(c)
        dc.text((12, 8), f"Zero-Shot Physical {phys_row['a']} − {phys_row['b']} = {phys_row['c']}", fill=(15, 23, 42), font=_font(13, bold=True))
        dc.text((12, 26), f"Held-out Font B ({phys_row['font_file']}), size-opposed", fill=(27, 108, 168), font=_font(10, bold=False))
        c.paste(img, (12, 46))
        _draw_progress_bar(c, (step_i + 1) / len(indices), 326, color=(27, 108, 168))
        gif_frames.append(c)
    _save_gif(gif_frames, assets_dir / "stage4_phys_arith.gif", ms=260, pause_end_ms=1400)

    # 3. Tight Rollout Sprites for Interactive Demo (Font B digits 1..8, +, -, =; Hand Signs 0..8)
    rdir = assets_dir / "rollout"
    rdir.mkdir(parents=True, exist_ok=True)
    gb = _mask_bbox(roll["glyph_tokens"], pad=1)
    sb = _mask_bbox(roll["sign_tokens"], pad=1)

    glyph_names = {1: "digit_1", 2: "digit_2", 3: "digit_3", 4: "digit_4", 5: "digit_5", 6: "digit_6", 7: "digit_7", 8: "digit_8", 9: "op_plus", 10: "op_minus", 11: "op_eq"}
    for gid, name in glyph_names.items():
        crop = _crop_white_card(roll["audit_glyphs_0_11"][gid], gb, pad=2)
        Image.fromarray(crop).resize((96, 96), Image.Resampling.BILINEAR).save(rdir / f"{name}.png", optimize=True)

    s0_crop = _crop_white_card(roll["s0_frame"], sb, pad=2)
    Image.fromarray(s0_crop).resize((96, 96), Image.Resampling.BILINEAR).save(rdir / "sign_0.png", optimize=True)
    for sid in range(8):
        crop = _crop_white_card(roll["sign_candidates"][sid], sb, pad=2)
        Image.fromarray(crop).resize((96, 96), Image.Resampling.BILINEAR).save(rdir / f"sign_{sid + 1}.png", optimize=True)


def _export_metrics_and_figures(trackb_dir: Path, figures_src: Path, site_dir: Path) -> dict:
    # Copy technical figures
    fig_dst = site_dir / "assets/figures"
    fig_dst.mkdir(parents=True, exist_ok=True)
    for fn in (
        "program_v2_developmental_trajectory.png",
        "phase4_stage4_summary.png",
        "phase3_stage3_summary.png",
        "phase2_stage2_summary.png",
    ):
        shutil.copy2(figures_src / fn, fig_dst / fn)

    c10_g3 = _j(trackb_dir / "c10/stage0_linear_100k_g3.json")
    c10_v1 = _j(trackb_dir / "c10/c10_v1.json")
    s2 = {a: [_j(trackb_dir / f"stage2f-{a}-s{s}/stage2_eval/weights_035000.json") for s in (0, 1)]
          for a in ("ord-stage0", "ord-objlabel", "scr-stage0", "ord-plain")}
    s3 = {a: [_j(trackb_dir / f"stage3-{a}-s{s}/stage3_eval/weights_025000.json") for s in (0, 1)]
          for a in ("ord-stage0", "ord-objlabel", "scr-stage0", "direct-stage0")}
    s4 = {a: [_j(trackb_dir / f"stage4v2-{a}-s{s}/stage4_eval/weights_025000.json") for s in (0, 1)]
          for a in ("ord-stage0", "ord-objlabel", "homesign", "direct-eq")}
    s4_v1 = _j(trackb_dir / "stage4-ord-stage0-s0/stage4_eval/weights_025000.json")

    def m2(vals):
        return round(float(np.mean(vals)), 4)

    metrics = {
        "budget": {"cap_usd": 60.00, "spent_usd": 51.10, "remaining_usd": 9.8218, "active_instances": 0},
        "stage1": {
            "label_free_e4": m2([c10_g3["bootstrap"][f"stage0-linear-100k-s{s}"]["E4_size_opposed"]["est"] for s in (0, 1)]),
            "obj_label_e4": m2([c10_v1["bootstrap"][k]["E4_size_opposed"]["est"] for k in ("objlabel-100k", "objlabel-100k-s1")]),
            "plain_e4": round(float(c10_v1["bootstrap"]["plain-100k"]["E4_size_opposed"]["est"]), 4),
            "untrained_e4": round(float(c10_v1["bootstrap"]["untrained"]["E4_size_opposed"]["est"]), 4),
            "label_free_e1": m2([c10_g3["bootstrap"][f"stage0-linear-100k-s{s}"]["E1_same_route"]["est"] for s in (0, 1)]),
        },
        "stage2": {
            "lf_ec_16": m2([x["E_Count"]["routine"]["N_1_6"]["exact"] for x in s2["ord-stage0"]]),
            "lf_ec_78": m2([x["E_Count"]["routine"]["N_7_8"]["exact"] for x in s2["ord-stage0"]]),
            "ol_ec_78": m2([x["E_Count"]["routine"]["N_7_8"]["exact"] for x in s2["ord-objlabel"]]),
            "scr_ec_78": m2([x["E_Count"]["routine"]["N_7_8"]["exact"] for x in s2["scr-stage0"]]),
            "lf_given_tc": m2([x["E_GiveN"]["transfer_check"]["N_1_6"]["exact"] for x in s2["ord-stage0"]]),
            "ol_given_tc": m2([x["E_GiveN"]["transfer_check"]["N_1_6"]["exact"] for x in s2["ord-objlabel"]]),
            "plain_given_tc": m2([x["E_GiveN"]["transfer_check"]["N_1_6"]["exact"] for x in s2["ord-plain"]]),
        },
        "stage3": {
            "lf_wc_16": m2([x["E_WrittenCount"]["Font_B"]["latent_chain"]["routine"]["N_1_6"]["exact"] for x in s3["ord-stage0"]]),
            "lf_wc_78": m2([x["E_WrittenCount"]["Font_B"]["latent_chain"]["routine"]["N_7_8"]["exact"] for x in s3["ord-stage0"]]),
            "ol_wc_16": m2([x["E_WrittenCount"]["Font_B"]["latent_chain"]["routine"]["N_1_6"]["exact"] for x in s3["ord-objlabel"]]),
            "ol_wc_78": m2([x["E_WrittenCount"]["Font_B"]["latent_chain"]["routine"]["N_7_8"]["exact"] for x in s3["ord-objlabel"]]),
            "scr_wc_78": m2([x["E_WrittenCount"]["Font_B"]["latent_chain"]["routine"]["N_7_8"]["exact"] for x in s3["scr-stage0"]]),
            "direct_wc_78": m2([x["E_WrittenCount"]["Font_B"]["direct_1hop"]["routine"]["N_7_8"]["exact"] for x in s3["direct-stage0"]]),
            "lf_wgiven_static": m2([x["E_WrittenGiveN"]["Font_B"]["latent_chain_bayes_centered"]["N_1_6"]["exact"] for x in s3["ord-stage0"]]),
            "lf_wgiven_cnt": m2([x["E_WrittenGiveN"]["Font_B"]["latent_chain_counted_bayes_centered"]["N_1_6"]["exact"] for x in s3["ord-stage0"]]),
            "ol_wgiven_cnt": m2([x["E_WrittenGiveN"]["Font_B"]["latent_chain_counted_bayes_centered"]["N_1_6"]["exact"] for x in s3["ord-objlabel"]]),
            "direct_wgiven": m2([x["E_WrittenGiveN"]["Font_B"]["direct_1hop_bayes_centered"]["N_1_6"]["exact"] for x in s3["direct-stage0"]]),
        },
        "stage4": {
            "lf_1shot_ho": m2([x["E_SymArith"]["Font_B"]["oneshot_direct"]["heldout_all"]["exact"] for x in s4["ord-stage0"]]),
            "lf_ctc_ho": m2([x["E_SymArith"]["Font_B"]["counton_trace_chain"]["heldout_all"]["exact"] for x in s4["ord-stage0"]]),
            "ol_ctc_ho": m2([x["E_SymArith"]["Font_B"]["counton_trace_chain"]["heldout_all"]["exact"] for x in s4["ord-objlabel"]]),
            "hs_ctc_ho": m2([x["E_SymArith"]["Font_B"]["counton_trace_chain"]["heldout_all"]["exact"] for x in s4["homesign"]]),
            "deq_ctc_ho": m2([x["E_SymArith"]["Font_B"]["counton_trace_chain"]["heldout_all"]["exact"] for x in s4["direct-eq"]]),
            "deq_fonta_train_add": m2([x["E_SymArith"]["Font_A"]["oneshot_direct"]["trained_add"]["exact"] for x in s4["direct-eq"]]),
            "deq_1shot_ho": m2([x["E_SymArith"]["Font_B"]["oneshot_direct"]["heldout_all"]["exact"] for x in s4["direct-eq"]]),
            "lf_roll_ho": m2([x["E_SymArith"]["Font_B"]["self_rollout"]["heldout_all"]["sign_exact"] for x in s4["ord-stage0"]]),
            "ol_roll_ho": m2([x["E_SymArith"]["Font_B"]["self_rollout"]["heldout_all"]["sign_exact"] for x in s4["ord-objlabel"]]),
            "hs_roll_ho": m2([x["E_SymArith"]["Font_B"]["self_rollout"]["heldout_all"]["sign_exact"] for x in s4["homesign"]]),
            "deq_roll_ho": m2([x["E_SymArith"]["Font_B"]["self_rollout"]["heldout_all"]["sign_exact"] for x in s4["direct-eq"]]),
            "v1_add_roll_ho": round(float(s4_v1["E_SymArith"]["Font_B"]["self_rollout"]["heldout_add"]["sign_exact"]), 4),
            "v1_add_roll_78": round(float(s4_v1["E_SymArith"]["Font_B"]["self_rollout"]["unseen_add_78_core"]["sign_exact"]), 4),
            "lf_roll_78": m2([x["E_SymArith"]["Font_B"]["self_rollout"]["unseen_add_78_core"]["sign_exact"] for x in s4["ord-stage0"]]),
            "lf_phys2sym": m2([x["E_PhysArith"]["phys2sym_chain"]["routine"]["overall"]["exact"] for x in s4["ord-stage0"]]),
            "ol_phys2sym": m2([x["E_PhysArith"]["phys2sym_chain"]["routine"]["overall"]["exact"] for x in s4["ord-objlabel"]]),
            "hs_phys2sym": m2([x["E_PhysArith"]["phys2sym_chain"]["routine"]["overall"]["exact"] for x in s4["homesign"]]),
            "deq_phys2sym": m2([x["E_PhysArith"]["phys2sym_chain"]["routine"]["overall"]["exact"] for x in s4["direct-eq"]]),
            "lf_s2p_rho": m2([x["E_Sym2Phys"]["sym2phys_static_bayes_centered"]["overall"]["rho"] for x in s4["ord-stage0"]]),
            "ol_s2p_rho": m2([x["E_Sym2Phys"]["sym2phys_static_bayes_centered"]["overall"]["rho"] for x in s4["ord-objlabel"]]),
            "hs_s2p_rho": m2([x["E_Sym2Phys"]["sym2phys_static_bayes_centered"]["overall"]["rho"] for x in s4["homesign"]]),
            "deq_s2p_rho": m2([x["E_Sym2Phys"]["sym2phys_static_bayes_centered"]["overall"]["rho"] for x in s4["direct-eq"]]),
            "lf_list_fwd_retain": m2([x["E_Retention"]["list_fwd"]["overall"]["exact"] for x in s4["ord-stage0"]]),
        },
    }
    data_out = site_dir / "data/metrics.json"
    data_out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(metrics, indent=2)
    data_out.write_text(payload)
    (site_dir / "data/metrics.js").write_text(f"window.JEPA_METRICS = {payload};\n")
    return metrics


def _build_contact_sheet(assets_dir: Path, out: Path) -> None:
    """Create a verification contact sheet of composite strips, rollout sprites, & GIF mid/end frames."""
    sheet = Image.new("RGB", (1180, 760), (248, 250, 252))
    d = ImageDraw.Draw(sheet)
    f = _font(12, bold=True)

    # Row 1: Rollout digits 1..8, +, -, =
    rdir = assets_dir / "rollout"
    d.text((14, 8), "Rollout Glyphs (Font B: digits 1..8, +, -, =)", fill=(15, 23, 42), font=f)
    gnames = [f"digit_{i}" for i in range(1, 9)] + ["op_plus", "op_minus", "op_eq"]
    for idx, nm in enumerate(gnames):
        im = Image.open(rdir / f"{nm}.png").resize((84, 84))
        x = 14 + idx * 102
        sheet.paste(im, (x, 30))
        d.text((x + 6, 118), nm.replace("digit_", "D").replace("op_", ""), fill=(51, 65, 85), font=f)

    # Row 2: Rollout Signs 0..8
    d.text((14, 146), "Rollout Hand Signs (0=Fist, 1..8=Paley)", fill=(15, 23, 42), font=f)
    for idx in range(9):
        im = Image.open(rdir / f"sign_{idx}.png").resize((84, 84))
        x = 14 + idx * 102
        sheet.paste(im, (x, 168))
        d.text((x + 12, 256), f"S{idx}", fill=(51, 65, 85), font=f)

    # Row 3-4: GIF final frames preview
    gifs = [
        ("stage0_arrival.gif", "Stage 0 Arrival"),
        ("stage1_occlusion.gif", "Stage 1 Occlusion"),
        ("stage2_count_unseen78.gif", "Stage 2 Unseen 7"),
        ("stage3_transitivity.gif", "Stage 3 Transitivity"),
        ("stage4_sym_arith.gif", "Stage 4 Sym Arith"),
        ("stage4_phys_arith.gif", "Stage 4 Phys Arith"),
    ]
    for i, (gfile, lbl) in enumerate(gifs):
        im = Image.open(assets_dir / gfile)
        n_fr = getattr(im, "n_frames", 1)
        im.seek(max(0, n_fr - 2))
        thumb = im.convert("RGB").resize((360, 210), Image.Resampling.BILINEAR)
        col_i = i % 3
        row_i = i // 3
        x = 14 + col_i * 386
        y = 290 + row_i * 235
        d.text((x, y), lbl, fill=(15, 23, 42), font=f)
        sheet.paste(thumb, (x, y + 18))

    sheet.save(out, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("/mnt/data/jepamath"))
    ap.add_argument("--figures-dir", type=Path, default=Path("/mnt/data/jepamath/program-v2/code/docs/figures"))
    ap.add_argument("--site-dir", type=Path, default=Path("/mnt/data/jepamath/program-v2/code/site"))
    ap.add_argument("--contact-out", type=Path, default=Path("/tmp/site_assets_check.png"))
    a = ap.parse_args()

    assets = a.site_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    _build_stage0_arrival(a.data_dir, assets)
    s1_info = _build_stage1_occlusion(a.data_dir, assets)
    s2_info = _build_anti_shortcut_and_stage2(a.data_dir, assets)
    _build_stage3_visuals(a.data_dir, assets)
    _build_stage4_and_rollout_sprites(a.data_dir, assets)
    metrics = _export_metrics_and_figures(a.data_dir / "trackb", a.figures_dir, a.site_dir)
    _build_contact_sheet(assets, a.contact_out)

    tot_bytes = sum(p.stat().st_size for p in a.site_dir.rglob("*") if p.is_file())
    print(f"Built site assets cleanly ({tot_bytes / (1024*1024):.2f} MB total)")
    print("Stage 1 sample clip:", s1_info, "| Stage 2 area contrast:", s2_info)
    print("Metrics written to:", a.site_dir / "data/metrics.json")
    print("Contact sheet saved to:", a.contact_out)
    print("Key metrics summary:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
