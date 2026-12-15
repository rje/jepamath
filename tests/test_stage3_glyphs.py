"""Tests for Stage 3 3D GlyphCard, equal-ink SDF, multi-mix PossibleClips, invariants, and tar eval."""

from __future__ import annotations

import argparse
import io
import itertools
import json
import os
import sys

import numpy as np
import pytest
import torch
import webdataset as wds

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_stage3  # noqa: E402
from jepagen.stage3 import (  # noqa: E402
    generate_direct_train, generate_eval, generate_glyph_train,
    render_glyph_pair_episode,
)
from jepagen.symworld import (  # noqa: E402
    FONT_A_FILES, FONT_B_FILES, SEG_GLYPH, SymSceneConfig, SymWorldRenderer,
    _resolve_font_path, enable_cpu_egl, glyph_token_mask, make_glyph_textures,
    measure_glyph_ink_and_l2, render_glyph_candidates, render_glyph_texture,
    sample_glyph_style, sample_sym_scene, sign_token_mask, tray_token_mask,
)
from jepatrain.data import PossibleClips, parse_mix_specs, token_seg  # noqa: E402


def _make_wds(root: str, tag: str, per: int, val: int) -> str:
    d = os.path.join(root, "train", "possible")
    os.makedirs(d, exist_ok=True)
    with wds.TarWriter(os.path.join(d, f"{tag}-000.tar")) as w:
        for i in range(per):
            buf = io.BytesIO()
            np.savez_compressed(buf, frames=np.full((4, 8, 8, 3), val, np.uint8))
            w.write({"__key__": f"{tag}-{i}", "clip.npz": buf.getvalue()})
    return root


def test_possible_clips_multi_mix_and_unlabelled(tmp_path):
    main = _make_wds(str(tmp_path / "main"), "m", 40, 10)
    mix1 = _make_wds(str(tmp_path / "mix1"), "x1", 20, 100)
    mix2 = _make_wds(str(tmp_path / "mix2"), "x2", 20, 200)

    ds = PossibleClips(
        main, set(), 8, buffer=16, seed=7,
        mix_data=f"{mix1},{mix2}", mix_frac="0.35,0.10",
    )
    vals = [int(c[0, 0, 0, 0]) for c in itertools.islice(iter(ds), 2000)]
    assert set(vals) == {10, 100, 200}
    assert 0.29 < vals.count(100) / len(vals) < 0.41
    assert 0.06 < vals.count(200) / len(vals) < 0.14

    ds_unlab = PossibleClips(
        main, set(), 8, buffer=4, seed=1, tokseg=True,
        mix_data=f"{mix1},{mix2}", mix_frac="0.2,0.1",
        allow_unlabelled=True, tokseg_shape=(8, 16, 16),
    )
    clip, seg = next(iter(ds_unlab))
    assert clip.shape == (4, 8, 8, 3)
    assert seg.shape == (8, 16, 16) and int(seg.sum()) == 0

    with pytest.raises(ValueError):
        parse_mix_specs(f"{mix1},{mix2}", "0.5")
    with pytest.raises(ValueError):
        parse_mix_specs(f"{mix1},{mix2}", "0.6,0.4")


def test_fonts_disjoint_and_equal_ink_l2():
    enable_cpu_egl()
    assert set(FONT_A_FILES).isdisjoint(set(FONT_B_FILES))
    for ff in FONT_A_FILES + FONT_B_FILES:
        assert os.path.isfile(_resolve_font_path(ff))

    # Pure 64x64 SDF equal-ink check across Font A and Font B (quantized uint8 spread < 0.5%)
    pooled_inks, pooled_ks = [], []
    for ff in (FONT_A_FILES[0], FONT_A_FILES[3], FONT_B_FILES[0], FONT_B_FILES[4]):
        inks = []
        for d in range(1, 9):
            img = render_glyph_texture(d, font_file=ff)
            # bg is 0.94..0.96 -> ink pixel fraction from darkness
            bg = float(img.max())
            fg = float(img.min())
            dark = np.clip((bg - img.mean(-1)) / max(1.0, bg - fg), 0.0, 1.0).mean()
            inks.append(float(dark))
        arr = np.asarray(inks)
        assert arr.std() / arr.mean() < 0.04
        assert float(arr.max() - arr.min()) < 0.005
        pooled_inks.extend(inks)
        pooled_ks.extend(range(1, 9))
    assert abs(np.corrcoef(np.asarray(pooled_inks), np.asarray(pooled_ks))[0, 1]) < 0.15

    # Full 128x128 rendered MuJoCo equal-ink & L2 across splits A and B
    for fs in ("A", "B"):
        inks, ks, l2_toks, l2_plqs = [], [], [], []
        for s in range(6):
            rng = np.random.default_rng(50 + s)
            scene, phys = sample_sym_scene(rng, SymSceneConfig(), include_glyph=True)
            gm = glyph_token_mask(scene.camera)
            px_mask = np.kron(gm, np.ones((8, 8), dtype=bool))
            r0 = SymWorldRenderer(scene, [], phys, show_glyph_plaque=True)
            try:
                r0.step_to(0.05)
                _, seg0 = r0.render_frame()
            finally:
                r0.close()
            plq_mask = (seg0 == SEG_GLYPH) & px_mask
            st = sample_glyph_style(rng, fs, jitter=True)
            tex = make_glyph_textures(st)
            cands = render_glyph_candidates(scene, [], phys, tex, glyph_ids=tuple(range(0, 9)))
            fracs, mt, mp = measure_glyph_ink_and_l2(cands, plq_mask, px_mask)
            inks.extend(fracs)
            ks.extend(range(1, 9))
            l2_toks.append(mt)
            l2_plqs.append(mp)
        arr = np.asarray(inks)
        assert arr.std() / arr.mean() < 0.08
        assert abs(np.corrcoef(arr, np.asarray(ks))[0, 1]) < 0.15
        assert np.mean(l2_toks) > 0.10 and np.mean(l2_plqs) > 0.10


def test_glyph_token_mask_non_overlap_and_seg_255():
    enable_cpu_egl()
    rng = np.random.default_rng(123)
    scene, phys = sample_sym_scene(rng, SymSceneConfig(), include_glyph=True)
    gm = glyph_token_mask(scene.camera)
    sm = sign_token_mask(scene.camera)
    bm = tray_token_mask(scene.camera, scene.box)
    hm = tray_token_mask(scene.camera, scene.hopper)

    assert SEG_GLYPH == 255
    assert gm.sum() >= 12
    assert (gm & sm).sum() == 0
    assert (gm & bm).sum() == 0
    assert (gm & hm).sum() == 0

    r = SymWorldRenderer(scene, [], phys, show_glyph_plaque=True, glyph_schedule=[(0.0, 8.0, 4)])
    try:
        r.step_to(0.25)
        _, seg = r.render_frame()
    finally:
        r.close()
    assert SEG_GLYPH in np.unique(seg)
    # token_seg only keeps 1..250 -> SEG_GLYPH (255) never pollutes object IDs
    seg_vid = np.broadcast_to(seg[None], (8, 128, 128))
    assert int(token_seg(seg_vid, 128, 8, 4).sum()) == 0


def test_stage3_glyph_pair_invariants():
    enable_cpu_egl()
    for d in ("sign2glyph", "glyph2sign"):
        fr_nodelay, m0 = render_glyph_pair_episode(101, k=5, direction=d, font_split="A", delay=False)
        fr_delay, m1 = render_glyph_pair_episode(101, k=5, direction=d, font_split="A", delay=True)
        fr_other, _ = render_glyph_pair_episode(101, k=2, direction=d, font_split="A", delay=False)
        assert fr_nodelay.shape == (32, 128, 128, 3)
        assert m0["n_objects"] == 0 and m1["n_objects"] == 0
        # Slots 0..3 match, slots 4..5 (frames 16..23) reflect delay reset, slots 6..7 differ across k=5 vs k=2
        assert np.array_equal(fr_nodelay[:16], fr_delay[:16])
        assert float(np.abs(fr_nodelay[18].astype(float) - fr_delay[18].astype(float)).mean()) > 0.5
        assert float(np.abs(fr_nodelay[28].astype(float) - fr_other[28].astype(float)).mean()) > 1.0


def test_stage3_train_datasets_invariants(tmp_path, monkeypatch):
    enable_cpu_egl()
    monkeypatch.setattr("jepagen.stage3.check_disk", lambda *a, **kw: None)
    g_dir = str(tmp_path / "g_train")
    d_dir = str(tmp_path / "d_train")
    generate_glyph_train(g_dir, 350_000, 350_012, workers=2)
    generate_direct_train(d_dir, 370_000, 370_012, workers=2)

    g_metas = [json.loads(s["meta.json"]) for s in wds.WebDataset(os.path.join(g_dir, "train", "possible", "shard-000000.tar"))]
    d_metas = [json.loads(s["meta.json"]) for s in wds.WebDataset(os.path.join(d_dir, "train", "possible", "shard-000000.tar"))]
    assert len(g_metas) == 12 and len(d_metas) == 12
    assert all(m["n_objects"] == 0 and m["font_file"] in FONT_A_FILES for m in g_metas)
    assert {m["kind"] for m in g_metas} == {"sign2glyph", "glyph2sign"}
    assert all(1 <= m["N"] <= 6 and m["sign_always_zero"] is True and m["font_file"] in FONT_A_FILES for m in d_metas)
    assert {m["kind"] for m in d_metas} == {"direct_count", "direct_given"}


def test_stage3_eval_tar_audit_and_smoke(tmp_path):
    enable_cpu_egl()
    eval_dir = str(tmp_path / "s3_eval")
    man = generate_eval(eval_dir, eval_seed_start=450_000, workers=6, eval_scale=0.05)

    files = sorted(os.listdir(eval_dir))
    assert files == ["manifest.json", "preview_stage3_glyphs.png", "stage3_eval_128.tar"]
    assert len(man["ewrittencount"]) == 32 and len(man["ewrittengiven"]) == 32

    audit_res = eval_stage3.evaluate_stage3(argparse.Namespace(
        run="", weights="untrained", eval_dir=eval_dir, out="", name="audit", device="cpu",
        boot=10, limit=0, audit_only=True,
    ))
    assert audit_res["shortcut_audit"]["passed"] is True

    # Untrained fast CPU smoke test covering every evaluation branch including tar access & counted Give-N
    tiny_run = tmp_path / "tiny_run"
    tiny_run.mkdir()
    (tiny_run / "args.json").write_text(json.dumps({
        "res": 128, "patch": 8, "dim": 64, "depth": 1, "pred_dim": 32, "pred_depth": 1,
    }))
    smoke = eval_stage3.evaluate_stage3(argparse.Namespace(
        run=str(tiny_run), weights="untrained", eval_dir=eval_dir, out="", name="smoke",
        device="cpu", boot=10, limit=0, audit_only=False,
    ))
    assert smoke["shortcut_audit"]["passed"] is True
    assert set(smoke["E_Sign2Glyph"]) == {"Font_A", "Font_B"}
    assert set(smoke["E_Glyph2Sign"]) == {"Font_A", "Font_B"}
    assert set(smoke["E_WrittenCount"]["Font_B"]) == {"latent_chain", "direct_1hop", "stage2_retain"}
    assert "latent_chain_bayes_centered" in smoke["E_WrittenGiveN"]["Font_B"]
    assert "latent_chain_counted_bayes_centered" in smoke["E_WrittenGiveN"]["Font_B"]
    assert "latent_chain_counted_bayes_margin" in smoke["E_WrittenGiveN"]["Font_B"]
    assert "latent_chain_counted_raw" not in smoke["E_WrittenGiveN"]["Font_B"]
    assert set(smoke["E_GlyphList"]) == {"latent_chain_list2glyph", "direct_1hop_glyph_list", "stage2_elist_retain"}


def test_eval_stage3_import_does_not_touch_cuda_or_mujoco():
    import subprocess
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": "src"}
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    code = (
        "import os, sys; sys.path.insert(0, 'scripts'); import eval_stage3; "
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0', os.environ.get('CUDA_VISIBLE_DEVICES'); "
        "assert 'mujoco' not in sys.modules, 'mujoco imported'; "
        "assert 'jepagen.symworld' not in sys.modules, 'symworld imported'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=repo_root, env=env, check=True)
