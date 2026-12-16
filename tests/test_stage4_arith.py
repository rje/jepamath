"""Tests for Stage 4 operator glyphs, pair splits, arithmetic data/eval builders, and evaluator."""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import subprocess
import sys

import numpy as np
import torch
import webdataset as wds

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_stage4  # noqa: E402
from jepagen.glyph_fonts import FONT_A_FILES, FONT_B_FILES  # noqa: E402
from jepagen.stage4 import (  # noqa: E402
    HELD_ADD, HELD_SUB, TRAIN_ADD, TRAIN_SUB, UNSEEN_ADD_78, UNSEEN_ADD_78_CORE,
    UNSEEN_SUB_78, _generate_train_wds, generate_eval, render_list_bwd_episode,
    render_phys_arith_episode, render_sym_arith_episode, render_sym2phys_eval,
)
from jepagen.symworld import (  # noqa: E402
    GLYPH_EQ, GLYPH_MINUS, GLYPH_PLUS, SEG_GLYPH, SymSceneConfig, SymWorldRenderer,
    enable_cpu_egl, glyph_token_mask, make_glyph_textures, measure_glyph_ink_and_l2,
    render_glyph_candidates, render_glyph_texture, sample_glyph_style, sample_sym_scene,
)


def test_operator_glyphs_all_12_fonts():
    enable_cpu_egl()
    all_fonts = FONT_A_FILES + FONT_B_FILES
    assert len(all_fonts) == 12

    for ff in all_fonts:
        inks = []
        imgs = {}
        for gid in range(1, 12):
            img = render_glyph_texture(gid, font_file=ff)
            assert img.shape == (64, 64, 3) and img.dtype == np.uint8
            assert int(img.min()) < 120, f"blank glyph {gid} in {ff}"
            bg = float(img.max())
            fg = float(img.min())
            dark = float(np.clip((bg - img.mean(-1)) / max(1.0, bg - fg), 0.0, 1.0).mean())
            assert abs(dark - 0.24) <= 0.015, f"ink={dark:.4f} out of range for gid={gid} font={ff}"
            inks.append(dark)
            imgs[gid] = img.astype(np.float32) / 255.0

        # Operators +, -, = must be cleanly distinct from one another (catches tofu boxes)
        for a, b in ((GLYPH_PLUS, GLYPH_MINUS), (GLYPH_MINUS, GLYPH_EQ), (GLYPH_PLUS, GLYPH_EQ)):
            l2 = float(np.sqrt(np.mean((imgs[a] - imgs[b]) ** 2)))
            assert l2 >= 0.05, f"operator pair ({a},{b}) collapsed L2={l2:.4f} in {ff}"
        arr = np.asarray(inks)
        assert arr.std() / arr.mean() < 0.04

    # Full 128x128 MuJoCo rendered 11-symbol equal-ink & L2 check across Font A and B (8 scenes each)
    for fs in ("A", "B"):
        inks, syms, l2s = [], [], []
        for s in range(8):
            rng = np.random.default_rng(70 + s)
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
            tex = make_glyph_textures(st, include_ops=True)
            cands = render_glyph_candidates(scene, [], phys, tex, glyph_ids=tuple(range(12)))
            fracs, mt, _ = measure_glyph_ink_and_l2(cands, plq_mask, px_mask)
            assert len(fracs) == 11
            f_arr = np.asarray(fracs)
            assert f_arr.std() / f_arr.mean() <= 0.055
            inks.extend(fracs)
            syms.extend(range(1, 12))
            l2s.append(mt)
        arr = np.asarray(inks)
        assert arr.std() / arr.mean() <= 0.08
        assert abs(np.corrcoef(arr, np.asarray(syms))[0, 1]) <= 0.12
        assert np.mean(l2s) >= 0.05


def test_stage4_pair_disjointness_and_no_78_leak():
    assert set(TRAIN_ADD).isdisjoint(HELD_ADD)
    assert set(TRAIN_ADD).isdisjoint(UNSEEN_ADD_78)
    assert set(HELD_ADD).isdisjoint(UNSEEN_ADD_78)
    assert set(UNSEEN_ADD_78_CORE).issubset(set(UNSEEN_ADD_78))

    assert set(TRAIN_SUB).isdisjoint(HELD_SUB)
    assert set(TRAIN_SUB).isdisjoint(UNSEEN_SUB_78)
    assert set(HELD_SUB).isdisjoint(UNSEEN_SUB_78)

    for a, b in TRAIN_ADD:
        assert 1 <= a <= 5 and 1 <= b <= 5
        assert a + b <= 6
    for a, b in TRAIN_SUB:
        assert 2 <= a <= 6 and 1 <= b <= 5
        assert 1 <= a - b <= 5


def test_stage4_phys_and_sym_invariants():
    enable_cpu_egl()
    for smode in ("area_matched", "size_opposed"):
        fr_add, m_add = render_phys_arith_episode(
            11, "+", 2, 3, ordered=True, size_mode=smode, with_glyph=False, with_candidates=True,
        )
        assert fr_add.shape == (32, 128, 128, 3)
        assert m_add["frames_nohint"].shape == (32, 128, 128, 3)
        assert m_add["c"] == 5

        fr_sub, m_sub = render_phys_arith_episode(
            17, "-", 6, 2, ordered=True, size_mode=smode, with_glyph=True, with_candidates=False,
        )
        assert fr_sub.shape == (32, 128, 128, 3) and m_sub["c"] == 4

    fr_sym, m_sym = render_sym_arith_episode(
        23, "+", 3, 4, ordered=True, font_split="B", mode="pure", with_candidates=True, with_op_audit=True,
    )
    assert fr_sym.shape == (32, 128, 128, 3) and m_sym["c"] == 7
    assert m_sym["s0_frame"].shape == (128, 128, 3)
    assert m_sym["op_probe_frames"].shape == (24, 128, 128, 3)
    assert len(m_sym["glyph_ink_fracs"]) == 11

    fr_bwd, m_bwd = render_list_bwd_episode(31, ordered=True, target_end=1, force_tail_slots67=True, with_candidates=True)
    assert fr_bwd.shape == (32, 128, 128, 3) and m_bwd["seq"] == [6, 5, 4, 3, 2, 1]

    s2p = render_sym2phys_eval(41, "-", 5, 3, size_mode="size_opposed", font_split="B")
    assert s2p["eq_ctx"].shape == (8, 4, 128, 128, 3) and s2p["box_candidates"].shape == (8, 128, 128, 3)
    assert s2p["s0_frame"].shape == (128, 128, 3)
    assert s2p["digit_1_frame"].shape == (128, 128, 3) and s2p["digit_2_frame"].shape == (128, 128, 3)
    assert s2p["sign_candidates"].shape == (8, 128, 128, 3)


def test_stage4_train_datasets_invariants(tmp_path, monkeypatch):
    enable_cpu_egl()
    monkeypatch.setattr("jepagen.stage4.check_disk", lambda *a, **kw: None)
    font_a_set = set(FONT_A_FILES)
    for arm_kind, base_seed in (("grounded_ordered", 900_000), ("homesign", 910_000), ("direct_eq", 920_000)):
        out_dir = str(tmp_path / arm_kind)
        man = _generate_train_wds(out_dir, arm_kind, base_seed, base_seed + 40, workers=4)
        assert man["total"] == 40
        shards = sorted(glob.glob(os.path.join(out_dir, "train", "possible", "shard-*.tar")))
        assert shards
        metas = []
        for s in wds.WebDataset(shards, shardshuffle=False):
            meta = json.loads(s["meta.json"])
            metas.append(meta)
            with np.load(io.BytesIO(s["clip.npz"])) as z:
                assert z["frames"].shape == (32, 128, 128, 3)
            if meta["kind"] in ("phys_arith", "sym_arith", "direct_eq"):
                assert meta["font_file"] in font_a_set
                assert meta["a"] <= 6 and meta["b"] <= 6 and meta["c"] <= 6
            if arm_kind == "direct_eq":
                assert meta["kind"] == "direct_eq" and meta["n_objects"] == 0 and meta["sign_always_zero"] is True
        seen = {m["kind"] for m in metas}
        if arm_kind == "direct_eq":
            assert sum(1 for m in metas if m["op"] == "+") == 20
            assert sum(1 for m in metas if m["op"] == "-") == 20
        else:
            assert seen == {"phys_arith", "sym_arith", "list_bwd", "list_fwd"}
            pa = [m for m in metas if m["kind"] == "phys_arith"]
            sa = [m for m in metas if m["kind"] == "sym_arith"]
            assert sum(1 for m in pa if m["op"] == "+") == 7 and sum(1 for m in pa if m["op"] == "-") == 7
            for op in ("+", "-"):
                assert {m["with_glyph"] for m in pa if m["op"] == op} == {True, False}
            assert sum(1 for m in sa if m["op"] == "+") == 9 and sum(1 for m in sa if m["op"] == "-") == 9
            for op in ("+", "-"):
                assert {m["mode"] for m in sa if m["op"] == op} == {"pure", "counton"}
            assert sum(1 for m in metas if m["kind"] == "list_bwd") == 6
            assert sum(1 for m in metas if m["kind"] == "list_fwd") == 2


def test_stage4_eval_tar_audit_and_smoke(tmp_path):
    enable_cpu_egl()
    eval_dir = str(tmp_path / "stage4_eval_tiny")
    man = generate_eval(eval_dir, eval_seed_start=930_000, workers=8, eval_scale=0.20)
    assert os.path.isfile(os.path.join(eval_dir, "stage4_eval_128.tar"))
    assert os.path.isfile(os.path.join(eval_dir, "preview_stage4_arith.png"))
    assert len(man["esymarith"]) > 0 and len(man["ephysarith"]) > 0 and len(man["esym2phys"]) > 0

    audit = eval_stage4.run_stage4_audit(man)
    assert audit["passed"] is True, audit

    tiny_run = tmp_path / "tiny_run"
    tiny_run.mkdir()
    (tiny_run / "args.json").write_text(json.dumps({
        "res": 128, "patch": 8, "dim": 64, "depth": 1, "pred_dim": 32, "pred_depth": 1,
    }))
    smoke = eval_stage4.evaluate_stage4(argparse.Namespace(
        run=str(tiny_run), weights="untrained", eval_dir=eval_dir, out="", name="smoke",
        device="cpu", boot=10, limit=0, audit_only=False,
    ))
    assert smoke["shortcut_audit"]["passed"] is True
    sb = smoke["E_SymArith"]["Font_B"]
    assert set(sb) == {
        "oneshot_direct", "oneshot_chain", "counton_trace_direct", "counton_trace_chain",
        "self_rollout", "self_rollout_pure_latent",
    }
    assert "unseen_add_78_core" in sb["self_rollout"]
    assert "unseen_add_78_core" in sb["self_rollout_pure_latent"]
    assert set(smoke["E_PhysArith"]) == {"phys2sign", "phys2sym_chain"}
    for gk in ("trained_add", "trained_sub", "heldout_add", "heldout_sub"):
        assert gk in smoke["E_PhysArith"]["phys2sign"]["routine"]
    assert set(smoke["E_Sym2Phys"]) == {
        "sym2phys_static_bayes_centered", "sym2phys_static_bayes_margin",
        "sym2phys_static_within_op_4way",
        "sym2phys_rollout_bayes_centered", "sym2phys_rollout_bayes_margin",
        "sym2phys_rollout_within_op_4way", "sym2phys_rollout_eq_exact",
        "sym2phys_pure_latent_bayes_centered", "sym2phys_pure_latent_bayes_margin",
        "sym2phys_pure_latent_within_op_4way", "sym2phys_pure_latent_eq_exact",
    }
    assert set(smoke["E_Retention"]) == {"list_fwd", "list_bwd", "S2G_B", "G2S_B"}


def test_eval_stage4_import_does_not_touch_cuda_or_mujoco():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": "src"}
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    code = (
        "import os, sys; sys.path.insert(0, 'scripts'); import eval_stage4; "
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0', os.environ.get('CUDA_VISIBLE_DEVICES'); "
        "assert 'mujoco' not in sys.modules, 'mujoco imported'; "
        "assert 'jepagen.symworld' not in sys.modules, 'symworld imported'"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=repo_root, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
