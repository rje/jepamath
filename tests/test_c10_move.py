"""Unit tests for C10-Move moving-camera renderer, proprioception telemetry, and arrival_seg failure audit."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from jepagen.c10_move import (  # noqa: E402
    MOTOR_DIM, audit_arrival_seg_failure, box_tokens_per_slot, extract_motor_telemetry,
    hopper_mask_per_frame, mask_hopper_moving, upgrade_episode_to_move,
)
from jepagen.limiter import RenderLimiter  # noqa: E402
from jepagen.run import run_episode  # noqa: E402
from jepagen.sampler import Manifest, Template, load_yaml, sample_episode  # noqa: E402
from jepagen.spec import Camera, CameraMotion, camera_pos_at  # noqa: E402
from jepagen.symworld import enable_cpu_egl  # noqa: E402
from jepagen.validate import validate_clip  # noqa: E402


def test_camera_pos_at_static_and_moving():
    c_static = Camera(pos=(0.0, -0.9, 0.7), lookat=(0.0, 0.0, 0.05), fovy=42.0)
    assert camera_pos_at(c_static, 0.0) == c_static.pos
    assert camera_pos_at(c_static, 3.5) == c_static.pos

    c_mv = c_static.model_copy(update={"motion": CameraMotion(az_amp_deg=12.0, el_amp_deg=4.0, zoom_amp=0.06, freq_hz=0.2)})
    p0 = np.array(camera_pos_at(c_mv, 0.0))
    p1 = np.array(camera_pos_at(c_mv, 1.25))
    assert float(np.linalg.norm(p1 - p0)) > 0.10


def test_mujoco_moving_camera_clutter_and_motor_telemetry():
    enable_cpu_egl()
    tpl = load_yaml(os.path.join(ROOT, "configs", "v4b_small.yaml"), Template)
    man = Manifest()
    lim = RenderLimiter("/tmp/pytest_c10move_lim", 10000.0)

    clip = None
    for seed in range(750000, 750050):
        ep = sample_episode(tpl, man, "train", seed)
        if ep.violation is not None or ep.glides or int(ep.meta.get("n0", 0)) < 1:
            continue
        ep_mv = upgrade_episode_to_move(ep, np.random.default_rng([seed, 11]), res=128)
        assert ep_mv.scene.camera.motion is not None
        assert ep_mv.scene.table_texture == "checker"
        assert len(ep_mv.scene.distractors) >= 2
        cl, diag = run_episode(ep_mv, "mujoco", lim)
        if validate_clip(cl, diag).ok:
            clip = cl
            break

    assert clip is not None, "failed to render a valid C10-Move clip"
    assert clip.frames.shape == (32, 128, 128, 3)
    # Camera motion must visibly shift background pixels across slots
    diff = np.abs(clip.frames[12].astype(np.float32) - clip.frames[0].astype(np.float32)).mean()
    assert diff > 4.0

    # Motor telemetry shape & non-trivial camera delta + zero NaNs
    mot = extract_motor_telemetry(clip)
    assert mot.shape == (8, MOTOR_DIM)
    assert np.isfinite(mot).all()
    assert float(np.abs(mot[:, 7:10]).max()) > 0.02  # non-zero camera odometry delta

    # Moving box tokens & hopper mask
    bt = box_tokens_per_slot(clip.episode, res=128, grid=16, tubelet=4)
    assert bt.shape == (8, 16, 16)
    assert bt.sum(axis=(1, 2)).min() >= 4
    hm, hr = hopper_mask_per_frame(clip.episode, res=128, patch=8)
    assert hm.shape == (32, 128, 128) and hr.shape == (32, 128, 128)
    masked = mask_hopper_moving(clip.frames, hm, hr, ctx=16)
    assert masked.shape == clip.frames.shape


def test_arrival_seg_degrades_on_c10_move():
    res = audit_arrival_seg_failure(os.path.join(ROOT, "configs", "v4b_small.yaml"), n_clips=8, seed_start=799000)
    assert res["n_clips"] == 8
    # Under moving camera, pixel_changed_frac explodes and arrival_seg fg precision collapses
    assert res["c10_move"]["pixel_changed_frac"] > 0.30
    assert res["c10_move"]["fg_prec"] < 0.25
