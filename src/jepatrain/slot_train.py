"""Phase 2 training loop for vision-only Slot-JEPA (no renderer labels, trackers, or count targets).

Run:
    python -m jepatrain.slot_train --data /mnt/data/jepamath/v4b_128s \
        --heldout /mnt/data/jepamath/heldout_v4b_128/v4b_triples2000_128.pt \
        --res 128 --out /mnt/data/jepamath/phase2/slotjepa-v4b-s0 --steps 30000
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import faulthandler
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from jepaeval.guard import ComputeGuard
from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .data import PossibleClips, heldout_res
from .evaluate import evaluate_all
from .slot_eval import SlotTrainedSurprise, evaluate_slot_binding, slot_diagnostics
from .slot_model import SlotJEPA, slot_diversity_loss, variance_floor_loss
from .train import change_mask, latest_ckpt, write_ckpt


def sample_spatial_keep(
    rng: random.Random,
    grid: int,
    mask_ratio: float,
    device: torch.device | str,
) -> torch.Tensor | None:
    """Sample visible spatial token indices [M] shared across the batch for context masking."""
    if mask_ratio <= 0.0:
        return None
    n_tok = grid * grid
    n_keep = max(1, int(round(n_tok * (1.0 - mask_ratio))))
    idx = list(range(n_tok))
    rng.shuffle(idx)
    idx.sort()
    return torch.tensor(idx[:n_keep], dtype=torch.long, device=device)


def patch_pix_targets(clips_u8: torch.Tensor, tubelet: int, patch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Vision-only patch targets (mean RGB in [-1, 1] + temporal motion magnitude) and temporal-deviation weights.

    clips_u8: uint8 [B, T, H, W, 3]
    Returns:
      pix_tgt: float [B, S, G*G, 4] (3 normalized RGB channels + 1 normalized frame-diff magnitude)
      salience: bool [B, S, G*G] patches deviating from the clip's temporal median by > 10/255
    """
    B, T, H, W, _ = clips_u8.shape
    S, G = T // tubelet, H // patch
    x = clips_u8.float() / 255.0  # [B, T, H, W, 3]
    # Temporal frame-to-frame motion magnitude (max channel abs diff)
    diff = torch.zeros_like(x[..., 0])
    diff[:, 1:] = (x[:, 1:] - x[:, :-1]).abs().amax(-1)  # [B, T, H, W]
    # Mean RGB & max motion over each (tubelet, patch, patch) cell
    rgb = x.view(B, S, tubelet, G, patch, G, patch, 3).mean(dim=(2, 4, 6)).reshape(B, S, G * G, 3)
    mot = diff.view(B, S, tubelet, G, patch, G, patch).amax(dim=2).mean(dim=(3, 5)).reshape(B, S, G * G, 1)
    # Standardize RGB to [-1, 1] and amplify motion channel to comparable scale
    pix_tgt = torch.cat([rgb * 2.0 - 1.0, (mot * 10.0).clamp(0.0, 2.0)], dim=-1)
    # Temporal salience: patches differing from temporal median (moving/transferred/occluded regions)
    med = rgb.median(dim=1, keepdim=True).values
    salience = (rgb - med).abs().amax(-1) > (10.0 / 255.0)  # [B, S, G*G]
    return pix_tgt, salience


def compute_slot_jepa_losses(
    model: SlotJEPA,
    tgt_enc,
    tgt_slot_attn,
    tgt_dynamics,
    clips_norm: torch.Tensor,
    clips_u8: torch.Tensor,
    ctx_steps: int,
    keep_spatial: torch.Tensor | None,
    *,
    loss_type: str = "l2",
    change_weight: float = 50.0,
    ctx_change_weight: float = 15.0,
    change_thresh: float = 10.0,
    pool_weight: float = 1.0,
    ctx_weight: float = 0.5,
    slot_weight: float = 0.25,
    pix_weight: float = 1.0,
    var_weight: float = 0.1,
    div_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the vision-only Slot-JEPA objective on one minibatch.

    clips_norm: float [B, 3, T, H, W] (ImageNet-normalized)
    clips_u8  : uint8 [B, T, H, W, 3] (for change_weight mask and vision-only patch RGB/motion target)
    """
    tb = model.enc.tubelet
    total_steps = clips_norm.shape[2] // tb
    n_fut_steps = total_steps - ctx_steps
    ctx_frames = ctx_steps * tb

    # Share initial Gaussian slot noise between online and EMA target so aligned slot trajectories match
    init_noise = torch.randn(
        clips_norm.shape[0], model.n_obj_slots, model.slot_dim, device=clips_norm.device, dtype=torch.float32
    )

    # EMA target tokens & slots on the full unmasked clip (stop-grad)
    with torch.no_grad():
        tgt_toks_all = tgt_enc(clips_norm).float()  # [B, S, G*G, D]
        tgt_toks_all = F.layer_norm(tgt_toks_all, (tgt_toks_all.size(-1),))
        tgt_slots_all, _ = tgt_slot_attn(tgt_toks_all, dynamics=tgt_dynamics, init_noise=init_noise)
        tgt_slots_fut = F.layer_norm(tgt_slots_all[:, ctx_steps:].float(), (tgt_slots_all.size(-1),))

    # Online forward on prefix context (optionally spatially masked) + future rollout
    out = model.predict_future(
        clips_norm[:, :, :ctx_frames], n_fut_steps, keep_spatial=keep_spatial, init_noise=init_noise
    )
    ctx_pred_toks, _ctx_alpha, ctx_pred_pix = model.decoder(out["slots"], return_pix=True)

    fut_pred_toks = out["fut_tokens"].float()
    fut_tgt_toks = tgt_toks_all[:, ctx_steps:]
    ctx_tgt_toks = tgt_toks_all[:, :ctx_steps]
    pix_tgt_all, salience = patch_pix_targets(clips_u8, tb, model.enc.patch)

    def dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if loss_type == "l1":
            return (a - b).abs().mean(-1)
        return (a - b).pow(2).mean(-1)

    # 1. Future spatial token prediction (with optional change weighting + per-step pooled loss)
    per_fut = dist(fut_pred_toks, fut_tgt_toks)  # [B, S_fut, G*G]
    if change_weight > 0.0:
        cm = change_mask(clips_u8, ctx_frames, tb, model.enc.patch, change_thresh).view_as(per_fut)
        w_fut = 1.0 + change_weight * cm.float()
        l_fut_tok = (per_fut * w_fut).sum() / w_fut.sum()
    else:
        w_fut = None
        l_fut_tok = per_fut.mean()

    if pool_weight > 0.0:
        l_pool = dist(fut_pred_toks.mean(dim=2), fut_tgt_toks.mean(dim=2)).mean()
    else:
        l_pool = fut_pred_toks.new_tensor(0.0)

    # 2. Context spatial grounding (weighted toward temporally salient / moving patches)
    per_ctx = dist(ctx_pred_toks.float(), ctx_tgt_toks)  # [B, S_ctx, G*G]
    if ctx_change_weight > 0.0:
        w_ctx = 1.0 + ctx_change_weight * salience[:, :ctx_steps].float()
        l_ctx_tok = (per_ctx * w_ctx).sum() / w_ctx.sum()
    else:
        w_ctx = None
        l_ctx_tok = per_ctx.mean()

    # 3. Vision-only patch appearance + motion-delta anchor (sharpens object boundaries from step 1)
    if pix_weight > 0.0:
        per_ctx_pix = dist(ctx_pred_pix.float(), pix_tgt_all[:, :ctx_steps])
        per_fut_pix = dist(out["fut_pix"].float(), pix_tgt_all[:, ctx_steps:])
        l_ctx_pix = (per_ctx_pix * w_ctx).sum() / w_ctx.sum() if w_ctx is not None else per_ctx_pix.mean()
        l_fut_pix = (per_fut_pix * w_fut).sum() / w_fut.sum() if w_fut is not None else per_fut_pix.mean()
        l_pix = 0.5 * (l_ctx_pix + l_fut_pix)
    else:
        l_pix = fut_pred_toks.new_tensor(0.0)

    # 4. Future latent slot consistency
    pred_slots_n = F.layer_norm(out["pred_slots"].float(), (out["pred_slots"].size(-1),))
    l_fut_slot = F.smooth_l1_loss(pred_slots_n, tgt_slots_fut)

    # 5. Anti-collapse variance floor & slot diversity
    l_var = variance_floor_loss(out["pre_norm"], target_std=1.0)
    l_div = slot_diversity_loss(out["slots"], margin=0.25)

    total = (
        l_fut_tok
        + pool_weight * l_pool
        + ctx_weight * l_ctx_tok
        + pix_weight * l_pix
        + slot_weight * l_fut_slot
        + var_weight * l_var
        + div_weight * l_div
    )

    diag = slot_diagnostics(out["attn"].detach())
    pn = out["pre_norm"].detach().float()
    tok_std_space = float(pn.std(dim=2, unbiased=False).mean().item())
    tok_std_batch = float(pn.std(dim=0, unbiased=False).mean().item()) if pn.shape[0] > 1 else tok_std_space
    metrics = {
        "loss": float(total.item()),
        "l_fut_tok": float(l_fut_tok.item()),
        "l_pool": float(l_pool.item()),
        "l_ctx_tok": float(l_ctx_tok.item()),
        "l_pix": float(l_pix.item()),
        "l_fut_slot": float(l_fut_slot.item()),
        "l_var": float(l_var.item()),
        "l_div": float(l_div.item()),
        "tok_std": tok_std_batch,
        "tok_std_space": tok_std_space,
        **diag,
    }
    return total, metrics


def main():
    ap = argparse.ArgumentParser(prog="jepatrain.slot_train")
    ap.add_argument("--data", required=True)
    ap.add_argument("--heldout", required=True, help="held-out triples at --res")
    ap.add_argument("--probe-data", default=None, help="optional v4b_probe dir for FG-ARI / object-sense eval")
    ap.add_argument("--probe-clips", type=int, default=64)
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    ap.add_argument("--loss", choices=("l1", "l2"), default="l2")
    ap.add_argument("--mask-ratio", type=float, default=0.25, help="spatial token masking ratio on context steps")
    ap.add_argument("--change-weight", type=float, default=50.0)
    ap.add_argument("--ctx-change-weight", type=float, default=15.0)
    ap.add_argument("--change-thresh", type=float, default=10.0)
    ap.add_argument("--pool-weight", type=float, default=1.0)
    ap.add_argument("--ctx-weight", type=float, default=0.5)
    ap.add_argument("--pix-weight", type=float, default=1.0)
    ap.add_argument("--slot-weight", type=float, default=0.25)
    ap.add_argument("--var-weight", type=float, default=0.1)
    ap.add_argument("--div-weight", type=float, default=0.05)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--n-obj-slots", type=int, default=10)
    ap.add_argument("--slot-dim", type=int, default=128)
    ap.add_argument("--slot-init", choices=("gaussian", "learned"), default="gaussian")
    ap.add_argument("--dyn-depth", type=int, default=2)
    ap.add_argument("--dec-dim", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--duty", type=float, default=0.5)
    ap.add_argument("--power-ceiling", type=float, default=200.0)
    ap.add_argument("--temp-ceiling", type=float, default=83.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--auto-resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hang-timeout", type=float, default=900)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = a.device
    use_cuda = dev.startswith("cuda") and torch.cuda.is_available()
    guard = (
        ComputeGuard(duty=a.duty, temp_ceiling_c=a.temp_ceiling, power_ceiling_w=a.power_ceiling)
        if use_cuda
        else contextlib.nullcontext()
    )

    model = SlotJEPA(
        img=a.res,
        patch=a.patch,
        dim=a.dim,
        depth=a.depth,
        heads=a.dim // 64,
        n_obj_slots=a.n_obj_slots,
        slot_dim=a.slot_dim,
        dyn_depth=a.dyn_depth,
        dyn_heads=max(1, a.slot_dim // 32),
        dec_dim=a.dec_dim,
        init_mode=a.slot_init,
    ).to(dev)
    tgt_enc = copy.deepcopy(model.enc).requires_grad_(False)
    tgt_slot_attn = copy.deepcopy(model.slot_attn).requires_grad_(False)
    tgt_dynamics = copy.deepcopy(model.dynamics).requires_grad_(False)

    params = list(model.parameters())
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=a.lr,
        betas=(0.9, 0.95),
    )

    step = 0
    ck_path = latest_ckpt(a.out)
    if a.resume and ck_path is None:
        raise FileNotFoundError(f"--resume: no ckpt_*.pt in {a.out}")
    if (a.resume or a.auto_resume) and ck_path is not None:
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        tgt_enc.load_state_dict(ck["tgt_enc"])
        tgt_slot_attn.load_state_dict(ck["tgt_slot_attn"])
        tgt_dynamics.load_state_dict(ck["tgt_dynamics"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        rng.setstate(ck["rng"])
        print(f"[slot_train] resumed from {ck_path} at step {step}", flush=True)

    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    n_params = sum(p.numel() for p in params)
    print(
        f"[slot_train] SlotJEPA {n_params / 1e6:.2f}M params | K={a.n_obj_slots} slots x {a.slot_dim}d | "
        f"grid {model.enc.grid}x{model.enc.grid} x {model.enc.slots} steps",
        flush=True,
    )

    with open(a.heldout + ".ids.json") as f:
        exclude = set(json.load(f))
    loader = torch.utils.data.DataLoader(
        PossibleClips(a.data, exclude, a.res, seed=a.seed + step),
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=use_cuda,
        persistent_workers=a.workers > 0,
        prefetch_factor=4 if a.workers > 0 else None,
    )
    it = iter(loader)

    triples = torch.load(a.heldout, weights_only=False)
    if {t["seed_id"] for t in triples} != exclude:
        raise RuntimeError("held-out ids file does not match held-out triples")
    if heldout_res(triples) != a.res:
        raise ValueError(f"held-out set is {heldout_res(triples)} px but --res is {a.res}")

    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1, 1)
    sj = SlotTrainedSurprise(model, tgt_enc, guard, precision="bf16" if use_cuda else "fp32", device=dev)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")
    acc: dict[str, list[float]] = {}
    t_last = time.monotonic()

    def lr_at(s: int) -> float:
        if s < a.warmup:
            return a.lr * s / max(1, a.warmup)
        q = (s - a.warmup) / max(1, a.steps - a.warmup)
        return 1e-6 + (a.lr - 1e-6) * 0.5 * (1 + math.cos(math.pi * q))

    def ema_at(s: int) -> float:
        return a.ema[0] + (a.ema[1] - a.ema[0]) * (s / max(1, a.steps))

    def save_ckpt():
        state = {
            "model": model.state_dict(),
            "tgt_enc": tgt_enc.state_dict(),
            "tgt_slot_attn": tgt_slot_attn.state_dict(),
            "tgt_dynamics": tgt_dynamics.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "rng": rng.getstate(),
        }
        write_ckpt(a.out, step, state, a.keep_ckpts)

    def arm(mult: float = 1.0):
        if a.hang_timeout:
            faulthandler.dump_traceback_later(a.hang_timeout * mult, exit=True)

    def do_eval():
        arm(3)
        t0 = time.monotonic()
        model.eval()
        r = evaluate_all(sj, triples)
        torch.save(r["raw"], os.path.join(a.out, f"eval_raw_{step:06d}.pt"))
        rec = {
            "eval_step": step,
            "reveal": r["reveal"],
            "probes": r["probes"],
            "eval_s": round(time.monotonic() - t0, 1),
        }
        if a.probe_data:
            rec["slot_binding"] = evaluate_slot_binding(
                model, a.probe_data, n_clips=a.probe_clips, res=a.res, device=dev
            )
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        rv = r["reveal"]["post_reveal"]
        sb = rec.get("slot_binding")
        sb_str = (
            f" | FG-ARI {sb['fg_ari_attn']:.3f}/{sb['fg_ari_alpha']:.3f} "
            f"hardAUC {sb['grouping_hard_auc']:.3f} movID {sb['identity_moved']:.1f}% vor {sb['voronoi_agree']:.2f}"
            if sb else ""
        )
        print(
            f"[eval {step}] imp>ctl {rv['imp>ctl']['acc']:.1f} add {rv['by']['imp=add']['imp>ctl']['acc']:.1f} "
            f"delete {rv['by']['imp=delete']['imp>ctl']['acc']:.1f}{sb_str}",
            flush=True,
        )
        torch.save(
            {
                "model": model.state_dict(),
                "tgt_enc": tgt_enc.state_dict(),
                "tgt_slot_attn": tgt_slot_attn.state_dict(),
                "tgt_dynamics": tgt_dynamics.state_dict(),
                "step": step,
            },
            os.path.join(a.out, f"weights_{step:06d}.pt"),
        )
        model.train()

    if step == 0:
        do_eval()

    model.train()
    while step < a.steps:
        arm()
        clips_u8 = next(it).to(dev, non_blocking=use_cuda)
        clips_norm = (clips_u8.permute(0, 4, 1, 2, 3).float() / 255.0 - mean) / std
        ctx_steps = rng.randint(1, model.enc.slots - 1)
        keep_spatial = sample_spatial_keep(rng, model.enc.grid, a.mask_ratio, dev)

        lr = lr_at(step + 1)
        for pg in opt.param_groups:
            pg["lr"] = lr

        with guard:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                loss, metrics = compute_slot_jepa_losses(
                    model,
                    tgt_enc,
                    tgt_slot_attn,
                    tgt_dynamics,
                    clips_norm,
                    clips_u8,
                    ctx_steps,
                    keep_spatial,
                    loss_type=a.loss,
                    change_weight=a.change_weight,
                    ctx_change_weight=a.ctx_change_weight,
                    change_thresh=a.change_thresh,
                    pool_weight=a.pool_weight,
                    ctx_weight=a.ctx_weight,
                    pix_weight=a.pix_weight,
                    slot_weight=a.slot_weight,
                    var_weight=a.var_weight,
                    div_weight=a.div_weight,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            # EMA update
            m = ema_at(step + 1)
            with torch.no_grad():
                for src, dst in (
                    (model.enc, tgt_enc),
                    (model.slot_attn, tgt_slot_attn),
                    (model.dynamics, tgt_dynamics),
                ):
                    for ps, pt in zip(src.parameters(), dst.parameters()):
                        pt.data.mul_(m).add_(ps.data, alpha=1.0 - m)

        step += 1
        for k, v in metrics.items():
            acc.setdefault(k, []).append(v)

        if step % a.log_every == 0 or step == a.steps:
            now = time.monotonic()
            dt = now - t_last
            t_last = now
            avg = {k: round(sum(v) / len(v), 4) for k, v in acc.items()}
            rec = {"step": step, "lr": round(lr, 6), "dt_s": round(dt, 2), **avg}
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            # JSON to stdout so cloudrun's progress_regex ('"step": (\d+)') tracks step rate accurately
            print(f"[slot_train] {json.dumps(rec)}", flush=True)
            acc.clear()

        if step % a.ckpt_every == 0 or step % a.eval_every == 0 or step == a.steps:
            save_ckpt()
        if step % a.eval_every == 0 or step == a.steps:
            do_eval()

    faulthandler.cancel_dump_traceback_later()
    logf.close()


if __name__ == "__main__":
    main()
