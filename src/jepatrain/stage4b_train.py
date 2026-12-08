"""Stage 4B: Pure vision-only JEPA training of elementary ±1 latent transition operators (+ Stage-2 replay).

NEVER trains on any multi-step sum b >= 2 — only single-step (+1 / -1) transitions in layer-normed tgt latent space
with attractor noise (std=0.05), plus 50% Stage-2 replay to preserve grounded Scene -> S(N) competence.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .model import Encoder, Predictor
from .stage2_eval import all_sign_token_mask, load_stage2_clips, sign_token_indices
from .stage2_train import Stage2Clips, sample_stage2_mask, stage2_step
from .stage3_eval import glyph_token_indices
from .stage4b_iter import evaluate_stage4b, op_token_indices, render_step_pair
from .train import latest_ckpt, write_ckpt

STEP_TRANSITIONS: list[tuple[int, str]] = (
    [(k, "+") for k in range(1, 6)] + [(k, "-") for k in range(2, 7)]
)


class StepClips(torch.utils.data.IterableDataset):
    """Infinite on-the-fly stream of (clip_cur, clip_next) uint8 pairs for same-slot (Slot 7 -> Slot 7) ±1 training."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        rng = random.Random(self.seed + wid * 10007)
        while True:
            k, op = rng.choice(STEP_TRANSITIONS)
            c_cur, c_next = render_step_pair(k, op, rng)
            yield torch.from_numpy(c_cur), torch.from_numpy(c_next)


def latent_transition_step(
    tgt: Encoder,
    pred: Predictor,
    clips_cur_u8: torch.Tensor,
    clips_next_u8: torch.Tensor,
    ctx_1d: torch.Tensor,
    tg_1d: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    noise_std: float = 0.0,
) -> torch.Tensor:
    """Train pred in same-slot (Slot 7 -> Slot 7) layer-normed tgt latent space with optional attractor noise."""
    dev = clips_cur_u8.device
    B = clips_cur_u8.shape[0]
    ctx = ctx_1d.to(dev).unsqueeze(0).expand(B, -1)
    tg = tg_1d.to(dev).unsqueeze(0).expand(B, -1)
    x_cur = (clips_cur_u8.permute(0, 4, 1, 2, 3).float() / 255.0 - mean) / std
    x_next = (clips_next_u8.permute(0, 4, 1, 2, 3).float() / 255.0 - mean) / std
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
    with amp_ctx:
        with torch.no_grad():
            h_cur = F.layer_norm(tgt(x_cur).float(), (tgt.dim,))
            h_next = F.layer_norm(tgt(x_next).float(), (tgt.dim,))
            hc = torch.gather(h_cur, 1, ctx[..., None].expand(-1, -1, h_cur.shape[-1]))
            ht = torch.gather(h_next, 1, tg[..., None].expand(-1, -1, h_next.shape[-1]))
            if noise_std > 0.0:
                hc = hc + noise_std * torch.randn_like(hc)
        p = pred(hc, ctx, tg).float()
    return (p - ht).pow(2).mean()


def main():
    ap = argparse.ArgumentParser(prog="jepatrain.stage4b_train")
    ap.add_argument("--replay-data", required=True, help="Stage-2 ordered train dir for 50% replay")
    ap.add_argument("--eval-data", required=True, help="Stage-2 held-out ordered dir (v4b_probe)")
    ap.add_argument("--init-ckpt", required=True, help="Stage-3 latent-aligned checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    ap.add_argument("--sign-weight", type=float, default=10.0)
    ap.add_argument("--noise-std", type=float, default=0.05)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--pred-dim", type=int, default=256)
    ap.add_argument("--pred-depth", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--auto-resume", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device)

    enc = Encoder(img=128, patch=8, frames=32, tubelet=4, dim=a.dim, depth=a.depth, heads=a.dim // 64).to(dev)
    pred = Predictor(enc, dim=a.pred_dim, depth=a.pred_depth, heads=a.pred_dim // 32).to(dev)
    tgt = copy.deepcopy(enc).requires_grad_(False)

    params = [p for m in (enc, pred) for p in m.parameters()]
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
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        tgt.load_state_dict(ck["tgt"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        rng.setstate(ck["rng"])
        print(f"[stage4b_train] resumed from {ck_path} at step {step}", flush=True)
    else:
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        tgt.load_state_dict(ck["tgt"])
        print(f"[stage4b_train] initialised from {a.init_ckpt} (step {ck.get('step')})", flush=True)

    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    replay_loader = torch.utils.data.DataLoader(
        Stage2Clips(a.replay_data, seed=a.seed + step),
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(a.workers > 0),
    )
    step_loader = torch.utils.data.DataLoader(
        StepClips(seed=a.seed + 70000 + step),
        batch_size=a.batch,
        num_workers=max(1, a.workers // 2) if a.workers > 0 else 0,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(a.workers > 0),
    )
    it_replay = iter(replay_loader)
    it_step = iter(step_loader)
    eval_samples = load_stage2_clips(a.eval_data)
    print(f"[stage4b_train] loaded {len(eval_samples)} held-out v4b_probe scenes", flush=True)

    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1, 1)
    sign_mask_all = all_sign_token_mask(enc.slots, enc.grid)
    ctx_step_1d = torch.cat([sign_token_indices(7, enc.grid), op_token_indices(7, enc.grid)], dim=0)
    tg_s7_1d = sign_token_indices(7, enc.grid)
    tg_g7_1d = glyph_token_indices(7, enc.grid)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    def lr_at(s: int) -> float:
        if a.warmup > 0 and s < a.warmup:
            return a.lr * max(1, s) / a.warmup
        q = (s - a.warmup) / max(1, a.steps - a.warmup)
        return 1e-6 + (a.lr - 1e-6) * 0.5 * (1.0 + math.cos(math.pi * q))

    def save_ckpt():
        state = {
            "enc": enc.state_dict(),
            "pred": pred.state_dict(),
            "tgt": tgt.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "rng": rng.getstate(),
        }
        write_ckpt(a.out, step, state, a.keep_ckpts)

    def do_eval():
        t0 = time.monotonic()
        res = evaluate_stage4b(enc, tgt, pred, eval_samples, device=dev, batch_size=max(8, a.batch))
        rec = {"eval_step": step, **res, "eval_s": round(time.monotonic() - t0, 1)}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        es = res["eval_4b_sym"]
        eg = res["eval_4b_grounded"]
        e2 = res["eval_2a_retention"]
        print(
            f"[stage4b_eval {step}] 4B_sym(b>=2)={es['zeroshot_bge2_sign_acc']}% (glyph={es['zeroshot_bge2_glyph_acc']}%, held8={es['stage4_held8_sign_acc']}%) | "
            f"4B_grd(b>=2)={eg['zeroshot_bge2_sign_acc']}% (opp={eg['area_opposed_acc']}%, held8={eg['stage4_held8_sign_acc']}%) | "
            f"2A_ret={e2['acc']}% ({rec['eval_s']}s)",
            flush=True,
        )
        wpath = os.path.join(a.out, f"weights_{step:06d}.pt")
        torch.save({"enc": enc.state_dict(), "pred": pred.state_dict(), "tgt": tgt.state_dict(), "step": step}, wpath + ".tmp")
        os.replace(wpath + ".tmp", wpath)
        enc.train()
        pred.train()

    if step == 0:
        do_eval()

    enc.train()
    pred.train()
    acc: dict[str, list[float]] = {}
    t_last = time.monotonic()

    while step < a.steps:
        cur_lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        if step % 2 == 0:
            clips_cur, clips_next = next(it_step)
            clips_cur = clips_cur.to(dev, non_blocking=(dev.type == "cuda"))
            clips_next = clips_next.to(dev, non_blocking=(dev.type == "cuda"))
            if rng.random() < 0.75:
                nstd = a.noise_std if rng.random() < 0.5 else 0.0
                loss = latent_transition_step(tgt, pred, clips_cur, clips_next, ctx_step_1d, tg_s7_1d, mean, std, noise_std=nstd)
                tag = "step_pm1"
            else:
                loss = latent_transition_step(tgt, pred, clips_next, clips_next, tg_s7_1d, tg_g7_1d, mean, std, noise_std=0.0)
                tag = "step_s2g"
        else:
            clips = next(it_replay).to(dev, non_blocking=(dev.type == "cuda"))
            kind, ctx_1d, tg_1d = sample_stage2_mask(rng, enc.slots, enc.grid)
            loss = stage2_step(enc, tgt, pred, clips, ctx_1d, tg_1d, sign_mask_all, mean, std, sign_weight=a.sign_weight)
            tag = f"replay_{kind}"

        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()

        m = a.ema[0] + (a.ema[1] - a.ema[0]) * step / max(1, a.steps)
        with torch.no_grad():
            torch._foreach_mul_(list(tgt.parameters()), m)
            torch._foreach_add_(list(tgt.parameters()), list(enc.parameters()), alpha=1.0 - m)

        step += 1
        val = float(loss.detach())
        acc.setdefault(tag, []).append(val)
        acc.setdefault("loss", []).append(val)
        acc.setdefault("gnorm", []).append(gn)

        if step % a.log_every == 0 or step == a.steps:
            dt = time.monotonic() - t_last
            t_last = time.monotonic()
            rec = {
                "step": step,
                "lr": round(cur_lr, 7),
                "sec_per_log": round(dt, 2),
                **{k: round(sum(v) / len(v), 5) for k, v in acc.items()},
            }
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            print(f"[stage4b_train] {json.dumps(rec)}", flush=True)
            acc.clear()

        if step % a.ckpt_every == 0 or step == a.steps:
            save_ckpt()
        if step % a.eval_every == 0 or step == a.steps:
            do_eval()

    logf.close()


if __name__ == "__main__":
    main()
