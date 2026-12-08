"""Stage 3: Pure vision-only JEPA fine-tuning on zero-object (Sign, Glyph) flashcards + Stage-2 replay.

Strict zero-leakage separation:
  - 50% of steps: Stage-2 replay clips (3D v4b objects + hand signs S(k), NEVER any written glyphs).
  - 50% of steps: Zero-object flashcard clips pairing S(k) (top-left) with G(k) (top-right; or G(rand) in the
    scrambled negative control) on randomized textured neutral backgrounds (ZERO 3D objects).
  - No supervised count or glyph cross-entropy — only L2 JEPA latent prediction against layer-normed EMA target.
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

import numpy as np
import torch
import torch.nn.functional as F

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .model import Encoder, Predictor
from .stage2_eval import all_sign_token_mask, load_stage2_clips, sign_token_indices
from .stage2_train import Stage2Clips, sample_stage2_mask, stage2_step
from .stage3_data import render_flashcard_clip
from .stage3_eval import all_symbol_token_mask, evaluate_stage3, glyph_token_indices
from .train import latest_ckpt, write_ckpt


class FlashcardClips(torch.utils.data.IterableDataset):
    """Infinite on-the-fly stream of zero-object uint8 [32, 128, 128, 3] (S(k), G(k)) flashcard clips."""

    def __init__(self, seed: int = 0, scrambled: bool = False):
        self.seed = seed
        self.scrambled = scrambled

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        rng = random.Random(self.seed + wid * 10007)
        while True:
            sign_id = rng.randint(1, 6)
            glyph_id = rng.randint(1, 6) if self.scrambled else sign_id
            clip = render_flashcard_clip(sign_id, glyph_id, rng)
            yield torch.from_numpy(clip)


def sample_flashcard_mask(rng: random.Random, slots: int = 8, grid: int = 16) -> tuple[str, torch.Tensor, torch.Tensor]:
    """Sample (kind, ctx_idx, tgt_idx) for zero-object flashcard JEPA prediction.

    Covers:
      - s2g_slot7 (p=0.45): Context = Slot 7 sign tokens (9), Target = Slot 7 glyph tokens (9) -> enables latent chaining!
      - g2s_slot7 (p=0.25): Context = Slot 7 glyph tokens (9), Target = Slot 7 sign tokens (9) -> bidirectional binding!
      - cross_slot (p=0.30): Context = Slots 0..3 (all tokens), Target = Slot 7 (all 256 tokens, symbol_weight on panels).
    """
    tps = grid * grid
    u = rng.random()
    if u < 0.45:
        return "s2g_slot7", sign_token_indices(7, grid), glyph_token_indices(7, grid)
    if u < 0.70:
        return "g2s_slot7", glyph_token_indices(7, grid), sign_token_indices(7, grid)
    ctx = torch.arange(4 * tps, dtype=torch.long)
    tg = torch.arange(7 * tps, 8 * tps, dtype=torch.long)
    return "cross_slot", ctx, tg


def stage3_flash_step(
    enc: Encoder,
    tgt: Encoder,
    pred: Predictor,
    clips_u8: torch.Tensor,
    ctx_1d: torch.Tensor,
    tg_1d: torch.Tensor,
    sym_mask_all: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    sign_weight: float = 10.0,
    latent_align: bool = False,
) -> torch.Tensor:
    """Flashcard JEPA step. When latent_align=True, feeds layer-normed tgt(x) context tokens into pred
    so Step-2 (Sign -> Glyph) operates in the EXACT latent output space of Step-1 (Scene -> Sign_hat)."""
    if not latent_align:
        return stage2_step(enc, tgt, pred, clips_u8, ctx_1d, tg_1d, sym_mask_all, mean, std, sign_weight=sign_weight)
    dev = clips_u8.device
    B = clips_u8.shape[0]
    ctx = ctx_1d.to(dev).unsqueeze(0).expand(B, -1)
    tg = tg_1d.to(dev).unsqueeze(0).expand(B, -1)
    x = (clips_u8.permute(0, 4, 1, 2, 3).float() / 255.0 - mean) / std
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else contextlib.nullcontext()
    with amp_ctx:
        with torch.no_grad():
            h = tgt(x).float()
            h = F.layer_norm(h, (h.size(-1),))
            hc = torch.gather(h, 1, ctx[..., None].expand(-1, -1, h.shape[-1]))
            ht = torch.gather(h, 1, tg[..., None].expand(-1, -1, h.shape[-1]))
        p = pred(hc, ctx, tg).float()
    per_tok = (p - ht).pow(2).mean(dim=-1)
    is_sym = sym_mask_all.to(dev)[tg_1d]
    w = torch.where(is_sym, torch.tensor(sign_weight, device=dev), torch.tensor(1.0, device=dev))
    return (per_tok * w[None, :]).sum() / (B * w.sum())


def main():
    ap = argparse.ArgumentParser(prog="jepatrain.stage3_train")
    ap.add_argument("--replay-data", required=True, help="Stage-2 ordered train dir for 50% replay (no glyphs)")
    ap.add_argument("--eval-data", required=True, help="Stage-2 held-out ordered dir for Eval 3A/3C/3S/2A")
    ap.add_argument("--init-ckpt", required=True, help="Stage-2 checkpoint (weights_*.pt or ckpt_*.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scrambled", action="store_true", help="Negative control: pair S(k) with random G(rand)")
    ap.add_argument("--latent-align", action="store_true",
                    help="Feed layer-normed tgt(x) sign tokens into pred on s2g/g2s flashcards so pred chains cleanly")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    ap.add_argument("--sign-weight", type=float, default=10.0)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--pred-dim", type=int, default=256)
    ap.add_argument("--pred-depth", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-max", type=int, default=None)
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
        print(f"[stage3_train] resumed from {ck_path} at step {step}", flush=True)
    else:
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        tgt.load_state_dict(ck["tgt"])
        print(f"[stage3_train] initialised from {a.init_ckpt} (its step {ck.get('step')}); scrambled={a.scrambled}", flush=True)

    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    replay_loader = torch.utils.data.DataLoader(
        Stage2Clips(a.replay_data, seed=a.seed + step),
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(a.workers > 0),
    )
    flash_loader = torch.utils.data.DataLoader(
        FlashcardClips(seed=a.seed + 50000 + step, scrambled=a.scrambled),
        batch_size=a.batch,
        num_workers=max(1, a.workers // 2) if a.workers > 0 else 0,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(a.workers > 0),
    )
    it_replay = iter(replay_loader)
    it_flash = iter(flash_loader)

    eval_samples = load_stage2_clips(a.eval_data, max_clips=a.eval_max)
    print(f"[stage3_train] loaded {len(eval_samples)} held-out eval clips from {a.eval_data}", flush=True)

    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1, 1)
    sign_mask_all = all_sign_token_mask(enc.slots, enc.grid)
    sym_mask_all = all_symbol_token_mask(enc.slots, enc.grid)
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
        res = evaluate_stage3(enc, tgt, pred, eval_samples, device=dev, batch_size=max(8, a.batch))
        rec = {"eval_step": step, **res, "eval_s": round(time.monotonic() - t0, 1)}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        e3a = res["eval_3a_direct"]
        e3c = res["eval_3c_chained"]
        e3cg = res["eval_3c_give_n"]
        e3s = res["eval_3s_flashcard"]
        e2a = res["eval_2a_retention"]
        print(
            f"[stage3_eval {step}] 3A_direct={e3a['acc']}% (opp={e3a['area_opposed_acc']}%) | "
            f"3C_chain={e3c['acc']}% (opp={e3c['area_opposed_acc']}%, giveN={e3cg['acc']}% {e3cg['per_n']}) | "
            f"3S_flash={e3s['acc']}% | 2A_ret={e2a['acc']}% ({rec['eval_s']}s)",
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

        # Strict 50/50 alternation: even steps = zero-object flashcards; odd steps = Stage-2 replay (no glyphs)
        if step % 2 == 0:
            clips = next(it_flash).to(dev, non_blocking=(dev.type == "cuda"))
            kind, ctx_1d, tg_1d = sample_flashcard_mask(rng, enc.slots, enc.grid)
            use_align = a.latent_align and kind in ("s2g_slot7", "g2s_slot7")
            loss = stage3_flash_step(
                enc, tgt, pred, clips, ctx_1d, tg_1d, sym_mask_all, mean, std,
                sign_weight=a.sign_weight, latent_align=use_align,
            )
            tag = f"flash_{kind}"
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
            print(f"[stage3_train] {json.dumps(rec)}", flush=True)
            acc.clear()

        if step % a.ckpt_every == 0 or step == a.steps:
            save_ckpt()
        if step % a.eval_every == 0 or step == a.steps:
            do_eval()

    logf.close()


if __name__ == "__main__":
    main()
