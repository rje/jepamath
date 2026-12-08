"""Stage 4: Pure vision-only JEPA fine-tuning on grounded & symbolic arithmetic (addition + subtraction).

Zero supervised cross-entropy or linear probes — pure L2 JEPA masked latent prediction against layer-normed EMA target.
Trains ONLY on the 22 seen equations (TRAIN_EQS); the 8 held-out equations (2+3=5, 4+2=6, 2+2=4, 3+3=6 and their 4
subtraction inverses) NEVER appear in training.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time

import torch

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .model import Encoder, Predictor
from .stage2_train import stage2_step
from .stage3_eval import glyph_token_indices
from .stage4_data import TRAIN_EQS, load_scene_bank, render_arithmetic_clip
from .stage4_eval import build_stage4_eval_suite, evaluate_stage4
from .train import latest_ckpt, write_ckpt


def answer_token_mask(slots: int = 8, grid: int = 16) -> torch.Tensor:
    """Boolean mask [slots * grid * grid] that is True on the top-right 3x3 answer-glyph panel in Slots 6..7."""
    m = torch.zeros(slots, grid, grid, dtype=torch.bool)
    m[6:, :3, grid - 3 :] = True
    return m.flatten()


class Stage4Clips(torch.utils.data.IterableDataset):
    """Infinite on-the-fly stream of uint8 [32, 128, 128, 3] Stage-4 arithmetic clips (TRAIN_EQS only)."""

    def __init__(self, scene_bank: dict[int, list] | None, grounded_frac: float = 0.5, sym_dropout: float = 0.0, seed: int = 0):
        self.scene_bank = scene_bank
        self.grounded_frac = grounded_frac
        self.sym_dropout = sym_dropout
        self.seed = seed

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        rng = random.Random(self.seed + wid * 10007)
        while True:
            eq = rng.choice(TRAIN_EQS)
            use_grounded = (self.scene_bank is not None) and (rng.random() < self.grounded_frac)
            drop_ops = use_grounded and (rng.random() < self.sym_dropout)
            clip, _ = render_arithmetic_clip(eq, rng, scene_bank=self.scene_bank if use_grounded else None, drop_operands=drop_ops)
            yield torch.from_numpy(clip)


def sample_stage4_mask(rng: random.Random, slots: int = 8, grid: int = 16) -> tuple[str, torch.Tensor, torch.Tensor]:
    """Sample (kind, ctx_idx, tgt_idx) for Stage-4 arithmetic JEPA prediction."""
    tps = grid * grid
    N = slots * tps
    u = rng.random()
    if u < 0.50:
        # Context = Slots 0..5 (sees G(a) op G(b) G(0) + grounded scenes), Target = Slot 7 (weighted on answer glyph)
        ctx = torch.arange(6 * tps, dtype=torch.long)
        tg = torch.arange(7 * tps, N, dtype=torch.long)
        return "ans_from_prefix", ctx, tg
    if u < 0.80:
        # Context = Slots 0..3 (sees ONLY operand scenes a, b + G(a) op G(b), NOT scene(ans)!), Target = Slot 7 answer
        ctx = torch.arange(4 * tps, dtype=torch.long)
        tg = glyph_token_indices(7, grid)
        return "ans_from_ops", ctx, tg
    # Context = Slots 0..3, Target = Slots 4..7 (predicts resulting scene(ans) + answer glyph!)
    ctx = torch.arange(4 * tps, dtype=torch.long)
    tg = torch.arange(4 * tps, N, dtype=torch.long)
    return "scene_from_ops", ctx, tg


def main():
    ap = argparse.ArgumentParser(prog="jepatrain.stage4_train")
    ap.add_argument("--train-scenes", required=True, help="Stage-2 ordered train dir (for real 3D v4b base scenes)")
    ap.add_argument("--eval-scenes", required=True, help="Stage-2 held-out ordered dir (disjoint v4b_probe scenes)")
    ap.add_argument("--init-ckpt", required=True, help="Stage-3 checkpoint (weights_*.pt or ckpt_*.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grounded-frac", type=float, default=0.5, help="Fraction of grounded 3D clips (0.0 = symbol-only)")
    ap.add_argument("--sym-dropout", type=float, default=0.0,
                    help="Fraction of grounded clips that blank operand glyphs G(a),G(b) to prevent symbolic shortcutting")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    ap.add_argument("--ans-weight", type=float, default=20.0)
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
        print(f"[stage4_train] resumed from {ck_path} at step {step}", flush=True)
    else:
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        tgt.load_state_dict(ck["tgt"])
        print(f"[stage4_train] initialised from {a.init_ckpt} (step {ck.get('step')}); grounded_frac={a.grounded_frac}", flush=True)

    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    t_load = time.monotonic()
    train_bank = load_scene_bank(a.train_scenes) if a.grounded_frac > 0 else None
    eval_bank = load_scene_bank(a.eval_scenes)
    eval_suite = build_stage4_eval_suite(eval_bank, seed=404)
    print(
        f"[stage4_train] loaded scene banks in {time.monotonic() - t_load:.1f}s "
        f"(train={sum(len(v) for v in train_bank.values()) if train_bank else 0}, "
        f"eval={sum(len(v) for v in eval_bank.values())})",
        flush=True,
    )

    loader = torch.utils.data.DataLoader(
        Stage4Clips(train_bank, grounded_frac=a.grounded_frac, sym_dropout=a.sym_dropout, seed=a.seed + step),
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(a.workers > 0),
    )
    it = iter(loader)

    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1, 1)
    ans_mask_all = answer_token_mask(enc.slots, enc.grid)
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
        res = evaluate_stage4(enc, tgt, pred, eval_suite, device=dev, batch_size=max(8, a.batch))
        rec = {"eval_step": step, **res, "eval_s": round(time.monotonic() - t0, 1)}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        e4a = res["eval_4a_seen_sym"]
        e4b = res["eval_4b_heldout_grounded"]
        e4bo = res["eval_4b_heldout_ops"]
        e4c = res["eval_4c_heldout_sym"]
        print(
            f"[stage4_eval {step}] 4A_seen={e4a['acc']}% | "
            f"4B_heldout_grd={e4b['acc']}% (opp={e4b.get('area_opposed_acc')}%) | "
            f"4B_ops={e4bo['acc']}% | 4C_heldout_sym={e4c['acc']}% ({rec['eval_s']}s)",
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
        clips = next(it).to(dev, non_blocking=(dev.type == "cuda"))
        kind, ctx_1d, tg_1d = sample_stage4_mask(rng, enc.slots, enc.grid)
        cur_lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        loss = stage2_step(enc, tgt, pred, clips, ctx_1d, tg_1d, ans_mask_all, mean, std, sign_weight=a.ans_weight)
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
        acc.setdefault(f"loss_{kind}", []).append(val)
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
            print(f"[stage4_train] {json.dumps(rec)}", flush=True)
            acc.clear()

        if step % a.ckpt_every == 0 or step == a.steps:
            save_ckpt()
        if step % a.eval_every == 0 or step == a.steps:
            do_eval()

    logf.close()


if __name__ == "__main__":
    main()
