"""Stage 2: Pure vision-only JEPA fine-tuning on visual counting routines (ordered vs. Spaepen scrambled control).

No supervised count labels or classification heads — only JEPA masked token prediction in latent space (L2 against
layer-normed EMA target encoder) with three structured masks:
  - cardinal (p=0.40): Context = Slot 0 (static scene), Target = Slot 7 (all 256 tokens, sign_weight on 3x3 panel)
  - step     (p=0.40): Random slot s in 1..7; Context = slots 0..s-1 + 247 non-sign tokens of s, Target = 9 sign tokens
  - prefix   (p=0.20): Random c in 1..6; Context = slots 0..c-1, Target = slots c..7 (sign_weight on 3x3 panels)
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import io
import json
import math
import os
import random
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F
import webdataset as wds

from jepaeval.vjepa import IMAGENET_MEAN, IMAGENET_STD

from .model import Encoder, Predictor
from .stage2_eval import all_sign_token_mask, evaluate_stage2, load_stage2_clips, sign_token_indices
from .train import latest_ckpt, write_ckpt


class Stage2Clips(torch.utils.data.IterableDataset):
    """Infinite shuffled stream of uint8 [32, 128, 128, 3] Stage-2 counting-routine clips."""

    def __init__(self, data_dir: str, seed: int = 0, shuffle_buf: int = 256):
        self.shards = sorted(glob.glob(os.path.join(data_dir, "train", "possible", "*.tar")))
        if not self.shards:
            raise FileNotFoundError(f"no shards under {data_dir}/train/possible")
        self.seed = seed
        self.shuffle_buf = shuffle_buf

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        nw = wi.num_workers if wi else 1
        rng = random.Random(self.seed + wid * 9973)
        shards = list(self.shards)
        if len(shards) >= nw:
            shards = shards[wid::nw]
        epoch = 0
        while True:
            rng.shuffle(shards)
            buf: list[torch.Tensor] = []
            for sh in shards:
                with tarfile.open(sh, "r") as tf:
                    for member in tf:
                        if not member.name.endswith(".clip.npz"):
                            continue
                        f = tf.extractfile(member)
                        if f is None:
                            continue
                        with np.load(io.BytesIO(f.read())) as z:
                            clip = torch.from_numpy(z["frames"].copy())
                        buf.append(clip)
                        if len(buf) >= self.shuffle_buf:
                            idx = rng.randrange(len(buf))
                            yield buf.pop(idx)
            rng.shuffle(buf)
            for clip in buf:
                yield clip
            epoch += 1


def sample_stage2_mask(
    rng: random.Random,
    slots: int = 8,
    grid: int = 16,
    p_cardinal: float = 0.40,
    p_step: float = 0.40,
) -> tuple[str, torch.Tensor, torch.Tensor]:
    """Sample (kind, ctx_idx, tgt_idx) for Stage-2 JEPA masked prediction."""
    tps = grid * grid
    N = slots * tps
    u = rng.random()
    if u < p_cardinal:
        ctx = torch.arange(tps, dtype=torch.long)                     # Slot 0
        tg = torch.arange((slots - 1) * tps, N, dtype=torch.long)     # Slot 7
        return "cardinal", ctx, tg
    if u < p_cardinal + p_step:
        s = rng.randint(1, slots - 1)
        tg = sign_token_indices(s, grid)
        tg_set = set(tg.tolist())
        ctx = torch.tensor([i for i in range((s + 1) * tps) if i not in tg_set], dtype=torch.long)
        return "step", ctx, tg
    c = rng.randint(1, slots - 2)
    ctx = torch.arange(c * tps, dtype=torch.long)
    tg = torch.arange(c * tps, N, dtype=torch.long)
    return "prefix", ctx, tg


def stage2_step(
    enc: Encoder,
    tgt: Encoder,
    pred: Predictor,
    clips_u8: torch.Tensor,
    ctx_1d: torch.Tensor,
    tg_1d: torch.Tensor,
    sign_mask_all: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    sign_weight: float = 10.0,
) -> torch.Tensor:
    """Single Stage-2 JEPA forward + weighted L2 latent prediction loss."""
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
            ht = torch.gather(h, 1, tg[..., None].expand(-1, -1, h.shape[-1]))
        z = enc(x, keep=ctx)
        p = pred(z, ctx, tg).float()

    per_tok = (p - ht).pow(2).mean(dim=-1)  # [B, Nt]
    is_sign = sign_mask_all.to(dev)[tg_1d]  # [Nt]
    w = torch.where(is_sign, torch.tensor(sign_weight, device=dev), torch.tensor(1.0, device=dev))
    return (per_tok * w[None, :]).sum() / (B * w.sum())


def main():
    ap = argparse.ArgumentParser(prog="jepatrain.stage2_train")
    ap.add_argument("--data", required=True, help="Stage-2 training arm directory (e.g. .../ordered or .../scrambled)")
    ap.add_argument("--eval-data", required=True, help="Stage-2 held-out ordered directory for Eval A/B/C")
    ap.add_argument("--init-ckpt", default=None, help="Stage-1 checkpoint (enc/pred/tgt) to fine-tune from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    ap.add_argument("--sign-weight", type=float, default=10.0)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--pred-dim", type=int, default=256)
    ap.add_argument("--pred-depth", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-max", type=int, default=None, help="optional cap on eval clips (for fast smoke tests)")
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
        print(f"[stage2_train] resumed from {ck_path} at step {step}", flush=True)
    elif a.init_ckpt:
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        enc.load_state_dict(ck["enc"])
        pred.load_state_dict(ck["pred"])
        tgt.load_state_dict(ck["tgt"])
        print(f"[stage2_train] initialised from {a.init_ckpt} (its step {ck.get('step')}); fresh optimizer, step 0", flush=True)

    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    loader = torch.utils.data.DataLoader(
        Stage2Clips(a.data, seed=a.seed + step),
        batch_size=a.batch,
        num_workers=a.workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(a.workers > 0),
    )
    it = iter(loader)
    eval_samples = load_stage2_clips(a.eval_data, max_clips=a.eval_max)
    print(f"[stage2_train] loaded {len(eval_samples)} held-out eval clips from {a.eval_data}", flush=True)

    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1, 1)
    sign_mask_all = all_sign_token_mask(enc.slots, enc.grid)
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
        res = evaluate_stage2(enc, tgt, pred, eval_samples, device=dev, batch_size=max(8, a.batch))
        rec = {"eval_step": step, **res, "eval_s": round(time.monotonic() - t0, 1)}
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        ea, eb, ec = res["eval_a"], res["eval_b"], res["eval_c"]
        print(
            f"[stage2_eval {step}] A={ea['acc']}% (opp={ea['area_opposed_acc']}%) | "
            f"B_succ={eb['acc']}% | C_giveN={ec['acc']}% {ec['per_n']} ({rec['eval_s']}s)",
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
        kind, ctx_1d, tg_1d = sample_stage2_mask(rng, enc.slots, enc.grid)
        cur_lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        loss = stage2_step(enc, tgt, pred, clips, ctx_1d, tg_1d, sign_mask_all, mean, std, sign_weight=a.sign_weight)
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
        acc.setdefault(f"loss_{kind}", []).append(float(loss.detach()))
        acc.setdefault("loss", []).append(float(loss.detach()))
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
            print(f"[stage2_train] {json.dumps(rec)}", flush=True)
            acc.clear()

        if step % a.ckpt_every == 0 or step == a.steps:
            save_ckpt()
        if step % a.eval_every == 0 or step == a.steps:
            do_eval()

    logf.close()


if __name__ == "__main__":
    main()
