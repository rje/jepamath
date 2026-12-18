"""Small video JEPA (V-JEPA style): ViT encoder over tubelet tokens, EMA target encoder, narrow predictor.

Tokens are ordered time-slot major: index = slot * grid**2 + row * grid + col, so "the first c slots" is a
prefix of the token sequence. Positions are fixed 3D sin-cos, so an encoder fed a subset of tokens (by index)
sees their true positions.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

FAST_SDPA = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]


def sincos_3d(t: int, h: int, w: int, dim: int) -> torch.Tensor:
    """[t*h*w, dim] fixed embedding; dim split 1/4 time, 3/8 rows, 3/8 cols (each an even count)."""
    dt = dim // 4 // 2 * 2
    dh = (dim - dt) // 2 // 2 * 2
    dw = dim - dt - dh
    if dw % 2:
        raise ValueError(f"dim {dim} does not split into even sin-cos parts")

    def one(n, d):
        pos = torch.arange(n, dtype=torch.float64)
        om = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2))
        a = pos[:, None] * om[None]
        return torch.cat([a.sin(), a.cos()], 1)

    et, eh, ew = one(t, dt), one(h, dh), one(w, dw)
    e = torch.cat([et[:, None, None].expand(t, h, w, dt), eh[None, :, None].expand(t, h, w, dh),
                   ew[None, None, :].expand(t, h, w, dw)], -1)
    return e.reshape(t * h * w, dim).float()


class Block(nn.Module):
    def __init__(self, dim, heads, mlp=4.0):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp)), nn.GELU(), nn.Linear(int(dim * mlp), dim))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        if q.is_cuda:
            # fast kernels only: the math fallback is ~27x slower at 8k tokens (measured on the RTX 6000 Ada), and
            # silently landing on it would waste a run; with neither fast kernel available this raises instead
            with sdpa_kernel(FAST_SDPA):
                a = F.scaled_dot_product_attention(q, k, v)
        else:
            a = F.scaled_dot_product_attention(q, k, v)
        a = a.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


def _init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class Encoder(nn.Module):
    def __init__(self, img=128, patch=8, frames=32, tubelet=4, dim=384, depth=8, heads=6):
        super().__init__()
        if img % patch or frames % tubelet:
            raise ValueError("img/patch and frames/tubelet must divide")
        self.img, self.patch, self.frames, self.tubelet, self.dim = img, patch, frames, tubelet, dim
        self.grid, self.slots = img // patch, frames // tubelet
        self.embed = nn.Conv3d(3, dim, (tubelet, patch, patch), (tubelet, patch, patch))
        self.register_buffer("pos", sincos_3d(self.slots, self.grid, self.grid, dim), persistent=False)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.apply(_init)
        for i, b in enumerate(self.blocks):   # depth-scaled residual init
            b.proj.weight.data.div_(math.sqrt(2 * (i + 1)))
            b.mlp[2].weight.data.div_(math.sqrt(2 * (i + 1)))

    @property
    def tokens_per_slot(self):
        return self.grid * self.grid

    def forward(self, x, keep: torch.Tensor | None = None):
        """x [B, 3, T, H, W] with T <= frames (a prefix of the clip is fine); keep [B, K] token indices."""
        t = self.embed(x).flatten(2).transpose(1, 2)
        t = t + self.pos[: t.shape[1]]
        if keep is not None:
            t = torch.gather(t, 1, keep[..., None].expand(-1, -1, t.shape[-1]))
        for b in self.blocks:
            t = b(t)
        return self.norm(t)


class Predictor(nn.Module):
    def __init__(self, enc: Encoder, dim=256, depth=4, heads=8, num_actions: int = 0, motor_dim: int = 0):
        super().__init__()
        self.num_actions = int(num_actions)
        self.motor_dim = int(motor_dim)
        self.tokens_per_slot = enc.tokens_per_slot
        self.slots = enc.slots
        self.inp = nn.Linear(enc.dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        if self.num_actions > 0:
            self.act_embed = nn.Embedding(self.num_actions, dim)
        if self.motor_dim > 0:
            self.motor_mlp = nn.Sequential(nn.Linear(self.motor_dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.register_buffer("pos", sincos_3d(enc.slots, enc.grid, enc.grid, dim), persistent=False)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, enc.dim)
        self.apply(_init)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        if self.num_actions > 0:
            # Zero-init preserves step-0 predictions when warm-starting from num_actions=0 checkpoints
            nn.init.zeros_(self.act_embed.weight)
        if self.motor_dim > 0:
            nn.init.zeros_(self.motor_mlp[2].weight)
            nn.init.zeros_(self.motor_mlp[2].bias)

    def forward(self, z, ctx_idx, tgt_idx, act: torch.Tensor | None = None, motor: torch.Tensor | None = None):
        """z [B, Nc, enc_dim] encodings of tokens ctx_idx [B, Nc]; returns predictions [B, Nt, enc_dim] for tgt_idx."""
        x = self.inp(z) + self.pos[ctx_idx]
        m = self.mask_token + self.pos[tgt_idx]
        if self.num_actions > 0:
            if act is None:
                act = torch.zeros(z.shape[0], dtype=torch.long, device=z.device)
            a_emb = self.act_embed(act).unsqueeze(1)  # [B, 1, dim]
            x = x + a_emb
            m = m + a_emb
        if self.motor_dim > 0:
            if motor is None:
                motor = torch.zeros((z.shape[0], self.slots, self.motor_dim), dtype=z.dtype, device=z.device)
            m_emb = self.motor_mlp(motor.to(dtype=x.dtype))  # [B, S, dim]
            d = m_emb.shape[-1]
            ctx_s = (ctx_idx // self.tokens_per_slot).clamp(max=m_emb.shape[1] - 1)
            tgt_s = (tgt_idx // self.tokens_per_slot).clamp(max=m_emb.shape[1] - 1)
            x = x + torch.gather(m_emb, 1, ctx_s.unsqueeze(-1).expand(-1, -1, d))
            m = m.expand(z.shape[0], -1, -1) + torch.gather(m_emb, 1, tgt_s.unsqueeze(-1).expand(-1, -1, d))
        h = torch.cat([x, m.expand(z.shape[0], -1, -1)], 1)
        for b in self.blocks:
            h = b(h)
        return self.out(self.norm(h[:, x.shape[1]:]))


class LatentSlotHead(nn.Module):
    """Auxiliary training-time Temporal Latent Slot Attention + DINOSAUR EMA-feature decoder (Workstream D3).

    Purely self-supervised in JEPA latent space (zero pixel decoder, zero external labels, zero arrival_seg):
    decomposes dense ViT patch tokens `z` into K temporally tracked slots (with optional motor/camera-conditioned
    slot transition, SAVi++ style) and reconstructs stop-gradient EMA target tokens `h`. Discarded at inference
    so downstream Stages 2-5 keep the standard dense ViT+Predictor with zero fixed-slot cap.
    """

    def __init__(self, enc_dim: int, grid: int, num_slots: int = 12, slot_dim: int = 192,
                 motor_dim: int = 0, iters: int = 3):
        super().__init__()
        self.enc_dim = int(enc_dim)
        self.grid = int(grid)
        self.num_slots = int(num_slots)
        self.slot_dim = int(slot_dim)
        self.motor_dim = int(motor_dim)
        self.iters = int(iters)

        self.in_norm = nn.LayerNorm(enc_dim)
        self.in_proj = nn.Linear(enc_dim, slot_dim)
        self.slot_mu = nn.Parameter(torch.randn(1, num_slots, slot_dim) * 0.05)
        self.slot_log_sigma = nn.Parameter(torch.zeros(1, num_slots, slot_dim) - 2.0)

        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_in = nn.LayerNorm(slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(slot_dim, slot_dim, bias=False)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)
        self.mlp = nn.Sequential(nn.Linear(slot_dim, slot_dim * 2), nn.GELU(), nn.Linear(slot_dim * 2, slot_dim))

        # Temporal slot transition (optionally conditioned on robot/camera proprioception)
        self.trans_in = nn.Linear(slot_dim + motor_dim, slot_dim)
        self.trans_mlp = nn.Sequential(nn.GELU(), nn.Linear(slot_dim, slot_dim))

        # DINOSAUR spatial-broadcast MLP decoder -> (reconstructed EMA feature [D], mask logit [1])
        self.dec_pos = nn.Parameter(torch.randn(1, 1, grid * grid, slot_dim) * 0.02)
        self.decoder = nn.Sequential(
            nn.Linear(slot_dim, slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, enc_dim + 1),
        )
        self.apply(_init)
        nn.init.zeros_(self.trans_mlp[1].weight)
        nn.init.zeros_(self.trans_mlp[1].bias)

    def _slot_step(self, x: torch.Tensor, slots: torch.Tensor, n_iters: int) -> tuple[torch.Tensor, torch.Tensor]:
        B, G, Ds = x.shape
        K = self.num_slots
        k = self.to_k(self.norm_in(x))
        v = self.to_v(self.norm_in(x))
        scale = Ds ** -0.5
        attn = None
        for _ in range(n_iters):
            q = self.to_q(self.norm_slots(slots))
            logits = torch.bmm(q, k.transpose(1, 2)) * scale  # [B, K, G]
            attn = torch.softmax(logits, dim=1)               # competitive across K slots
            attn_n = attn / (attn.sum(dim=-1, keepdim=True) + 1e-6)
            upd = torch.bmm(attn_n, v)                        # [B, K, Ds]
            slots = self.gru(upd.reshape(B * K, Ds), slots.reshape(B * K, Ds)).reshape(B, K, Ds)
            slots = slots + self.mlp(self.norm_mlp(slots))
        return slots, attn

    def forward(self, z_slots: torch.Tensor, h_slots: torch.Tensor,
                motor: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """z_slots, h_slots: [B, S_c, G, D]; motor: optional [B, S, motor_dim].
        Returns (recon_loss, dec_masks [B, S_c, K, G], slots_seq [B, S_c, K, Ds])."""
        B, Sc, G, D = z_slots.shape
        K, Ds = self.num_slots, self.slot_dim
        x_in = self.in_proj(self.in_norm(z_slots.float()))    # [B, Sc, G, Ds]

        sigma = self.slot_log_sigma.exp().clamp(max=1.0)
        if self.training:
            slots = self.slot_mu + sigma * torch.randn((B, K, Ds), device=z_slots.device, dtype=x_in.dtype)
        else:
            slots = self.slot_mu.expand(B, -1, -1).to(dtype=x_in.dtype)

        slots_list = []
        for s in range(Sc):
            if s > 0:
                if self.motor_dim > 0:
                    m_s = (
                        motor[:, s].to(dtype=x_in.dtype)
                        if motor is not None
                        else torch.zeros((B, self.motor_dim), device=z_slots.device, dtype=x_in.dtype)
                    )
                    tr_in = torch.cat([slots, m_s.unsqueeze(1).expand(-1, K, -1)], dim=-1)
                else:
                    tr_in = slots
                slots = slots + self.trans_mlp(self.trans_in(tr_in))
            slots, _ = self._slot_step(x_in[:, s], slots, self.iters if s == 0 else max(2, self.iters - 1))
            slots_list.append(slots)

        slots_seq = torch.stack(slots_list, dim=1)            # [B, Sc, K, Ds]
        # Broadcast decode all B * Sc frames in one vectorized pass
        bs = B * Sc
        s_flat = slots_seq.reshape(bs, K, 1, Ds) + self.dec_pos
        dec_out = self.decoder(s_flat)                        # [bs, K, G, D + 1]
        feat_k = dec_out[..., :D]
        alpha_k = dec_out[..., D]                             # [bs, K, G]
        masks = torch.softmax(alpha_k, dim=1)                 # [bs, K, G]
        h_hat = (masks.unsqueeze(-1) * feat_k).sum(dim=1)     # [bs, G, D]
        recon_loss = (h_hat - h_slots.float().reshape(bs, G, D)).pow(2).mean()
        return recon_loss, masks.view(B, Sc, K, G), slots_seq
