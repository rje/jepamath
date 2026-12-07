"""Phase 2 v3: SAVi-JEPA — Local CNN + Permutation-Equivariant Slot Attention + 64x64 Spatial Broadcast Conv Decoder
+ Autoregressive SlotDynamics JEPA Rollout.

Designed directly from Phase 2 v1/v2 empirical diagnostics:
  1. Strictly local 4-layer CNN encoder (no global ViT smoothing before slot competition).
  2. Permutation-equivariant shared Gaussian slot init (prevents fixed (x,y) Voronoi-tile memorization).
  3. Compact slot_dim=64 + shared 5x5 Spatial Broadcast Conv Decoder at 64x64 (RGB + temporal-delta motion),
     so a single slot cannot memorize multiple objects + box interior.
  4. Autoregressive SlotDynamics Transformer trained via EMA latent slot prediction + future 64x64 prediction
     behind the occluder (100% vision-only, zero renderer labels or trackers).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import _init
from .slot_model import SlotAttentionCell, SlotDynamics


class SoftPositionEmbed(nn.Module):
    """Learned linear projection of normalized 4-direction grid coords (y, x, 1-y, 1-x) -> hidden_dim."""

    def __init__(self, hidden_dim: int, resolution: tuple[int, int]):
        super().__init__()
        h, w = resolution
        yy = torch.linspace(0.0, 1.0, h)
        xx = torch.linspace(0.0, 1.0, w)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack([gy, gx, 1.0 - gy, 1.0 - gx], dim=-1)  # [H, W, 4]
        self.register_buffer("grid", grid, persistent=False)
        self.proj = nn.Linear(4, hidden_dim)
        nn.init.normal_(self.proj.weight, std=0.1)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N, C, H, W] -> [N, C, H, W] with projected 2D coords added."""
        pos = self.proj(self.grid).permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
        return x + pos


class LocalCNNEncoder(nn.Module):
    """Strictly local 4-layer CNN mapping 64x64 (RGB + frame-delta) -> 16x16 crisp local tokens [B, S, 256, D]."""

    def __init__(self, in_ch: int = 6, dim: int = 64, img_size: int = 64):
        super().__init__()
        if img_size % 4 != 0:
            raise ValueError(f"img_size {img_size} must be divisible by 4")
        self.img_size = img_size
        self.grid = img_size // 4
        self.dim = dim
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, dim, kernel_size=5, stride=1, padding=2),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=2),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.pos = SoftPositionEmbed(dim, (self.grid, self.grid))
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.mlp.apply(_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, S, 6, 64, 64] -> [B, S, 256, dim]."""
        B, S, C, H, W = x.shape
        h = self.net(x.reshape(B * S, C, H, W))  # [B*S, D, G, G]
        h = self.pos(h)
        toks = h.flatten(2).transpose(1, 2)  # [B*S, G*G, D]
        toks = self.mlp(self.norm(toks))
        return toks.reshape(B, S, self.grid * self.grid, self.dim)


class SpatialBroadcastConvDecoder(nn.Module):
    """Classic Locatello/SAVi Spatial Broadcast Conv Decoder: 8x8 broadcast -> 64x64 (RGB + flow + alpha)."""

    def __init__(self, slot_dim: int = 64, hidden_dim: int = 64, out_ch: int = 6, img_size: int = 64):
        super().__init__()
        if img_size != 64:
            raise ValueError("SpatialBroadcastConvDecoder currently targets 64x64")
        self.slot_dim = slot_dim
        self.out_ch = out_ch
        self.init_res = (8, 8)
        self.slot_norm = nn.LayerNorm(slot_dim)
        self.pos = SoftPositionEmbed(slot_dim, self.init_res)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(slot_dim, hidden_dim, kernel_size=5, stride=2, padding=2, output_padding=1),  # 16x16
            nn.GELU(),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=5, stride=2, padding=2, output_padding=1),  # 32x32
            nn.GELU(),
            nn.ConvTranspose2d(hidden_dim, hidden_dim, kernel_size=5, stride=2, padding=2, output_padding=1),  # 64x64
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=5, stride=1, padding=2),
            nn.GELU(),
            nn.Conv2d(hidden_dim, out_ch + 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """slots: [..., K, D] -> (pred [..., out_ch, 64, 64], alpha [..., K, 64, 64])."""
        lead = slots.shape[:-2]
        K, D = slots.shape[-2], slots.shape[-1]
        flat = self.slot_norm(slots.reshape(-1, K, D))  # [N, K, D]
        N = flat.shape[0]
        x = flat.reshape(N * K, D, 1, 1).expand(-1, -1, self.init_res[0], self.init_res[1])
        x = self.pos(x)
        y = self.deconv(x).reshape(N, K, self.out_ch + 1, 64, 64)
        content = y[:, :, : self.out_ch]  # [N, K, C, 64, 64]
        mask_logits = y[:, :, -1]         # [N, K, 64, 64]
        alpha = F.softmax(mask_logits.float(), dim=1).to(content.dtype)  # [N, K, 64, 64]
        pred = (alpha.unsqueeze(2) * content).sum(dim=1)  # [N, C, 64, 64]
        return pred.reshape(*lead, self.out_ch, 64, 64), alpha.reshape(*lead, K, 64, 64)


class SAViJEPA(nn.Module):
    """Vision-only object-centric world model combining SAVi slot discovery with SlotDynamics JEPA rollout."""

    def __init__(
        self,
        n_obj_slots: int = 10,
        slot_dim: int = 64,
        enc_dim: int = 64,
        dec_dim: int = 64,
        dyn_depth: int = 2,
        dyn_heads: int = 4,
        n_iters_first: int = 3,
        n_iters: int = 2,
        frame_stride: int = 2,
    ):
        super().__init__()
        self.n_obj_slots = n_obj_slots
        self.slot_dim = slot_dim
        self.frame_stride = frame_stride
        self.n_iters_first = n_iters_first
        self.n_iters = n_iters

        self.enc = LocalCNNEncoder(in_ch=6, dim=enc_dim, img_size=64)
        self.slot_mu = nn.Parameter(torch.zeros(1, 1, slot_dim))
        self.slot_logsigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
        nn.init.xavier_uniform_(self.slot_mu)

        self.cell = SlotAttentionCell(enc_dim, slot_dim=slot_dim, mlp_hidden=slot_dim * 2)
        self.dynamics = SlotDynamics(slot_dim=slot_dim, depth=dyn_depth, heads=dyn_heads)
        self.decoder = SpatialBroadcastConvDecoder(slot_dim=slot_dim, hidden_dim=dec_dim, out_ch=6, img_size=64)

    @staticmethod
    def prepare_frames(clips_u8: torch.Tensor, frame_stride: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert raw uint8 clips [B, T, H, W, 3] -> (inp_6ch [B, S, 6, 64, 64], salience [B, S, 64, 64]).

        inp_6ch channels:
          0..2: RGB in [-1, 1]
          3..5: temporal RGB diff (RGB_t - RGB_{t-1}) * 4.0, clamped to [-2, 2]
        salience: bool mask of pixels deviating from clip temporal median RGB by > 10/255.
        """
        x = clips_u8[:, ::frame_stride].permute(0, 1, 4, 2, 3).float() / 255.0  # [B, S, 3, H, W]
        B, S, C, H, W = x.shape
        if (H, W) != (64, 64):
            x = F.interpolate(
                x.reshape(B * S, C, H, W), size=(64, 64), mode="bilinear", antialias=True, align_corners=False
            ).reshape(B, S, C, 64, 64)
        rgb = x * 2.0 - 1.0
        delta = torch.zeros_like(rgb)
        delta[:, 1:] = ((rgb[:, 1:] - rgb[:, :-1]) * 4.0).clamp(-2.0, 2.0)
        inp = torch.cat([rgb, delta], dim=2)  # [B, S, 6, 64, 64]
        med = x.median(dim=1, keepdim=True).values
        salience = (x - med).abs().amax(dim=2) > (10.0 / 255.0)  # [B, S, 64, 64]
        return inp, salience

    def sample_init_slots(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if noise is None:
            if self.training:
                noise = torch.randn(batch_size, self.n_obj_slots, self.slot_dim, device=device, dtype=torch.float32)
            else:
                gen = torch.Generator(device="cpu").manual_seed(0)
                noise = torch.randn(
                    1, self.n_obj_slots, self.slot_dim, generator=gen, dtype=torch.float32
                ).to(device).expand(batch_size, -1, -1)
        sigma = self.slot_logsigma.float().clamp(-4.0, 2.0).exp()
        return (self.slot_mu.float() + sigma * noise.float()).to(dtype=dtype)

    def encode_slots(
        self,
        inp_6ch: torch.Tensor,
        init_noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """inp_6ch: [B, S, 6, 64, 64] -> (slots [B, S, K, D], attn [B, S, K, 256])."""
        toks = self.enc(inp_6ch)  # [B, S, 256, enc_dim]
        B, S, _M, _D = toks.shape
        cur = self.sample_init_slots(B, toks.device, toks.dtype, noise=init_noise)
        all_slots, all_attn = [], []
        for s in range(S):
            if s > 0:
                cur = self.dynamics(cur)
            iters = self.n_iters_first if s == 0 else self.n_iters
            cur, attn = self.cell(toks[:, s], cur, n_iters=iters)
            all_slots.append(cur)
            all_attn.append(attn)
        return torch.stack(all_slots, dim=1), torch.stack(all_attn, dim=1)

    def rollout(self, last_slots: torch.Tensor, n_steps: int) -> torch.Tensor:
        """Autoregressively roll SlotDynamics forward for `n_steps` future steps."""
        preds = []
        cur = last_slots
        for _ in range(n_steps):
            cur = self.dynamics(cur)
            preds.append(cur)
        return torch.stack(preds, dim=1)

    def forward_video(
        self,
        inp_6ch: torch.Tensor,
        init_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        slots, attn = self.encode_slots(inp_6ch, init_noise=init_noise)
        recon, alpha = self.decoder(slots)
        return {"slots": slots, "attn": attn, "recon": recon, "alpha": alpha}

    def predict_future(
        self,
        inp_ctx: torch.Tensor,
        n_future_steps: int,
        init_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode context steps 0..c-1 and roll out + decode n_future_steps future steps."""
        slots, attn = self.encode_slots(inp_ctx, init_noise=init_noise)
        pred_slots = self.rollout(slots[:, -1], n_future_steps)
        fut_recon, fut_alpha = self.decoder(pred_slots)
        return {
            "ctx_slots": slots,
            "ctx_attn": attn,
            "pred_slots": pred_slots,
            "fut_recon": fut_recon,
            "fut_alpha": fut_alpha,
        }


def savi_diagnostics(alpha: torch.Tensor, active_thresh: float = 0.25) -> dict[str, float]:
    """Normalized entropy & active slot count on 64x64 alpha masks [B, S, K, 64, 64]."""
    B, S, K, H, W = alpha.shape
    p = alpha.float().reshape(B, S, K, H * W).clamp(min=1e-8)
    ent = -(p * p.log()).sum(dim=2) / math.log(max(2, K))
    active = (p.amax(dim=-1) > active_thresh).float().sum(dim=-1)
    return {"alpha_entropy": float(ent.mean().item()), "active_slots": float(active.mean().item())}
