"""Phase 2: Object-centric Slot-JEPA for vision-only video world modeling.

Replaces flat 3D patch-to-patch JEPA prediction with:
  1. Per-step spatial tubelet encoder (zero future leakage across time steps).
  2. Recurrent competitive Slot Attention over spatial tokens (softmax across K object slots).
  3. Autoregressive SlotDynamics Transformer predicting future slots from context slots.
  4. Spatial broadcast feature decoder mapping slots back to EMA target token space.

All training signals are vision-only (no renderer IDs, trackers, or count labels).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Block, _init


def sincos_2d(h: int, w: int, dim: int) -> torch.Tensor:
    """[h*w, dim] fixed 2D sin-cos positional embedding (dim must be divisible by 4)."""
    if dim % 4:
        raise ValueError(f"dim {dim} must be divisible by 4 for 2D sin-cos embeddings")
    dh = dim // 2
    dw = dim - dh

    def one(n: int, d: int) -> torch.Tensor:
        pos = torch.arange(n, dtype=torch.float64)
        om = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2))
        a = pos[:, None] * om[None]
        return torch.cat([a.sin(), a.cos()], dim=1)

    eh, ew = one(h, dh), one(w, dw)
    e = torch.cat(
        [eh[:, None].expand(h, w, dh), ew[None, :].expand(h, w, dw)],
        dim=-1,
    )
    return e.reshape(h * w, dim).float()


class FrameTubeletEncoder(nn.Module):
    """Per-time-step ViT encoder over 4-frame tubelet patches.

    Attention runs strictly within each time step ([B*S, G*G, D]), guaranteeing:
      - prefix consistency (encoding 0..c-1 gives identical step features to full clips),
      - no future leakage in EMA targets,
      - temporal binding must flow through the object slots rather than dense cross-time patches.
    """

    def __init__(
        self,
        img: int = 128,
        patch: int = 8,
        frames: int = 32,
        tubelet: int = 4,
        dim: int = 384,
        depth: int = 6,
        heads: int = 6,
    ):
        super().__init__()
        if img % patch or frames % tubelet:
            raise ValueError("img/patch and frames/tubelet must divide evenly")
        self.img, self.patch, self.frames, self.tubelet, self.dim = img, patch, frames, tubelet, dim
        self.grid = img // patch
        self.slots = frames // tubelet  # time steps (named `slots` to match jepatrain.model.Encoder)
        self.embed = nn.Conv3d(3, dim, (tubelet, patch, patch), (tubelet, patch, patch))
        self.register_buffer("pos", sincos_2d(self.grid, self.grid, dim), persistent=False)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.apply(_init)
        for i, b in enumerate(self.blocks):
            b.proj.weight.data.div_(math.sqrt(2 * (i + 1)))
            b.mlp[2].weight.data.div_(math.sqrt(2 * (i + 1)))

    @property
    def tokens_per_slot(self) -> int:
        return self.grid * self.grid

    def forward(
        self,
        x: torch.Tensor,
        keep_spatial: torch.Tensor | None = None,
        return_pre_norm: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """x: [B, 3, T, H, W] -> [B, S, M, D] where S = T // tubelet and M = G*G (or keep_spatial.shape[-1]).

        keep_spatial: optional long tensor [M] or [B, S, M] selecting visible spatial token indices per step.
        """
        B = x.shape[0]
        # Conv3d -> [B, D, S, G, G] -> [B, S, G*G, D]
        t = self.embed(x).flatten(3).permute(0, 2, 3, 1)
        S, G2, D = t.shape[1], t.shape[2], t.shape[3]
        t = t + self.pos.view(1, 1, G2, D)
        if keep_spatial is not None:
            if keep_spatial.ndim == 1:
                t = t[:, :, keep_spatial]
            elif keep_spatial.ndim == 3:
                idx = keep_spatial[..., None].expand(-1, -1, -1, D)
                t = torch.gather(t, 2, idx)
            else:
                raise ValueError(f"keep_spatial must be 1D or 3D, got shape {tuple(keep_spatial.shape)}")
        M = t.shape[2]
        h = t.reshape(B * S, M, D)
        for b in self.blocks:
            h = b(h)
        pre = h.reshape(B, S, M, D)
        out = self.norm(pre)
        if return_pre_norm:
            return out, pre
        return out


class SlotDynamics(nn.Module):
    """Permutation-equivariant Transformer over K object slots for step-to-step prediction & rollout."""

    def __init__(self, slot_dim: int = 192, depth: int = 2, heads: int = 6, mlp: float = 4.0):
        super().__init__()
        self.blocks = nn.ModuleList(Block(slot_dim, heads, mlp=mlp) for _ in range(depth))
        self.norm = nn.LayerNorm(slot_dim)
        self.apply(_init)
        for i, b in enumerate(self.blocks):
            b.proj.weight.data.div_(math.sqrt(2 * (i + 1)))
            b.mlp[2].weight.data.div_(math.sqrt(2 * (i + 1)))

    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """slots: [B, K, D_slot] -> predicted next-step slots [B, K, D_slot]."""
        h = slots
        for b in self.blocks:
            h = b(h)
        return self.norm(slots + h)


class SlotAttentionCell(nn.Module):
    """Competitive Slot Attention (Locatello et al., 2020) over spatial patch tokens."""

    def __init__(
        self,
        in_dim: int,
        slot_dim: int = 192,
        mlp_hidden: int = 384,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.scale = slot_dim ** -0.5
        self.eps = eps

        self.norm_inputs = nn.LayerNorm(in_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)

        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(in_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(in_dim, slot_dim, bias=False)

        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, slot_dim),
        )
        self.apply(_init)

    def forward(
        self,
        inputs: torch.Tensor,
        slots: torch.Tensor,
        n_iters: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """inputs: [B, M, D_in], slots: [B, K, D_slot] -> (updated_slots [B, K, D_slot], attn [B, K, M]).

        `attn` is softmax-normalized across the K slots (sum_k attn[:, k, m] == 1 for each token m).
        """
        B, M, _ = inputs.shape
        K = slots.shape[1]
        x = self.norm_inputs(inputs)
        k = self.to_k(x)  # [B, M, D_slot]
        v = self.to_v(x)  # [B, M, D_slot]

        attn = None
        for _ in range(n_iters):
            slots_prev = slots
            q = self.to_q(self.norm_slots(slots))  # [B, K, D_slot]
            # Competitive attention normalized across K slots
            logits = torch.einsum("bkd,bmd->bkm", q, k) * self.scale
            attn = F.softmax(logits.float(), dim=1).to(v.dtype)  # [B, K, M]
            # Weighted mean over tokens assigned to each slot
            weights = attn / (attn.sum(dim=-1, keepdim=True) + self.eps)
            updates = torch.einsum("bkm,bmd->bkd", weights, v)
            slots = self.gru(
                updates.reshape(B * K, self.slot_dim),
                slots_prev.reshape(B * K, self.slot_dim),
            ).reshape(B, K, self.slot_dim)
            slots = slots + self.mlp(self.norm_mlp(slots))
        assert attn is not None
        return slots, attn


class VideoSlotAttention(nn.Module):
    """Recurrent Video Slot Attention (SAVi/VideoSAUR style).

    Supports two slot initialization modes:
      - 'gaussian' (default in v2, Locatello et al. 2020): shared (mu, log_sigma) across all K slots,
        strictly permutation-equivariant so slot k cannot memorize fixed (x, y) Voronoi tiles across clips.
      - 'learned' (v1 baseline): distinct learned query per slot index.
    """

    def __init__(
        self,
        in_dim: int,
        n_obj_slots: int = 10,
        slot_dim: int = 128,
        n_iters_first: int = 3,
        n_iters: int = 2,
        init_mode: str = "gaussian",
        init_noise_std: float = 0.02,
    ):
        super().__init__()
        if init_mode not in ("gaussian", "learned"):
            raise ValueError(f"init_mode must be 'gaussian' or 'learned', got {init_mode!r}")
        self.n_obj_slots = n_obj_slots
        self.slot_dim = slot_dim
        self.n_iters_first = n_iters_first
        self.n_iters = n_iters
        self.init_mode = init_mode
        self.init_noise_std = init_noise_std
        if init_mode == "gaussian":
            self.slot_mu = nn.Parameter(torch.zeros(1, 1, slot_dim))
            self.slot_logsigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
            nn.init.xavier_uniform_(self.slot_mu)
        else:
            self.init_slots = nn.Parameter(torch.empty(1, n_obj_slots, slot_dim))
            nn.init.trunc_normal_(self.init_slots, std=0.05)
        self.cell = SlotAttentionCell(in_dim, slot_dim=slot_dim, mlp_hidden=slot_dim * 2)

    def sample_init_slots(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.init_mode == "learned":
            cur = self.init_slots.expand(batch_size, -1, -1).to(dtype=dtype)
            if self.training and self.init_noise_std > 0:
                eps = noise if noise is not None else torch.randn_like(cur)
                cur = cur + eps.to(dtype=dtype) * self.init_noise_std
            return cur
        # Shared Gaussian init (permutation-equivariant across all K slots)
        if noise is None:
            if self.training:
                noise = torch.randn(batch_size, self.n_obj_slots, self.slot_dim, device=device, dtype=torch.float32)
            else:
                gen = torch.Generator(device="cpu").manual_seed(0)
                noise = torch.randn(
                    1, self.n_obj_slots, self.slot_dim, generator=gen, dtype=torch.float32
                ).to(device).expand(batch_size, -1, -1)
        sigma = self.slot_logsigma.float().clamp(-4.0, 2.0).exp()
        cur = self.slot_mu.float() + sigma * noise.float()
        return cur.to(dtype=dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        dynamics: SlotDynamics | None = None,
        init_noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens: [B, S, M, D_in] -> (slots [B, S, K, D_slot], attn [B, S, K, M])."""
        B, S, _M, _D = tokens.shape
        cur = self.sample_init_slots(B, tokens.device, tokens.dtype, noise=init_noise)

        all_slots, all_attn = [], []
        for s in range(S):
            if s > 0 and dynamics is not None:
                cur = dynamics(cur)
            iters = self.n_iters_first if s == 0 else self.n_iters
            cur, attn = self.cell(tokens[:, s], cur, n_iters=iters)
            all_slots.append(cur)
            all_attn.append(attn)
        return torch.stack(all_slots, dim=1), torch.stack(all_attn, dim=1)


class SlotFeatureDecoder(nn.Module):
    """Spatial broadcast MLP decoder mapping K object slots to spatial target token features, alpha masks,
    and optional low-res patch appearance+motion targets (mean RGB + temporal motion magnitude).

    Normalizes slots before adding a learned 2D coordinate projection so positional embeddings cannot
    overwhelm slot content at initialization (preventing early Voronoi-tile lock-in).
    """

    def __init__(
        self,
        slot_dim: int = 128,
        out_dim: int = 384,
        grid: int = 16,
        hidden_dim: int = 256,
        pix_dim: int = 4,
    ):
        super().__init__()
        self.grid = grid
        self.out_dim = out_dim
        self.pix_dim = pix_dim
        yy = torch.linspace(-1.0, 1.0, grid)
        xx = torch.linspace(-1.0, 1.0, grid)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        coords = torch.stack([gy, gx, -gy, -gx], dim=-1).reshape(grid * grid, 4)  # [G*G, 4]
        self.register_buffer("coords", coords, persistent=False)
        self.slot_norm = nn.LayerNorm(slot_dim)
        self.pos_proj = nn.Linear(4, slot_dim)
        self.net = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim + pix_dim + 1),
        )
        self.apply(_init)
        # Keep initial coordinate amplitude modest relative to unit-norm slots
        nn.init.normal_(self.pos_proj.weight, std=0.1)

    def forward(
        self,
        slots: torch.Tensor,
        return_pix: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """slots: [..., K, D_slot] -> (pred_tokens [..., G*G, out_dim], alpha [..., K, G*G], [pred_pix [..., G*G, pix_dim]])."""
        lead = slots.shape[:-2]
        K, D = slots.shape[-2], slots.shape[-1]
        G2 = self.grid * self.grid
        flat = self.slot_norm(slots.reshape(-1, K, D))
        pos = self.pos_proj(self.coords).view(1, 1, G2, D)
        x = flat.unsqueeze(2) + pos
        y = self.net(x)  # [N, K, G2, out_dim + pix_dim + 1]
        feat = y[..., : self.out_dim]
        pix = y[..., self.out_dim : self.out_dim + self.pix_dim]
        mask_logits = y[..., -1]  # [N, K, G2]
        alpha = F.softmax(mask_logits.float(), dim=1).to(feat.dtype)
        pred = torch.einsum("nkp,nkpd->npd", alpha, feat).reshape(*lead, G2, self.out_dim)
        alpha_out = alpha.reshape(*lead, K, G2)
        if return_pix:
            pred_pix = torch.einsum("nkp,nkpd->npd", alpha, pix).reshape(*lead, G2, self.pix_dim)
            return pred, alpha_out, pred_pix
        return pred, alpha_out


class SlotJEPA(nn.Module):
    """Complete online Slot-JEPA world model."""

    def __init__(
        self,
        img: int = 128,
        patch: int = 8,
        frames: int = 32,
        tubelet: int = 4,
        dim: int = 384,
        depth: int = 6,
        heads: int = 6,
        n_obj_slots: int = 10,
        slot_dim: int = 128,
        dyn_depth: int = 2,
        dyn_heads: int = 4,
        dec_dim: int = 256,
        n_iters_first: int = 3,
        n_iters: int = 2,
        init_mode: str = "gaussian",
    ):
        super().__init__()
        self.enc = FrameTubeletEncoder(
            img=img, patch=patch, frames=frames, tubelet=tubelet, dim=dim, depth=depth, heads=heads
        )
        self.dynamics = SlotDynamics(slot_dim=slot_dim, depth=dyn_depth, heads=dyn_heads)
        self.slot_attn = VideoSlotAttention(
            in_dim=dim,
            n_obj_slots=n_obj_slots,
            slot_dim=slot_dim,
            n_iters_first=n_iters_first,
            n_iters=n_iters,
            init_mode=init_mode,
        )
        self.decoder = SlotFeatureDecoder(
            slot_dim=slot_dim,
            out_dim=dim,
            grid=self.enc.grid,
            hidden_dim=dec_dim,
        )

    @property
    def n_obj_slots(self) -> int:
        return self.slot_attn.n_obj_slots

    @property
    def slot_dim(self) -> int:
        return self.slot_attn.slot_dim

    def encode_video(
        self,
        x: torch.Tensor,
        keep_spatial: torch.Tensor | None = None,
        init_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode video frames into spatial tokens and recurrent object slots."""
        toks, pre = self.enc(x, keep_spatial=keep_spatial, return_pre_norm=True)
        slots, attn = self.slot_attn(toks, dynamics=self.dynamics, init_noise=init_noise)
        return {"tokens": toks, "pre_norm": pre, "slots": slots, "attn": attn}

    def rollout(self, last_slots: torch.Tensor, n_steps: int) -> torch.Tensor:
        """Autoregressively roll SlotDynamics forward for `n_steps` future time steps."""
        preds = []
        cur = last_slots
        for _ in range(n_steps):
            cur = self.dynamics(cur)
            preds.append(cur)
        return torch.stack(preds, dim=1)  # [B, n_steps, K, D_slot]

    def predict_future(
        self,
        x_ctx: torch.Tensor,
        n_future_steps: int,
        keep_spatial: torch.Tensor | None = None,
        init_noise: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode context clip `x_ctx` and roll out + decode `n_future_steps` future time steps."""
        ctx = self.encode_video(x_ctx, keep_spatial=keep_spatial, init_noise=init_noise)
        pred_slots = self.rollout(ctx["slots"][:, -1], n_future_steps)
        fut_tokens, fut_alpha, fut_pix = self.decoder(pred_slots, return_pix=True)
        return {
            **ctx,
            "pred_slots": pred_slots,
            "fut_tokens": fut_tokens,  # [B, n_future_steps, G*G, D]
            "fut_alpha": fut_alpha,    # [B, n_future_steps, K, G*G]
            "fut_pix": fut_pix,        # [B, n_future_steps, G*G, 4]
        }

    @staticmethod
    def project_tokens_from_slots(slots: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        """Assign each spatial patch the attention-weighted slot vector: [B, S, G*G, D_slot]."""
        return torch.einsum("bskp,bskd->bspd", attn, slots)

    def slot_token_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract slot-projected token features [B, S, G*G, D_slot], attn [B, S, K, G*G], and decoder alpha."""
        out = self.encode_video(x)
        _, alpha = self.decoder(out["slots"])
        h_slot = self.project_tokens_from_slots(out["slots"], out["attn"])
        return h_slot, out["attn"], alpha


def variance_floor_loss(pre_norm_tokens: torch.Tensor, target_std: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """Two-axis VICReg variance hinge preventing both static-position collapse and uniform-frame collapse.

    pre_norm_tokens: [B, S, M, D]
      - batch std (dim=0): prevents ignoring video content (e.g. outputting static 2D positional embeddings).
      - spatial std (dim=2): prevents collapsing all patches in a frame to one clip-level vector.
    """
    x = pre_norm_tokens.float()
    std_space = torch.sqrt(x.var(dim=2, unbiased=False) + eps)
    loss_space = F.relu(target_std - std_space).mean()
    if x.shape[0] > 1:
        std_batch = torch.sqrt(x.var(dim=0, unbiased=False) + eps)
        loss_batch = F.relu(target_std - std_batch).mean()
        return 0.5 * (loss_batch + loss_space)
    return loss_space


def slot_diversity_loss(slots: torch.Tensor, margin: float = 0.25) -> torch.Tensor:
    """Penalize off-diagonal positive cosine similarity above `margin` between distinct slots in the same step."""
    # slots: [B, S, K, D]
    z = F.normalize(slots.float(), dim=-1)
    sim = torch.einsum("bsid,bsjd->bsij", z, z)  # [B, S, K, K]
    K = slots.shape[2]
    eye = torch.eye(K, dtype=torch.bool, device=slots.device).view(1, 1, K, K)
    off_diag = sim.masked_fill(eye, -1.0)
    return F.relu(off_diag - margin).pow(2).sum(dim=(-1, -2)).mean() / max(1, K * (K - 1))
