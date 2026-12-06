# Phase 2 Design & Pre-Registered Protocol: Object-Centric Slot-JEPA

**Date:** 2026-12-06  
**Builds on:** [Phase 1 findings synthesis](file:///home/rje/src/python/jepamath/docs/2026-12-06-phase1-findings.md)  
**Target code:** `src/jepatrain/slot_model.py`, `src/jepatrain/slot_train.py`, `src/jepatrain/slot_eval.py`, `tests/test_slot_jepa.py`

---

## 1. Scientific Hypothesis

Phase 1 showed that on identical 128 px v4b/v5 videos:
- **Plain patch-token ViT-JEPA** fails to bind object parts (0.607 grouping AUC, 0.432 color-hard AUC, 36.8% size-opposed hidden count).
- **Renderer-ID-supervised ViT-JEPA** succeeds (0.988 grouping AUC, 0.925 color-hard AUC, 80.5% / 75.2% size-opposed hidden count).
- **Pixel-heuristic motion contrastive supervision** fails because 79.7% of sampled cross-time positive pairs land on background/non-object tokens.

**Phase 2 Hypothesis:** Replacing flat patch-to-patch prediction with an **object-centric slot bottleneck (Slot-JEPA)**—recurrent competitive slot attention over per-step tubelet features coupled with autoregressive slot-dynamics prediction in EMA latent space—will induce unsupervised object individuation and temporal identity persistence from raw video alone, closing a substantial fraction of the gap between Plain JEPA and Renderer-ID JEPA on both object sense and size-opposed hidden counting.

---

## 2. Architecture (`src/jepatrain/slot_model.py`)

Inputs match Phase 1 exactly: clips `x` of shape `[B, 3, T=32, H=128, W=128]`, tokenized into `S = T // tubelet = 8` time steps of `G × G = 16 × 16 = 256` spatial tokens each (`patch = 8`, `tubelet = 4`).

### A. Per-Step Spatial Tubelet Encoder (`FrameTubeletEncoder`)
- Uses the same `Conv3d(3, dim, (tubelet, patch, patch), stride=(tubelet, patch, patch))` stem and `depth`-layer ViT (`dim=384, depth=6, heads=6` default; configurable).
- Self-attention runs **within each time step** (`[B * S, G * G, D]`) with 2D sin-cos spatial positional embeddings.
- **Why per-step instead of full 3D self-attention:**
  1. **Zero future leakage:** Encoding a prefix `0..c-1` yields identical per-step features to encoding the full clip, and EMA target features at step `s` never leak post-reveal frames into pre-reveal steps.
  2. **Forces temporal memory into slots:** Cross-step correspondence cannot be bypassed via dense patch-to-patch attention; it must flow through the `K` object slots.
  3. **Efficiency:** Attention operates on `256` tokens instead of `2,048` (`~64×` fewer attention pairs).

### B. Recurrent Competitive Slot Attention (`VideoSlotAttention`)
- Maintains `K` object slots (default `K = 10`, dimension `D_slot = 192`): enough capacity for up to 6 scene objects + claw + screen + container/background without artificial 4-slot truncation.
- **Initialization at `s = 0`:** Per-slot learned embeddings `init_slots ∈ R^{1 × K × D_slot}` (deterministic at eval, breaks symmetry cleanly without eval noise; small Gaussian jitter optional during training).
- **Step-to-step transition (`s > 0`):** Prior slots `Z_{s-1}` are passed through `SlotDynamics` (a 2-layer Transformer over the `K` slots with residual connection) to predict prior state `Z_prior_s` before attending to step `s` tokens.
- **Competitive spatial binding:** Standard Slot Attention with softmax normalized **across the `K` slots** (`A_s = softmax_k(Q K^T / sqrt(d))`, shape `[B, K, G*G]`), weighted-mean update + GRU + residual MLP, iterated `n_iters_first = 3` times at `s = 0` and `n_iters = 2` times for `s > 0`.
- **Slot-projected token representation (`tokens_from_slots`):** For compatibility with patch-level probes (`object_sense.py`, `count_by_n.py`), each patch `p` at step `s` receives `H_slot[s, p] = sum_k A_s[k, p] * Z_s[k]`. Patches bound to the same slot automatically share cosine similarity ≈ 1.0 regardless of color similarity to other objects.

### C. Autoregressive Slot Predictor (`SlotDynamics`) & Spatial Broadcast Feature Decoder (`SlotFeatureDecoder`)
- Given context slots `Z_{c-1}` at prefix cutoff `c`, `SlotDynamics` rolls forward autoregressively for `t = c .. S-1` to produce predicted future slots `Z_hat_t` (with learned step-delta conditioning).
- `SlotFeatureDecoder` maps any set of slots `Z ∈ R^{B × K × D_slot}` back to EMA target token space `R^{B × G*G × D}` via an MLP spatial broadcast decoder:
  - Each slot `k` is broadcast to the `G × G` grid concatenated with 2D sin-cos grid embeddings, producing per-slot predicted token features `F_k ∈ R^{G*G × D}` and spatial mask logits `m_k ∈ R^{G*G}`.
  - Normalized mask weights `alpha = softmax_k(m)` combine the per-slot predictions: `Y_hat = sum_k alpha_k * F_k`.
- **Native surprise compatibility:** Predicting `Y_hat_c .. Y_hat_{S-1}` against EMA target tokens `Y_c .. Y_{S-1}` produces the exact `[B, (S - c) * G * G, D]` prediction/target tensors expected by `TrainedSurprise` (`src/jepatrain/evaluate.py`).

---

## 3. Vision-Only Training Objective (Zero Labels, Anti-Collapse)

Every training step uses an EMA copy of the encoder + slot attention (`tgt_enc`, `tgt_slots`, momentum `0.996 → 1.0`, stop-grad) and samples a prefix cutoff `c ∈ [1, S - 1]` (plus optional spatial masking on context tokens with probability `mask_ratio`, default `0.25`, so slots must infer occluded/masked parts).

The total loss combines four clean, label-free terms:

1. **Future Token Prediction Loss (`L_fut_tok`, weight `1.0`):**
   - L2 (or Huber/L1) error between decoded predicted future tokens `Y_hat_t` (`t = c .. S-1`) and layer-normed EMA target tokens `Y_t`.
   - Supports the Phase 1 `change_weight` (upweighting patches that changed relative to frame `c * tubelet - 1`) and `pool_weight` (per-step mean feature prediction) so moving objects cannot be ignored.
2. **Context Spatial Grounding Loss (`L_ctx_tok`, weight `0.5`):**
   - Decodes context slots `Z_s` (`s = 0 .. c-1`) to predict `Y_s` (including any spatially masked context patches). This anchors slot masks cleanly to visible scene structure at every time step.
3. **Future Slot Consistency Loss (`L_fut_slot`, weight `0.25`):**
   - Smooth-L1 / L2 error between rolled-out predicted slots `Z_hat_t` and EMA target slots `Z_tgt_t` (`t = c .. S-1`, layer-normed). Because recurrent slot tracking maintains slot identity `k` across time, matching aligned slot indices directly trains latent object dynamics.
4. **Anti-Collapse & Slot Diversity Regularizers (`L_var` + `L_div`):**
   - **Feature variance floor (`L_var`, weight `0.1`):** VICReg-style hinge `mean(relu(1.0 - std(h, dim=batch_and_space)))` on online encoder outputs before final norm, preventing scratch-trained EMA collapse without resorting to pixel MSE.
   - **Slot cosine diversity (`L_div`, weight `0.05`):** Penalizes off-diagonal positive cosine similarity between distinct slots in the same clip/step (`mean(relu(cos(Z_i, Z_j) - margin))`), discouraging duplicate slots while allowing empty slots to stay distinct.

**Training diagnostics logged every 50 steps:** total loss, each loss component, encoder token feature std (collapse detector), slot attention entropy (normalized by `log K`), and number of active slots per clip (slots with max mask weight > 0.25).

---

## 4. Pre-Registered Evaluation & Go/No-Go Gates

All experiments train **vision-only** on the exact Phase 1 `v4b_128` (and/or `v5_128`) possible-clip shards with the same held-out triple exclusion list (`v4b_triples2000_128.pt.ids.json`), using two independent seeds (`seed 0`, `seed 1`) at matched step budgets (`30k` pilot; `100k` only if `30k` passes).

### Primary Endpoints (Evaluated Frozen Against Renderer Ground Truth)

| Endpoint | Metric | Plain JEPA 30k/100k (Floor) | Renderer-ID 30k/100k (Ceiling) | Slot-JEPA 30k Gate (Go to 100k) |
|---|---|---:|---:|---:|
| **Unsupervised object binding** | Foreground ARI (FG-ARI) of slot masks `A` / `alpha` vs `token_seg` | N/A (patch ViT) | N/A | **> 0.55** (both seeds) |
| **Object grouping** | Color-hard grouping AUC on `H_slot` (via `object_sense.py`) | 0.432 (v5 30k) | 0.925 (v5 30k) | **> 0.70** (both seeds, +0.25 over plain) |
| **Temporal identity** | Moved identity accuracy (`>= 2` tokens moved) | 54.8% (v5 30k) | 83.6% (v5 30k) | **> 68%** (both seeds) |
| **Visible count** | Box exact accuracy (0–3) & area-minus-size gap | 33.8% (v5 30k) | 57.8% (v5 30k) | **> 55%**, `|area - size| < 8 pts` |
| **Hidden size-opposed count** | Mixed-size 240-scene size-opposed ranking (100k gate) | 36.8% (v4b 100k) | 80.5% / 75.2% | **> 60%** lower CI bound (both seeds) |

### Explicit Kill Criteria
- **Kill at 5k steps (cheap sanity check):** If encoder feature std collapses (`< 0.1`), attention entropy stays near `1.0` (uniform masks across slots), or FG-ARI stays below a spatial-grid k-means baseline on `v4b_probe`, stop and diagnose before spending on 30k.
- **Kill at 30k steps:** If **neither** seed beats Plain JEPA by > 15 points on color-hard grouping AUC **and** clears FG-ARI > 0.50, close scratch-trained Slot-JEPA and evaluate Option C (frozen DINOv2/V-JEPA2 features + Slot-JEPA dynamics, i.e., DINOSAUR/VideoSAUR-JEPA) as the controlled ablation isolating encoder pretraining from slot binding.
