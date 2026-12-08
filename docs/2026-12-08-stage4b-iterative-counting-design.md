# Stage 4B Design: Iterative Latent-Space "Counting On" (`succ^b(a)` / `pred^b(a)`)

**Date:** 2026-12-08  
**Motivation:** Stage 4 showed that a feedforward ViT-JEPA predictor cannot synthesize compositional `a ± b` in a single forward pass from 22 discrete equations (100% seen, 12.5–25.5% held-out due to symbolic lookup-table collapse). Here we test the human developmental mechanism—**procedural "counting on" / "counting down"**—by training ONLY elementary `±1` latent transition operators and rolling them out iteratively `b` times purely in JEPA latent space.

## 1. Training Protocol (ZERO Multi-Step Sums `b >= 2` Ever Seen!)
- **50% Stage-2 Replay (`stage2_train_ordered`):** Preserves Stage-1/2 grounded cardinality `Scene → S(N)` (~88–90%).
- **50% Elementary `±1` Transition Clips (zero 3D objects, randomized textured slate):**
  - **Successor (`+1`, `k ∈ {1..5}`):** Slots `0..3` show `(S(k), '+', G(k))`; Slots `4..7` show `(S(k+1), '+', G(k+1))`.
  - **Predecessor (`-1`, `k ∈ {2..6}`):** Slots `0..3` show `(S(k), '-', G(k))`; Slots `4..7` show `(S(k-1), '-', G(k-1))`.
- **Latent-Aligned Attractor Training (`--latent-align` + noise `std=0.05`):**
  - Context = `[Slot 3 sign tokens (9), Slot 3 operator tokens (9)]` taken from `F.layer_norm(tgt(x))` (+ light Gaussian noise `std=0.05` on 50% of steps so each `S(k)` becomes a self-denoising attractor in latent space!).
  - Target = `Slot 7 sign tokens (9)` (mapped to `S(k±1)` in the exact same layer-normed `tgt` space!) — PLUS `s2g_slot7` (`S(k) → G(k)`) so Stage-3 glyph readout stays aligned.
  - **Note on positional embeddings:** Since `pred` maps `Slot 3 sign + Slot 3 op → Slot 7 sign`, at test time we simply pass the output `ẑ` back into `pred` with positional indices `Slot 3 sign` (re-indexing the 9 latent vectors from Slot 7 to Slot 3!), allowing arbitrary `b = 1, 2, 3, 4, 5` iterative rollouts with a single shared predictor!

## 2. Pre-Registered Zero-Shot Compositional Evaluations (100% Native JEPA, Zero Probes)
1. **Eval 4B-Sym (Pure Symbolic Zero-Shot Iterative Arithmetic — All 30 Equations):**
   - Start from `ẑ_0 = F.layer_norm(tgt(S(a)))[:, slot3_sign]` and iterate `ẑ_{t+1} = pred([ẑ_t, z_op], [slot3_sign, slot3_op], slot7_sign)` `b` times purely in latent space (never decoding to pixels!).
   - Score `ẑ_b` against `S(1)..S(6)` (and via 1 final hop against `G(1)..G(6)`).
   - Reports **1-step (`b=1`, 10 equations)** and **ZERO-SHOT multi-step (`b >= 2`, 20 unseen equations, including all 8 Stage-4 held-out equations: `2+2=4, 3+3=6, 2+3=5, 4+2=6, 4-2=2, 6-3=3, 5-2=3, 6-4=2`)**, broken down by hop depth `b = 1, 2, 3, 4, 5`!
2. **Eval 4B-Grounded (End-to-End 3D Visual Scene Arithmetic `Scene A ± Scene B` — ZERO-SHOT!):**
   - Given two disjoint held-out `v4b_probe` 3D scenes (`Scene A` with `a` objects, `Scene B` with `b` objects — NO symbolic operands `a, b` in pixels!) and operator `op ∈ {+, -}`:
     - Step 1 (Stage 1→2): Predict `ẑ_0 = pred(enc(Scene A), slot0, slot7_sign)` purely in latent space.
     - Step 2 (Stage 1→2): Read `b̂` from `Scene B` via native JEPA prediction-error argmin.
     - Step 3 (Stage 4B): Roll out `pred` `b̂` times purely in JEPA latent space starting from `ẑ_0` → `ẑ_final`.
     - Score `ẑ_final` against `S(1)..S(6)` (and `G(1)..G(6)`).
   - Reports exact 6-way accuracy on all **20 zero-shot `b >= 2` equations** (and all 30 equations) + **area-opposed 2-AFC**!
3. **Eval 2A (Stage-2 Retention):** Verifies `Scene → S(N)` static cardinality & area-opposed 2-AFC are retained.

## 3. Pre-Registered 2-Arm Comparison (5,000 steps each, ~$0.35–$0.50 total)
- **`stage4b-iter-objlabel-s0`:** Initialized from `stage3-align-objlabel-s0` @ 2.5k.
- **`stage4b-iter-plain-s0`:** Initialized from `stage3-align-plain-s0` @ 5.0k.
- **Pre-registered Hypotheses:**
  - **H4B.1 (Zero-Shot Symbolic Composition):** `stage4b-iter-objlabel-s0` achieves `>= 90%` zero-shot accuracy on the 20 unseen `b >= 2` equations in `Eval 4B-Sym` (including `100%` on the 8 Stage-4 held-out equations!).
  - **H4B.2 (End-to-End Grounded 3D Visual Arithmetic):** `stage4b-iter-objlabel-s0` achieves `>= 70%` 6-way accuracy (and `>= 80%` area-opposed 2-AFC) on zero-shot `Scene A ± Scene B` (`b >= 2`), beating `stage4b-iter-plain-s0` by `>= 35 pp`.
