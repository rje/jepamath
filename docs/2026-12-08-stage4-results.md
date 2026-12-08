# Stage 4 Results: Grounded Symbolic Arithmetic (`G(a) ± G(b) = G(c)`)

**Date:** 2026-12-08  
**Branch / Commit:** `experiment/stage4` (`f392cf6`)  
**Pre-registered design:** [`docs/2026-12-08-stage4-grounded-arithmetic-design.md`](2026-12-08-stage4-grounded-arithmetic-design.md)  
**Total Stage-4 Vast.ai spend:** **$2.32** across 5 runs (all instances verified destroyed; **$15.78 / $20.00** session cap used, **$4.22 remaining**)

---

## 1. Executive Summary

We tested whether fine-tuning our Stage-3 grounded JEPA world model (`stage3-align-objlabel-s0`) on 22 addition and subtraction equations paired with real 3D `v4b` scenes enables **compositional generalization to 8 completely held-out equations** (`2+3=5`, `4+2=6`, `2+2=4`, `3+3=6`, and their 4 subtraction inverses), evaluated strictly via native JEPA L2 prediction-error ranking (zero supervised loss, zero probes).

**Honest Result — Both H4.1 and H4.2 Are Falsified in Single-Pass ViT-JEPA:**

1. **100% Memorization of Seen Equations, ~Chance on Held-Out Equations:**
   - All five arms reached **`100.0%`** accuracy on the 22 seen equations (`Eval 4A`) by step 2,500–5,000, yet stayed near chance (`12.5–25.5%` 6-way, chance `16.7%`) on the 8 held-out equations—both in pure symbolic form (`Eval 4C`: `12.5–15.6%`) and even when the resulting 3D `scene(ans)` was shown in Slots `4..5` (`Eval 4B`: `12.5–18.5%` without operand dropout; `25.5%` peak with `--sym-dropout 0.7`).
2. **Exact Mechanistic Cause — Symbolic Shortcut / Modality Collapse:**
   - Memorizing a 22-entry lookup table over the crisp 27 top-strip symbolic tokens `(G(a), op, G(b)) → G(ans)` is vastly easier than counting 3D objects in the bottom `y=24..128` region. As soon as `G(a) op G(b)` appears in the top strip at test time (`Eval 4B`), the memorized symbolic lookup table **overrides the 3D scene below** (`area_opposed_acc = 46.5–52.7%` without dropout).
   - Blocking the shortcut during training via `--sym-dropout 0.7` (blanking `G(a), G(b)` on 70% of grounded clips) raised held-out `Eval 4B` modestly from `12.5% → 25.5%` at step 2,500 (`area_opposed_acc` `46.5% → 58.4%`, with `4+2=6` at `32%` and `5-2=3` at `72%`), before overfitting back to the symbolic lookup table by step 5,000 (`16.5%`).
3. **Unifying Principle Across Stages 2 → 3 → 4:**
   - **Stage 2 succeeded (`89–95%` CP-knower, `91–95%` area-opposed)** because static cardinality `Scene → S(N)` is a 1-hop perceptual readout over Stage-1 individuated objects, and the sequential successor `S(k) → S(k+1)` reached **`99.6–100.0%`**.
   - **Stage 3 succeeded ONLY via 2-hop latent chaining (`64.3%` zero-shot Glyph-Give-N, `75.1%` area-opposed)** while 1-hop direct `Scene → Glyph` stayed at chance (`16.0%`).
   - **Stage 4 failed in 1-hop single-pass prediction (`12.5–25.5%`)** for the exact same architectural reason: a standard feedforward ViT predictor does not spontaneously synthesize a multi-step arithmetic algorithm (`a + b`) from 22 discrete symbolic facts in one forward pass. Just as human children bridge Stage 2/3 into Stage 4 via **procedural "counting on"** (iterating the `+1` successor operator `b` times starting from `a`), compositional arithmetic in JEPA requires **iterative latent-space execution** (`succ^b(a)`), not single-pass table lookup.

---

## 2. Full Stage-4 Results Table (Chance = 16.7% 6-Way, 50.0% Area-Opposed)

| Arm | Step | Eval 4A: 22 Seen Symbolic | Eval 4B: 8 Held-Out Grounded | Eval 4B Area-Opposed *(8,266 dec.)* | Eval 4B-Ops *(Slots 0..3 only)* | Eval 4C: 8 Held-Out Pure Symbolic | Spend |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`grounded-objlabel-s0`** | 10k | **100.0%** | 12.5% *(13.5% @ 2.5k)* | 46.5% *(52.1% @ 2.5k)* | 12.5% | 15.6% *(17.2% @ 7.5k)* | $0.24 |
| **`grounded-plain-s0`** | 10k | **100.0%** | 18.5% | 48.3% | 20.5% | 14.1% | $0.55 |
| **`symonly-objlabel-s0`** | 10k | **100.0%** | 12.5% | 52.7% | 12.5% | 12.5% | $0.60 |
| **`symdrop-objlabel-s0`** | 2.5k / 5k | **100.0%** | **25.5%** / 16.5% | **57.6%** / **58.4%** | **25.0%** / 16.5% | 12.5% | $0.76 |
| **`symdrop-plain-s0`** | 5k | **100.0%** | **24.5%** | **59.9%** | 17.5% | 15.6% | $0.17 |

---

## 3. Complete Developmental Roadmap Synthesis (Stages 1 → 4)

| Developmental Stage | Core Result | Mechanism / Bottleneck Discovered |
|---|---|---|
| **Stage 1 (Core Number Sense)** | `objlabel-100k`: `0.99` grouping AUC, `96%` moved ID, `0.92–0.93` C10 hidden count. Unsupervised Slot-JEPA / SAVi / `trackv3` failed (< 0.50 AUC). | Object individuation is the causal bottleneck; pixel-heuristic & global-slot unsupervised methods fail on small 2–4% area 3D objects. |
| **Stage 2 (Visual Counting Routine)** | **PASS:** `objlabel` → **89.2–93.0%** static 6-way, **91.5–94.9%** area-opposed (60,160 dec.), **91.8–95.5%** Give-N (full **CP-knower** progression `pre → 3 → 4 → CP`). `plain` → **1-knower** (`34–45%`) despite `100%` rote count-list mastery. | Pure vision-only JEPA grounds arbitrary non-iconic symbols in area-invariant cardinality *if and only if* Stage-1 object individuation is present. Reproduces Wynn (1990) count-list vs. cardinality dissociation. |
| **Stage 3 (Written Glyphs — Zero-Shot)** | **PASS (via 2-hop latent chaining):** `align-objlabel` → **51.0%** 6-way, **75.1%** area-opposed, **64.3%** zero-shot Glyph-Give-N (`94/53/53/56/66/64%`), beating `plain` (+22.8 pp) and `scrambled` (+41.0 pp). Direct 1-hop = chance (`16.0%`). | Multi-hop transitive grounding works purely in JEPA latent space *only* with explicit latent chaining + `--latent-align`; single-pass ViT does not collapse 2-hop transitivity automatically. |
| **Stage 4 (Grounded Arithmetic)** | **FAIL in 1-hop single-pass:** `100.0%` on 22 seen equations, `12.5–25.5%` on 8 held-out equations across all 5 arms. | Symbolic lookup-table shortcut overrides 3D scenes; single-pass ViT cannot synthesize compositional `a ± b` from 22 facts. Next frontier: **iterative latent-space "counting on" (`succ^b(a)`)** using Stage 2's 99.6% successor operator. |
