# Stage 3 Design: Written Glyphs & Zero-Shot Transitive Transfer (`Scene → Sign → Glyph`)

**Date:** 2026-12-08  
**Prerequisite:** Stage 2 CP-knower (`objlabel-ordered-s0` @ step 7,500: 89.2% static cardinality, 91.5% area-opposed 2-AFC, 91.8% Give-N across `N=1..6`).

## 1. Scientific Question
In human mathematical development, once spoken or signed number words `S(1)..S(6)` are grounded in individuated objects (Stage 2), children acquire written numerals `G(1)..G(6)` through **symbol-to-symbol pairings** (e.g., flashcards pairing `"3"` with `"THREE"`) and transfer cardinality to written numerals **zero-shot**—without needing to re-experience counted object sets for every new notation.

**Question:** Can a 100% vision-only JEPA world model transfer grounded, area-invariant cardinality (`N = 1..6`) **zero-shot** from visual hand signs `S(k)` to completely novel written glyphs `G(k)` that have **never appeared in any clip containing 3D objects**?

## 2. Visual Design & Anti-Shortcut Guarantees
- **Disjoint glyph panel:** Top-right `24×24` corner (`y=0..24, x=104..128`, exact `3×3` ViT patch tokens `r=0..2, c=13..15`), completely disjoint from the top-left `24×24` hand-sign panel (`c=0..2`) and non-overlapping with 3D objects.
- **Six distinct written Arabic-numeral glyphs `G(1)..G(6)`** rendered in dark ink (`[32, 36, 48]`) on a warm cream card (`[236, 232, 220]`), opposite polarity to the light-on-dark hand signs `S(k)`.
- **Exact ink-area equalization:** Every active glyph `G(1)..G(6)` contains **exactly 72 ink pixels** and has the **exact same total RGB pixel sum**, eliminating any brightness or ink-area shortcut.
- **Strict zero-object flashcard isolation:**
  - **Stream 1 (50% of training batches — Stage-2 Replay):** Existing `stage2_train_ordered` clips (3D `v4b` objects + hand signs `S(k)`, **no written glyphs ever shown**).
  - **Stream 2 (50% of training batches — Stage-3 Flashcards):** Purely **zero-object** synthetic flashcard clips pairing `S(k)` (top-left) with `G(k)` (top-right) on randomized textured neutral backgrounds across three layouts (`sign_to_glyph`, `glyph_to_sign`, `joint`).
  - **Objects and written glyphs NEVER co-occur in any training clip.**

## 3. Pre-Registered 3-Arm Experiment
All arms run 10,000 steps of pure vision-only JEPA masked latent prediction (L2 loss against layer-normed EMA target encoder, zero supervised count/glyph cross-entropy) on preemptible RTX 5090s (~$0.25–$0.35/arm, ~$1.00 total):

| Arm | Initialization | Flashcard Pairing | Role |
|---|---|---|---|
| `stage3-objlabel-s0` | `objlabel-ordered-s0` @ 7.5k (Stage-2 CP-knower) | Matched `(S(k), G(k))` | **Primary treatment** |
| `stage3-plain-s0` | `plain-ordered-s0` @ 15k (Stage-2 1-knower) | Matched `(S(k), G(k))` | **Stage-1/2 prerequisite control** |
| `stage3-scrambled-s0` | `objlabel-ordered-s0` @ 7.5k (Stage-2 CP-knower) | Random `(S(k), G(rand))` | **Zero-leakage negative control** |

## 4. Pre-Registered Native JEPA Evaluations (Zero Supervised Probes)
Evaluated on 600 held-out `v4b_probe` scenes (100/count, 30,080 area-opposed pairs = 60,160 decisions):
1. **Eval 3A (Direct Zero-Shot `Scene → Glyph`):** Context = Slot 0 static 3D scene (`S(0)` top-left, `G(0)` top-right — no hand sign `S(N)` in pixels!). Target = Slot 7 glyph panel (`r=0..2, c=13..15`). Rank `G(1)..G(6)` by L2 error. Tests single-pass spontaneous transitivity.
2. **Eval 3C (Latent-Chained Zero-Shot `Scene → Ŝign → Glyph`):** Two-step compositional inference **purely in JEPA latent space** (never decoding to pixels!):
   - Step 1: `ẑ_sign = pred(enc(Slot 0 scene), ctx_slot0, tg_slot7_sign)`
   - Step 2: `p_glyph = pred(ẑ_sign, tg_slot7_sign, tg_slot7_glyph)`
   - Rank `G(1)..G(6)` by L2 error on Slot 7 glyph panel. Reports 6-way accuracy, **area-opposed 2-AFC (60,160 decisions)**, and **Glyph-Give-N** (`N=1..6`).
3. **Eval 3S (Flashcard Sanity):** `S(k) → G(k)` accuracy on zero-object flashcards (verifies symbol-to-symbol learning).
4. **Eval 2A (Stage-2 Retention):** Original `Scene → S(N)` static cardinality & area-opposed 2-AFC (verifies no catastrophic forgetting).

## 5. Pre-Registered Hypotheses
- **H3.1 (Zero-Shot Transitive Grounding):** `stage3-objlabel-s0` achieves `>= 75%` 6-way accuracy and `>= 80%` area-opposed 2-AFC on zero-shot `Scene → Glyph` (via Eval 3C latent chaining, and we also measure whether Eval 3A single-pass transitivity emerges), with **CP-knower** profile on zero-shot Glyph-Give-N.
- **H3.2 (Stage-1/2 Gate):** `stage3-objlabel-s0` beats `stage3-plain-s0` by `>= 35 pp` on zero-shot `Scene → Glyph` and area-opposed 2-AFC, even though `stage3-plain-s0` reaches `~100%` on Eval 3S (`S(k) → G(k)` flashcards).
- **H3.3 (Zero Leakage Control):** `stage3-scrambled-s0` stays at chance (`~16.7%` 6-way, `~50%` area-opposed) on Eval 3A & Eval 3C while retaining `~88–90%` on Eval 2A (`Scene → S(N)`).
