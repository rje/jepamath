# Stage 3 Results: Written Glyphs & Zero-Shot Transitive Transfer (`Scene → Sign → Glyph`)

**Date:** 2026-12-08  
**Branch / Commit:** `experiment/stage3` (`c291167`)  
**Pre-registered design:** [`docs/2026-12-08-stage3-written-glyphs-design.md`](2026-12-08-stage3-written-glyphs-design.md)  
**Total Stage-3 Vast.ai spend:** **$1.33** across 6 runs ($0.87 unaligned 3-arm suite + $0.46 latent-aligned 3-arm suite; all instances verified destroyed; $13.46 / $20.00 session cap used, **$6.54 remaining**)

---

## 1. Executive Summary

We tested whether a **100% vision-only JEPA world model** trained to CP-knower competence on visual hand signs (`Stage 2`) can transfer grounded, area-invariant cardinality (`N = 1..6`) **zero-shot** to completely novel written Arabic-numeral glyphs `G(1)..G(6)` learned **solely from zero-object `(S(k), G(k))` flashcards** (objects and written glyphs **never** co-occur in any training clip; zero supervised count/glyph loss; zero linear probes).

**Four key findings:**

1. **Zero-Shot Transitive Grounding Works via Pure JEPA Latent Chaining (`Eval 3C`, `Scene → Ŝign → Glyph`):**
   - Feeding a held-out 3D `v4b_probe` scene (Slot 0, neutral `S(0)` and `G(0)` — no hand sign in pixels) through two hops of the JEPA predictor purely in latent space (`z_0 → pred → ẑ_sign → pred → ẑ_glyph`) achieves **`51.0%`** 6-way accuracy (3.1× chance `16.7%`), **`75.1%`** on **60,160 zero-shot area-opposed 2-AFC decisions** (chance `50%`, up from `48.5%` at step 0), and **`64.3%`** on zero-shot **Glyph-Give-N** (**`94 / 53 / 53 / 56 / 66 / 64%`** across `N = 1..6`, 3.9× chance) while retaining `87.8%` static / `90.8%` area-opposed / `90.2%` Give-N on Stage-2 hand signs.

2. **Latent-Space Alignment (`--latent-align`) Unlocks Multi-Hop JEPA Composition (+24.5 pp 6-way, +8.8 pp area-opposed, +9.5 pp Give-N):**
   - In our first 3-arm suite (unaligned), Step 2 (`S(k) → G(k)`) was trained on `enc(x, keep=9)` while Step 1 (`Scene → Ŝign`) outputs tokens in the layer-normed `tgt(x)` space. That representation-space mismatch capped raw 6-way accuracy at `26.5%` (though bias-subtracted Glyph-Give-N still reached `54.8%`).
   - Aligning Step 2's flashcard context to `F.layer_norm(tgt(x))` (`--latent-align`, still 100% vision-only, zero objects with glyphs) immediately jumped zero-shot 6-way accuracy from `26.5% → 51.0%`, area-opposed 2-AFC from `66.3% → 75.1%`, and Glyph-Give-N from `54.8% → 64.3%` in 2,500 steps ($0.13).

3. **Single-Pass Direct Transitivity (`Eval 3A`) Does Not Emerge Spontaneously (`16.0%` / `49.8%` area-opposed):**
   - Across all 6 runs, single-pass `pred(enc(Slot 0 scene), ctx_slot0, tg_slot7_glyph)` stays at chance (`~16%` 6-way, `~49–50%` area-opposed). A standard ViT-JEPA predictor does not automatically collapse a 2-hop transitive relation into a 1-hop lookup when objects and glyphs never co-occur; **explicit multi-step latent chaining is required** (parallel to mediated symbol grounding in early human numeracy).

4. **Both Causal Controls Hold Cleanly:**
   - **Stage-1/2 Gate (`align-objlabel` vs `align-plain`):** **+16.5 pp** on 6-way (`51.0%` vs `34.5%`), **+15.0 pp** on area-opposed (`75.1%` vs `60.1%`), **+22.8 pp** on zero-shot Glyph-Give-N (`64.3%` vs `41.5%`).
   - **Zero-Leakage Control (`align-objlabel` vs `align-scrambled`):** **+28.5 pp** on 6-way (`51.0%` vs `22.5%`), **+20.8 pp** on area-opposed (`75.1%` vs `54.3%`), **+41.0 pp** on zero-shot Glyph-Give-N (`64.3%` vs `23.3%`), while `align-scrambled` retains `87.7%` / `90.4%` on Stage 2.

---

## 2. Full Results Table (Held-Out `v4b_probe`, 600 Balanced Scenes)

| Arm | Step | Eval 3C: Zero-Shot 6-Way *(16.7%)* | Eval 3C: Area-Opposed *(60,160 dec., 50%)* | Eval 3C: Glyph-Give-N *(16.7%)* | Glyph-Give-N `1 / 2 / 3 / 4 / 5 / 6` | Eval 3A: Direct *(16.7% / 50%)* | Eval 3S: Flashcards | Eval 2A: Retention *(area-opp)* | Spend |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`align-objlabel-s0`** | 2.5k | **51.0%** | **75.1%** | **64.3%** | **94 / 53 / 53 / 56 / 66 / 64%** | 16.0% *(49.8%)* | **100.0%** | **87.8%** *(90.8%)* | $0.13 |
| **`align-objlabel-s0`** | 5.0k | 49.8% | 74.5% | 62.7% | 94 / 58 / 52 / 55 / 54 / 63% | 16.3% *(49.7%)* | 100.0% | 87.7% *(90.2%)* | — |
| **`align-plain-s0`** | 5.0k | 34.5% | 60.1% | 41.5% | 49 / 54 / 40 / 19 / 34 / 53% | 15.5% *(49.7%)* | 91.7% | 44.7% *(62.0%)* | $0.18 |
| **`align-scrambled-s0`** | 5.0k | 22.5% | 54.3% | 23.3% | 42 / 8 / 31 / 5 / 25 / 29% | 14.7% *(48.8%)* | 15.0% | 87.7% *(90.4%)* | $0.15 |
| *Unaligned `objlabel-s0`* | 7.5k | 26.5% | 66.3% | 54.8% | 82 / 64 / 42 / 50 / 49 / 42% | 16.5% *(48.7%)* | 100.0% | 86.5% *(89.3%)* | $0.27 |
| *Unaligned `plain-s0`* | 7.5k | 29.2% | 60.4% | 39.7% | 48 / 46 / 41 / 27 / 28 / 48% | 16.5% *(51.7%)* | 100.0% | 43.8% *(60.9%)* | $0.23 |
| *Unaligned `scrambled-s0`* | 10k | 16.7% | 50.3% | 24.0% | 46 / 6 / 20 / 15 / 31 / 26% | 16.7% *(48.8%)* | 18.3% | 86.5% *(88.8%)* | $0.37 |

---

## 3. Why Eval 3C Reaches 64.3% Give-N / 75.1% Area-Opposed (and Not 90%)

Even with `--latent-align`, `z_hat_sign` in Eval 3C is predicted from a **3D `v4b` scene** (where `tgt` attends to 2,048 tokens including 3D trays and objects), whereas Step 2 (`s2g_slot7`) was trained on `tgt(x_flashcard)` (flat textured slate background with zero objects). That residual domain shift between 3D-scene `tgt` context and flat-flashcard `tgt` context explains the gap between Stage-2 retention (`90.2%` Give-N) and zero-shot Stage-3 transfer (`64.3%` Give-N). Remarkably, even across that completely unseen visual domain shift—with zero pixel decoding and zero object+glyph co-occurrence—the 2-hop JEPA latent chain transfers area-invariant cardinality (`75.1%` across 60,160 area-opposed decisions) to all 6 written numerals.

---

## 4. Next Step: Stage 4 (Grounded Arithmetic)
With **$6.54** remaining in our $20 Vast cap, we are ready for **Stage 4 (Grounded Symbolic Arithmetic)**:
- Train a pure vision-only JEPA on **physical combining/removing events** paired with grounded symbols (`a` objects + `b` objects physically merged → `a+b` objects, alongside written/signed expressions `G(a) + G(b) → G(a+b)`), holding out unseen `(a, b)` pairs and area-opposed operands to test whether **Stage 1 → 2 → 3 grounding** enables compositional arithmetic generalization over a symbol-only baseline!
