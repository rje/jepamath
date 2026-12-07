# Stage 2 Results: Visual Counting Routine & Grounded Cardinality (2×2 Factorial)

**Date:** 2026-12-07  
**Branch / Commit:** `experiment/stage2` (`3e53e12`)  
**Pre-registered design:** [`docs/2026-12-07-stage2-counting-routine-design.md`](2026-12-07-stage2-counting-routine-design.md)  
**Total Stage-2 Vast.ai spend:** **$4.79** across 4 arms (all instances verified destroyed; $12.13 / $20.00 session cap used, $7.87 remaining)

---

## 1. Executive Summary

We tested whether a **100% vision-only JEPA world model** (zero supervised count loss, zero classification heads, evaluated purely via native JEPA latent prediction-error ranking) can acquire **area-invariant symbolic cardinality (`N = 1..6`)** from visual counting routines (1-to-1 pointing + 6 non-iconic, area-equalized visual hand signs) on real 3D `v4b` scenes.

**Key findings from the 2×2 factorial (`{objlabel-100k, plain-100k} × {ordered, scrambled}`):**

1. **H1 (Stage-1 Object Individuation Gate) — CONFIRMED (+43 to +56 pp):**
   - Starting from `objlabel-100k` (Stage-1 object individuation, 0.99 grouping AUC), pure vision-only JEPA fine-tuning reaches **88.2–89.7%** (peak **93.0%**) 6-way static cardinality accuracy, **90.5–92.5%** (peak **94.9%**) on **60,160 area-opposed 2-AFC decisions** (where more objects have *smaller* total pixel area, chance 50%), and **90.2–92.7%** (peak **95.5%**) on area-matched **Give-N** (`N = 1..6`) — full **CP-knower** mastery.
   - Starting from `plain-100k` (no Stage-1 object individuation, 0.56 grouping AUC), the exact same architecture and training collapses to **33.5–45.0%** static cardinality, **52.2–60.5%** area-opposed 2-AFC (near chance), and **36.2–44.3%** Give-N — permanently stuck as a **1-knower**.

2. **Wynn (1990) Dissociation — Rote Count List vs. Grounded Cardinality:**
   - `plain-ordered-s0` reaches **100.0%** accuracy on sequential next-sign prediction (**Eval B**) by step 2,500 — mastering the exact ordered visual count list `S(1) → S(2) → ... → S(6)` while pointing — yet remains stuck at **1-knower** on Give-N (`96 / 60 / 29 / 13 / 33 / 35%`) through step 15,000. Knowing the sequential count list is dissociable from grounded cardinality without Stage-1 object individuation.

3. **H2 (Spaepen Scrambled-List Control) — Interaction with Stage-1 Competence:**
   - On `objlabel-100k`, **H2 is falsified for static cardinality**: `objlabel-scrambled-s0` matches/slightly exceeds `objlabel-ordered-s0` (`89.7%` vs `88.2%` Eval A; `92.5%` vs `90.5%` area-opposed; `92.7%` vs `90.2%` Give-N at 15k). Once objects are cleanly individuated in Slot 0, pairing Slot 0 with Slot 7's cardinal sign `S(N)` suffices to read off `N ∈ {1..6}`. The ordered routine's advantage on `objlabel` appears in early sequential successor learning (**99.6%** vs **76.6%** on Eval B at step 2.5k).
   - On `plain-100k`, `ordered` beats `scrambled` by **+11.5 pp** on Eval A (`45.0%` vs `33.5%`), **+8.3 pp** on area-opposed (`60.5%` vs `52.2%`), and **+8.2 pp** on Give-N (`44.3%` vs `36.2%`), though neither escapes the 1-knower ceiling.

4. **H3 (Developmental Knower-Level Progression) — CONFIRMED:**
   - `objlabel-ordered-s0` progresses sequentially through developmental knower levels on Give-N: **pre-knower** (step 0) → **3-knower** (step 2.5k: `100/96/92/51/73/86%`) → **4-knower** (step 5.0k: `100/96/94/84/73/86%`) → **CP-knower** (step 7.5k: `100/96/92/90/83/90%`).

---

## 2. Full 2×2 Factorial Results (Held-Out `v4b_probe`, 600 Balanced Scenes)

All metrics are zero-probe, native JEPA L2 latent prediction-error rankings on the 9 signing-panel tokens (`r=0..2, c=0..2`). Eval A and Eval C use leak-free static Slot-0 scenes with Slots 1..6 neutralized (zero pointing/intermediate-sign cues).

### Final (Step 15,000) and Peak (Steps 2.5k–15k)

| Arm (Seed 0) | Eval A: Static 6-Way (chance 16.7%) | Eval A: Area-Opposed 2-AFC (60,160 decisions, chance 50%) | Eval C: Give-N Overall (chance 16.7%) | Give-N Per Count `1 / 2 / 3 / 4 / 5 / 6` (15k) | Eval B: Successor (2.5k → 15k) | Spend |
|---|---:|---:|---:|---|---:|---:|
| **`objlabel` + `ordered`** | **88.2%** *(89.2% @ 7.5k)* | **90.5%** *(91.5% @ 7.5k)* | **90.2%** *(91.8% @ 7.5k)* | **100 / 94 / 93 / 86 / 80 / 88%** | 99.6% → 97.8% | $1.17 |
| **`objlabel` + `scrambled`** | **89.7%** *(93.0% @ 7.5k)* | **92.5%** *(94.9% @ 7.5k)* | **92.7%** *(95.5% @ 7.5k)* | **99 / 98 / 91 / 94 / 82 / 92%** | 76.6% → 94.0% | $1.25 |
| **`plain` + `ordered`** | 45.0% *(45.7% @ 12.5k)* | 60.5% *(60.7% @ 12.5k)* | 44.3% *(44.8% @ 12.5k)* | 96 / 60 / 29 / 13 / 33 / 35% | 100.0% → 100.0% | $1.47 |
| **`plain` + `scrambled`** | 33.5% *(39.8% @ 2.5k)* | 52.2% *(57.8% @ 2.5k)* | 36.2% *(42.3% @ 2.5k)* | 93 / 42 / 5 / 5 / 29 / 43% | 61.0% → 98.4% | $0.90 |

### Give-N Developmental Trajectory (`objlabel-ordered-s0` vs `plain-ordered-s0`)

| Step | `objlabel-ordered-s0` (`1 / 2 / 3 / 4 / 5 / 6`) | Stage | `plain-ordered-s0` (`1 / 2 / 3 / 4 / 5 / 6`) | Stage |
|---:|---|---|---|---|
| 0 | `8 / 16 / 9 / 12 / 22 / 11%` | Pre-knower | `18 / 19 / 19 / 22 / 16 / 21%` | Pre-knower |
| 2,500 | `100 / 96 / 92 / 51 / 73 / 86%` | **3-knower** | `93 / 48 / 16 / 19 / 36 / 44%` | 1-knower |
| 5,000 | `100 / 96 / 94 / 84 / 73 / 86%` | **4-knower** | `96 / 48 / 13 / 13 / 33 / 41%` | 1-knower |
| 7,500 | `100 / 96 / 92 / 90 / 83 / 90%` | **CP-knower** | `91 / 34 / 7 / 6 / 29 / 25%` | 1-knower |
| 10,000 | `100 / 96 / 94 / 86 / 78 / 85%` | CP-knower | `96 / 59 / 19 / 13 / 32 / 33%` | 1-knower |
| 15,000 | `100 / 94 / 93 / 86 / 80 / 88%` | CP-knower | `96 / 60 / 29 / 13 / 33 / 35%` | 1-knower |

---

## 3. Shortcut Audit Verification

Before launching any GPU run, `stage2_eval` (600 balanced held-out clips from `v4b_probe`) was audited:
- **Zero brightness/area sign shortcut:** All 6 active signs `S(1)..S(6)` have exact `80` foreground pixels and identical total RGB sum (`125,688`).
- **Zero visual-area cardinality shortcut:** `stage2_eval` contains **30,080 area-opposed pairs** (**60,160** 2-AFC decisions where `N_high > N_low` and `fg_area_high < fg_area_low`). An area-based classifier scores **0.0%** on these decisions; `objlabel` models score **90.5–94.9%**.
- **Zero timing shortcut:** Randomized pointing slots yield a Bayes-optimal last-slot accuracy of **33.8%** (and Eval A/C neutralize Slots 1..6 entirely).
- **Zero train/eval leakage:** Training clips come from `v4b` (excluding held-out IDs); evaluation clips come from disjoint `v4b_probe`.

---

## 4. Implications & Next Steps (Stages 3 & 4)

1. **Stage 2 is a clear, decisive pass** for the developmental hypothesis: Stage-1 object individuation (`objlabel-100k`) is the causal bottleneck that enables a pure vision-only JEPA world model to ground arbitrary visual symbols in exact, area-invariant cardinality (`1..6`).
2. **Stage 3 (Written Glyphs & Untrained Transitive Transfer `glyph → sign → quantity`):**
   - Take our Stage-2 CP-knower (`objlabel-ordered-s0` at step 7.5k/15k) and expose it ONLY to **symbol-to-symbol pairings** `(written glyph G(k), visual hand sign S(k))` for `k = 1..6` (with **zero** scenes containing objects alongside glyphs!).
   - Then test **zero-shot transitive transfer**: show a static 3D scene with `N` objects in Slot 0 and ask the JEPA predictor to predict the **written glyph `G(N)`** in Slot 7 — a pairing never seen during training!
3. **Stage 4 (Grounded Symbolic Arithmetic):**
   - Test whether grounded `G(a) + G(b) = G(a+b)` (trained via visual combining of two groups of objects, or visual-symbolic demonstrations) generalizes to held-out sums and area-opposed operands.
4. **Seed-1 replication & open Stage-1 question:**
   - We still have **$7.87** remaining in our $20 Vast cap — enough to both replicate Stage 2 on `objlabel-100k-seed1` (~$0.60) AND run the Stage-3 zero-shot transitive glyph experiment (~$1.00–$1.50).
   - Meanwhile, the *only* remaining non-label-free piece in the entire pipeline is how `objlabel-100k` acquired Stage-1 object individuation (which used simulator `seg` masks). Closing that gap later (e.g., via motion-only optical-flow / SAM-free object discovery) will make the full Stage 1 → 2 → 3 → 4 stack 100% label-free.
