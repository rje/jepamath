# Phase 3 Results: Written Numeral Glyphs & Zero-Shot Transitivity (`stage3`)

**Date:** 2026-12-15  
**Branch:** `program/v2` (`274b1fc` + this report & figure)  
**Spend:** **\$8.9174** net live Vast debit across all 8 runs (`\$29.8877 → \$20.9703` remaining; `\$9.0896` sum of per-job state ledgers; `0` active Vast instances against the \$60.00 hard cap)  
**Pre-Registered Phase 3 Gate Verdict:** **PASS**

---

## 1. Executive Summary

Across **4 experimental arms × 2 independent seeds (8 runs × 25,000 steps)** with equal-ink 3D numeral plaques (`Font A` training / unseen `Font B` evaluation), a vision-only JEPA trained solely on **object-free** `HandSign ↔ GlyphCard` pairs transfers zero-shot across **Objects → Hand Sign → Written Glyph** — while a equal-compute baseline trained directly on `Objects ↔ GlyphCard` collapses on unseen extrapolation and written Give-N:

1. **Zero-Shot Transitive Written Math Without Any `Objects ↔ Glyph` Pairing:**
   - Despite **never seeing physical objects alongside written numeral glyphs** during Stage 3, the grounded Ordered JEPA arms chain unseen `Font B` glyphs through their Stage-2 hand signs (`E_WrittenCount` `latent_chain` routine):
     - **Object-label branch (`ord-objlabel`):** **77.9%** overall (`85.8%` on `1..6`, **54.2%** on unseen `7..8`; `s1` reaches **89.2%** overall / **78.3%** on `7..8`), `E_GlyphList` = **79.3%** (`S_7,8` = **87.5%**), and `Sign ↔ Glyph` pairing = **77.2% / 83.4%** (`Font B`) and **85.3% / 91.2%** (`Font A`).
     - **Label-free branch (`ord-stage0`):** **63.5%** overall (`65.0%` on `1..6`, **59.2%** on unseen `7..8`), `E_GlyphList` = **70.7%** (`S_7,8` = **77.5%**), and `Sign ↔ Glyph` pairing = **71.9% / 82.8%** (`Font B`) and **77.8% / 89.7%** (`Font A`).
2. **Breaking the Static Subitizing Ceiling via Sequential Counting (`E_WrittenGiveN`):**
   - Just as in Stage 2, matching a **static slot-0** candidate box directly to a written glyph plaque (`latent_chain_bayes_centered`) hits the ~40–50% subitizing ceiling (**38.9%** on `ord-stage0` [`1-knower`], **46.7%** on `ord-objlabel` [`2-knower / 3-knower`]).
   - When the model first executes its **counted routine trace** (`latent_chain_counted_bayes_centered` / `latent_chain_counted_bayes_margin`, scored in strictly within-scene token-aligned octuples), zero-shot `Font B` written Give-N jumps to **81.1% / 88.6%** (`1..6`) and **75.0% / 84.6%** (`1..8`) on `ord-objlabel` (`pw_so = 0.944 / 0.961`, with `s1` passing **all `k = 1..8`** as a full **`CP-knower`**, `extrap_78_pass = True`) and **65.0% / 71.1%** (`1..6`, `pw_so = 0.863 / 0.876`, `5-knower / CP-knower` on `s0`) on the **label-free branch** (`ord-stage0`).
3. **Decisive Separation Over Both Pre-Registered Controls (`scr-stage0` & `direct-stage0`):**
   - **Scrambled control (`scr-stage0`):** Learns `Font B` `Sign ↔ Glyph` moderately (**59.4% / 54.1%**), yet collapses on compositional written math: `E_WrittenCount` = **27.5%** (`7..8` = **10.0%**), counted `E_WrittenGiveN` = **33.1%** (`1-knower`, both seeds), and `E_GlyphList` = **17.1%**.
   - **Direct-to-Glyph baseline (`direct-stage0`):** Even after direct supervised-style visual pairing on `12,000` `Objects ↔ GlyphCard` clips (`S_0` only), `direct-stage0` reaches only **35.2%** `E_WrittenCount` (`45.6%` `1..6`, **4.2%** on unseen `7..8` — complete failure to extrapolate), **19.7%** static `direct_1hop_bayes_centered` (`non-knower`, `pw_so = 0.594`), and **5.7%** `E_GlyphList`, with zero counting-routine bonus (`routine = 35.2%`, `nohint = 35.4%`, `static = 34.0%`).
4. **Strict Anti-Shortcut Audit & Zero Catastrophic Forgetting:**
   - `shortcut_audit["passed"] == True` on all 8 checkpoints (`fonts_disjoint = True`; `Font A` / `Font B` ink CV = `0.039` / `0.036`, `|corr(ink, k)| = 0.024 / 0.028`; object `ec = 0.0`, `eg = 0.0`, `dur = 0.068`, `inv = 0.994`). Both ordered arms generalize cleanly from seen `Font A` to unseen `Font B` (~6–8 pp gap) while fully preserving Stage-2 counting (`stage2_retain` = **95.2%** label-free / **91.0%** object-label) and Stage-0 permanence (`n0@start` = **42.8→43.3%** / **42.2→42.9%**).

![Phase 3 Summary Figure](figures/phase3_stage3_summary.png)

---

## 2. Protocol, Anti-Shortcut Equal-Ink `GlyphCard`, Leak Audit Fix, & Arms

### 2.1 Stimulus & Training Design
- **Equal-Ink SDF `GlyphCard` (`src/jepagen/glyph_fonts.py`, `src/jepagen/symworld.py`):** Digits `"1".."8"` are rendered onto a matte plaque (`GLYPH_BG_RGBA = (0.94, 0.94, 0.96, 1.0)`, `GLYPH_INK_RGB = (0.04, 0.05, 0.08)`) via 28-step signed-distance-field stroke-width bisection around `GLYPH_TARGET_INK = 0.24` (`fill = 0.82`), matching ink fraction across numerals `1..8` and isolating 6 training fonts (`Font A`) from 6 held-out evaluation fonts (`Font B`; `FONT_A_FILES ∩ FONT_B_FILES == ∅`).
- **Two Stage-3 Datasets (`12,000` clips each, `128 px`):**
  - `stage3_glyph_128`: `6,000` `sign2glyph` + `6,000` `glyph2sign` clips in **empty scenes with zero tray/floor objects**, pairing `HandSign` `S_k` with `Font A` `GlyphCard` `G_k` (`k = 1..8`, `SEG_GLYPH = 255` plaque mask).
  - `stage3_direct_128`: `6,000` `direct_count` + `6,000` `direct_given` clips (`N = 1..6`, `S_0` fist only) pairing physical tray objects directly with `Font A` `GlyphCard` `G_N` for equal-compute comparison.
- **Arms (`stage3-*`, 25,000 steps, `--lr 2e-4 --warmup 1000 --eval-every 5000 --loss l2 --pool-weight 2.0 --pool-grid 2 --change-weight 50`, seeds `0` and `1`):**
  1. **`ord-stage0` (label-free branch):** Initialized from `stage2f-ord-stage0-s{0,1}/ckpt_035000.pt`, 3-way mix (`55% stage3_glyph_128 + 35% stage2f_ordered_128 + 10% stage0_empty_128a`), `--mask-weight 0.25 --mask-head linear --mask-sample fg`.
  2. **`ord-objlabel` (object-label branch):** Initialized from `stage2f-ord-objlabel-s{0,1}/ckpt_035000.pt`, same 3-way mix (`35% stage2f_ordered_128 + 10% stage0_empty_128a`), `--mask-weight 0.25 --mask-head mlp --mask-sample fg`.
  3. **`scr-stage0` (scrambled negative control):** Initialized from `stage2f-scr-stage0-s{0,1}/ckpt_035000.pt`, 3-way mix (`55% stage3_glyph_128 + 35% stage2f_scrambled_128 + 10% stage0_empty_128a`), `--mask-head linear`.
  4. **`direct-stage0` (direct-to-glyph baseline):** Initialized from `stage1_inits/stage0_s{0,1}/ckpt_100000.pt` (skipping Stage 2), `85% stage3_direct_128 + 15% stage0_empty_128a`, `--mask-head linear` — same total Stage-3 compute budget (`25,000` steps) without the intermediate hand-sign bridge.

### 2.2 Anti-Leak Audit Fix (`aaede33`) & Baseline Clarifications
- **Within-Scene Octuple Fix for Counted `E_WrittenGiveN` (`aaede33`):** The pilot evaluation initially included `latent_chain_counted_raw` and cross-scene pooled `M_cnt`, which inadvertently paired scene `k`'s counted frames with query scene `q_idx`'s glyph renders (`row_q_mean = 0.1410` vs. `other_mean = 0.2392`, a same-scene illumination/viewpoint leak). Commit `aaede33` removed `latent_chain_counted_raw` completely and replaced cross-scene pooling with a strictly **within-scene, token-aligned `8×8` octuple energy matrix** `M_cnt[k, g] = ||P_sign(video_k) - P_sign(G_g^(k))||^2`, evaluated via `bayes_given_energies` (`latent_chain_counted_bayes_centered` and `latent_chain_counted_bayes_margin`). Verified at 5k (`stage3-ord-objlabel-s0`, `--limit 64`: `0.292`; full 5k runs on post-fix code: `0.122–0.483`) vs. 25k (`0.567–0.906` on ordered runs).
- **Note on `direct_1hop_transfer` in `E_WrittenGiveN`:** Just as `transfer_check` in Stage 2 tests Stage-0/1 object tracking during physical cube transfer rather than symbol comprehension, `direct_1hop_transfer` feeds the model the dynamic 6-frame `frames_glyph[:24]` clip showing the hand physically transferring `N` cubes into the tray. Consequently, all 4 grounded arms including `scr-stage0` (**70.6%**) and `direct-stage0` (**73.1%**, `4-knower`) solve `direct_1hop_transfer`, whereas true glyph-to-quantity comprehension (`latent_chain_bayes_*`, `latent_chain_counted_bayes_*`, and `direct_1hop_bayes_centered`) starkly separates the grounded ordered arms from both controls.

---

## 3. Quantitative Results at 25,000 Steps

### 3.1 Per-Run Results, 95% Bootstrap CIs, & Cloud Spend

| Run | Arm | State \$ | `S2G (B)` | `G2S (B)` | `WC Chain (B)` (`95% CI`) | `WC Dir (B)` | `WGiveN Stat (1-6)` | `WGiveN Cnt BC (1-6)` (`95% CI`, Wynn) | `WGiveN Cnt M (1-6)` | `GList (B)` (`95% CI`) | `n0@start` (`0k→25k`) |
|---|---|---:|---:|---:|---|---:|---:|---|---:|---|---:|
| `stage3-ord-stage0-s0` | label-free | \$1.3175 | 0.762 | 0.881 | 0.700 `[.646, .758]` | 0.142 | 0.361 | **0.733** `[.667, .794]` (**5K**) | **0.783** | 0.714 `[.643, .786]` | 43.0→42.4 |
| `stage3-ord-stage0-s1` | label-free | \$0.8143 | 0.675 | 0.775 | 0.571 `[.508, .625]` | 0.113 | 0.417 | **0.567** `[.506, .633]` (**2K**) | **0.639** | 0.700 `[.629, .772]` | 42.5→44.2 |
| `stage3-ord-objlabel-s0` | object-label | \$1.0199 | 0.750 | 0.781 | 0.667 `[.621, .717]` | 0.117 | 0.422 | **0.717** `[.656, .772]` (**3K**) | **0.806** | 0.750 `[.671, .821]` | 42.0→41.3 |
| `stage3-ord-objlabel-s1` | object-label | \$1.5954 | 0.794 | 0.887 | **0.892** `[.854, .925]` | 0.138 | **0.511** | **0.906** `[.861, .944]` (**CP\***) | **0.967** | **0.836** `[.771, .893]` | 42.3→44.5 |
| `stage3-scr-stage0-s0` | scrambled | \$1.7362 | 0.637 | 0.725 | 0.346 `[.300, .392]` | 0.113 | 0.389 | 0.378 `[.322, .439]` (**1K**) | 0.428 | 0.193 `[.136, .264]` | 43.7→45.2 |
| `stage3-scr-stage0-s1` | scrambled | \$0.8320 | 0.550 | 0.356 | 0.204 `[.163, .250]` | 0.096 | 0.300 | 0.283 `[.222, .344]` (**1K**) | 0.289 | 0.150 `[.093, .214]` | 41.8→43.9 |
| `stage3-direct-stage0-s0` | direct | \$0.9515 | 0.131 | 0.119 | 0.125 `[.083, .163]` | 0.329 | 0.217 | 0.106 `[.067, .150]` (**NK**) | 0.122 | 0.071 `[.036, .114]` | 46.1→46.5 |
| `stage3-direct-stage0-s1` | direct | \$0.8229 | 0.138 | 0.113 | 0.150 `[.108, .192]` | 0.375 | 0.194 | 0.200 `[.144, .256]` (**NK**) | 0.183 | 0.107 `[.057, .157]` | 46.0→45.7 |

*Notes: `\*CP` on `stage3-ord-objlabel-s1` passes both `1..6` and unseen extrapolation `7, 8` (`extrap_78_pass = True`). `direct-stage0` static `direct_1hop_bayes_centered` `1-6` = `0.233 [.183, .289]` (`s0`) / `0.161 [.111, .217]` (`s1`, both `NK`) and `direct_1hop_glyph_list` = `0.050` / `0.064`. Net live Vast debit across all 8 runs was **\$8.9174** (`\$29.8877 → \$20.9703`, vs. `\$9.0896` state-ledger sum including refunded/credit adjustments).*

### 3.2 Two-Seed Arm Means (`25k`) Across Font Splits, Modes, & Shortcut Controls

| Metric | `ord-stage0` (Label-Free) | `ord-objlabel` (Object-Label) | `scr-stage0` (Scrambled) | `direct-stage0` (Direct Baseline) |
|---|---:|---:|---:|---:|
| **`E_Sign2Glyph` (`Font B` / `Font A`)** | 0.719 / 0.778 | **0.772** / **0.853** | 0.594 / 0.675 | 0.134 / 0.112 |
| **`E_Glyph2Sign` (`Font B` / `Font A`)** | 0.828 / 0.897 | **0.834** / **0.912** | 0.541 / 0.606 | 0.116 / 0.119 |
| **`WCount` native\* routine `Font B` (`Font A`)** | 0.635 (0.706) | **0.779** (**0.850**) | 0.275 (0.300) | 0.352 (0.300) |
| **`WCount` native\* `1-6` / unseen `7-8` (`Font B`)** | 0.650 / **0.592** | **0.858** / 0.542 | 0.333 / 0.100 | 0.456 / **0.042** |
| **`WCount` native\* `am` / `so` (`Font B`)** | 0.650 / 0.621 | **0.767** / **0.792** | 0.279 / 0.271 | 0.396 / 0.308 |
| **`WCount` native\* `nohint` / `static` (`Font B`)** | 0.285 / 0.287 | **0.438** / **0.427** | 0.258 / 0.238 | 0.354 / 0.340 |
| **`WCount` `stage2_retain` routine `Font B` (`7-8`)** | **0.952** (**0.850**) | 0.910 (0.708) | 0.362 (0.017) | 0.067 (0.058) |
| **`WGiveN` Static `BC`\* `1-6` (`rho16` / `pw_so`)** | 0.389 (0.839 / 0.703) | **0.467** (0.921 / 0.729) | 0.344 (0.713 / 0.640) | 0.197 (0.330 / 0.594) |
| **`WGiveN` Counted `BC` `1-6` (`am` / `so`)** | **0.650** `(0.683 / 0.617)` | **0.811** `(0.833 / 0.789)` | 0.331 `(0.367 / 0.294)` | 0.153 `(0.139 / 0.167)` |
| **`WGiveN` Counted `BC` `N1_8` (`rho16` / `pw_so`)** | 0.592 `(0.766 / 0.863)` | **0.750** `(0.945 / 0.944)` | 0.267 `(0.534 / 0.619)` | 0.144 `(0.149 / 0.560)` |
| **`WGiveN` Counted `Margin` `1-6` (`N1_8` / `pw_so`)** | **0.711** `(0.692 / 0.876)` | **0.886** `(0.846 / 0.961)` | 0.358 `(0.292 / 0.624)` | 0.153 `(0.148 / 0.549)` |
| **`WGiveN` `direct_1hop_transfer` `1-6` (`pw_so`)** | 0.697 (0.984) | **0.869** (1.000) | 0.706 (0.982) | 0.731 (0.982) |
| **`E_GlyphList` native\* `overall` (`S_7_8`)** | 0.707 (0.775) | **0.793** (**0.875**) | 0.171 (0.213) | 0.057 (0.050) |
| **`E_GlyphList` `stage2_elist_retain` (`S_7_8`)** | 0.932 (0.962) | **0.954** (0.963) | 0.196 (0.138) | 0.046 (0.050) |

*\*Native route = `latent_chain` for Sign-bridged arms (`ord-*`, `scr-*`) and `direct_1hop` for `direct-stage0` (`direct_1hop_bayes_centered` for Static `BC`, `direct_1hop_glyph_list` for `E_GlyphList`).*

### 3.3 Wynn Per-$k$ Diagnostic on Zero-Shot `Counted Bayes Centered` (`Font B`, `25k`)

| Arm & Seed | `k = 1..8` Hit / False-Alarm (`Pass` at ≥ 0.67 hit & < 0.33 FA) | Wynn Stage (`extrap 7, 8`) |
|---|---|---|
| `ord-stage0-s0` (label-free) | `1:.87/.02P  2:.83/.07P  3:.70/.04P  4:.73/.06P  5:.67/.04P  6:.60/.05  7:.40/.04  8:.63/.04` | **5-knower** (False) |
| `ord-stage0-s1` (label-free) | `1:.77/.05P  2:.80/.10P  3:.53/.09   4:.43/.08   5:.40/.09   6:.47/.09  7:.20/.05  8:.43/.02` | **2-knower** (`cnt_bm`: 3K) |
| `ord-objlabel-s0` (object-label) | `1:1.00/.04P 2:.93/.09P  3:.73/.09P  4:.53/.04   5:.60/.06   6:.50/.05  7:.17/.01  8:.53/.06` | **3-knower** (`cnt_bm`: 4K) |
| `ord-objlabel-s1` (object-label) | `1:1.00/.01P 2:.97/.03P  3:.87/.04P  4:.90/.01P  5:.77/.02P  6:.93/.02P 7:.67/.00P 8:.90/.00P` | **CP-knower** (**True**) |
| `scr-stage0-s0` / `s1` | `s0: 1:.87/.08P 2:.53/.12 .. 7:.03 8:.13` · `s1: 1:.70/.08P 2:.33/.11 .. 7:.07 8:.07` | **1-knower / 1-knower** |
| `direct-stage0-s0` / `s1` | `s0: max .20/.12 (all fail)` · `s1: max .30/.09 (all fail)` | **non-knower / non-knower** |

---

## 4. Developmental Trajectories (`5k/10k → 15k → 25k`, `Font B`)

Because commit `aaede33` landed after the two pilot runs (`stage3-ord-stage0-s0` and `stage3-ord-objlabel-s0`), their `25k` checkpoints were re-evaluated under `aaede33` while their intermediate `5k/10k/15k` JSONs retain the unaffected `S2G`, `G2S`, `WCount`, static `WGiveN`, and `GList` curves (plus a leak-free 5k `--limit 64` check on `ord-objlabel-s0`: `counted_chain = 0.292`):

- **`ord-stage0` (label-free):**
  - `s0`: `S2G` `0.569 (10k) → 0.700 (15k) → 0.762 (25k)`; `WCount` `0.446 → 0.633 → 0.700`; `GList` `0.457 → 0.621 → 0.714`.
  - `s1` (all post-fix): `S2G` `0.338 (5k) → 0.562 (15k) → 0.675 (25k)`; `WCount` `0.183 → 0.475 → 0.571`; `WGiveN counted BC` `0.161 → 0.494 → 0.567`; `GList` `0.207 → 0.614 → 0.700`.
- **`ord-objlabel` (object-label):**
  - `s0`: `S2G` `0.306 (5k) → 0.669 (15k) → 0.750 (25k)`; `WCount` `0.300 → 0.633 → 0.667`; `GList` `0.314 → 0.650 → 0.750`.
  - `s1` (all post-fix): `S2G` `0.325 (5k) → 0.725 (15k) → 0.794 (25k)`; `WCount` `0.442 → 0.875 → 0.892`; `WGiveN counted BC` `0.483 → 0.861 → 0.906`; `GList` `0.414 → 0.736 → 0.836`.
- **`scr-stage0` (all post-fix):** `S2G` rises (`0.194/0.237 → 0.637/0.550`), yet `WCount` stalls (`0.142/0.150 → 0.275/0.225 → 0.346/0.204`) and `WGiveN counted BC` plateaus (`0.128/0.144 → 0.322/0.250 → 0.378/0.283`).
- **`direct-stage0` (all post-fix):** Direct 1-hop `WCount` plateaus early (`0.146/0.204 → 0.333/0.317 → 0.329/0.375`), `7-8` never leaves chance (**4.2%**), and `GList` remains flat at **5.7%**.

---

## 5. Mechanistic Findings & Honest Limitations

1. **Why the Intermediate Hand Sign Solves Extrapolation Where Direct Pairing Fails:** Pairing objects directly with printed digits (`direct-stage0`) gives `45.6%` on trained `1..6` and collapses to **4.2%** on unseen `7, 8`, with identical performance whether pointing cues are present (`35.2%`), removed (`nohint 35.4%`), or absent (`static 34.0%`). Because `G_7, G_8` never co-occurred with objects in `stage3_direct_128`, a direct object↔glyph learner cannot link glyph syntax to cardinality beyond static pattern matching. Routing through the grounded Stage-2 hand sign lets Ordered JEPAs compose the learned iterative counting dynamic (`Objects → S_k`) with the empty-scene symbolic bijection (`S_k ↔ G_k`), yielding **54.2%–59.2%** zero-shot `WCount 7-8` and **70.7%–79.3%** `GlyphList`.
2. **Sequential Counting Unlocks Large-Number Written Give-N:** Matching a static slot-0 box to a written numeral hits the same ~40–50% subitizing ceiling seen in Stage 2 (**38.9%** LF / **46.7%** OL), whereas generating the sequential counted sign trace before matching (`counted_bayes_centered` / `margin`) lifts zero-shot Give-N to **65.0% / 71.1%** (LF) and **81.1% / 88.6%** (OL, `CP-knower` across `1..8` on `s1`).
3. **Seed Variance & Label-Free vs. Object-Label Bottleneck:** Both ordered arms show ~13–22 pp seed spread (`ord-stage0` `WCount`: `0.700` vs. `0.571`; `ord-objlabel`: `0.667` vs. `0.892`). Interestingly, the label-free arm matches or exceeds `ord-objlabel` on `stage2_retain` (`95.2%` vs. `91.0%`) and unseen `WCount 7-8` (`59.2%` vs. `54.2%`), and its main gap vs. `ord-objlabel` sits at `Sign → Glyph` (`71.9%` vs. `77.2%`) and `N = 1..6` written readout (`65.0%` vs. `85.8%`).
4. **Cloud Execution Lessons Applied:** Mid-eval 20m stall timeouts killed `ep0` of `stage3-scr-stage0-s0` after completing training and `5k/15k` evals on a slower-CPU node (`stall_min = 20`); we salvaged `25k` locally on CPU at `\$0` cloud cost and raised `stall_min = 40`, `max_spend = 1.8` (`274b1fc`) for Wave 2C, which completed 100% cleanly on first episodes (`\$0.95` and `\$0.82`).

---

## 6. Gate Verification & Authorization for Phase 4

- **Pre-Registered Phase 3 Criterion Check:**
  - Held-out `Font B` zero-shot compositional transfer & written Give-N reaches **77.9–88.6%** (`ord-objlabel`, up to `89.2% / 96.7%` on `s1` with `CP-knower` extrapolation) and **63.5–71.1%** (`ord-stage0`), beating `scr-stage0` (**27.5–35.8%**, `1K`) and `direct-stage0` (**15.3–35.2%**, `NK`, **4.2%** on unseen `7, 8`) with cleanly separated CIs.
  - Anti-shortcut audit (`passed = True`), unseen font generalization, and Stage-0/Stage-2 retention (`42.8→43.3%`, `95.2%`) all pass.
- **Budget Status for Phase 4:** **\$20.9703** live Vast credit remaining (`0` active instances), comfortably covering the **\$13.00** Phase 4 (Stage 4 Grounded Symbolic Arithmetic) allocation while staying under the **\$60.00** cumulative hard cap.
