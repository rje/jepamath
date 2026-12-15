# Phase 2 Results: Vision-Only Symbolic Counting & Wynn Give-N (`stage2f`)

**Date:** 2026-12-15  
**Branch:** `program/v2` (`fa81fd7` + this report)  
**Spend:** **\$11.7338** across all 8 training/eval runs (`0` active Vast instances; **\$29.8877** live Vast credit remaining against the \$60.00 hard cap)  
**Pre-Registered Phase 2 Gate Verdict:** **PASS**

---

## 1. Executive Summary

Across **4 experimental arms × 2 independent seeds (8 runs × 35,000 steps)** on the anti-shortcut `stage2f` benchmark, a pure-vision JEPA world model acquires grounded symbolic counting and progressive Wynn Give-N comprehension **without language supervision or area/duration shortcuts**:

1. **Ordered Successor Principle vs. Spaepen Scrambled Control (+80.4 pp on unseen `N = 7, 8`):**
   - Starting from identical label-free Stage-1 checkpoints (`ord-stage0` vs. `scr-stage0`), ordered counting yields **91.9%** `E-List` accuracy (`97.5%` on `S_7,8`), **98.2%** trained `E-Count` (`1..6`), and **81.2%** unseen `N = 7, 8` Point-and-Count extrapolation (`s0: 80.8% [74.2%, 86.7%]`, `s1: 81.7% [75.0%, 88.3%]`).
   - Replacing the ordered sequence with a scrambled permutation control collapses `E-List` to **14.1%**, trained `E-Count` (`1..6`) to **44.2%**, and unseen `N = 7, 8` extrapolation to **0.8%** (`0.008` on both seeds, `[0.0%, 2.5%]` — an **80.4 percentage-point gap** with completely disjoint 95% CIs).
2. **Stage-1 Object Grounding Drives Hidden/Occluded Give-N Transfer:**
   - All three ordered arms solve visible pointing (`E-Count` `1..6`: **98.2%–99.2%**). However, removing Stage-1 object grounding (`ord-plain`, `--mask-weight 0`) degrades **Stage-0 `n0@start` object permanence** (`34.1% / 31.4%`, at or below the `35.2%` chance baseline) and sharply impairs occluded **Give-N `transfer_check`** (`1..6`: **55.6%** mean; `non-knower` / `2-knower`).
   - By contrast, the **label-free branch** (`ord-stage0`) preserves Stage-0 permanence (`43.0% / 42.5%`) and reaches **`5-knower` on both seeds** of `transfer_check` (**75.6%** `1..6`, `pw_so = 0.989`), while the **object-label branch** (`ord-objlabel`) reaches **`CP-knower` (full `1..6`) on both seeds** (**91.2%** `1..6`, `s0: 90.4% [87.1%, 93.8%]`, `s1: 92.1% [88.7%, 95.4%]`, `pw_so = 1.000`, `rho16 = 0.987`).
3. **Zero Area or Duration Shortcut Leakage (`stage2f_shortcut_audit.json`):**
   - `passed = True` across all 8 checkpoints (`ecount_area_size_opposed_acc = 0.0`, `egiven_area_size_opposed_acc = 0.0`, `ecount_duration_corr_N = 0.0078`, `egiven_size_opposed_strict_inversion_rate = 0.99375`). Area-matched and size-opposed accuracies match within noise on every grounded arm.

![Phase 2 Summary Figure](figures/phase2_stage2_summary.png)

---

## 2. Protocol, Generator Anti-Shortcut Design, & Audit

Each arm runs **35,000 steps** of `--loss l2 --pool-weight 2.0 --pool-grid 2 --change-weight 50 --p-prefix 0.85 --p-slot0 0.30 --p-slot6 0.25` mixing `85%` `stage2f_{ordered,scrambled}_128` (`16,000` clips: `3,200` List Recitation `L = 2..8`, `6,400` Point-and-Count `N = 1..6`, `6,400` Give-N `N = 1..6`) with `15%` Stage-0 `stage0_empty_128a` (`--allow-unlabelled`).

- **Arm definitions (`stage2f-*`, seeds `0` and `1`):**
  1. **`ord-stage0` (label-free branch):** Initialized from `stage1_inits/stage0_s{0,1}/ckpt_100000.pt`, `--mask-weight 0.25 --mask-head linear --mask-sample fg`.
  2. **`scr-stage0` (scrambled control):** Same Stage-0 label-free init & mask loss, trained on `stage2f_scrambled_128` (List Recitation and Point-and-Count signs permuted per clip; Give-N `S_N` sign identity preserved so cardinality–sign frequency matches `ord-stage0`).
  3. **`ord-plain` (no Stage-1 object grounding baseline):** Initialized from `plain_s{0,1}/ckpt_100000.pt`, `--mask-weight 0`.
  4. **`ord-objlabel` (object-label branch):** Initialized from `objlabel_s{0,1}/ckpt_100000.pt`, `--mask-weight 0.25 --mask-head mlp --mask-sample fg`.
- **`stage2f` Structural Controls:**
  - Constant-weight **(11, 5, 2) Paley BIBD** 3D hand signs (`S_1..S_8`, Hamming distance 6 between every pair, equal pixel area, closed fist `S_0`).
  - **50% N-independent static background distractor scenes** in List Recitation (`start_slot = 0`, `bg_box_n = 1..8`, `corr(bg_box_n, seq[-1]) = -0.0029` ordered / `-0.0060` scrambled).
  - **1.0s tubelet-aligned signs** (`[tail[0]]*(5-k_vis)+tail`) in slots `1..5` during Point-and-Count (`50%` silent pointing `frames_nohint`), never revealing `S_N` before slot `6..7`.
  - **Fixed 14-object hopper (`1 XL + 2 L + 3 M + 8 S`)** in `area_matched` Give-N plus strict `size_opposed` (`1..4` large vs. `5..8` small) candidate blocks; `99.4%` strict area inversion (`ecount_area_size_opposed_acc = 0.0`, `egiven_area_size_opposed_acc = 0.0`, `ecount_duration_corr_N = 0.0078`).
- **Parameter-Free Bayes-Inverted Give-N (`bayes_centered`, `bayes_margin`):** Evaluates `[8, 8]` prediction energies $E(c_k \to S_s)$ from static candidate piles $c_1..c_8$ in slot `0` to signs $S_1..S_8$ in slots `6..7`, removing target-sign visual entropy bias by row-centering (`col - row_mean`) or margin (`col - min_other`) with zero fitted parameters.

---

## 3. Quantitative Results at 35,000 Steps

### 3.1 Per-Run Results & Cloud Spend

| Run | Arm | Spend | `E-List` (`S7-8`) | `EC rt 1-6` (`95% CI`) | `EC rt 7-8` (`95% CI`) | `nh 1-6` | `st 1-6` | `GiveN BC 1-6` (`rho16`, Wynn) | `GiveN TC 1-6` (`pw_so`, Wynn) | `n0@start` (`0k→35k`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `stage2f-ord-stage0-s0` | label-free | \$1.2240 | 0.925 (0.967) | 0.992 `[.983, 1.00]` | 0.808 `[.742, .867]` | 0.467 | 0.481 | 0.417 (`0.871`, **2K**) | 0.750 (`0.992`, **5K**) | 46.2→43.0 |
| `stage2f-ord-stage0-s1` | label-free | \$1.3825 | 0.912 (0.983) | 0.972 `[.956, .986]` | 0.817 `[.750, .883]` | 0.475 | 0.472 | 0.408 (`0.836`, **2K**) | 0.762 (`0.986`, **5K**) | 46.0→42.5 |
| `stage2f-scr-stage0-s0` | scrambled | \$1.5466 | 0.175 (0.083) | 0.519 `[.475, .567]` | 0.008 `[.000, .025]` | 0.439 | 0.436 | 0.358 (`0.780`, **1K**) | 0.792 (`1.000`, **5K**) | 46.1→43.5 |
| `stage2f-scr-stage0-s1` | scrambled | \$1.2666 | 0.106 (0.100) | 0.364 `[.328, .406]` | 0.008 `[.000, .025]` | 0.333 | 0.317 | 0.287 (`0.701`, **1K**) | 0.679 (`0.986`, **3K**) | 46.0→41.8 |
| `stage2f-ord-plain-s0` | plain JEPA | \$1.4437 | 0.956 (1.000) | 0.981 `[.967, .992]` | 0.783 `[.725, .850]` | 0.533 | 0.522 | 0.425 (`0.886`, **2K**) | 0.492 (`0.902`, **NK**) | 33.1→34.1 |
| `stage2f-ord-plain-s1` | plain JEPA | \$1.3551 | 0.963 (0.983) | 0.992 `[.981, 1.00]` | 0.725 `[.650, .800]` | 0.439 | 0.314 | 0.296 (`0.695`, **1K**) | 0.621 (`0.914`, **2K**) | 33.8→31.4 |
| `stage2f-ord-objlabel-s0` | object-label | \$0.9645 | 0.900 (0.967) | 0.986 `[.975, .997]` | 0.542 `[.458, .625]` | 0.564 | 0.551 | 0.496 (`0.936`, **2K**) | 0.904 (`1.000`, **CP**) | 40.6→42.0 |
| `stage2f-ord-objlabel-s1` | object-label | \$2.5507 | 0.950 (1.000) | 0.997 `[.992, 1.00]` | 0.883 `[.825, .933]` | 0.631 | 0.608 | 0.504 (`0.946`, **3K**) | 0.921 (`1.000`, **CP**) | 44.0→42.4 |

*Abbreviations: `EC rt` = routine Point-and-Count; `nh` = silent pointing (`frames_nohint`); `st` = static box slot-0 only; `GiveN BC` = `bayes_centered`; `GiveN TC` = `transfer_check`; `pw_so` = pairwise size-opposed accuracy; Wynn stages `NK` = non-knower, `1K..5K` = 1..5-knower, `CP` = CP-knower.*  
*Total Stage-2 Vast spend: **\$11.7338**. (Run `stage2f-ord-objlabel-s1` experienced 5 failed/timed-out throttled-network setup episodes at \$2.08 before finishing cleanly from `ckpt_025000.pt` in 35m43s on episode 6 after adding `min_inet_down_mbps = 2500`, spending \$0.47 on ep6 for \$2.5507 cumulative).*

### 3.2 Two-Seed Arm Means & Area-Matched vs. Size-Opposed Breakdown (`35k`)

| Metric | `ord-stage0` (Label-Free) | `ord-objlabel` (Object-Label) | `ord-plain` (Plain JEPA) | `scr-stage0` (Scrambled) |
|---|---:|---:|---:|---:|
| **`E-List` overall (`S7-8`)** | **0.919** (0.975) | **0.925** (0.983) | **0.959** (0.992) | **0.141** (0.092) |
| **`E-Count` routine `1-6`** | **0.982** | **0.992** | **0.986** | 0.442 |
| **`E-Count` unseen `7-8`** | **0.812** | **0.712** `(0.542, 0.883)` | **0.754** | **0.008** |
| **`E-Count` nohint `1-6` / static `1-6`** | 0.471 / 0.476 | **0.597** / **0.580** | 0.486 / 0.418 | 0.386 / 0.376 |
| **`Give-N bayes_centered` `1-6` (`am` / `so`)** | **0.412** `(0.392 / 0.433)` | **0.500** `(0.504 / 0.496)` | 0.360 `(0.358 / 0.362)` | 0.323 `(0.292 / 0.354)` |
| **`Give-N bayes_centered` `rho16` / `pw_so`** | 0.854 / 0.721 | **0.941** / **0.770** | 0.790 / 0.690 | 0.741 / 0.642 |
| **`Give-N bayes_margin` `1-6` (`rho16` / `pw_so`)** | 0.394 `(0.798 / 0.754)` | **0.537** `(0.912 / 0.791)` | 0.377 `(0.736 / 0.718)` | 0.333 `(0.700 / 0.676)` |
| **`Give-N transfer_check` `1-6` (`am` / `so`)** | **0.756** `(0.771 / 0.742)` | **0.912** `(0.933 / 0.892)` | 0.556 `(0.537 / 0.575)` | 0.735 `(0.729 / 0.742)` |
| **`Give-N transfer_check` `ov` (`rho16` / `pw_so`)** | 0.631 `(0.929 / 0.989)` | **0.714** `(0.987 / 1.000)` | 0.472 `(0.710 / 0.908)` | 0.613 `(0.903 / 0.993)` |
| **`Give-N pure_request` `ov` (uncalibrated)** | 0.102 | 0.138 | 0.138 | 0.138 |
| **Wynn Knower Stage (`bayes_centered` / `TC`)** | **2K** / **5K** (both) | **2K–3K** / **CP** (both) | **1K–2K** / **NK–2K** | **1K** / **3K–5K** |

### 3.3 Wynn Per-$k$ Hit / False-Alarm Diagnostic (`35k`)

| Arm & Seed | `bayes_centered` (`k=1..4` Hit/FA, Pass at ≥0.67 hit & <0.33 FA) | `transfer_check` (`k=1..6` Hit/FA, Pass) |
|---|---|---|
| `ord-stage0` (`s0`, `s1`) | `1:1.00/.12P 2:.72/.09P 3:.35/.07 4:.38/.13` · `1:1.00/.15P 2:.78/.09P` → **2K, 2K** | passes `k=1..5` (`.70–1.00` hit, `.01–.07` FA); `k=6: .47/.12, .53/.12` → **5K, 5K** |
| `ord-objlabel` (`s0`, `s1`) | `1:1.00/.13P 2:.93/.05P 3:.55/.06` · `1:1.00/.16P 2:.95/.10P 3:.68/.05P` → **2K, 3K** | passes **all `k=1..6`** (`k=6: .75/.16P, .82/.14P`) → **CP, CP** |
| `ord-plain` (`s0`, `s1`) | `1:.97/.10P 2:.70/.12P` · `1:.93/.17P 2:.35/.08` → **2K, 1K** | `s0` fails `k=1` (`.65/.07`); `s1` passes `1..2` (`.90/.07P, .75/.08P`) → **NK, 2K** |
| `scr-stage0` (`s0`, `s1`) | `1:.95/.14P 2:.53/.11` · `1:.90/.12P 2:.35/.10` → **1K, 1K** | `s0` passes `1..5` (`.70–1.00` hit); `s1` passes `1..3` (`.72–.90`) → **5K, 3K** |

---

## 4. Developmental Trajectory (`5k → 35k`)

Training shows clean, progressive Wynn knower stage acquisition rather than lookup memorization:
- **`ord-stage0`:** `E-List` rises `0.48 → 0.92`; unseen `E-Count 7-8` climbs `0.32 (5k) → 0.57 (10k) → 0.77 (15k) → 0.84 (20k) → 0.81 (35k)`; `Give-N bayes_centered 1-6` climbs `0.26 (1K) → 0.28 (1K) → 0.35 (1K) → 0.35 (1K) → 0.41 (2K)` on both seeds; `transfer_check` progresses `2K (5k) → 5K (35k)`.
- **`ord-objlabel`:** `Give-N bayes_centered 1-6` advances `0.27 (1K) → 0.34 (1K) → 0.42 (1K/2K) → 0.47 (2K) → 0.50 (2K/3K)`; `transfer_check` reaches **`CP-knower` by `10k–15k`** and holds `0.904–0.921` through `35k`.
- **`scr-stage0`:** Remains flat at **`0.01`** on unseen `E-Count 7-8` from `5k` through `35k` and stalls at **`1-knower`** on `bayes_centered`.

---

## 5. Mechanistic Findings & Honest Limitations

1. **Ordered Recitation Teaches an Extendable Successor Map, Not Slot Memorization:** Only ordered training allows predicting never-counted cardinalities `7` and `8` (`0.812` vs. `0.008`) because the pointing trace steps through the same successor transitions `S_{k-1} → S_k` practiced in `E-List`. When pointing cues are stripped (`nohint`), `ord-objlabel` still scores `0.597` (`1..6`) vs. `0.386` for scrambled, showing internal iterative enumeration even without finger motion — though all arms fail `nohint` `N = 7, 8` (`0.000`).
2. **Stage-1 Object Permanence Is Required for Action-Grounded Give-N:** Despite matching `ord-stage0` on symbolic `E-List` (`0.959`) and visible `E-Count` (`0.986`), `ord-plain` (`--mask-weight 0`) loses tracked object permanence (`n0@start = 34.1 / 31.4`, chance `35.2%`) and collapses on `transfer_check` (`0.472` overall, `non-knower / 2-knower`). Tracking occluded/moved hopper items (`v4b` Stage 1) directly anchors how objects are removed and counted in Give-N.
3. **Raw Uncalibrated `pure_request` vs. Bayes-Inverted `Give-N`:** Because `S_k` visually varies across requests while candidate box piles do not shift the marginal energy of signs equally, raw `pure_request` energy without normalizing sign-specific visual entropy scores near chance (`0.10–0.16`). Parameter-free Bayes centering (`col - row_mean`) cleanly recovers calibrated subitizing/static matching (`0.412` / `0.500` `1-6`, `rho16 = 0.854 / 0.941`, `pw_so = 0.721 / 0.770`).
4. **Subitizing Ceiling vs. Sequential Counting (`1..6` vs. `7..8`):** In static slot-0 Give-N (`bayes_centered`), both grounded arms behave like developmental **subset-knowers** (`2-knower` / `3-knower` on exact criteria, smooth rank correlation `rho16 = 0.85–0.94` across `1..6`, near-chance `0.06` at unseen `7..8`). Extending `E-GiveN` beyond static subitizing to larger or unseen cardinalities (`7, 8`) motivates testing sequential/written numeral grounding in **Phase 3 (Stage 3)**.
5. **Infrastructure Lesson Applied:** Syncing `962` tiny individual `.npz` eval files choked `1684–1715` Mbps hosts during early `stage2f-ord-objlabel-s1` episodes; Phase 3+ evaluation datasets will be archived into single `.tar` bundles (`min_inet_down_mbps = 2500`).

---

## 6. Gate Verification & Authorization for Phase 3

- **Ordered > Scrambled on unseen `N = 7, 8`?** Yes (`0.812` vs. `0.008`, non-overlapping 95% CIs).
- **Ordered > Scrambled on Give-N?** Yes (`bayes_centered 1-6`: `0.412` / `2-knower` [`rho16 = 0.854`, `pw_so = 0.721`] vs. `0.323` / `1-knower` [`rho16 = 0.741`, `pw_so = 0.642`]).
- **Grounded Stage-1 > Plain JEPA on transfer Give-N & Permanence?** Yes (`ord-objlabel 0.912` `CP-knower` > `ord-stage0 0.756` `5-knower` > `ord-plain 0.556` `NK/2K`; `n0@start` `42.2–42.8%` vs. `32.8%`).
- **Stage 3 Proceeds** with **\$29.8877** Vast credit remaining (Phase 3 cap **\$11.00**, Phase 4 cap **\$13.00**) using Stage-2 checkpoints (`ord-stage0` and `ord-objlabel`) plus `scr-stage0` and a Stage-0/1 Direct-to-Glyph control (`stage3-direct-stage0`).
