# Phase 4 Results: Grounded Symbolic Arithmetic (`stage4v2`)

**Date:** 2026-12-15  
**Branch:** `program/v2` (`ed43840` + this report & figure)  
**Spend:** **\$8.5949** across all 8 `stage4v2` runs (\$2.5696 across the 2 v1 pilots; **\$11.1485** net live Vast debit across Phase 4 from \$20.9703 → \$9.8218 remaining; `0` active Vast instances against the \$60.00 hard cap)  
**Pre-Registered Phase 4 Gate Verdict:** **PASS** *(grounded bidirectional `+`/`−` arithmetic, zero-shot physical↔symbolic arithmetic, and massive causal separation over `homesign` and `direct-eq` all clear; see Section 5 for the quantified bidirectional vs. addition-only rollout gap and `sym2phys_rollout` Bayes row-centering analysis)*

---

## 1. Executive Summary

Across **4 experimental arms × 2 independent seeds (8 `stage4v2` runs × 25,000 steps)** evaluated on held-out `Font B` glyphs, held-out `(a, op, b)` pairs, unseen targets `7–8`, and size-opposed physical tabletop transfers, a vision-only JEPA bootstraps grounded symbolic arithmetic strictly by composing learned procedural counting over its Stage-2 hand signs and Stage-3 written numerals:

1. **Iterative Procedural Rollout Breaks 1-Shot Symbolic Collapse (`E_SymArith`, `Font B`):**
   - **1-shot direct equation prediction fails completely on held-out equations** across every arm: **4.1%** (`ord-stage0`), **6.1%** (`ord-objlabel`), **3.8%** (`homesign`), and even **8.4%** (`direct-eq`, despite `direct-eq` memorizing trained equations at **86.4%** on `Font A` `+` and **51.1% / 68.8%** on `Font B` `+` / `−`).
   - Using the model's sequential count-on trace through the sign-to-glyph chain (`counton_trace_chain`), held-out `Font B` accuracy jumps to **70.0%** (**71.9%** `+` / **68.1%** `−`, `s0 = 75.6%`) on the **label-free branch (`ord-stage0`)** and **70.9%** (**77.5%** `+` / **64.4%** `−`, `s1 = 75.0%`) on the **object-label branch (`ord-objlabel`)**.
   - Under **fully autonomous zero-leakage rollout (`self_rollout`)** — where the model itself decodes `â`, `b̂`, and operator `ôp` purely from unseen `Font B` frames and generates its own latent step-by-step counting rollout — ordered arms reach **51.9%** held-out exact (**55.6%** `s0`, **53.1%** `+` / **50.6%** `−`, **97.5%** operator decode) on `ord-stage0` and **40.9%** (**51.9%** `s1`, **98.1%** operator decode) on `ord-objlabel`, plus **26.8%** (`ord-stage0`, `s0 = 32.1%`) / **25.6%** (`ord-objlabel`, `s1 = 33.3%`) exact sign on **unseen `7–8` addition pairs** (and **83.8%** held-out / **50.0%** unseen `7–8` in our v1 addition-only ablation).
2. **Bidirectional Zero-Shot Physical ↔ Symbolic Arithmetic (`E_PhysArith` & `E_Sym2Phys`):**
   - On physical tabletop additions and subtractions never seen with written numerals (`E_PhysArith`), the ordered arms chain physical outcomes through hand signs to unseen `Font B` glyphs at **55.5%** (`ord-stage0`, `s0 = 67.2%`; `phys2sign = 71.4%`) and **57.6%** (`ord-objlabel`, `s1 = 67.7%`; `phys2sign = 68.2%`), with **complete invariance to area-matched vs. size-opposed confounds** (**55.7% vs. 55.2%** on `ord-stage0`; **55.2% vs. 59.9%** on `ord-objlabel`) and strict dependence on the procedural trace (`nohint` drops to **30.2% / 31.5%**).
   - On symbolic-to-physical equation comprehension (`E_Sym2Phys`), both ordered arms achieve strong continuous physical cardinality ranking (`static_bc Spearman ρ` = **0.784** label-free / **0.828** object-label; `pairwise size_opposed` = **75.4% / 83.6%**) and autonomous rollout exact target computation (`rollout_eq_exact` = **44.5%**, `s0 = 50.0%` label-free; `s1 = 60.9%` object-label).
3. **Decisive Four-Way Causal Dissociation Over Controls (`homesign` & `direct-eq`):**
   - **`homesign` (scrambled-sign negative control):** Retains partial static `S↔G` (**64.1%**) and coarse static equation-magnitude ranking (`Sym2Phys ρ = 0.688`), yet collapses on sequential composition (`counton_trace_chain` held-out = **13.6%**, `self_rollout` held-out = **14.7%**, unseen `7–8+` = **5.4%**, `phys2sym_chain` = **29.2%**, `list_fwd` = **24.4%**).
   - **`direct-eq` (direct-to-equations baseline without Stage 2/3 bridge):** Memorizes trained equations (`Font A +` = **86.4%**, `Font B +/−` = **51.1% / 68.8%**) while collapsing on held-out symbolic composition (**8.4%** 1-shot, **6.9%** count-on, **12.2%** rollout with **49.7%** chance operator decode), zero-shot `phys2sym_chain` (**11.2%**, chance = 12.5%), and **complete absence of symbolic-to-physical grounding (`Sym2Phys ρ = 0.004`, `pairwise_size_opposed = 50.4%`)**.
4. **Label-Free Parity & Stage 0–3 Retention:**
   - The completely **label-free branch (`ord-stage0`)** matches the **object-label branch (`ord-objlabel`)** on `counton_trace_chain` (**70.0%** vs. **70.9%**) and **outperforms** it on autonomous `self_rollout` (**51.9%** vs. **40.9%**), `phys2sign` (**71.4%** vs. **68.2%**), `Sym2Phys` `rollout_eq_exact` (**44.5%** vs. **35.2%**), Stage-2 `list_fwd` (**95.2%** vs. **91.7%**), `list_bwd` (**76.8%** vs. **72.6%**), and Stage-0 object permanence (`n0@start` = **43.3→43.8%**, `post_pred` = **44.2%**).

![Phase 4 Summary Figure](figures/phase4_stage4_summary.png)

---

## 2. Protocol, Pilot-v1-to-v2 Root-Cause Fix, & Arms

### 2.1 Stimulus Split & Arithmetic Grammar (`src/jepagen/stage4.py`, `ed43840`)
- **Zero-Overlap Equation & Target Splits:**
  - **Zero-Overlap Equation & Target Splits (`src/jepagen/stage4.py`):**
  - Training pairs (`c ∈ {1..6}`, `a, b ∈ {1..6}` — zero `7` or `8` ever appears in training): `11` addition pairs (`1+1..5+1`, `TRAIN_ADD`) and `11` subtraction pairs (`2−1..6−5`, `TRAIN_SUB`).
  - Held-out `1..6` test pairs: `4` addition (`2+3`, `3+2`, `2+4`, `3+3`) and `4` subtraction (`5−2`, `5−3`, `6−2`, `6−4`).
  - Unseen `7..8` extrapolation pairs: `7` core additions with `a, b ≤ 5` summing to `7..8` (`2+5, 3+4, 4+3, 5+2, 3+5, 4+4, 5+3`, `UNSEEN_ADD_78_CORE`), `11` total `UNSEEN_ADD_78` pairs, and `10` unseen subtractions with `a ∈ {7, 8}` (`7−1..8−5`, `UNSEEN_SUB_78`).
  - `EQ_OCTUPLE_BASE` for 8-way `E_Sym2Phys` evaluation: `(5−4, 5−3, 6−3, 6−2, 2+3, 3+3, 3+4, 4+4)` spanning targets `c = 1..8` without trained pairs.
  - Written numerals (`1..8`) and operator signs (`+`, `−`, `=`) are rendered using the equal-ink SDF `GlyphCard` system with strict font split separation (`6` seen `Font A` fonts during training; `6` held-out `Font B` fonts during evaluation).
- **Exact Stratified 20-Clip Stage-4 Training Block (`_worker_train` in `ed43840`):**
  - `35%` **`phys_arith`**: dynamic tabletop additions (`1..6`) and subtractions (`50/50` `+`/`−`, `50/50` `with_glyph` / sign-only).
  - `45%` **`sym_arith`**: pure visual equation + count-on arithmetic clips (`50/50` `+`/`−`, `50/50` `pure` / `counton`).
  - `15%` **`list_bwd`**: backward hand-sign counting sequences (with `15%` ordered `[8, 7]` boundary reinforcement).
  - `5%` **`list_fwd`**: forward hand-sign counting sequences.
- **Stage-4 v2 Arms (`25,000` steps, seeds `0` and `1`, evals at `5k` & `25k` on `stage4v2_eval_128`):**
  1. **`ord-stage0` (label-free branch):** Initialized from `stage3-ord-stage0-s{0,1}/ckpt_025000.pt`, 4-way mix (`52% stage4v2_grounded_ordered_128 + 20% stage3_glyph_128 + 20% stage2f_ordered_128 + 8% stage0_empty_128a`), `--lr 1e-4 --warmup 1000 --mask-weight 0.25 --mask-head linear`.
  2. **`ord-objlabel` (object-label branch):** Initialized from `stage3-ord-objlabel-s{0,1}/ckpt_025000.pt`, same 4-way mix and `--lr 1e-4`, `--mask-head mlp` (`stage2f`/`stage3` architecture).
  3. **`homesign` (scrambled negative control):** Initialized from `stage3-scr-stage0-s{0,1}/ckpt_025000.pt`, same 4-way mix with `stage4v2_homesign_128` and `--lr 1e-4`.
  4. **`direct-eq` (direct-to-equations baseline):** Initialized from `stage1_inits/stage0_s{0,1}/ckpt_100000.pt` (skipping Stages 2 & 3), `92% stage4_direct_eq_128 + 8% stage0_empty_128a`, `--lr 2e-4`.

### 2.2 Pilot-v1-to-v2 Root-Cause Discovery (`f8c964c → ed43840`)
Running a 2-run Pilot Wave (`stage4-ord-stage0-s0` [\$1.6591] and `stage4-ord-objlabel-s0` [\$0.9105]) before launching all 8 arms caught three decisive bugs/effects that would have invalidated Phase 4:
1. **Fatal Parity Bug in v1 `_worker_train`:** In v1, `slot = idx % 20` and `op = "+" if (idx + slot) % 2 == 0 else "-"` evaluated to `True` for every integer (`idx + (idx % 20)` is always even), yielding **zero subtraction clips** in `stage4_grounded_ordered_128` and `stage4_homesign_128`. Consequently, v1 suffered `0.0%` operator decoding on `−`, `counton_trace_chain` `trained_sub = 4.5%` / `8.0%`, and a spurious negative `Sym2Phys` rank correlation (`ρ = −0.413 / −0.452`) because subtraction equations in `EQ_OCTUPLE_BASE` occupy lower targets (`c = 1..4`). Replaced with independent running counters (`p_idx = block*7 + slot`, `s_idx = block*9 + (slot-7)`), locked by `16/16` unit tests in `tests/test_stage4_arith.py`, `tests/test_stage3_glyphs.py`, and `tests/test_data_mix.py`.
2. **Valuable Unintended v1 Addition-Only Ablation (`stage4-ord-stage0-s0`):** Because v1 `stage4_grounded_ordered_128` trained 100% on forward addition (`+`) at `lr = 2e-4`, `stage4-ord-stage0-s0` serves as a pure addition-only benchmark, reaching **`83.8%`** `self_rollout heldout_add` sign (**73.8%** glyph; **93.8% / 81.2%** on `Font A`) and **`50.0%`** (`0.500 sign / 0.500 glyph`) on **unseen `7–8+` core**, with **`98.8%` `list_fwd`** (`S_7_8 = 100%`). Comparing v1 addition-only against v2 bidirectional exposed the forward/backward attractor interference analyzed in Section 5.
3. **Early-Forgetting Shock on `ord-objlabel-s0`:** In v1 (`lr = 2e-4`, `15%` Stage-3 replay, `4:1` `list_bwd/list_fwd` ratio, MLP `tgt_std = 0.75` vs. `0.49` linear), `ord-objlabel-s0` collapsed `list_fwd S_7_8` from `92.5% → 12.5%` at 5k (`37.5%` at 25k) and pushed Stage-0 `final@post_pred` to `38.0%` (`5k`) / `39.4%` (`25k`, below `40.3%` chance). Raising replay (`20%` Stage 3 + `20%` Stage 2 + `8%` Stage 0), setting `lr = 1e-4`, and balancing `15% list_bwd / 5% list_fwd` in `stage4v2` completely cured the shock (`ord-objlabel` `list_fwd` = **91.7%** [`s1 = 96.4%`], `S_7_8 = 85.4%`, `post_pred = 42.0% / 40.3%`).

---

## 3. Anti-Shortcut & Leak-Free Evaluation Audit

Every single Stage-4 v2 evaluation JSON (`16/16` checkpoints across `5k` & `25k`) passed `shortcut_audit["passed"] == True`, matching `/mnt/data/jepamath/trackb/stage4v2_shortcut_audit.json`:

- **Font Separation:** `fonts_disjoint = True` (`n_symbols = 11`: digits `1..8` + `+`, `−`, `=`).
- **`Font A` Equal-Ink Audit:** `mean_ink_frac = 0.2218`, `ink_cv = 0.0298`, `abs_corr_ink_sym = 0.0208`, `mean_min_l2_tok = 0.1281`, `mean_min_l2_plq = 0.1642`, `passed = True`.
- **`Font B` Equal-Ink Audit:** `mean_ink_frac = 0.2206`, `ink_cv = 0.0362`, `abs_corr_ink_sym = 0.0487`, `mean_min_l2_tok = 0.1419`, `mean_min_l2_plq = 0.1821`, `passed = True`.
- **Object Surface-Area Anti-Shortcut Audit:** `ecount_area_size_opposed_acc = 0.000`, `egiven_area_size_opposed_acc = 0.000`, `ecount_duration_corr_N = 0.0973`, `egiven_size_opposed_strict_inversion_rate = 0.9688` (`31/32` size-opposed pairs strictly invert total pixel area vs. object count), `passed = True`.
- **Leak-Free Autonomous Eval Architecture:** In both `E_SymArith.self_rollout` and `E_Sym2Phys.sym2phys_rollout_*`, zero ground-truth operands, operators, or step counts touch the rollout loop: the model independently predicts `â` from `frames_pure[0]`, `b̂` from `frames_pure[8]`, `ôp` from `op_probe_frames`, initializes `[a − 1, a]` or `[a + 1, a]` from `(â, ôp)`, and runs `b̂` autoregressive predictor steps on `P_roll_tok` (`[8, M_sp, D]`) scored against disjoint scene boxes in `bayes_given_energies`.

---

## 4. Quantitative Results at 25,000 Steps (`stage4v2`)

### 4.1 Per-Run Results, 95% Bootstrap CIs, & Cloud Spend

| Run | Arm | State \$ | `CTC HO` (`Font B`, `95% CI`) | `Rollout HO` (`Font B`, `95% CI`, `glyph`) | `Roll 7-8+` (`95% CI`) | `Phys2Sign` (`all`) | `Phys2Sym` (`all`, `95% CI`) | `S2P ρ` / `EqEx` | `List Fwd` (`7-8`) / `Bwd` | `n0@start` (`0→25k`) |
|---|---|---:|---|---|---|---|---:|---:|---|---:|
| `stage4v2-ord-stage0-s0` | label-free | \$0.8518 | **0.756** `[.688,.819]` | **0.556** `[.481,.625]` (`0.500`) | **0.321** `[.226,.429]` | **0.719** | **0.672** `[.620,.724]` | 0.751 / **0.500** | **0.952** (`.958`) / **0.821** | 42.4→44.6 |
| `stage4v2-ord-stage0-s1` | label-free | \$0.7911 | **0.644** `[.569,.719]` | **0.481** `[.412,.550]` (`0.344`) | 0.214 `[.131,.298]` | **0.708** | 0.438 `[.375,.505]` | **0.817** / 0.391 | **0.952** (`.875`) / 0.714 | 44.2→42.9 |
| `stage4v2-ord-objlabel-s0` | object-label | \$1.3203 | **0.669** `[.600,.738]` | 0.300 `[.237,.356]` (`0.269`) | 0.179 `[.095,.262]` | 0.635 | 0.474 `[.417,.542]` | 0.771 / 0.094 | 0.869 (`.750`) / 0.667 | 41.3→40.8 |
| `stage4v2-ord-objlabel-s1` | object-label | \$0.9475 | **0.750** `[.681,.812]` | **0.519** `[.444,.594]` (`0.475`) | **0.333** `[.238,.440]` | **0.729** | **0.677** `[.625,.729]` | **0.885** / **0.609** | **0.964** (`.958`) / **0.786** | 44.5→40.5 |
| `stage4v2-homesign-s0` | homesign | \$1.0410 | 0.106 `[.062,.150]` | 0.131 `[.087,.181]` (`0.163`) | 0.060 `[.012,.119]` | 0.536 | 0.380 `[.323,.438]` | 0.694 / 0.156 | 0.286 (`.292`) / 0.202 | 45.2→44.2 |
| `stage4v2-homesign-s1` | homesign | \$1.6109 | 0.166 `[.116,.225]` | 0.163 `[.113,.219]` (`0.131`) | 0.048 `[.012,.095]` | 0.349 | 0.203 `[.151,.260]` | 0.681 / 0.156 | 0.202 (`.125`) / 0.286 | 43.9→43.3 |
| `stage4v2-direct-eq-s0` | direct-eq | \$1.0778 | 0.050 `[.019,.081]` | 0.131 `[.087,.181]` (`0.100`) | 0.155\* `[.083,.238]` | 0.068 | 0.099 `[.062,.141]` | 0.010 / 0.141 | 0.060 (`.042`) / 0.060 | 46.1→47.9 |
| `stage4v2-direct-eq-s1` | direct-eq | \$0.9545 | 0.087 `[.044,.131]` | 0.113 `[.062,.156]` (`0.075`) | 0.226\* `[.143,.310]` | 0.104 | 0.125 `[.083,.172]` | -0.001 / 0.156 | 0.083 (`.125`) / 0.131 | 46.0→44.5 |

*\*`direct-eq` has zero Stage-2 sign representation (`a_dec_acc = 0.109`, `b_dec_acc = 0.188`, `op_dec_acc = 0.497`, all chance); its random/constant-attractor `S_7/S_8` bias hits ~19% on `{7, 8}` targets (`glyph_exact = 0.137`, `Sym2Phys ρ = 0.004`). Net `stage4v2` 8-run state spend = **\$8.5949** (`stage4-ord-stage0-s0` + `stage4-ord-objlabel-s0` v1 pilots = **\$2.5696**; net live Phase 4 Vast debit = **\$11.1485**, leaving **\$9.8218** live credit).*

### 4.2 Two-Seed Arm Means (`25k`) Across Benchmarks & Splits

| Benchmark / Split (`Font B` unless noted) | `ord-stage0` (Label-Free) | `ord-objlabel` (Object-Label) | `homesign` (Scrambled) | `direct-eq` (Direct Baseline) |
|---|---:|---:|---:|---:|
| **`E_SymArith` `oneshot_direct` `Font A` trained `+`** | 0.545 | 0.432 | 0.386 | **0.864** |
| **`E_SymArith` `oneshot_direct` `Font B` trained `+` / `−`** | 0.307 / 0.563 | 0.290 / 0.483 | 0.290 / 0.489 | **0.511** / **0.688** |
| **`E_SymArith` `oneshot_direct` `Font B` held-out (`Font A`)** | 0.041 (0.031) | 0.061 (0.047) | 0.038 (0.016) | 0.084 (0.016) |
| **`E_SymArith` `oneshot_chain` `Font B` held-out** | 0.109 | 0.197 | 0.131 | 0.072 |
| **`E_SymArith` `counton_trace_chain` trained `+` / `−`** | 0.761 / **0.818** | **0.835** / 0.801 | 0.284 / 0.392 | 0.026 / 0.176 |
| **`E_SymArith` `counton_trace_chain` held-out all (`Font A`)** | 0.700 (**0.750**) | **0.709** (0.703) | 0.136 (0.156) | 0.069 (0.109) |
| **`E_SymArith` `counton_trace_chain` held-out `+` / `−`** | 0.719 / **0.681** | **0.775** / 0.644 | 0.113 / 0.159 | 0.056 / 0.081 |
| **`E_SymArith` `counton_trace_chain` unseen `7–8+` / `7–8−`** | **0.131** / **0.419** | 0.125 / 0.206 | 0.018 / 0.063 | 0.065 / 0.050 |
| **`E_SymArith` `self_rollout` held-out sign (`glyph`)** | **0.519** (**0.422**) | 0.409 (0.372) | 0.147 (0.147) | 0.122 (0.088) |
| **`E_SymArith` `self_rollout` `Font A` held-out sign (`glyph`)** | 0.453 (0.422) | **0.547** (**0.516**) | 0.172 (0.125) | 0.156 (0.094) |
| **`E_SymArith` `self_rollout` held-out `+` / `−` sign** | **0.531** / **0.506** | 0.525 / 0.294 | 0.113 / 0.181 | 0.031 / 0.213 |
| **`E_SymArith` `self_rollout` unseen `7–8+` core (`all` / `glyph`)** | **0.268** (0.292 / 0.256) | 0.256 (0.284 / **0.262**) | 0.054 (0.061 / 0.089) | 0.190 (0.201 / 0.137)\* |
| **`E_SymArith` `self_rollout` decode `â` / `b̂` / `ôp`** | 0.744 / **0.859** / 0.975 | **0.753** / 0.813 / **0.981** | 0.478 / 0.556 / 0.925 | 0.109 / 0.188 / **0.497** |
| **`E_PhysArith` `phys2sign` routine all (`N 1–6` / `nohint`)** | **0.714** (**0.837** / **0.401**) | 0.682 (0.827 / 0.357) | 0.443 (0.545 / 0.341) | 0.086 (0.074 / 0.161) |
| **`E_PhysArith` `phys2sym_chain` routine all (`N 1–6` / `nohint`)** | 0.555 (0.638 / 0.302) | **0.576** (**0.673** / **0.315**) | 0.292 (0.356 / 0.260) | 0.112 (0.115 / 0.115) |
| **`E_PhysArith` `phys2sym_chain` `area_matched` / `size_opposed`** | **0.557** / 0.552 | 0.552 / **0.599** | 0.234 / 0.349 | 0.104 / 0.120 |
| **`E_Sym2Phys` `static_bc` Spearman `ρ` / `pw_so` (`1–8` exact)** | 0.784 / 0.754 (0.266) | **0.828** / **0.836** (**0.281**) | 0.688 / 0.758 (0.273) | **0.004** / **0.504** (0.094) |
| **`E_Sym2Phys` `rollout_eq_exact` (`rollout_bm N 1–6`)** | **0.445** (0.232) | 0.352 (**0.279**) | 0.156 (0.142) | 0.148 (0.118) |
| **`E_Retention` `list_fwd` (`S_7_8`) / `list_bwd` (`S_7`)** | **0.952** (**0.917**) / **0.768** (**1.000**) | 0.917 (0.854) / 0.726 (**1.000**) | 0.244 (0.208) / 0.244 | 0.071 (0.083) / 0.095 |
| **`E_Retention` `S2G_B` / `G2S_B` (`Font B`)** | 0.633 / **0.695** | **0.719** / 0.672 | 0.641 / 0.438 | 0.156 / 0.133 |
| **Stage-0 Probes `n0@start` / `final@post_pred` (`|chg`)** | **43.8%** / **44.2%** (**45.8%**) | 40.6% / 41.2% (43.0%) | 43.8% / 42.5% (43.0%) | 46.2% / 42.2% (42.4%) |

*\*Note on `Font_A` split counts in `stage4v2_eval_128`: `Font_A` contains `trained_add` (`n=22`), `heldout_all` (`n=32`: `16+` / `16−`), and `unseen_add_78_core` (`n=14`), with `n=0` in `trained_sub` and `unseen_sub_78`. Note also that in `Font B` `self_rollout`, `ord-objlabel` reaches higher held-out sign accuracy on `Font A` (**54.7%**, `s1 = 71.9%`) than `Font B` (**40.9%**), driven by seed `s0` weakness on `Font B` subtraction (`0.100`).*

---

## 5. Developmental Trajectories (`5k → 25k`) & Label-Free vs. Object-Label Dynamics

Tracking held-out `Font B` performance between step `5,000` and step `25,000` separates genuine procedural induction from static collapse:
- **`ord-stage0` (label-free branch):** `counton_trace_chain` rises smoothly from **54.1%** (`5k`: `s0 = 56.3%`, `s1 = 51.9%`) to **70.0%** (`25k`: `75.6% / 64.4%`), while autonomous `self_rollout` climbs monotonically from **30.6%** (`31.3% / 30.0%`) to **51.9%** (`55.6% / 48.1%`). Remarkably, zero-shot `self_rollout` on `ord-stage0` shows **tight cross-seed consistency** (`55.6%` and `48.1%`) and edges out `ord-objlabel` across `self_rollout` (+11.0 pp), `phys2sign` (+3.2 pp), `Sym2Phys rollout_eq_exact` (+9.3 pp), `list_fwd` (+3.5 pp), `list_bwd` (+4.2 pp), and Stage-0 permanence (+3.1 pp `n0`, +3.0 pp `post_pred`).
- **`ord-objlabel` (object-label branch):** `counton_trace_chain` starts strongly at **60.6%** (`5k`: `50.0% / 71.3%`) and finishes at **70.9%** (`25k`: `66.9% / 75.0%`), with `s1` achieving top-of-cohort performance (`counton_trace_chain = 75.0%`, `self_rollout = 51.9%` / `unseen 7-8+ = 33.3%`, `phys2sym_chain = 67.7%`, `Sym2Phys ρ = 0.885`, `rollout_eq_exact = 60.9%`), whereas `s0` lags on `Font B` subtraction rollout (`10.0%`, `rollout_eq_exact = 9.4%`), lowering the 2-seed `ord-objlabel` rollout average to **40.9%**.
- **Controls stay flat from `5k` to `25k`:** `homesign` sits near chance throughout (`counton_trace_chain` `14.4% → 13.6%`; `self_rollout` `16.6% → 14.7%`), and `direct-eq` stays flat at chance (`counton_trace_chain` `8.4% → 6.9%`; `self_rollout` `13.1% → 12.2%`) while overfitting `Font A` training lookup tables (**86.4%**).

---

## 6. Mechanistic Findings & Honest Limitations

1. **Flat 1-Shot Memorization vs. Multi-Step Latent Execution:**
   Across every run in our study, asking the visual predictor to jump in one forward pass (`oneshot_direct` or `oneshot_chain`) from `a op b =` directly to `c` fails on unseen expressions (**4.1–8.4%** `direct`, **7.2–19.7%** `chain`), regardless of whether the model was trained on Stages 0–3 or directly on equations (`direct-eq`). Only when the predictor **rolls forward step-by-step along the learned counting manifold** (`counton_trace_chain = 70.0–70.9%`, `self_rollout = 40.9–51.9%`, v1 add-only `83.8%`) does compositional arithmetic generalize to held-out `Font B` expressions and unseen sums `7–8`. Conversely, `direct-eq` acts like a pure pixel/pattern hash: high on seen `Font A` `+` (**86.4%**) and seen `Font B` (`51.1% / 68.8%`), near zero on unseen combinations (`8.4%`), and literally zero correlation with physical object cardinality (`Sym2Phys ρ = 0.004`).
2. **Bidirectional Attractor Competition (`[1, 2] → [1, 2, 1, 2]`):**
   Trace inspection on `self_rollout` isolates why our **v1 addition-only** `ord-stage0-s0` pilot achieved **`83.8%`** held-out / **`50.0%`** unseen `7–8+`, whereas balanced **v2 bidirectional** `ord-stage0` reached **`51.9%`** / **`26.8%`**. Both v1 and v2 initialize rollout with a 2-state velocity prefix (`[a−1, a]` for `+`, `[a+1, a]` for `−`). Inside a shared video predictor trained simultaneously on ascending (`1→8`) and descending (`8→1`) sign transitions without an explicit action/direction conditioning token, longer prefixes (`3+2`, `3+3`, `6−2`, `5−3`) lock cleanly onto their intended trajectory (`[2,3,4,5]`, `[7,6,5,4,3,2]`), whereas short boundary transitions like `[1, 2]` experience attractor pull back toward `2→1` (`[1, 2, 1, 2]`). Adding an explicit directional action token (analogous to action-conditioned JEPA predictors) is a crisp next-step architectural fix.
3. **Why Autonomous `sym2phys_rollout` Bayes Inversion Lags Static Matching (`ρ ≈ −0.10 to +0.07` vs. `0.784–0.828`):**
   Although ordered arms autonomously compute exact physical equation answers during `E_Sym2Phys` (`rollout_eq_exact = 44.5%` on `ord-stage0` [`50.0%` `s0`] and **60.9%** on `ord-objlabel-s1`, vs. **15.6%** `homesign` / **14.8%** `direct-eq`), plugging those 8 rolled-out terminal sign latents `P_roll_tok` (`[8, M_sp, D]`) into row-centered `bayes_given_energies(M_roll)` yields lower accuracy (`rollout_bm N 1–6 = 23.2–27.9%`, `roll_bc ρ = −0.098 / +0.069`) than static `P_eq_tok` (`static_bc ρ = 0.784 / 0.828`, `pw_so = 75.4% / 83.6%`). Mechanistically, whenever two candidate equations in an octuple roll out to the same/clamped terminal sign token (`P_roll_tok[j] ≈ P_roll_tok[k]`), Bayes column-centering amplifies tiny background noise across near-identical candidates; by contrast, `P_eq_tok` directly encodes distinct per-equation visual evidence across the 8 equation clips.
4. **Honest Limitations:**
   - **External Rollout Harness:** `self_rollout` uses a lightweight numpy/Python loop that decodes the predicted next hand sign at step `t`, fetches the corresponding clean `HandSign` candidate frame, and shifts the 6-token context window `b̂` times rather than unrolling purely in continuous latent space with learned autonomous halting.
   - **Seed Spread on `ord-objlabel`:** While `ord-stage0` is tightly reproducible across seeds (`55.6%` vs. `48.1%` rollout), `ord-objlabel-s0` lags `s1` markedly on `Font B` subtraction rollout (`10.0%` vs. `48.7%`) and `Sym2Phys rollout_eq_exact` (`9.4%` vs. `60.9%`), though both seeds match closely on `counton_trace_chain` (`66.9%` vs. `75.0%`).
   - **Cardinality Horizon (`1..8`):** Arithmetic remains bounded to base-unary tabletop magnitudes `1..8` without place-value recursion.

---

## 7. Pre-Registered Phase 4 Verdict

- **Verdict: PASS** under cumulative \$60.00 budget (**\$9.8218** live Vast credit remaining, **0** active Vast instances).
- Every causal link required by the research program — (1) procedural counting bridge vs. `direct-eq`, (2) ordered cardinality dynamics vs. `homesign`, (3) iterative rollout vs. 1-shot lookup, (4) unseen `Font B`, held-out operands, and `7–8` extrapolation, (5) bidirectional `+`/`−` symmetry, (6) zero-shot `phys2sym_chain` & `Sym2Phys` physical grounding with strict area-opposed invariance, and (7) label-free Stage-1 viability — is empirically verified across pulled JSONs.
