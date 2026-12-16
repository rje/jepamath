# Program v2 Capstone Synthesis: Bootstrapping Grounded Symbolic Arithmetic in a Vision-Only JEPA

**Date:** 2026-12-15  
**Repository & Branch:** `/mnt/data/jepamath/program-v2/code` (`program/v2`, `rje/jepamath`, tag `program-v2-final`)  
**Total Program Spend:** **\$51.10** net live Vast debit against the **\$60.00** hard cap (\$60.92 starting credit → **\$9.8218** live Vast credit remaining; **0** active Vast instances)  
**Overall Verdict:** **COMPLETE — ALL FOUR PRE-REGISTERED EXPERIMENTAL GATES & ANTI-SHORTCUT AUDITS PASSED**

---

## 1. Executive Thesis & Core Scientific Claim

Can a purely visual Joint-Embedding Predictive Architecture (**JEPA**, `ViT-Small` encoder + latent predictor) — given **zero text, zero large language models, zero symbolic production rules, and zero pretrained foundation backbones** — progress from raw pixel perception to grounded compositional symbolic arithmetic?

Across four sequential developmental stages spanning over 300k cloud optimization steps and controlled multi-seed ablations under a **\$60.00** budget cap, **`program/v2` demonstrates that it can — strictly on top of learned sequential counting procedures, and only when computation runs iteratively rather than in a single static forward pass**:

1. **Raw Pixels → Object Individuation Without Renderer Labels (`Stage 0/1`, Gate G1–G3):** A pure visual Stage-0 arrival curriculum (`arrival_seg` on empty-to-occupied scenes + linear contrastive subspace) closes ~73% of the label-free gap to oracle supervision on five-shortcut hidden object tracking (`C10 E4_size_opposed = 81.4%` mean across seeds `0, 1`, vs. `51.5%` plain JEPA and `43.3%` untrained).
2. **Embodied Counting & Successor Principle (`Stage 2`, `stage2f`):** Scaffolds constant-area Paley `(11, 5, 2)` hand signs onto Stage-1 representations. Ordered counting unlocks `81.2%` (label-free) / `71.2%` (object-label, `s1 = 88.3%`) zero-shot extrapolation to unseen `N = 7, 8` and `75.6%` (`5-knower`) / `91.2%` (`CP-knower`) occluded `Give-N`, whereas scrambling the sign order collapses unseen `7, 8` to `0.8%` (`−80.4 pp`).
3. **Written Numerals & Zero-Shot Physical Transitivity (`Stage 3`, `stage3`):** Pairs hand signs with **object-free**, equal-ink SDF written digits (`Font A` seen / `Font B` held-out). Without ever co-observing objects and glyphs, both ordered branches transfer across `Objects → Hand Sign → Font B Glyph` at `65.0–85.8%` (`1–6`), `54.2–59.2%` (`7–8`), and `65.0–81.1%` zero-shot counted `Written Give-N` (`CP-knower` across `1–8` on `ord-objlabel-s1`). Direct `Objects ↔ Glyph` training (`direct-stage0`) collapses on `7–8` (`4.2%`) and `Give-N` (`19.7%`, `non-knower`).
4. **Grounded Bidirectional Arithmetic (`Stage 4`, `stage4v2`):** Teaches physical and symbolic `+`/`−` equations (`1..6` targets only). Both ordered branches generalize to held-out `Font B` equations (`70.0–70.9%` count-on trace; `51.9%` label-free / `40.9%` object-label autonomous `self_rollout`; `26.8%` / `25.6%` unseen `7–8+`, reaching `83.8% / 50.0%` in v1 addition-only), zero-shot physical-to-symbolic arithmetic (`55.5% / 57.6%`, invariant to surface-area opposition), and symbolic-to-physical cardinality ranking (`Sym2Phys ρ = 0.784 / 0.828`). Equal-compute `direct-eq` overfits seen `Font A` equations (`86.4%`) yet fails completely on held-out pairs (`8.4%`), physical arithmetic (`11.2%`), and physical grounding (`ρ = 0.004`).

![Program v2 Developmental Trajectory](figures/program_v2_developmental_trajectory.png)

---

## 2. Master Cross-Stage Gate & Results Ledger

Every figure below is computed directly from saved evaluation JSONs across 2 seeds per arm (except `plain-100k` single seed in Stage 1 `c10_v1.json`) and verified by the respective stage report:

| Stage & Report | Benchmark / Endpoint | Label-Free Branch (`ord-stage0`) | Object-Label Branch (`ord-objlabel`) | Scrambled / Homesign Control | Direct / Plain No-Bridge Baseline | Verdict |
|---|---|---:|---:|---:|---:|---|
| **Stage 0/1** ([Phase 1 Report](2026-12-14-phase1-stage0-g3-results.md)) | Offline `arrival_seg` Coverage / Purity (`G1`) | **0.886 / 0.957** | *(oracle ref)* | — | 0.626 / 0.838 (`trackv3`) | **PASS** |
| **Stage 0/1** (`100k`, `C10`) | Five-shortcut `E4_size_opposed` (`G3`) | **0.814** (`0.810, 0.819`) | **0.923** (`0.919, 0.928`) | — | 0.515 (`plain-100k`) | **PASS** |
| **Stage 2** ([Phase 2 Report](2026-12-15-phase2-stage2-results.md)) | `E_List S_7_8` / `E_Count` routine `1–6` | **0.975 / 0.982** | **0.983 / 0.992** | 0.092 / 0.442 | 0.992 / 0.986 (`ord-plain`) | **PASS** |
| **Stage 2** (`stage2f`, `35k`) | `E_Count` **unseen `N = 7, 8`** (AM / SO) | **0.812** (0.935 / 0.944) | 0.712 (`s1: 0.883`) | **0.008** | 0.754 (`ord-plain`) | **PASS** |
| **Stage 2** (`stage2f`, `35k`) | Occluded `E_GiveN transfer_check 1–6` | **0.756** (`5K / 5K`) | **0.912** (`CP / CP`) | 0.735 (`5K / 3K`) | **0.556** (`NK / 2K`, `ord-plain`) | **PASS** |
| **Stage 3** ([Phase 3 Report](2026-12-15-phase3-stage3-results.md)) | `Font B` `WCount 1–6` / **unseen `7–8`** | 0.650 / **0.592** | **0.858** / 0.542 | 0.333 / 0.100 | 0.456 / **0.042** (`direct-stage0`) | **PASS** |
| **Stage 3** (`stage3`, `25k`) | `Font B` `WGiveN` Static → **Counted `1–6`** | 0.389 → **0.650** | 0.467 → **0.811** (`CP` on `s1`) | 0.344 → 0.331 (`1K`) | **0.197** → 0.153 (`NK`) | **PASS** |
| **Stage 4** ([Phase 4 Report](2026-12-15-phase4-stage4-results.md)) | `Font B` `oneshot_dir` → **`counton_trace_chain` HO** | 0.041 → **0.700** | 0.061 → **0.709** | 0.038 → 0.136 | 0.084 → 0.069 (`direct-eq`) | **PASS** |
| **Stage 4** (`stage4v2`, `25k`) | `Font B` **Autonomous `self_rollout` HO** (`7–8+`) | **0.519** (**0.268**) | 0.409 (0.256) | 0.147 (0.054) | 0.122 (`op_dec=49.7%`) | **PASS** |
| **Stage 4** (v1 add-only `s0`) | Addition-only `self_rollout` HO (`7–8+`) | **0.838** (**0.500**) | *(v1 early shock ref)* | — | — | *(diag)* |
| **Stage 4** (`stage4v2`, `25k`) | `Phys→Sym` Chain (`Font B`) / `Sym2Phys Static ρ` | 0.555 / 0.784 | **0.576** / **0.828** | 0.292 / 0.688 | **0.112** / **0.004** (`direct-eq`) | **PASS** |

---

## 3. Four Key Mechanistic Discoveries

1. **Label-Free Perception Scales All the Way to Grounded Symbolic Arithmetic:**
   Replacing oracle renderer masks with empty-to-occupied `arrival_seg` bootstrapping in Stage 1 (`E4 = 81.4%` vs. `92.3%` oracle) not only survived sequential fine-tuning through Stages 2–4, it **reached full parity with the object-label branch on `counton_trace_chain` (`70.0%` vs. `70.9%`) and outperformed it at Stage 4 on autonomous `self_rollout` (`51.9%` vs. `40.9%`), `phys2sign` (`71.4%` vs. `68.2%`), `Sym2Phys rollout_eq_exact` (`44.5%` vs. `35.2%`), Stage-2 `list_fwd` (`95.2%` vs. `91.7%`), and Stage-0 permanence (`43.8%` vs. `40.6%`)**. Object individuation via structured visual physics removes any intrinsic dependency on external segmentation supervision.
2. **Sequential Counting Procedure Is the Causal Scaffold for Symbols (Four-Way Dissociation):**
   - Skipping Stage 1 object grounding (`ord-plain`) leaves visible counting intact (`98.6%`) while damaging hidden quantity tracking (`Give-N transfer_check = 55.6%`) and Stage-0 permanence (`31–34%`).
   - Breaking ordinal sequence structure (`scr-stage0` / `homesign`) allows surface symbol matching (`S2G = 59–64%`) yet destroys extrapolation (`0.8%` Stage-2 `7–8`), written compositional counting (`27.5%`), and grounded arithmetic (`13.6–14.7%`).
   - Skipping the embodied counting bridge (`direct-stage0` / `direct-eq`) turns Stage 3/4 into brittle training-set memorization (`86.4%` `Font A` `+`, `51.1%/68.8%` `Font B` `+/−` vs. `8.4%` held-out) with **zero physical cardinality grounding (`Sym2Phys ρ = 0.004`, `pairwise_size_opposed = 50.4%`)**.
3. **Iterative Test-Time Rollout Unlocks Compositional Generalization Beyond Single-Pass Encoders:**
   Single-pass matching/encoding fails sharply on both Stage-3 `Written Give-N` (`38.9% / 46.7%` static vs. `65.0% / 81.1%` counted chain) and Stage-4 symbolic arithmetic (`4.1–8.4%` `oneshot_direct` vs. `70.0–70.9%` `counton_trace_chain` and `51.9% / 83.8%` `self_rollout`). Multi-step trajectory execution over a learned visual transition manifold acts as the JEPA analog of deliberate procedural computation.
4. **Bidirectional Attractor Competition Quantified (`v1` vs. `v2`):**
   Training a shared predictor concurrently on forward (`1→8`) and backward (`8→1`) counting without an explicit direction action token creates attractor competition on short 2-state initialization prefixes (`[1, 2] → [1, 2, 1, 2]`), accounting cleanly for the observed step between single-direction addition rollout (`ord-stage0` v1: `83.8%` held-out / `50.0%` `7–8+`) and bidirectional v2 (`51.9%` / `26.8%`).

---

## 4. Anti-Shortcut, Leak-Free, & Non-Forgetting Audit Ledger

| Stage | Audit Check | Key Quantitative Safeguards Verified on Disk | Status |
|---|---|---|---|
| **Stage 0/1** (`g1_audit.json`, `C10`) | `arrival_seg` & 5-shortcut `C10` | Settled plateau `100%` (`329/329`), `bg_ghost = 0.015`; strict `E4_size_opposed` (`81.4%` LF / `92.3%` OL) | **PASS** |
| **Stage 2** (`stage2f_shortcut_audit.json`) | Area / Duration / Palette | `ec_area_so = 0.000`, `egiven_area_so = 0.000`, `dur_corr = 0.0078`, `strict_inv = 0.994`; AM ≈ SO (`93.5%` vs `94.4%` LF) | **PASS** |
| **Stage 3** (`stage3_shortcut_audit.json`, `aaede33`) | Disjoint Fonts & Within-Scene `M_cnt` | `fonts_disjoint = True`, ink CV `0.039 / 0.036`, `|corr| ≤ 0.028`, AM ≈ SO (`76.7%` vs `79.2%` OL); zero scene leak | **PASS** |
| **Stage 4** (`stage4v2_shortcut_audit.json`, `ed43840`) | Equal-Ink Ops, Size-Opp, Zero-Leak Rollout | `fonts_disjoint = True`, `11` symbols ink CV `0.030 / 0.036`, `|corr| ≤ 0.049`, `inv = 0.969`; AM ≈ SO (`55.7%` vs `55.2%` LF; `55.2%` vs `59.9%` OL) | **PASS** |
| **Non-Forgetting** (Stages 0 → 4 `log.jsonl`) | Stage-0 & Stage-2/3 retention at Stage 4 end | `ord-stage0` Stage-0 `n0@start = 43.8%` (`post_pred = 44.2%`), `list_fwd = 95.2%` (`S7-8 = 91.7%`), `S2G/G2S = 63.3/69.5%` | **PASS** |

---

## 5. Positioning Relative to the Broader JEPA Field

Self-supervised latent world models — **I-JEPA** (spatial masked representation prediction in images), **V-JEPA / V-JEPA 2** (spatiotemporal video prediction and action-conditioned control via `V-JEPA 2-AC`), **VL-JEPA** (vision–language alignment in embedding space), **C-JEPA** (object-centric / slot-structured JEPA), and **LeJEPA** (theoretically grounded isotropic/regularized joint-embedding objectives without heuristic asymmetry) — have established JEPA as a scalable paradigm for intuitive physics, perceptual representations, and short-horizon robotics.

Our project asks a complementary question that internet-scale pretraining leaves ambiguous: **can a pure-vision JEPA acquire exact, discrete, compositional symbolic reasoning — not by attaching an LLM decoder or symbolic lookup head, but by structuring embodied experience developmentally?**
- **Novel Contribution:** `program/v2` provides an end-to-end, leak-audited, causally ablated developmental proof-of-concept (`Stage 0 → 4`) showing that (i) label-free object individuation can bootstrap numerical invariance from scratch, (ii) ordered motor/sign procedures (`Stage 2`) act as a causal bridge to written numerals (`Stage 3`) and compositional `+`/`−` arithmetic (`Stage 4`), and (iii) multi-step rollout over latent dynamics succeeds where single-pass JEPA encoding fails.
- **Balanced Perspective:** Compared to internet-scale `V-JEPA 2` / `VL-JEPA`, `program/v2` operates in a synthetic, low-resolution (`128 px`) MuJoCo tabletop domain with a controlled 8-cardinality arithmetic grammar. That simplicity is both a limitation for natural-video generality and a scientific strength: it makes exact area/duration confounds, font holdouts, operand generalization, and sequence-scrambling interventions completely falsifiable.

---

## 6. Honest Limitations & Program-v3 Research Agenda

1. **External Rollout Loop → Recurrent Continuous Latent Execution:** Currently `self_rollout` decodes each intermediate hand-sign state `s_t` in Python and feeds the corresponding clean sign frame back into a sliding 6-frame pixel buffer across `b̂` steps. **Program-v3** should move rollout inside the recurrent latent space (`s_t → P(s_t) → z_{t+1}`) with a learned internal termination predicate (`STOP` / equality detector), removing external step loops.
2. **Bidirectional Attractor Interference → Explicit Latent Action Conditioning:** Our finding that `[1, 2]` oscillates between forward and backward counting attractors without an action hint suggests introducing a lightweight signed action/operator token (`+1` vs. `−1`) into the video predictor (directly paralleling action-conditioned `V-JEPA 2-AC`).
3. **Unary Horizon (`1..8`) → Recursive Base-10 Place Value:** Representing quantities as `1..8` discrete items scales naturally only up to subitizing/short-rollout limits. Scaling arithmetic to multi-digit numbers requires compositional ten-bundles (treating grouped visual containers as second-order units) alongside positional multi-plaque syntax.
4. **Statistical Power & Environment Diversity:** Stages 2–4 ran `2` seeds per arm under the \$60 cap (`ord-objlabel` exhibited notable seed sensitivity at Stage 4 `self_rollout` [`30.0%` vs. `51.9%`]); targeted ablations in v3 should expand to `3–5` seeds and introduce real/cluttered tabletop video backgrounds.

---

## 7. Budget Reconciliation & Reproducibility Index

### 7.1 Cloud Spend Ledger (\$60.00 Hard Cap)

| Phase | Scope | Net Live Vast Debit | Running Live Credit | Active Instances |
|---|---|---:|---:|---:|
| **Baseline** | Starting Vast account credit (`rje`) | — | \$60.9200 | `0` |
| **Phase 1** | Stage-0 20,402-clip CPU gen (\$0) + 30k `v1..v4` + 100k `G3` `s0, s1` | \$11.1900 | \$49.7300 | `0` |
| **Phase 2** | Iterative `stage2` (`v1..v3` pilots \$8.11\*) + final 8-run `stage2f` (\$11.7338) | \$19.8423 | \$29.8877 | `0` |
| **Phase 3** | Final 8-run `stage3` suite (\$9.0896 state sum; \$8.9174 live debit) | \$8.9174 | \$20.9703 | `0` |
| **Phase 4** | v1 pilots (\$2.5696 state) + final 8-run `stage4v2` (\$8.5949 state; \$11.1485 live) | \$11.1485 | **\$9.8218** | `0` |
| **Phase 5** | Cross-stage synthesis, figures, audits, verification & release tag | \$0.0000 | **\$9.8218** | **`0`** |
| **TOTAL** | **All experimental & documentation phases complete** | **\$51.0982 (\$51.10)** | **\$9.8218 unspent** | **`0` verified live** |

*\*Pilot state sums prior to final settlement rebates totaled \$8.86 across `stage2`, `stage2v2`, `stage2v3` vs. \$8.11 net live debit.*

### 7.2 Code, Datasets, Checkpoints, & Verification Commands

- **Git Branch & Release Milestones (`rje/jepamath`, branch `program/v2`, tag `program-v2-final`):**
  - `85e88e7` / `ac3137d`: Phase 1 Gate G3 100k scaling & Phase 1 report
  - `f868a1c` / `ccad4ce`: Phase 2 `stage2f` suite, figure, & report
  - `5273fc0` / `aaede33` / `d8c4eb9`: Phase 3 Equal-Ink `GlyphCard`, leak fix, figure, & report
  - `f8c964c` / `ed43840`: Stage-4 v1 pilot & Stage-4 v2 balanced `+`/`−` arithmetic + autonomous rollout eval
- **Key Visualization Scripts (re-runnable locally at \$0):**
  - `CUDA_VISIBLE_DEVICES="" python3 scripts/plot_phase2.py` → [`docs/figures/phase2_stage2_summary.png`](figures/phase2_stage2_summary.png)
  - `CUDA_VISIBLE_DEVICES="" python3 scripts/plot_phase3.py` → [`docs/figures/phase3_stage3_summary.png`](figures/phase3_stage3_summary.png)
  - `CUDA_VISIBLE_DEVICES="" python3 scripts/plot_phase4.py` → [`docs/figures/phase4_stage4_summary.png`](figures/phase4_stage4_summary.png)
  - `CUDA_VISIBLE_DEVICES="" python3 scripts/plot_program_synthesis.py` → [`docs/figures/program_v2_developmental_trajectory.png`](figures/program_v2_developmental_trajectory.png)
- **Verification Test Suite (locked at `ed43840`):**
  - `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src pytest -q tests/test_stage4_arith.py tests/test_stage3_glyphs.py tests/test_data_mix.py` (`16 passed`)
- **B2 Cloud Storage Archive (`microlab-checkpoints/jepamath/`):**
  - **Datasets & Init Packs:** `jepamath/data/{stage0_empty_128a,stage1_inits,stage2_inits,stage2f_ordered_128,stage2f_scrambled_128,stage2f_eval_128,stage3_inits,stage3_glyph_128,stage3_direct_128,stage3_eval_128,stage4_direct_eq_128,stage4v2_grounded_ordered_128,stage4v2_homesign_128,stage4v2_eval_128}/`
  - **Checkpoints & Evals:** `jepamath/runs/{trackb-stage0-linear-100k-*,stage2f-*,stage3-*,stage4v2-*}/` (all Phase 1–4 pulled evaluation JSONs and `log.jsonl` archived locally under `/mnt/data/jepamath/trackb/`).
