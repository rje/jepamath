# JEPA Math Program v3 Research Plan: Adversarial-Hardened World-Model Mathematics

**Date:** 2026-12-16  
**Status:** Draft research plan awaiting approval (recommended branch: `program/v3`, rooted at `program-v2-final` / `program/v2`)  
**Current Cloud Credit:** **\$9.8218** remaining on Vast.ai (`0` active instances)  
**Budget Structure:**
- **Tier 1 — Immediate Zero-Top-Up Sprint (Workstreams A & B, hard cap \$8.00 within existing \$9.82 credit):** Resolves the three highest-leverage architectural & statistical critiques immediately (`ActionPredictor`, pure continuous latent rollout without pixel snap-back, and confound-free `Sym2Phys` + webpage hardening).
- **Tier 2 — Full Program v3 Expansion (Workstreams C, D, & E, est. \$39–\$54 additional top-up, gated on Tier 1 passing):** Internal self-halting without Python `for`-loop counting, moving-camera cluttered object discovery without `arrival_seg`, and recursive Base-5 / Base-10 place-value arithmetic via Hierarchical JEPA (`H-JEPA`).

**Primary Scientific Aim:** Upgrade JEPA Math from an externally stepped, static-camera `1..8` developmental proof-of-concept into a **genuinely action-conditioned, self-halting, continuous-latent world model** capable of unsupervised object discovery under moving cameras and recursive multi-digit composition.

---

## 1. Starting Position & Adversarial Critique Traceability

`program/v2` established across four sequential developmental stages (`\$51.10` total cloud spend) that a vision-only JEPA (`ViT-Small` + latent predictor) acquires shortcut-immune object tracking (`C10 E4 = 81.4%`), extrapolates embodied counting to unseen `7–8` (`81.2%` vs. `0.8%` scrambled), transfers zero-shot to unseen `Font B` written numerals (`65–81%` counted `Written Give-N`), and solves held-out `+`/`−` arithmetic via step-by-step rollout (`70.0%` trace, `51.9%` autonomous bidirectional, `83.8%` v1 addition-only pilot, `55.5–57.6%` `Phys→Sym` vs. `11.2%` / `ρ = 0.004` `direct-eq`).

An adversarial JEPA/systems review exposes **six concrete scientific vulnerabilities** in `program/v2`. Every workstream in `program/v3` maps directly to closing one of these vulnerabilities:

| # | Adversarial Critique of `program/v2` | Targeted Fix & File Touchpoints | Workstream & Gate |
|---|---|---|---|
| **1a** | `self_rollout` in [eval_stage4.py](file:///mnt/data/jepamath/program-v2/code/scripts/eval_stage4.py) snaps `argmin` back to clean rendered `HandSign` pixel frames at every step, hiding latent drift. | Measure zero-shot latent drift (`k = 1..5`), then train multi-step recurrent latent unrolling + variance/covariance regularization (`SIGReg`/`VICReg`) inside [train.py](file:///mnt/data/jepamath/program-v2/code/src/jepatrain/train.py). | **B2** (`V3-G2`) |
| **1b** | Python `for step_i in range(b_hat):` runs the external loop counter and decides when to stop outside the neural model. | Dual-register visual state `(S_acc, S_rem)` + internal latent halt energy readout detecting `S_rem == S_0`, executing unguided latent steps up to `T_max = 8`. | **C** (`V3-G3`) |
| **2** | Label-free Stage 0 uses a classical RGB chromaticity-differencing heuristic (`arrival_seg`) on static-camera empty scenes, rather than pure JEPA object discovery. | Retire `arrival_seg` on moving-camera, non-empty cluttered tabletops (`C10-Move`) via Motor-Conditioned JEPA (`V-JEPA 2-AC` style) and predictor-residual self-distillation. | **D** (`V3-G4`) |
| **3** | Shared unconditional L2 `Predictor` over ascending (`+`) and descending (`−`) counts makes `[1, 2]` bimodal, causing `[1, 2] → [1, 2, 1, 2]` attractor oscillation. | Add action conditioning `act_embed ∈ {passive, +1, −1, halt}` inside `Predictor.forward(...)` ([model.py](file:///mnt/data/jepamath/program-v2/code/src/jepatrain/model.py)) so transition dynamics disambiguate direction cleanly. | **B1** (`V3-G1`) |
| **4** | `EQ_OCTUPLE_BASE` ([stage4.py](file:///mnt/data/jepamath/program-v2/code/src/jepagen/stage4.py#L504-L507)) puts `−` in answers `1..4` and `+` in `5..8`, letting `homesign` reach static `Sym2Phys ρ = 0.688`; hero pill over-indexes on `70%/83.8%`. | Build operator-balanced `EQ_OCTUPLE_V3` + `within_op` pairwise/Spearman metrics (local `\$0` re-eval), and harden [site/](file:///mnt/data/jepamath/program-v2/code/site/index.html) to lead with `51.9%` autonomous + disclose loop & `homesign` nuance. | **A** (`V3-G0`) |
| **5–6** | Unary `1..8` finger-counting doesn't prove recursive scale-up; 2-seed variance on `ord-objlabel` (`30%` vs `52%`) and 22-equation `direct-eq` baseline need stronger controls. | Hierarchical Base-5 / Base-10 visual bundling + carry/borrow equations (`H-JEPA`), 3 seeds on headline claims, and high-epoch/augmented `direct-eq` capacity controls. | **E** (`V3-G5`) |

---

## 2. Workstream Specifications & Pre-Registered Gates

### Workstream A: Statistical Audit Tightening & Webpage Adversarial Hardening (Tier 1 · Cost: \$0 Local CPU)

- **A1 — Confound-Free `Sym2Phys` Evaluation (`EQ_OCTUPLE_V3`):**
  - **Root cause:** In `EQ_OCTUPLE_BASE`, expressions with targets `1..4` are all subtractions (`5−4, 5−3, 6−3, 6−2`) and targets `5..8` are all additions (`2+3, 3+3, 3+4, 4+4`), conflating coarse operator polarity (`−` = smaller, `+` = larger) with true cardinal quantity computation.
  - **Design:** Add `EQ_OCTUPLE_V3` in [src/jepagen/stage4.py](file:///mnt/data/jepamath/program-v2/code/src/jepagen/stage4.py) and [scripts/eval_stage4.py](file:///mnt/data/jepamath/program-v2/code/scripts/eval_stage4.py) pairing overlapping addition and subtraction expressions across overlapping target bands (`c = 2..6`, e.g., `1+1=2, 6−4=2; 1+2=3, 6−3=3; 2+2=4, 6−2=4; 2+3=5, 7−2=5; 3+3=6, 8−2=6`), and compute `within_op_pairwise_size_opposed` alongside overall `ρ`.
  - **Zero-cost backward check:** Re-render a small local CPU `stage4v3_sym2phys_eval` shard and score existing pulled `stage4v2-*` checkpoints locally (`CUDA_VISIBLE_DEVICES=""`).
- **A2 — Public Report Hardening ([site/](file:///mnt/data/jepamath/program-v2/code/site/index.html)):**
  - Update the hero headline pill from `70.0% / 83.8%` to **`51.9% autonomous / 70.0% trace`** (keeping the `83.8%` single-seed add-only result explicitly labeled inside Stage 4 text and charts).
  - Add an explicit callout in the Interactive Rollout Sandbox noting that Python orchestrates the `b̂` loop counter and snaps back to crisp sign frames in `v2`, framing Workstreams B–C clearly.
  - Document the `homesign ρ = 0.688` operator-polarity confound on the Stage-4 Grounding tab and redeploy `gh-pages`.
- **Pre-Registered Gate `V3-G0`:** On `EQ_OCTUPLE_V3` `within_op` evaluation, `homesign` accuracy falls near chance (`≤ 0.58` pairwise) while both ordered JEPA branches (`ord-stage0` label-free branch and `ord-objlabel` object-label branch) remain cleanly above `homesign` (`Δ ≥ +0.15`).

---

### Workstream B: Action-Conditioned Predictor & Pure Continuous Latent Rollout (Tier 1 · Hard Cap: \$8.00)

*Funded entirely within the remaining **\$9.8218** Vast.ai credit, directly answering Critiques #1a and #3.*

- **B1 — Action-Conditioned Dynamics (`ActionPredictor`, est. \$2.50–\$3.50):**
  - **Architecture ([src/jepatrain/model.py](file:///mnt/data/jepamath/program-v2/code/src/jepatrain/model.py)):** Extend `Predictor.forward(z, ctx_idx, tgt_idx, act=None)` with a lightweight learned action embedding `self.act_embed = nn.Embedding(4, dim)` (`0 = passive/none`, `1 = step +1`, `2 = step −1`, `3 = halt/hold`), zero-initialized so existing Stage-3 checkpoints (`stage3-ord-stage0-s{0,1}`, `stage3-ord-objlabel-s{0,1}`) load cleanly without forgetting.
  - **Training:** Stage-4 training provides `+1` action ID on ascending `list_fwd` / `add` count-on steps, `−1` on `list_bwd` / `sub` countdown steps, and `0` on `Stage 0/1/3` replay & passive transfers. At evaluation (`self_rollout`), **zero ground-truth action leaks**: the model predicts `ôp` from pixels (`op_probe_frames`) and passes `act = 1` (`+1`) or `2` (`−1`) to its own predictor.
  - **Pre-Registered Gate `V3-G1`:** Bidirectional autonomous `self_rollout heldout_all` (`Font B`, `ord-stage0` 2-seed mean) ≥ **0.72** (both seeds ≥ `0.68`, closing the gap to the `0.838` v1 add-only ceiling), `unseen_add_78_core` ≥ **0.42**, and `[1, 2] → [1, 2, 1, 2]` reversal errors reduced by ≥ **70%** vs. `stage4v2`.
- **B2 — Zero-Pixel-Snap Continuous Latent Rollout (est. \$3.00–\$4.50):**
  - **Step 1 (\$0 Diagnostic):** Run pure latent-space unrolling (`z_{t+1} = enc_or_pred_norm(Predictor(ctx_latents, tgt_idx, act))`, shifting latent tokens directly without calling MuJoCo templates or re-encoding pixels!) on existing `stage4v2` and `B1` checkpoints to quantify exact embedding drift over `k = 1..5` steps.
  - **Step 2 (Recurrent Multi-Step Training in [src/jepatrain/train.py](file:///mnt/data/jepamath/program-v2/code/src/jepatrain/train.py)):** Add scheduled multi-step latent rollout loss (`K = 2 → 4` unrolled predictor slots matched against stop-gradient EMA target-encoder tokens at each intermediate slot) combined with an isotropic covariance / variance regularizer (`SIGReg`/`VICReg`-style term on rolled-out tokens) to prevent norm explosion or collapse off the encoder manifold.
  - **Evaluation:** Evaluate **both** `self_rollout_pixel_snap` and **`self_rollout_pure_latent`** (zero pixel re-encoding between steps), plus `sym2phys_pure_latent` matching the continuous terminal state `z_last` directly against scene boxes.
  - **Pre-Registered Gate `V3-G2`:** Pure continuous latent rollout (`self_rollout_pure_latent`, zero pixel snap-back) achieves `heldout_all` ≥ **0.65** (retaining ≥ **85%** of pixel-snapped accuracy across `b = 1..5`), and `sym2phys_pure_latent within_op ρ` ≥ **0.65** (resolving `stage4v2`'s discrete duplicate row-centering failure).

---

### Workstream C: Internal Self-Halting Without Python Loop Control (Tier 2 · Est. \$10–\$14)

*Requires Tier-2 budget top-up; launches only after Tier 1 (`V3-G1`, `V3-G2`) passes. Directly resolves Critique #1b.*

- **Hypothesis:** External Python control (`for step_i in range(b_hat):`) exists only because the scene contains a single visible hand-sign card (`S_acc`) without a visual remaining-budget register (`S_rem`). Human finger counting pairs an accumulator ("4, 5...") with a depleting tally or subitized beat budget ("...3 left, 2 left, 1 left, done!").
- **Architecture & Stimulus (`stage5_dualreg`):**
  - Add a compact second hand-sign card (`S_rem` initialized at `S_b`, decrementing to `S_0` closed fist as `S_acc` steps `a → c`) in embodied arithmetic training episodes, plus an internal `HaltHead` energy probe (or slot-6 predictor energy against a learned `S_0` halt attractor) trained strictly in latent space.
  - **Autonomous Inference Loop (`rollout_internal_halt`):** Given only `a op b =`, roll purely in continuous latent space up to `T_max = 8`, reading only `p_halt(z_t) > τ` (never decoding `b_hat` to a Python integer `range(b_hat)`!) to emit `z_final`.
- **Pre-Registered Gate `V3-G3`:** Zero-loop, zero-pixel-snap autonomous latent rollout achieves `heldout_all` ≥ **0.60** and exact autonomous stop-step accuracy (`t_halt == b_true`) ≥ **0.85** across `b ∈ {1..5}` (`2`–`3` seeds).

---

### Workstream D: Retiring `arrival_seg` Under Moving Cameras & Naturalistic Clutter (Tier 2 · Est. \$14–\$20)

*Directly resolves Critique #2 (`arrival_seg` static-camera dependency).*

- **New Benchmark (`C10-Move`):** Upgrade the Stage 0/1 tabletop renderer with:
  1. Continuous smooth camera orbit/pan/zoom during every clip (so raw frame-differencing / `arrival_seg` fails due to global background shift).
  2. Non-empty initial scenes (`n0 ∈ {1..3}`) and textured background mats/distractors so empty-to-occupied segmentation shortcuts are eliminated.
  3. Zero `--mask-weight` from external RGB heuristics.
- **Controlled 30k Two-Method Bake-Off → 100k Validation (2–3 seeds):**
  1. **`D1 — Motor-Conditioned JEPA (V-JEPA 2-AC style)`:** Predict future latent patches conditioned on continuous robotic claw telemetry `(Δx, Δy, Δz, grip_state)` (`ActionPredictor`) + isotropic covariance regularization (`LeJEPA`/`SIGReg`), testing whether physical action invariance alone yields object-individuation in Layer-8 tokens (`--mask-weight 0`).
  2. **`D2 — Predictor-Residual Self-Distillation`:** Warm up unconditional + camera/claw action-conditioned JEPA for 15k steps; extract spatiotemporal clusters where the model's own prediction error concentrates during object contact/transport, and self-distill those residuals into the contrastive subspace (strictly from learned JEPA latents, zero pixel RGB differencing).
- **Baselines & Gate `V3-G4`:** Confirm classical `arrival_seg` degrades near baseline on `C10-Move`, while `D1` or `D2` achieves **`C10-Move E4_size_opposed ≥ 0.75`** across `2`–`3` independent seeds and transfers cleanly when plugged into Stage 2 counting (`E_Count unseen 7–8 ≥ 0.75`).

---

### Workstream E: Recursive Base-5 / Base-10 Place Value via Hierarchical JEPA (Tier 2 · Est. \$15–\$20)

*Directly resolves Critiques #5 & #6 (`1..8` unary cap, hierarchy, and scaling baselines).*

- **Curriculum Design (`stage6_place_value`):**
  - Introduce **packaged visual bundles** (a tray holding `B = 5` blocks—small enough for `128–160 px` clarity before scaling to `B = 10`—visually snapping into a compact grouped "five-pack" or "ten-pack" token alongside loose `0..4` / `0..9` unit blocks and two-digit equal-ink plaques).
  - **Two-Timescale `H-JEPA`:**
    - *Fast unit predictor:* Rolls unit transitions `0 → 1 → ... → B−1 → 0 + CARRY` conditioned on `+1` / `−1`.
    - *Slow bundle predictor:* Fires only on unit wrap-around (`CARRY` / `BORROW` latent signal), incrementing/decrementing the bundle digit recursively using the **same shared successor dynamics**.
- **Stronger Baselines & Seed Discipline (`3` seeds):**
  - Compare `H-JEPA` against (i) a flat unary predictor without bundle abstraction and (ii) a **3×-data / high-epoch `direct-eq-scale` baseline** to test sample efficiency vs. compositional generalization fairly.
- **Pre-Registered Gate `V3-G5`:** Held-out two-digit arithmetic **including unseen carry/borrow transitions** achieves ≥ **0.65** exact accuracy via hierarchical latent rollout (`Font B`), beating flat (`< 0.15`) and `direct-eq-scale` with non-overlapping 95% CIs across 3 seeds.

---

## 3. Master Budget & Decision-Gate Ledger

| Tier | Workstream | Scope & Seeds | Hard Cap | Est. Spend | Gate & Go/No-Go Rule |
|---|---|---|---:|---:|---|
| **Tier 1** | **A. Confound Audit & Site Hardening** | `EQ_OCTUPLE_V3` CPU eval + [site/](file:///mnt/data/jepamath/program-v2/code/site/index.html) update & redeploy | **\$0.00** | \$0.00 | **`V3-G0`**: `homesign within_op ≤ 0.58`; live site updated |
| **Tier 1** | **B1. Action-Conditioned Predictor** | `ActionPredictor` on `ord-stage0` (`2` seeds × `25k`) | **\$4.00** | \$2.5–\$3.5 | **`V3-G1`**: Bidirectional `self_rollout ≥ 0.72`, `7–8+ ≥ 0.42`, `≥ 70%` loop drop |
| **Tier 1** | **B2. Pure Continuous Latent Rollout** | Zero-snap drift diagnostic + `K=2→4` latent rollout + `SIGReg` (`2` seeds) | **\$4.00** | \$3.0–\$4.5 | **`V3-G2`**: Pure-latent `rollout ≥ 0.65`, `Sym2Phys within_op ρ ≥ 0.65` |
| *Tier 1 Subtotal* | | *Uses existing **\$9.8218** Vast credit (`≥ \$1.82` buffer)* | **\$8.00** | **\$5.5–\$8.0** | **Pause & diagnose before any Tier-2 top-up if B1/B2 miss gates** |
| **Tier 2** | **C. Internal Self-Halting** | Dual-register `(S_acc, S_rem)` + latent `HaltHead` (`2–3` seeds) | \$14.00 | \$10–\$14 | **`V3-G3`**: Zero-loop pure-latent `≥ 0.60`, stop-step `≥ 0.85` |
| **Tier 2** | **D. Moving-Camera Object Discovery** | `C10-Move` `D1` (`V-JEPA 2-AC`) vs `D2` (`30k` → `100k` × `2–3` seeds) | \$20.00 | \$14–\$20 | **`V3-G4`**: `C10-Move E4 ≥ 0.75` (`mask-weight=0` / no `arrival_seg`) |
| **Tier 2** | **E. Hierarchical Place Value** | Base-5/Base-10 bundles, `H-JEPA`, `direct-eq-scale` (`3` seeds) | \$20.00 | \$15–\$20 | **`V3-G5`**: Unseen two-digit carry/borrow `≥ 0.65` |
| **TOTAL v3** | **Full Adversarial-Hardened Program** | **Tier 1 (existing credit) + Tier 2 (\$45–\$55 top-up)** | **\$62.00** | **\$44–\$62** | Preemptible RTX 5090 first, `--auto-resume`, `0` left running |

---

## 4. Operational Governance Rules

1. **Preemptible-First Cloud Discipline:** Always rank preemptible RTX 5090 / PRO 6000 offers first (`interruptible = true`, `--ckpt-every 2500`, `min_inet_down_mbps = 2500`, exclude high-failure hosts) and fall back to on-demand only if spot preemption stalls a seed twice. Verify `0` active Vast instances after every wave.
2. **Audit Before Scaling:** Every new dataset (`EQ_OCTUPLE_V3`, `C10-Move`, `stage5_dualreg`, `stage6_place_value`) must pass `shortcut_audit` (font disjointness, equal-ink CV `< 0.05`, size-opposed area baseline `= 0.000`, zero leaked action/target tokens) *before* uploading to B2 or launching training.
3. **Branch Discipline:** `program-v2-final` (`99ccf50`) and the archived v2 site (`84db146`) remain immutable historical milestones on `program/v2`. Experimental `v3` code starts cleanly after Tier-1 authorization on a new branch `program/v3`.
