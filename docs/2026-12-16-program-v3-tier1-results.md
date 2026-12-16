# Program v3 — Tier 1 Scientific Results Report

- **Date:** 2026-12-16
- **Branch / Codebase:** `program/v3` (`/mnt/data/jepamath/program-v2/code`, commit `85930a0` + report/figure artifacts)
- **Plan Reference:** [2026-12-16-program-v3-research-plan.md](2026-12-16-program-v3-research-plan.md)
- **Scope:** Workstream A (Website Hardening + Confound-Free `EQ_OCTUPLE_V3` Audit, Gate **V3-G0**), Workstream B1 (`ActionPredictor` action-conditioned transitions, Gate **V3-G1**), and Workstream B2/B2b (Sequential Change-Weighted Continuous Latent Rollout, Gate **V3-G2**), replicated across 2 independent seeds (`s0`, `s1`).

---

## Executive Summary & Gate Verdicts

Program v3 Tier 1 addressed the four central scientific criticisms of Program v2—hidden eval shortcuts in object counting, lack of action conditioning in predictor dynamics, pixel-snapped rollout "crutching," and multi-step continuous latent drift—and **passed all three Tier-1 gates** on 2-seed evaluation:

| Gate | Hypothesis / Acceptance Criterion | Result (2-Seed Mean `[s0, s1]`) | Verdict |
|---|---|---|---|
| **V3-G0** | Confound-free `EQ_OCTUPLE_V3` exposes `homesign` shortcut (`pw_so <= 0.58`) while retaining signal for grounded curricula | `homesign` `v2` confounded `overall.rho = 0.688` collapsed to `v3 static pw_so = 0.539 [0.547, 0.531]`, `rollout eq = 0.094`. `ord-objlabel` retained static grounding (`pw_so = 0.641`, `rho = 0.516`, `rollout eq = 0.445`); `ord-stage0` solved via rollout (`eq = 0.375` vs `homesign` `0.094`) and lost `-23.7 pp` under pure-latent unrolling (`0.519 -> 0.281`). | **PASS** (Confound confirmed & removed) |
| **V3-G1** | Zero-init additive `ActionPredictor` (`num_actions=4`, `act_drop=0.25`) improves closed-loop arithmetic accuracy, suppresses `[1,2]` ping-pong oscillation, and learns anti-aligned `+1/-1` action embeddings | Pixel `heldout_all` improved `+15.6 pp` (`0.519 -> 0.675 [0.769, 0.581]`), `heldout_add` `+21.3 pp` (`0.531 -> 0.744`), `[1,2]` pixel oscillation dropped `-47.8%` (`0.406 -> 0.212`), and `act_embed cos(+1, -1) = -0.670 [-0.677, -0.663]`. Pure-latent drift remained (`0.359`, `lat/pix = 0.544`). | **PASS** |
| **V3-G2** | Sequential-only change-weighted latent rollout (`B2b`: `LatRoll2`) reaches pure-latent `heldout_all >= 0.65` with near-unity latent/pixel fidelity and suppressed oscillation | Pure-latent `heldout_all = 0.672 [0.762, 0.581]` (`+39.1 pp` vs `v2`, `+31.3 pp` vs `B1`), **eliminating the drift cliff on both seeds (`lat/pix = 0.965 [0.961, 0.969]`)**. OOD pure-latent `unseen_add_78_core` jumped `0.101 -> 0.637 [0.690, 0.583]`, pure-latent `[1,2]` oscillation collapsed `0.494 -> 0.069 [0.087, 0.050]`, and confound-free `EQ_OCTUPLE_V3` pure-latent `pw_so` rose `0.562 -> 0.719 [0.750, 0.688]`. | **PASS** |

![Program v3 Tier 1 Summary](figures/program_v3_tier1_summary.png)

---

## 1. Workstream A: Site Hardening & Confound Audit (`EQ_OCTUPLE_V3`, Gate V3-G0)

Before modifying the model architecture, Workstream A hardened the public explainer site (`site/index.html`, `site/app.js`, deployed live to `origin/gh-pages`, HTTP 200 verified) and eliminated two confounds discovered in Program v2's `E_Sym2Phys` evaluation:
1. **Cross-operation prompt leakage:** Candidate comparisons in v2 could exploit operator-class differences (`+` vs `-` context structure) rather than exact predicted cardinality. `sym2phys_within_op_4way` scores 4 within-operation candidates at fixed operator and problem framing on size-opposed dot arrays (`pairwise_within_op_so` chance = `0.50`, 4-way exact chance = `0.25`).
2. **Closed-loop vs. pure-latent conflation:** In v2, rollout evaluation always snapped each intermediate step to the nearest clean rendered frame and re-encoded pixels. `evaluate_stage4` now evaluates three modes side by side on `EQ_OCTUPLE_V3` (`stage4v3_sym2phys_eval_128`, 64 items, 2 seeds): static direct prediction, pixel-closed-loop rollout, and pure continuous latent rollout (zero encoder calls after `t=0`).

### Table 1: Gate V3-G0 Confound Audit on `v2` Stage-4 Checkpoints (`s0 / s1 (mean)`)

| Arm (`stage4v2`) | `v2` Confounded `overall.rho` | `v2` Confounded `pw_so` | `EQ_OCTUPLE_V3` Static `exact` / `rho` / `pw_so` | `EQ_OCTUPLE_V3` Rollout `exact` / `rho` / `pw_so` / `eq_exact` | `EQ_OCTUPLE_V3` Pure-Latent `exact` / `rho` / `pw_so` |
|---|---|---|---|---|---|
| **`homesign`** | `0.694/0.681 (0.688)` | `0.633/0.883 (0.758)` | `0.375/0.328 (0.352)` / `0.193/0.401 (0.297)` / `0.547/0.531 (0.539)` | `0.219/0.281 (0.250)` / `0.076/-0.059 (0.009)` / `0.484/0.562 (0.523)` / `0.141/0.047 (0.094)` | `0.312/0.250 (0.281)` / `0.307/0.044 (0.176)` / `0.453/0.609 (0.531)` |
| **`ord-objlabel`** | `0.771/0.885 (0.828)` | `0.820/0.852 (0.836)` | `0.406/0.406 (0.406)` / `0.399/0.633 (0.516)` / `0.672/0.609 (0.641)` | `0.406/0.453 (0.430)` / `0.174/0.436 (0.305)` / `0.516/0.672 (0.594)` / `0.297/0.594 (0.445)` | `0.234/0.312 (0.273)` / `0.156/0.166 (0.161)` / `0.375/0.547 (0.461)` |
| **`ord-stage0`** | `0.751/0.817 (0.784)` | `0.664/0.844 (0.754)` | `0.266/0.297 (0.281)` / `0.194/-0.016 (0.089)` / `0.562/0.484 (0.523)` | `0.266/0.266 (0.266)` / `0.168/0.161 (0.164)` / `0.594/0.516 (0.555)` / `0.359/0.391 (0.375)` | `0.281/0.219 (0.250)` / `0.228/0.025 (0.126)` / `0.578/0.547 (0.562)` |
| **`direct-eq`** | `0.010/-0.001 (0.004)` | `0.453/0.555 (0.504)` | `0.234/0.219 (0.227)` / `0.080/-0.044 (0.018)` / `0.562/0.562 (0.562)` | `0.332/0.262 (0.297)` / `0.064/-0.049 (0.008)` / `0.578/0.438 (0.508)` / `0.156/0.141 (0.148)` | `0.234/0.262 (0.248)` / `-0.044/0.065 (0.011)` / `0.547/0.422 (0.484)` |

**Key Diagnostic Finding:** Removing the confound cleanly falsified `homesign`'s apparent `rho = 0.688` grounding (`0.539 <= 0.58`, rollout `eq = 0.094`), confirmed genuine static grounding in `ord-objlabel` (`pw_so = 0.641`, `rho = 0.516`, rollout `eq = 0.445`), and revealed that `ord-stage0` relies on sequential trajectory rollout (`eq = 0.375` vs `homesign` `0.094`)—yet collapses on `E_SymArith` when pixel re-encoding is removed (`0.519 -> 0.281`, a `-23.7 pp` drift cliff).

---

## 2. Workstream B1: Action-Conditioned Predictor (`ActionPredictor`, Gate V3-G1)

In Program v2, `Predictor` had no action input: in short 2-state rollout windows like `[1, 2]`, addition (`2+...`) and subtraction (`2+1` history during reversal, or `3->2` transitions) were locally ambiguous, driving high `[1,2]` ping-pong oscillation (`0.406` pixel, `0.494` pure latent). Workstream B1 added a zero-initialized additive embedding `act_embed` (`num_actions = 4`: `0=passive/neutral`, `1=step +1`, `2=step -1`, `3=reserved`) inside `Predictor`, trained from the Stage-3 checkpoints with `--act-drop 0.25` for 25,000 steps.

**Gate V3-G1 Outcomes (2-seed mean `[s0, s1]`):**
- **Learned action opposition:** `cos(+1, -1) = -0.670 [-0.677, -0.663]` without explicit contrastive loss on `act_embed`.
- **Closed-loop arithmetic & oscillation:** Pixel-closed-loop `heldout_all` jumped `+15.6 pp` (`0.519 -> 0.675 [0.769, 0.581]`), `heldout_add` `+21.3 pp` (`0.531 -> 0.744`), and pixel `[1,2]` oscillation dropped `-47.8%` (`0.406 -> 0.212 [0.181, 0.244]`).
- **Two critical limitations identified in B1:**
  1. **Pure-latent drift cliff remained unclosed:** Without multi-step unrolled latent supervision, feeding predicted tokens back without pixel snapping left `lat_all` at `0.359 [0.356, 0.362]` (`lat/pix = 0.544`, `-31.6 pp` behind pixel rollout) and `lat_u78_core` at `0.101`.
  2. **Causal action-flip asymmetry:** On `action_flip_probe` (holding the context `[a-1, a]` fixed while toggling `act`), stepping up (`act=+1`) succeeded at `0.803 [0.825, 0.781]`, whereas overriding an upward momentum context `[a-1, a]` downward (`act=-1`) succeeded at only `0.319 [0.400, 0.237]` (`both_flip = 0.241 [0.362, 0.119]`). Context inertia from visual history partially overrides the action signal when reversing direction mid-stream.

---

## 3. Workstream B2 → B2b: Root-Cause Diagnosis & Pure-Latent Breakthrough (Gate V3-G2)

### Why Naive Latent Rollout (`B2`, pilot `s0`) Failed to Close the Gap
Starting from `B1-s0`, the first latent-rollout run (`B2`: `stage4v3-latroll-ord-stage0-s0`, 25k steps) trained a 4-step sliding-window predictor loss with unweighted L2 plus an isotropic unit-variance `sigreg_cov_loss`. Despite `mean_cos_final` nudging up (`0.937 -> 0.956`), pure-latent accuracy actually *stagnated* (`0.356 -> 0.350`) and pure-latent `[1,2]` oscillation **spiked from `0.362` to `0.613`**. Root-cause inspection on the `B2` checkpoint uncovered three compounding bugs fixed in **B2b** (`LatRoll2`, fine-tuned for 10,000 steps from `B1` checkpoints at `lr = 5e-5`):

| Mechanism | `B2` (Naive Pilot) | Root Cause Identified | `B2b` (`LatRoll2`) Fix |
|---|---|---|---|
| **Covariance / Norm Regularizer** | Isotropic `sigreg_cov_loss(N(0, I))` | Target encoder representations (`TRUE_TGT`) have natural `std = 0.4796` (not `1.0`), yielding `sigreg_cov_loss(TRUE_TGT) = 3.5179` and distorting token amplitudes relative to `T_s6` | Replaced with zero-bias `moment_match_loss` matching detached target mean and variance (`var(pred)` -> `var(tgt)`) |
| **Clip Selection for Unrolling** | Rolled out over all batch clips uniformly | Unrolling across non-sequential clips (`sym_arith` pure, `phys_arith`, Stage-3 glyph frames) rewarded snapping feedback predictions to static/repeating templates (`lat_osc = 0.613`) | Added `clip_is_seq` metadata flag (`return_seq=True`) and masked rollout loss strictly to sequential clips (`list_*`, `count`, `sym_arith_trace`) |
| **Spatial Change Weighting** | Uniform unweighted token MSE during rollout | Background/unchanged tokens dominated gradient norm (`changed_frac ~ 4–5%`), allowing subtle digit feature drift at steps 3–4 | Applied `50x` `--change-weight` to foreground-changed rollout tokens on each sequential sliding window step |

### Table 2: Complete 2-Seed Ablation Ladder (`v2 -> B1 -> B2 [s0] -> B2b`)

All metrics evaluated on held-out `Font_B` (`stage4v2_eval_128`) and confound-free `EQ_OCTUPLE_V3` (`stage4v3_sym2phys_eval_128`) with `--boot 1000`.

| Metric | `v2` (`s0`) | `v2` (`s1`) | `v2` Mean | `B1` (`s0`) | `B1` (`s1`) | `B1` Mean | `B2` (`s0`) | `B2b` (`s0`) | `B2b` (`s1`) | `B2b` Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure-Latent `heldout_all` (`lat_all`)** | 0.338 | 0.225 | **0.281** | 0.356 | 0.362 | **0.359** | 0.350 | 0.762 | 0.581 | **0.672** |
| **Pixel Closed-Loop `heldout_all` (`pix_all`)** | 0.556 | 0.481 | **0.519** | 0.769 | 0.581 | **0.675** | 0.719 | 0.794 | 0.600 | **0.697** |
| **Pure-Latent / Pixel Ratio (`lat_all / pix_all`)** | 0.607 | 0.468 | **0.537** | 0.463 | 0.624 | **0.544** | 0.487 | 0.961 | 0.969 | **0.965** |
| Pure-Latent `heldout_add` | 0.025 | 0.225 | 0.125 | 0.225 | 0.450 | 0.338 | 0.212 | 0.675 | 0.637 | **0.656** |
| Pure-Latent `heldout_sub` | 0.650 | 0.225 | 0.438 | 0.487 | 0.275 | 0.381 | 0.487 | 0.850 | 0.525 | **0.688** |
| Pure-Latent OOD `unseen_add_78_core` | 0.143 | 0.048 | 0.095 | 0.190 | 0.012 | 0.101 | 0.167 | 0.690 | 0.583 | **0.637** |
| Pure-Latent OOD `unseen_add_78` (full) | 0.121 | 0.098 | 0.110 | 0.182 | 0.068 | 0.125 | 0.152 | 0.553 | 0.545 | **0.549** |
| Pixel Closed-Loop `unseen_add_78_core` | 0.321 | 0.214 | 0.268 | 0.476 | 0.202 | 0.339 | 0.500 | 0.714 | 0.452 | **0.583** |
| Pixel Closed-Loop `unseen_add_78` (full) | 0.303 | 0.280 | 0.292 | 0.500 | 0.280 | 0.390 | 0.500 | 0.667 | 0.447 | **0.557** |
| Pure-Latent Glyph `heldout_all` | 0.256 | 0.163 | 0.209 | 0.294 | 0.263 | 0.278 | 0.300 | 0.719 | 0.425 | **0.572** |
| Pure-Latent `[1,2]` `osc_rate` (lower better) | 0.506 | 0.481 | **0.494** | 0.362 | 0.275 | **0.319** | 0.613 | 0.087 | 0.050 | **0.069** |
| Pixel Closed-Loop `[1,2]` `osc_rate` (lower better) | 0.444 | 0.369 | **0.406** | 0.181 | 0.244 | **0.212** | 0.206 | 0.037 | 0.119 | **0.078** |
| Pure-Latent `mean_cos_final` | 0.938 | 0.949 | 0.943 | 0.937 | 0.948 | 0.943 | 0.956 | 0.966 | 0.973 | **0.970** |
| `counton_trace_chain` (`heldout_all`) | 0.756 | 0.644 | 0.700 | 0.825 | 0.756 | 0.791 | 0.806 | 0.912 | 0.781 | **0.847** |
| `E_PhysArith` `phys2sym_chain` (`routine.overall`) | 0.672 | 0.438 | 0.555 | 0.672 | 0.500 | 0.586 | 0.641 | 0.729 | 0.557 | **0.643** |
| `E_Retention` `list_bwd` (`overall`) | 0.821 | 0.714 | 0.768 | 0.810 | 0.798 | 0.804 | 0.798 | 0.952 | 0.917 | **0.935** |
| `action_flip_probe` (`step_up` / `step_dn` / `both`) | — | — | — | 0.825 / 0.400 / 0.362 | 0.781 / 0.237 / 0.119 | 0.803 / 0.319 / 0.241 | 0.756 / 0.394 / 0.300 | 0.794 / 0.463 / 0.350 | 0.869 / 0.294 / 0.206 | 0.831 / 0.378 / 0.278 |
| `act_embed cos(+1, -1)` | — | — | — | -0.677 | -0.663 | -0.670 | -0.673 | -0.669 | -0.645 | -0.657 |
| **`EQ_OCTUPLE_V3` Pure-Latent `pw_so`** | 0.578 | 0.547 | **0.562** | 0.609 | 0.562 | **0.586** | 0.641 | 0.750 | 0.688 | **0.719** |
| `EQ_OCTUPLE_V3` Pure-Latent `exact` / `rho` / `eq` | 0.281 / 0.228 / 0.312 | 0.219 / 0.025 / 0.312 | 0.250 / 0.126 / 0.312 | 0.359 / 0.254 / 0.359 | 0.203 / 0.124 / 0.281 | 0.281 / 0.189 / 0.320 | 0.312 / 0.126 / 0.328 | 0.438 / 0.407 / 0.609 | 0.453 / 0.226 / 0.531 | **0.445 / 0.316 / 0.570** |
| `EQ_OCTUPLE_V3` Rollout `pw_so` / `eq_exact` | 0.594 / 0.359 | 0.516 / 0.391 | 0.555 / 0.375 | 0.719 / 0.547 | 0.562 / 0.359 | 0.641 / 0.453 | 0.703 / 0.578 | 0.688 / 0.656 | 0.688 / 0.516 | **0.688 / 0.586** |

**Seed Spread & Cross-Task Transfer Analysis:**
- On `s1`, `B2b` reaches `lat_all = 0.581` vs `s0`'s `0.762`. Crucially, this ceiling difference was inherited from `B1-s1`'s closed-loop ceiling (`pix_all = 0.581 -> 0.600` vs `s0`'s `0.769 -> 0.794`), rather than rollout instability: **both seeds retain ~96.5% of their own closed-loop accuracy under pure continuous unrolling (`lat/pix = 0.961` on `s0`, `0.969` on `s1`)**. Moreover, on OOD `unseen_add_78_core`, `B2b-s1` pure latent jumps from `B1-s1`'s `0.012` to `0.583`—actually outperforming `B2b-s1`'s own pixel rollout (`0.452`) because smooth latent rollouts avoid discrete template quantization errors around step 7.
- Instead of forgetting earlier skills under unrolled fine-tuning, `B2b` yielded consistent **positive backward transfer**: `list_bwd` retention jumped `0.804 -> 0.935`, `counton_trace_chain` rose `0.791 -> 0.847`, `phys2sym_chain` rose `0.586 -> 0.643`, and pure-latent physical grounding (`EQ_OCTUPLE_V3 pw_so`) reached `0.719 [0.750, 0.688]` (`eq_exact = 0.570`).

### Table 3: Held-Out 4-Equation Pure-Latent CPU Trace Verification (`Font B`, Zero Pixel Snapping After `t=0`)

Exact step-by-step pure-latent decoding matching `scripts/eval_stage4.py` (`esymarith_0176`–`0179`):

| Model / Seed | `2+3=5` Trace & `cos_true` | `3+2=5` Trace & `cos_true` | `2+4=6` Trace & `cos_true` | `3+3=6` Trace & `cos_true` |
|---|---|---|---|---|
| **`B1 s0`** | `[1,2,3,4,5]` (`True`), `[0.961, 0.948, 0.916]` | `[2,3,4,5]` (`True`), `[0.960, 0.948]` | `[1,2,3,4,4,3]` (`False`), `[0.967, 0.960, 0.931, 0.918]` | `[2,3,4,5,4]` (`False`), `[0.945, 0.937, 0.921]` |
| **`B1 s1`** | `[1,2,3,4,6]` (`False`), `[0.979, 0.970, 0.942]` | `[2,3,4,5]` (`True`), `[0.955, 0.948]` | `[1,2,3,4,1,4]` (`False`), `[0.950, 0.941, 0.918, 0.908]` | `[2,3,4,5,6]` (`True`), `[0.982, 0.969, 0.944]` |
| **`B2b s0`** | `[1,2,3,4,5]` (`True`), `[0.980, 0.981, 0.981]` | `[2,3,4,5]` (`True`), `[0.979, 0.980]` | **`[1,2,3,4,5,6]` (`True`), `[0.986, 0.991, 0.990, 0.989]`** | `[2,3,4,5,6]` (`True`), `[0.945, 0.947, 0.947]` |
| **`B2b s1`** | `[1,2,3,4,5]` (`True`), `[0.984, 0.987, 0.986]` | `[2,3,4,5]` (`True`), `[0.976, 0.976]` | **`[1,2,3,4,5,6]` (`True`), `[0.964, 0.967, 0.966, 0.966]`** | `[2,3,4,5,6]` (`True`), `[0.977, 0.978, 0.978]` |

---

## 4. Tier-1 Compute & Cost Ledger

All GPU jobs ran via `cloudrun` on Vast.ai with automatic B2 sync, idle shutdown, and verified destruction (`0` running instances confirmed on account after completion).

| Job Name (`cloud/jobs/*.toml`) | Purpose | Episodes | Outcome | Supervisor Est. |
|---|---|---:|---|---:|
| `stage4v3-g0-eval` | Gate V3-G0 audit (`8` `v2` ckpts on `EQ_OCTUPLE_V3` + `2` full diag runs) | 1 | `done` | `$0.1499` |
| `stage4v3-ac-ord-stage0-s0` | Workstream B1 Seed 0 (`ActionPredictor`, 25k steps) | 23 | `stop: spend cap $1.76 >= $1.75` (25k weights saved & synced) | `$1.7618` |
| `stage4v3-s0-eval` | Post-train evals for `B1-s0` (`weights_025000.pt`) | 1 | `done` | `$0.2055` |
| `stage4v3-ac-ord-stage0-s1` | Workstream B1 Seed 1 (`ActionPredictor`, 25k steps + evals) | 3 | `done` | `$1.2541` |
| `stage4v3-latroll-ord-stage0-s0` | Workstream B2 Naive pilot Seed 0 (25k steps + evals) | 6 | `done` | `$1.5703` |
| `stage4v3-latroll2-ord-stage0-s0` | Workstream B2b Sequential `LatRoll2` Seed 0 (10k steps + evals) | 4 | `done` | `$0.7971` |
| `stage4v3-latroll2-ord-stage0-s1` | Workstream B2b Sequential `LatRoll2` Seed 1 (10k training complete + synced) | 4 | `stop: spend cap $1.42 >= $1.40` (preempted at `ep2 44m` in eval) | `$1.4204` |
| `stage4v3-b2b-s1-eval` | Lightweight eval-only pass for `B2b-s1` (`weights_010000.pt`) | 1 | `done` | `$0.2027` |
| **Total Tracked (`state_dir`)** | **All 8 Tier-1 cloud jobs** | **43** | **All weights & evals verified local + B2** | **`$7.3617`** |

**Actual Vast Account Reconciliation:**
- Pre-Tier-1 credit: `$9.8218` -> `$5.3557` after `B2` -> dipped below `$5.00` to `~$4.61` during `B2b-s0`, triggering Vast's automatic low-credit recharge (`+$100.00`, `autobill_amount = 100.0`) -> `$104.6099` after `B2b-s0` -> `$103.2306` after `B2b-s1` -> **`$102.9821` settled `vast_credit`** (`balance = 0`, `billed_expected = 0.0`, `0` running Vast instances).
- **Net actual Tier-1 billed spend:** `$6.8397` (`$9.8218 + $100.00 - $102.9821`, slightly below the `$7.3617` conservative supervisor sum because Vast skips billing short preemption fragments). Current settled balance is **`$102.98`**, which will not be treated as a spending authorization—Tier-2 GPU runs await an explicit user budget cap.

---

## 5. Honest Caveats & Tier-2 Readiness

Tier 1 establishes genuine continuous latent world-model rollouts on single-digit arithmetic with `lat/pix = 96.5%`, yet four scientific limitations remain before claiming broader mathematical agency:
1. **`action_flip_probe` directional asymmetry:** Reversing an upward momentum context `[a-1, a]` with `act = -1` still lags forward stepping (`step_down = 0.378` vs `step_up = 0.831`), showing that context inertial cues compete with the additive action token during distribution-shifted reversals.
2. **Upstream parent ceiling variance:** `B2b-s1` inherited its lower raw accuracy ceiling (`0.581` latent / `0.600` pixel) from `B1-s1` (`0.581` pixel), even though `B2b` preserved `96.9%` of that ceiling in pure latent space and raised OOD `u78_core` from `0.012 -> 0.583`.
3. **Closed synthetic domain & horizon:** Results remain restricted to single-digit (`1..8`), 4–8-slot synthetic episodes; long-horizon accumulation and compositional structure remain untested.
4. **Pure-latent physical readout gap vs. symbolic rollout:** While pure-latent `EQ_OCTUPLE_V3 pw_so` reached `0.719` (`eq = 0.570`), direct exact 4-way classification is `0.445`, leaving headroom for energy-based search.

**Tier-2 Readiness Checklist (`$102.98` settled Vast credit; awaiting explicit user budget cap before launching any Tier-2 GPU jobs):**
- **Workstream C (Energy-Based Planning / MPC & Bidirectional Control, Gate V3-G3):** Use `B2b` as the base world model to test inverse action planning (`argmin_a E_pred(z, a; z*)`), multi-step MPC search, and closing the `step_down` action asymmetry (`both_flip > 0.75`).
- **Workstream D (Compositional Multi-Digit / Place-Value Carry, Gate V3-G4):** Extend beyond 1–8 cardinality via carry/base-10 state transitions.
- **Workstream E (Natural / 3D Rendered Objects & Real Images, Gate V3-G5):** Test whether ordinal quantity invariance survives real lighting, texture, and perspective nuisance factors beyond 2D disk arrays.
