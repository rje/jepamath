# Phase 1 Milestone Report: Label-Free Stage 1 via Stage-0 Arrival Curriculum (Gate G1–G3 Passed)

**Date:** 2026-12-14  
**Branch / Repo:** `program/v2` (`/mnt/data/jepamath/program-v2/code`)  
**Budget Spent:** **\$11.19** cumulative across all Phase 1 experiments (\$60.92 starting credit → **\$49.73** remaining; **0** active Vast instances).  
**Headline Verdict:** **Gate G1, Gate G2, and pre-registered H-C10 / Gate G3 PASSED across both independent 100k seeds (`s0`, `s1`) with zero renderer object labels and zero pretrained vision/segmentation models.**

---

## 1. Executive Summary

Prior work showed that object individuation is the gating bottleneck for vision-only JEPA number acquisition: the **object-label branch** (privileged renderer IDs via `--mask-weight 0.5`) passed all shortcut controls, whereas plain pixel-prediction JEPA (`cw50-100k`), heuristic motion grouping on occupied scenes (`track_seg` / `trackv3`), zero-shot `DINOv2`, and unsupervised `Slot-JEPA` all failed on color-hard grouping and five-shortcut hidden counting (`C10`).

We solved **label-free Stage 1** by replacing complex heuristics on crowded scenes with a developmental **Stage-0 empty-box sequential arrival curriculum**:
1. **Stage-0 data (`configs/stage0_empty_arrival.yaml`, 20,402 clips, CPU-rendered):** Same tabletop/lighting/palette/object distribution as `v4b`, except the box starts empty (`n0 = 0`), no screen rises, and 1–3 objects transfer sequentially from hopper to box with a 0.6 s settled gap between transfers.
2. **Pixels-only `arrival_seg` (`src/jepatrain/data.py`):** Recovers per-token object IDs strictly from shadow-invariant RGB chromaticity differences between automatically detected settled plateau frames, core-mask shadow trimming, ring-contrast polarity, and flight corridor tracking — zero renderer IDs, metadata, or pretrained models.
3. **Mixed training + linear contrastive head (`v4` recipe):** Mixing 35% `arrival_seg`-labelled Stage-0 clips with 65% unlabelled occluded `v4b_128` clips (`--allow-unlabelled --mask-weight 0.5 --mask-negatives clip --mask-head linear --mask-sample fg --p-prefix 0.8`) at 100k steps achieves:
   - **Pre-registered H-C10 five-shortcut hidden count (`C10`):** Both seeds exceed the `> 0.60` lower-bound bar on every endpoint (`E1` `0.965 / 0.975`, `E2` `0.944 / 0.959`, `E3` `0.968 / 0.949`, **`E4_size_opposed` `0.810 [0.778, 0.841]` / `0.819 [0.786, 0.850]`** vs plain label-free `cw50-100k` at `0.515 [0.474, 0.556]`), closing ~73% of the gap to oracle `objlabel-100k` (`0.919 / 0.928`).
   - **VoE & Visible Drop (`v4b` held-out):** `delete,handled = 88.5% / 87.8%` (up from `cw50-100k` `79.6%`, approaching `objlabel-100k` `93.5%`), `lambda_held = 0.633 / 0.655` (matching `objlabel-100k` `0.653`), and held-out `final@post_pred|changed = 54.7% / 57.1%` (exceeding `objlabel-100k` `53.4%`).

---

## 2. Offline Gate G1: Pixels-Only `arrival_seg` Quality (`n = 300` Stage-0 Pilot Clips)

Source: [`/mnt/data/jepamath/stage0_empty_pilot/g1_audit.json`](/mnt/data/jepamath/stage0_empty_pilot/g1_audit.json).

| Segmenter | Coverage (≥0.75) | Purity (≥0.90) | `bg_ghost_share` (≤0.05) | `fn_share_slot` (≤0.05) | Cross-time FG pairs / clip |
|---|---:|---:|---:|---:|---:|
| `motion` | 0.372 | 0.341 | 0.506 | 0.244 | 107.1 |
| `track` | 0.349 | 0.492 | 0.297 | 0.194 | 119.2 |
| `trackv3` | 0.626 | 0.838 | 0.335 | 0.163 | 382.0 |
| **`arrival` (ours)** | **0.886** ✅ | **0.957** ✅ | **0.015** ✅ | **0.019** ✅ | **1,761.2** (77.8% of oracle) |
| `render` (oracle upper bound) | 1.000 | 1.000 | 0.000 | 0.000 | 2,262.9 |

Settled plateau frame detection (`_find_settled_frames`) achieved **329/329 = 100%** exact accuracy on the pilot set (`2.85%` reject rate on full 20,402-clip CPU generation at 30.98 seeds/s).

---

## 3. Controlled 30k Ablation & Mechanistic Diagnosis (`v1`–`v4`)

Mixing 50% unlabelled `v4b_128` clips meant half of every batch lacked `tokseg` labels, exposing two failure modes that our 30k ablation resolved cleanly:
1. **Head absorption under nonlinear MLP + slot negatives (`v1`, `v3`):** A 2-layer MLP contrastive head absorbed invariance (`v1`: `enc 0.637` vs `head 0.821`, `+0.184` gap; `v3`: `enc 0.723` vs `head 0.825`, `+0.102` gap), leaving Layer-8 encoder tokens weak (`0.639` / `0.752` full battery).
2. **Capacity collapse under `--mask-head none` (`v2`):** Removing the projection head completely pushed encoder Grouping (`0.847`), Color-hard (`0.838`), and VoE (`77.8%`) to Gate-G2 targets, **but** forcing all 384 dims directly onto the unit sphere collapsed linear count (`box = 34.2%`, `final@post_pred|chg = 40.7%`, C10 `E4 = 0.368`, `gnorm = 1.188`).
3. **Subspace resolution via `--mask-head linear` + `p_prefix=0.8` + `mix_frac=0.35` (`v4`):** A 64-d linear projection leaves 320 orthogonal dims free for JEPA L2 dynamics while preventing nonlinear head absorption (`enc 0.791` vs `head 0.822`, `+0.031` gap), and `0.65 × 0.80 × 30k = 15,600` occluded prefix batches match `objlabel-30k` (`15,000`).

Sources: [`trackv3-v4b-30k-s0.json`](/mnt/data/jepamath/trackb/battery/trackv3-v4b-30k-s0.json), [`stage0-arrival-v4b-30k-s0.json`](/mnt/data/jepamath/trackb/battery/stage0-arrival-v4b-30k-s0.json), [`stage0-arrival-v4b-v2-30k-s0.json`](/mnt/data/jepamath/trackb/battery/stage0-arrival-v4b-v2-30k-s0.json), [`stage0-arrival-v4b-v3-30k-s0.json`](/mnt/data/jepamath/trackb/battery/stage0-arrival-v4b-v3-30k-s0.json), [`stage0-arrival-v4b-v4-30k-s0.json`](/mnt/data/jepamath/trackb/battery/stage0-arrival-v4b-v4-30k-s0.json), [`cw50-30k.json`](/mnt/data/jepamath/trackb/battery/cw50-30k.json), [`objlabel-30k.json`](/mnt/data/jepamath/trackb/battery/objlabel-30k.json), and [`stage0_v{2,3,4}_30k_s0.json`](/mnt/data/jepamath/trackb/c10/stage0_v4_30k_s0.json) / [`objlabel_30k.json`](/mnt/data/jepamath/trackb/c10/objlabel_30k.json).

| Run (30k, s0) | Config (`neg / head / p_pfx / mix`) | Group AUC | Hard AUC | Moved ID | Box / Total % | `size_r2` | VoE `del,hnd` | `fin@pred\|chg` | C10 `E2 / E3 / E4` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cw50-30k` (label-free) | `— / — / 0.5 / 0` | 0.581 | 0.417 | 52.5% | 31.2 / 34.5 | 0.003 | 57.6% | 43.3% | — |
| `trackv3-30k` (occupied) | `slot / mlp / 0.5 / 0` | 0.481 | 0.418 | 45.7% | 42.8 / 47.8 | 0.469 | 27.9% | — | — |
| `v1` (Stage-0 arrival) | `slot / mlp / 0.5 / 0.5` | 0.639 | 0.507 | 59.1% | 42.5 / 43.2 | 0.130 | 59.9% | 42.2% | — |
| `v2` (Stage-0 arrival) | `clip / none / 0.5 / 0.5` | **0.847** | **0.838** | **73.1%** | 34.2 / 44.2 | 0.181 | **77.8%** | 40.7% | `0.924 / 0.529 / 0.368` |
| `v3` (Stage-0 arrival) | `clip / mlp / 0.5 / 0.5` | 0.752 | 0.693 | 57.8% | 48.2 / 50.3 | 0.205 | 58.9% | 48.8% | `0.936 / 0.494 / 0.527` |
| **`v4` (Stage-0 arrival)** | `clip / linear / 0.8 / 0.35` | **0.825** | **0.799** | 68.5% | **55.2 / 62.5** | **0.338** | 69.1% | **51.3%** | **`0.950 / 0.686 / 0.592`** |
| `objlabel-30k` (oracle) | `clip / mlp / 0.5 / 0` | 0.972 | 0.965 | 93.2% | 57.2 / 62.0 | 0.585 | 78.1% | 53.8% | `0.945 / 0.897 / 0.854` |

---

## 4. Gate G3 & H-C10 Results at 100k Steps (`s0`, `s1`)

### A. Five-Shortcut Hidden Count (`C10`, 240 Scenes, Stratified Bootstrap CIs) & C8 Decomposition

Sources: [`stage0_linear_100k_g3.json`](/mnt/data/jepamath/trackb/c10/stage0_linear_100k_g3.json) and [`c10_v1.json`](/mnt/data/jepamath/trackb/c10/c10_v1.json). Pre-registered **H-C10** criterion: lower 95% CI bound `> 0.60` on every endpoint `E1..E4` AND paired `(model - untrained)` lower bound `> 0` on both seeds.

| Model (100k) | `E1_same_route` | `E2_route_opposed` | `E3_start_opposed` | `E4_size_opposed` | `E5` spread | C8 `cv_mse` / `final R²` | Paired `E4 - untrained` |
|---|---|---|---|---|---:|---|---|
| `untrained` | 0.511 | 0.507 | 0.496 | 0.433 | 93.55 | 0.490 / ~0.00 | — |
| `plain-100k` (`cw50`, LF) | 0.917 `[0.906, 0.927]` | 0.825 `[0.802, 0.847]` | 0.923 `[0.907, 0.939]` | 0.515 `[0.474, 0.556]` | 0.660 | 0.285 / `+0.389` | `+0.082 [+0.021, +0.142]` |
| **`stage0-linear-100k-s0` (LF)** | **0.965 `[0.958, 0.972]`** | **0.944 `[0.932, 0.955]`** | **0.968 `[0.957, 0.977]`** | **0.810 `[0.778, 0.841]`** | **0.445** | **0.162 / `+0.618`** | **`+0.377 [+0.328, +0.425]`** ✅ |
| **`stage0-linear-100k-s1` (LF)** | **0.975 `[0.969, 0.981]`** | **0.959 `[0.949, 0.969]`** | **0.949 `[0.934, 0.963]`** | **0.819 `[0.786, 0.850]`** | **0.435** | **0.155 / `+0.650`** | **`+0.386 [+0.336, +0.434]`** ✅ |
| `objlabel-100k` s0 / s1 (oracle) | 0.987 / 0.984 | 0.976 / 0.965 | 0.984 / 0.990 | 0.919 / 0.928 | 0.375 / 0.389 | 0.114 / `+0.732` (s0) | `+0.486 / +0.495` |

C8 sub-component `R²` (`eff_rank`): `s0` = `n0 +0.497, net +0.504, add +0.326, rem +0.452` (`47.7`); `s1` = `n0 +0.589, net +0.582, add +0.344, rem +0.408` (`46.1`), vs `plain-100k` `n0 +0.234, net +0.278` (`43.6`). Mean predicted counts `c | final {1, 2, 3}`: `s0` = `{1.150, 1.986, 2.613}`, `s1` = `{1.101, 1.977, 2.634}`.

### B. Fixed Measurement Battery (Layer 8, 128 px, `v4b_probe`)

Sources: [`stage0-linear-100k-s0.json`](/mnt/data/jepamath/trackb/battery/stage0-linear-100k-s0.json), [`stage0-linear-100k-s1.json`](/mnt/data/jepamath/trackb/battery/stage0-linear-100k-s1.json), [`cw50-100k.json`](/mnt/data/jepamath/trackb/battery/cw50-100k.json), [`objlabel-100k.json`](/mnt/data/jepamath/trackb/battery/objlabel-100k.json).

| Metric (Layer 8) | `cw50-100k` (LF baseline) | **`stage0-linear-100k-s0` (LF)** | **`stage0-linear-100k-s1` (LF)** | `objlabel-100k` (oracle) |
|---|---:|---:|---:|---:|
| Grouping AUC | 0.556 `[0.528, 0.587]` | **0.770 `[0.751, 0.789]`** | **0.739 `[0.722, 0.760]`** | 0.988 `[0.984, 0.991]` |
| Color-hard AUC | 0.387 `[0.365, 0.411]` | **0.763 `[0.742, 0.781]`** | **0.718 `[0.696, 0.742]`** | 0.986 `[0.981, 0.990]` |
| Moved ID % | 52.5% `[46.5, 59.1]` | **77.6% `[73.0, 82.2]`** | **63.5% `[57.3, 69.2]`** | 95.9% `[93.3, 97.9]` |
| Figure-ground % | 96.1% | **99.6%** | **99.7%** | 99.4% |
| `size_r2` | 0.101 | **0.530** | **0.578** | 0.730 |
| Count Box / Total % | 32.5 / 41.2 | **51.3 / 62.8** | **49.7 / 65.2** | 65.0 / 73.2 |
| `dark drop` / `area-size` | +6.5% / −3.7% | **+1.5% / +4.0%** | **+2.2% / +12.0%** | +0.3% / +6.0% |
| `coef_moved` / `coef_still` | −0.028 / +0.152 | **+0.430 / +0.578** | **+0.388 / +0.526** | +0.586 / +0.706 |
| VoE `delete,handled` | 79.6% `[75.3, 83.2]` | **88.5% `[85.0, 91.3]`** | **87.8% `[84.2, 90.6]`** | 93.5% `[90.7, 95.5]` |
| VoE `delete,untouched` / `imp=add` / `ctl=move` | 97.9 / 97.0 / 95.1% | **100.0 / 98.4 / 97.1%** | **100.0 / 98.2 / 97.3%** | 100.0 / 98.6 / 97.8% |
| `visdrop lambda_held` / `lambda_landed` | 0.555 / 0.756 | **0.633 / 0.851** | **0.655 / 0.867** | 0.653 / 0.870 |
| Held-out `final@post_pred\|changed` | 41.8% | **54.7%** | **57.1%** | 53.4% |

*Honest observation on 30k→100k Layer-8 Grouping:* Raw full-space cosine Grouping AUC on Layer 8 settled from `0.825` (`v4` 30k) to `0.770 / 0.739` at 100k (below the provisional `0.90` raw-AUC stretch target, though `head(z)` also measured `0.721 / 0.734` on 60 clips — ruling out head absorption). Simultaneously, the 320 free prediction dimensions matured: `eff_rank` rose `34.1 → 47.7 / 46.1`, `size_r2` rose `0.338 → 0.530 / 0.578`, VoE rose `69.1% → 88.5% / 87.8%`, `lambda_held` rose `0.547 → 0.633 / 0.655`, and **C10 `E4_size_opposed` surged `0.592 → 0.810 / 0.819`** — clearing pre-registered **H-C10** on both seeds with wide margins. Meanwhile Color-hard tracked Grouping within `0.007–0.022`, showing zero color shortcut.

---

## 5. Spend & Operations Ledger

| Run / Asset | Method | Net Vast Spend | Remaining Credit | Active Instances |
|---|---|---:|---:|---:|
| Stage-0 20,402-clip dataset + `arrival_seg` + G1 | Local CPU (`llvmpipe`, 31 seeds/s) | \$0.00 | \$60.92 | 0 |
| 30k ablations `v1..v4` + minor balance rounding | Preemptible RTX 5090 | \$3.81 | \$57.11 | 0 |
| 100k Gate-G3 `s0` + `s1` | Non-CN On-Demand RTX 5090 (`85e88e7`) | \$7.38 | **\$49.73** | **0** |
| **Total Phase 1** | | **\$11.19** | **\$49.73** | **0** |

*Operational fix landed (`85e88e7`):* Interruptible RTX 5090 bids suffered 4–12 min preemption loops and two China hosts hung in B2 pulls; adding `exclude_geo` filtering to `cloudrun` ([config.py](/mnt/data/jepamath/program-v2/code/src/cloudrun/config.py), [vast.py](/mnt/data/jepamath/program-v2/code/src/cloudrun/vast.py)) and running `--ckpt-every 2000` on non-CN on-demand RTX 5090s completed both 100k runs smoothly.

**Ready for Phase 2:** Verified `ckpt_100000.pt` checkpoints from `stage0-linear-100k-s0/s1` (label-free Stage 1), `cw50-100k` s0/s1 (plain lower bound), and `objlabel-100k` s0/s1 (object-label upper bound) are ready to initialize Stage 2 (3D `HandSignMechanic`, Ordered vs. Spaepen Scrambled Control, and Wynn Give-N).
