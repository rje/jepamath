# Phase 2 Results: Vision-Only Slot-JEPA Experiments (v1–v3)

**Date:** 2026-12-07  
**Design & gates:** [2026-12-06-slot-jepa-design.md](file:///home/rje/src/python/jepamath/docs/2026-12-06-slot-jepa-design.md)  
**Code branch:** `experiment/slot-jepa` (`7a5275d`)  
**Total Vast.ai spend:** **$6.38** of $20.00 cap ($28.43 → $22.05 credit remaining; 0 active instances)

---

## 1. Verdict

**Close unsupervised Slot-JEPA / SAVi-JEPA on `v4b` (kill criterion triggered at 30k steps).**

Across three systematically diagnosed architectures—progressing from pure latent EMA Slot-JEPA (`v1`) → anti-Voronoi Gaussian Slot-JEPA with patch RGB/motion anchors (`v2`) → classic local-CNN + 64×64 Spatial Broadcast Conv SAVi-JEPA (`v3`)—**none** cleared the pre-registered 30k go/no-go gates (`FG-ARI > 0.55`, `color-hard grouping AUC > 0.70`, `moved identity > 68%`).

More importantly, the failure mode is **not** a bug or representation collapse—it is a clean structural finding about why unsupervised slot bottlenecks fail on small-object scenes like `v4b`.

---

## 2. Head-to-Head Comparison (v4b 128 px, Frozen Eval on `v4b_probe` & Held-Out Triples)

| Model (Vision-only unless noted) | Steps | Spend | FG-ARI (64/16) | Grouping AUC | Color-hard AUC | Moved ID | Voronoi agree | Reveal `imp>ctl` (add / del) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Plain ViT-JEPA (Phase 1, v5) | 30k | — | N/A | 0.607 | 0.432 | 54.8% | N/A | — |
| Renderer-ID ViT-JEPA (Phase 1, **privileged**) | 30k | — | N/A | **0.947** | **0.925** | **83.6%** | N/A | — |
| Zero-shot DINOv2-ViT-S/14 (local check, 30 clips) | 0 | $0.00 | N/A | 0.336 | 0.376 | 47.6% | N/A | — |
| **Slot-JEPA v1** (6-layer ViT + learned slot queries + 192-d EMA) | 30k | $2.19 | — / 0.408 | 0.453 | 0.442 | 30.2% | 0.696 (15k) | 54.0% (58.4 / 49.5) |
| **Slot-JEPA v2** (ViT + Gaussian slots + scaled pos + 16×16 RGB/motion) | 10k* | ~$1.05 | — / 0.241 | 0.472 | 0.397 | 41.0% | 0.655 | 47.9% (60.0 / 35.6) |
| **SAVi-JEPA v3** (4-layer local CNN + 64-d Gaussian slots + 64×64 conv broadcast) | 30k | $2.13 | 0.227 / 0.159 | 0.348 | 0.337 | 28.8% | 0.510 | 47.6% (74.8 / 20.1) |

*\*v2 was stopped early at step 10k after mask inspection showed all foreground objects still absorbed into one slot; an additional ~$1.01 was spent on the unoptimized v3 run before switching to `dec_steps=4`.*

---

## 3. Diagnostic Findings (Why Unsupervised Slots Failed Here)

1. **v1 (`slotjepa-v4b-128-s0`, 30k, $2.19):** Did not collapse (`tok_std ~ 5.0`), achieved symmetric add/delete reveal surprise (**58.4% / 49.5%**), and reached `FG-ARI (alpha) = 0.408`. However, inspecting `weights_015000.pt` proved **Voronoi-tile collapse** (`voronoi_agree = 0.696`): fixed per-slot queries + large unscaled 2D sin-cos embeddings let slots memorize static `(x, y)` scene tiles (wall, left-box, right-box, front-wall) instead of tracking moving objects (`moved ID = 30.2%`).
2. **v2 (`slotjepa-v2-v4b-128-s0`, 10k, ~$1.05):** Permutation-equivariant shared Gaussian slots + scaled coordinates broke initial Voronoi collapse (`voronoi = 0.445` at 5k) and raised `moved ID` to **41.0%**. However, foreground object pixel MSE (`0.118`) remained ~3× worse than background (`0.044`), and a single background/box slot still absorbed every foreground object because the 6-layer global ViT smoothed small 2×2-patch objects into the box floor before slot competition.
3. **v3 (`savijepa-v4b-64-fast-s0`, 30k, $2.13):** Switching to a strictly local 4-layer CNN + 64-d Gaussian slots + 64×64 Spatial Broadcast Conv Decoder kept Voronoi agreement lower (`0.32–0.51`) and briefly lifted `final@post_pred|changed` above chance (`43.0%` at 5k), **but foreground reconstruction error stalled permanently at `fgMSE = 0.133` vs `bgMSE = 0.024` (5.6× worse)**, `alpha_entropy` never sharpened below `0.904`, reveal surprise reverted to the classic blur/deletion asymmetry (**74.8% add / 20.1% delete**), and a ridge visible-count readout on 400 `v4b_probe` clips scored at chance (**30.0%** from final slots / **32.5%** from local CNN tokens vs ~33.5% chance). Mask inspection at 30k confirmed one slot (`Slot 1`) absorbed the entire lower table, box, and all objects inside it.
4. **Root structural reason:** Unsupervised Slot Attention / SAVi succeeds on CLEVR/MOVi because objects occupy **15–30% of the image** on a simple backdrop. In `v4b` (and real tabletops), individual objects occupy **~2–4% of the image** inside a complex 3D box with walls, shadows, a moving claw, and a moving screen. Even with 15× temporal-salience weighting, background/box/screen geometry dominates the slot competition, leaving small objects blurred into background slots.
5. **Zero-shot DINOv2 control ($0):** Also tested frozen `dinov2_vits14` locally on `v4b_probe` (`grouping_auc = 0.336`, `color-hard AUC = 0.376`, `moved ID = 47.6%`), confirming that semantic pretrained features pull distinct identical-color primitives *together* rather than separating instances.

---

## 4. Implications for Next Direction (Remaining Budget: $13.62 of $20.00 Cap)

With **both** flat patch-JEPA (Phase 1) and unsupervised parallel Slot-JEPA (Phase 2) cleanly falsified on small-object individuation—while Phase 1's Renderer-ID control (**0.988 AUC, 80.5% size-opposed hidden count**) proved dense ViT tokens *can* solve the task when instance binding is learned—the two genuinely uncapped, high-leverage paths forward are:

1. **Dense self-supervised instance-binding (no fixed `K` slot cap):** Train dense ViT-JEPA token embeddings using **clean, self-supervised motion/optical-flow segmentation** (e.g., RAFT / dense optical flow + motion-boundary clustering + explicit foreground filtering so we don't repeat Phase 1's 79.7%-background heuristic), or **crop/foveate on the box/motion region** so objects aren't 3% of the image.
2. **Active / interactive probing or serial foveated attention:** Let the learner attend/crop one object at a time (or choose a physical nudge) and update an uncapped recurrent/symbolic state—directly addressing both small-object scale and arbitrary count generalization (`N > K`).
