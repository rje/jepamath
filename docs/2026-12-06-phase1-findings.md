# Phase 1 Findings Synthesis: Learning Number from Video (Nov 19 – Dec 4, 2026)

**Status:** Phase 1 (passive-video ViT-JEPA + downstream readout/curriculum/detector sprint) is **closed**. Phase 2 pivots to an **object-centric world model (Slot-JEPA)** tested on the same shortcut-controlled v4b/v5 benchmarks.

**Scope of evidence:** 607 logged experiments ([worklog](file:///home/rje/src/python/jepamath/sites/number-worklog/dist/log.json)), 432 Vast.ai cloud jobs (~$139.82 total banked spend; $3.09 in the Nov 30 – Dec 4 window), and 1,105 dated protocol/result records under `docs/`. Primary milestone summaries: [Nov 26 handoff](file:///home/rje/src/python/jepamath/docs/2026-11-26-research-handoff.md), [Nov 27 hidden-count report](file:///home/rje/src/python/jepamath/docs/2026-11-27-hidden-count-results.md), [rolling research plan](file:///home/rje/src/python/jepamath/docs/2026-11-27-number-learning-research-plan.md), and the [Dec 4 program close-out](file:///home/rje/src/python/jepamath/docs/2026-12-04-does-isolating-one-object-at-a-time-teach-transferable-counting-results.md).

---

## 1. Executive Summary

Phase 1 asked whether a **vision-only JEPA world model** trained on video can acquire discrete object quantity, update that quantity behind an occluder, and ground written arithmetic that transfers to unseen settings and real footage.

- **What was proven:**
  1. **Object individuation is the gating bottleneck.** Giving the exact same 128 px ViT-JEPA privileged renderer object IDs during training produces near-ceiling object grouping (**0.988 AUC**), strong identity tracking across motion (**92–93%**), and size-invariant hidden counting (**89.6% / 84.2%** balanced; **80.5% / 75.2%** size-opposed).
  2. **Once a clean discrete quantity is available, symbolic arithmetic grounding works and extrapolates.** Grounded signs drove **96–98.7%** accuracy on held-out written arithmetic steps above the training ceiling (6 → 7, 8), versus **5.7–6.4%** for lookup.
  3. **Pixel-heuristic motion grouping fails due to mask/background dilution, not minor noise.** Replaying actual training masks showed **79.7%** of motion-group cross-time positive pairs linked non-object/background tokens and only **8.6%** linked the same true object.

- **What failed (and is now retired):**
  1. **Vision-only frozen ViT-JEPA encoders did not acquire transferable discrete number.** Both pretrained V-JEPA 1/2 (47.9% / 48.2% Wynn reveal accuracy, dominated by add/delete visibility bias) and scratch-trained 100k plain v4b JEPA failed size-opposed hidden counting (**36.8%**) and matched random untrained encoders on Dec 4 cross-setting arithmetic (**18.0–20.4%** vs **17.5–19.2%** random; **10.5–14.8%** exact count from spatial token grouping vs **12.5%** chance).
  2. **Staged "developmental" curricula showed no equal-budget advantage over direct practice.** Across tray-and-journey order, full-motion arithmetic (15/16 identical learner outcomes), 90-fact arithmetic, and the Dec 4 isolated-vs-crowded counting exam (**84.4–91.7%** staged vs **85.4–89.6%** direct on swings; **12.5%** for all models on rails), early staging saved arithmetic-only demonstrations but never outperformed direct training at equal total experience.
  3. **Real-world 4-slot detectors failed cross-setting transfer.** On OCID tabletops, CLUBS unpacking boxes, and HO-Cap handling clips, learned 4-slot detectors scored **7/32 & 3/32** natural tabletop series, **0/32** mixed, **2/6 & 1/6** boxes, and **0/24** real handling moves—well below a fixed RGB photo-change baseline (**19/32**, **14/32**, **4/6**).

---

## 2. Quantitative Benchmark Ledger (Targets for Phase 2)

These are the locked Phase 1 numbers on the v4b/v5 128 px benchmarks that **Slot-JEPA** (vision-only, zero renderer IDs during training) must be judged against.

### A. Visible Object Sense & Counting (Fixed Battery, 128 px, Layer 8)

Source: [Nov 26 handoff](file:///home/rje/src/python/jepamath/docs/2026-11-26-research-handoff.md#L24-L45).

| Condition (steps, dataset) | Box exact (0–3) | Box + hopper exact | Grouping AUC | Color-hard AUC | Moved identity |
|---|---:|---:|---:|---:|---:|
| Plain JEPA, s0 (30k, v5) | 33.8% | 36.2% | 0.607 | 0.432 | 54.8% |
| Motion-group JEPA, s0 (30k, v5) | 61.5% | 46.7% | 0.501 | 0.481 | 41.3% |
| Motion-group JEPA, s1 (30k, v5) | 59.0% | 51.8% | 0.483 | 0.473 | 39.7% |
| Renderer-ID JEPA, s0 (30k, v5) | 57.8% | 68.8% | **0.947** | **0.925** | **83.6%** |
| Motion-group JEPA, s0 (100k, v5) | **78.3%** | — | 0.472 | — | 42.9% |
| Renderer-ID JEPA, s0 (100k, v4b) | 65.0% | — | **0.988** | — | **93.2%** (30k) |

*Key lesson:* Visible box accuracy alone can be gamed by foreground/occupancy statistics (motion-group 100k gets 78.3% box exact with 0.472 grouping AUC, then collapses on hidden reversals and small-object shift). **Color-hard grouping AUC** and **moved identity** are the decisive object-representation diagnostics.

### B. Hidden Count Under Five Competing Shortcuts (Fresh Mixed-Size Panel, 240 Scenes)

Source: [Nov 27 hidden-count report](file:///home/rje/src/python/jepamath/docs/2026-11-27-hidden-count-results.md#L62-L77).

| Model | Same route | Route opposed | Start opposed | Size opposed | Relative-area opposed | Balanced | Gain over best shortcut |
|---|---:|---:|---:|---:|---:|---:|---:|
| Untrained, s0 | 52.4 | 52.0 | 48.8 | 45.8 | 52.2 | 47.4 | −2.6 |
| Plain v5 30k, s0 | 75.3 | 70.8 | 57.8 | 58.6 | 66.5 | 62.3 | +12.3 |
| Motion v5 30k, s0 / s1 | 80.5 / 80.8 | 78.8 / 82.1 | 48.0 / 45.1 | 46.9 / 50.2 | 53.4 / 58.8 | 52.1 / 53.7 | +2.1 / +3.7 |
| Motion v5 100k, s0 | 85.6 | 93.8 | 24.4 | 70.6 | 66.8 | 55.6 | +5.6 |
| Plain v4b 100k, s0 | 89.1 | 64.8 | 97.6 | **36.8** | 61.7 | 63.8 | +13.8 |
| **Renderer v4b 100k, s0** | **95.9** | **88.2** | **99.1** | **80.5** | **84.8** | **89.6** | **+39.6** |
| **Renderer v4b 100k, s1** | **95.3** | **83.1** | **98.9** | **75.2** | **79.4** | **84.2** | **+34.2** |

*Key lesson:* Only the renderer-ID models passed all five conflict thresholds and the shortcut-advantage gate. Plain v4b 100k tracked starting count and route well, but inverted when size opposed count (36.8%).

### C. Cross-Setting Frozen-Encoder & Curriculum Close-Out (Dec 4)

Sources: [Frozen encoder arithmetic](file:///home/rje/src/python/jepamath/docs/2026-12-04-can-a-trained-video-encoder-supply-the-number-for-arithmetic-results.md), [Spatial token grouping](file:///home/rje/src/python/jepamath/docs/2026-12-04-do-spatial-video-tokens-identify-the-units-of-arithmetic-results.md), [Developmental counting decision](file:///home/rje/src/python/jepamath/docs/2026-12-04-does-isolating-one-object-at-a-time-teach-transferable-counting-results.md), [Real unpacking](file:///home/rje/src/python/jepamath/docs/2026-12-04-does-training-on-real-unpacking-help-the-model-count-objects-results.md).

| Experiment | Model / Arm | Primary Result | Matched Control / Baseline | Verdict |
|---|---|---|---|---|
| Swinging arithmetic (pooled readout) | Frozen v4b JEPA 100k | 18.0–20.4% arith; 2.7–9.4% exact | Random enc: 17.5–19.2%; Structured: 96.3–98.3% | **Closed** (null) |
| Swinging arithmetic (spatial tokens) | Frozen v4b JEPA 100k | 10.5–14.8% exact; 50.0–50.6% pair bal | Random enc: 3.1–10.5% part; Pixels: 53.2–56.0% arith | **Closed** (null) |
| Developmental counting (swings / rails) | Staged isolated vs Direct | Swings: 84.4–91.7% vs 85.4–89.6%; Rails: 12.5% all | Direct matched staged (all CIs span 0); gate was ≥90% both | **Closed** (null) |
| Real-world 4-slot detector (OCID/CLUBS/HO-Cap) | +13 unpacking boxes | 7/32 & 3/32 table; 0/32 mixed; 2/6 & 1/6 box; 0/24 move | Fixed RGB photo-change rule: 19/32, 14/32, 4/6 | **Closed** (failed) |

---

## 3. Strategic & Methodological Lessons for Phase 2

1. **Do not keep probing a failed representation.** Over ~450 experiments between Nov 29 and Dec 4, the loop iterated heavily on downstream readouts, symbolic wrappers, and small detectors on top of the same frozen Nov 26 patch-token ViT encoders. When patch tokens lack object binding, downstream probes cannot manufacture it.
2. **Make object-binding structural, not a noisy external pseudo-label.** Patch-level contrastive losses fed by heuristic pixel trackers failed because tube masks and background noise destroyed positive pairs. An architectural bottleneck—**competitive slot attention over video tokens with slot-level predictive JEPA dynamics**—forces the encoder itself to factor scenes into discrete entities without renderer labels.
3. **Keep the Phase 1 evaluation battery as the single source of truth.** Every new architecture must be evaluated head-to-head on the exact same v4b/v5 benchmarks (ordinary & color-hard grouping AUC, moved identity, visible count, and size-opposed hidden count) against Plain JEPA (lower bound) and Renderer-ID JEPA (upper bound).
4. **Prevent repo & artifact drift.** All Phase 2 code lives cleanly inside `src/jepatrain/`, is covered by `pytest`, and uses reproducible CLI/cloud job configs rather than one-off scripts archived in worklog tarballs.
