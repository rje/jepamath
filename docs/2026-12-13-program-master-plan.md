# JEPA Math Research Program Master Plan (Dec 13, 2026)

**Status:** Approved & active (`program/v2` clean branch).  
**Total Budget Cap:** **\$60.00 hard cap** across Phases 0–5 (\$60.92 Vast.ai credit available at kickoff; 0 active instances).  
**Primary Aim:** Determine whether a **vision-only JEPA world model** acquires discrete number sense (Stage 1) and whether that Stage 1 foundation supports grounded symbolic counting (Stage 2), written numeral symbols via transitive grounding (Stage 3), and grounded arithmetic (Stage 4), following the human developmental trajectory without language or shortcut leakage.

---

## 1. Starting Position & Verified Assets

1. **Object-label Stage 1 upper bound (`objlabel-100k` s0/s1, verified on B2 & local disk):**
   - Fixed battery (128 px, Layer 8): `0.99` grouping AUC, `96%` moved identity, `65.0%` box count / `73.2%` total count, VoE `94%` handled / `100%` untouched.
   - Five-shortcut hidden count (`C10` 240-scene panel, verified Dec 13 local/handoff audit): passes P1 + C10 on both seeds (`E4` size-opposed hidden count `0.92` / `0.93`; Nov 27 balanced `89.6%` / `84.2%`, size-opposed `80.5%` / `75.2%`).
2. **Plain JEPA lower bound (`cw50-100k` s0/s1, verified on B2 & local disk):**
   - Fixed battery: `0.56` grouping AUC, `53%` moved ID, `32.5%` box count, `36.8%` size-opposed (`E4`) hidden count — fails shortcut-controlled object counting.
3. **Prior Label-Free Stage 1 Failures (Retired):**
   - Zero-shot `DINOv2-ViT-S/14`: `0.336` grouping AUC / `0.376` color-hard AUC (groups distinct same-color objects).
   - Unsupervised `Slot-JEPA` / `SAVi-JEPA` (v1–v3): `0.227` FG-ARI64, `0.348` grouping AUC (`fgMSE` 5.6× worse than `bgMSE` because objects occupy 2–4% of frame area).
   - Heuristic motion/static `track_seg` & `track_seg_v3` `SupCon` on occupied scenes: `0.46–0.48` grouping AUC (blocked by 25.6% pure-background ghosts + 10.8% core-vs-rim false negatives).

---

## 2. Five-Phase Program Roadmap & Budget Ledger

| Phase | Scientific Objective | Pre-Registered Gate | Hard Cap | Est. Cost |
|---|---|---|---:|---:|
| **Phase 0** | Clean `program/v2` worktree, baseline `pytest`, B2 asset verification | Clean tree, baseline verified, 0 active Vast instances | \$0 | \$0 |
| **Phase 1** | **Label-free Stage 1 solution:** Test 1A (Stage-0 empty-box sequential arrival curriculum + pixels-only `arrival_seg`), plus Test 1B fallback (frozen SAM 2 masks on occupied `v4b`) & 100k/C10 validation | **G1** (300 pilot clips): cov ≥ 75%, purity ≥ 90%, bg_ghost ≤ 5%, fn_slot_all ≤ 5%; **G2** (30k battery): grouping AUC ≥ 0.80, color-hard ≥ 0.70, moved ID ≥ 75%; **G3** (100k 2-seed): AUC ≥ 0.90, C10 E1–E4 ≥ 0.75 | \$10.00 | \$4–\$8 |
| **Phase 2** | **Stage 2 (Vision-Only Counting Routine & Give-N):** Built-in 3D `HandSignMechanic` (pointing + non-iconic equal-area 3D hand signs `S_1..S_8`) trained across Ordered Count vs. Spaepen Scrambled Control vs. Plain-100k (2 seeds each) | Ordered > Scrambled (`p < 0.05` scene bootstrap) on unseen Give-N and `N = 7, 8` cardinality extrapolation; knower progression under incremental data | \$15.00 | \$7–\$10 |
| **Phase 3** | **Stage 3 (Written Numeral Glyphs & Untrained Transitivity):** Equal-ink 3D `GlyphCard` glyphs (Font A train / Font B holdout), Sign ↔ Glyph pairing with no objects present, zero-shot `Glyph → Sign → Quantity` and written Give-N | Held-out Font B zero-shot `Glyph → Quantity` & written Give-N > 80% for grounded Ordered JEPA, beating Direct & Scrambled baselines | \$12.00 | \$5–\$7 |
| **Phase 4** | **Stage 4 (Grounded Symbolic Arithmetic):** Physical `+`/`−` grounding (`a, b ∈ {1..5}`), physical↔symbolic translation, and pure symbolic `a ± b = ?` (held-out pairs + unseen sums `7, 8`) vs. equal-compute Direct-to-Equations & Homesigner controls | Held-out pairs ≥ 85%, unseen sums `7, 8` ≥ 75%, outperforming Lookup / Direct-to-Equations & Homesigner controls with non-overlapping 95% CIs | \$14.00 | \$6–\$9 |
| **Phase 5** | **Synthesis & Release:** End-to-end technical report, developmental trajectory figures, clean git tag, 0 active Vast instances | All numbers reproducible from disk/B2 JSONs | \$0 | \$0 |
| **Reserve** | Preemption retries, seed replications, robustness checks | Never exceed \$60.00 cumulative | \$9.00 | \$5–\$6 |

---

## 3. Experimental & Governance Protocol

1. **Terminology:** Refer to supervised renderer-ID runs as the **object-label branch** and unprivileged runs as the **label-free branch** (existing CLI flags such as `--mask-weight` keep their flag names).
2. **Pre-registered controls & statistics:** Every major claim uses **2 independent seeds** and **95% bootstrap CIs** over held-out scenes. Layer 8 is the claim layer for the Stage 1 battery.
3. **Cloud discipline:** Preemptible/budget RTX 5090 / RTX PRO 6000 instances (`interruptible = true`, `--auto-resume`, `--ckpt-every 2500`, avoid slow-upload China hosts). Verify 0 active instances after every job.
4. **Honest Stage-2 branching rule:** Regardless of whether label-free Stage 1 clears G3 or falls short, if Test 1A + Test 1B saturate within the \$10 Phase-1 cap, Phase 1 documents the exact result and Phase 2 proceeds using the best label-free checkpoint (if G3 passes) or alongside the verified object-label Stage 1 (`objlabel-100k`) & plain-100k baseline (`cw50-100k`) so Stages 2–4 are cleanly tested without circular dependency.
