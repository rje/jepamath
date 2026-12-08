# Stage 4 Design: Grounded Symbolic Arithmetic (`G(a) ± G(b) = G(c)`)

**Date:** 2026-12-08  
**Prerequisite:** Stage 3 latent-aligned checkpoints (`stage3-align-objlabel-s0` @ 2.5k and `stage3-align-plain-s0` @ 5.0k).

## 1. Scientific Question
Does the full developmental stack (**Stage 1 object individuation → Stage 2 visual counting → Stage 3 written glyphs**) enable a **100% vision-only JEPA world model** (zero supervised loss, zero linear probes) to acquire **grounded addition and subtraction** that generalizes to **held-out operand pairs `(a, b)` never seen in any symbolic equation**?

## 2. Equation Split (Zero Memorization Possible)
Across `{1..6}` with valid results in `{1..6}`, there are 15 addition equations (`a + b = c`) and 15 subtraction equations (`c - a = b`). We hold out **4 addition** and **4 subtraction** equations (never shown in training):

- **Held-out Addition (`HELD_OUT_ADD`):** `2 + 3 = 5`, `4 + 2 = 6` *(commutativity)*, `2 + 2 = 4`, `3 + 3 = 6` *(novel symmetric pairs)*.
- **Held-out Subtraction (`HELD_OUT_SUB`):** `5 - 2 = 3`, `6 - 4 = 2`, `4 - 2 = 2`, `6 - 3 = 3` *(exact inverses)*.
- **Training Equations (`TRAIN_ADD` 11 + `TRAIN_SUB` 11 = 22 equations):** All remaining pairs. Every glyph `G(1)..G(6)` and both operators (`+`, `-`) appear frequently in training, so a symbol-only model sees all symbols but cannot look up held-out pairs.

## 3. Visual Layout & Anti-Shortcut Guarantees
- **Top symbolic strip (`y=0..24`, token rows `r=0..2`):** Four disjoint `24×24` (`3×3`-token) panels:
  1. `x=0..24` (`c=0..2`): Operand 1 glyph `G(a)`
  2. `x=32..56` (`c=4..6`): Operator (`+` or `-`, both **area-equalized to 72 ink px**, identical RGB sum!)
  3. `x=64..88` (`c=8..10`): Operand 2 glyph `G(b)`
  4. `x=104..128` (`c=13..15`): Answer glyph `G(ans)` — neutral `G(0)` in Slots `0..5`, revealed as `G(ans)` in Slots `6..7`.
- **Grounded 3D visual stream (`y=24..128`):** Uses real settled 3D `v4b` frames (`stage2_train_ordered` for train; disjoint `v4b_probe` `stage2_eval_ordered` for eval):
  - **Addition `a + b = c`:** Slots `0..1` show a real `a`-object scene; Slots `2..3` show a real `b`-object scene; Slots `4..7` show a real `c`-object scene.
  - **Subtraction `c - a = b`:** Slots `0..1` show a real `c`-object scene; Slots `2..3` show a real `a`-object scene; Slots `4..7` show a real `b`-object scene.
- **Pure symbolic stream (`y=24..128`):** Randomized textured neutral slate background (**zero 3D objects**).

## 4. Pre-Registered 3-Arm Experiment (10,000 steps each, ~$0.75 total on RTX 5090s)

| Arm | Init | Training Stream | Role |
|---|---|---|---|
| **`stage4-grounded-objlabel-s0`** | `stage3-align-objlabel-s0` @ 2.5k | 50% Grounded 3D + 50% Pure Symbolic (`TRAIN_ADD ∪ TRAIN_SUB`) | **Primary treatment (Full Stage 1→2→3→4)** |
| **`stage4-grounded-plain-s0`** | `stage3-align-plain-s0` @ 5.0k | 50% Grounded 3D + 50% Pure Symbolic (`TRAIN_ADD ∪ TRAIN_SUB`) | **Stage-1/2/3 grounding ablation** |
| **`stage4-symonly-objlabel-s0`** | `stage3-align-objlabel-s0` @ 2.5k | 100% Pure Symbolic (`TRAIN_ADD ∪ TRAIN_SUB`, zero 3D objects) | **Grounded-vs-Symbol-Only ablation** |

## 5. Pre-Registered Native JEPA Evaluations (Zero Probes, Chance = 16.7% 6-Way)
1. **Eval 4A (Seen Symbolic Arithmetic):** Pure symbolic (zero-object) accuracy on the 22 seen equations (sanity check: verifies arithmetic learning).
2. **Eval 4B (Held-Out Grounded 3D Arithmetic):** On the **8 held-out equations** with disjoint `v4b_probe` 3D scenes in Slots `0..5` (and `G(0)` in answer slot), predict `G(ans)` in Slot 7. Also reports **area-opposed 2-AFC** (pairs where `ans_high > ans_low` AND `fg_area(scene_high) < fg_area(scene_low)`, chance 50%).
3. **Eval 4C (Held-Out Pure Symbolic Arithmetic — Zero Objects in Pixels!):** On the **8 held-out equations** with **zero objects** (blank slate background), predict `G(ans)` in Slot 7 — testing both **1-hop direct** (`Eval 4C-direct`) and **2-hop latent-imagined scene** (`Eval 4C-imagined`: `Slots 0..3 symbolic → pred → ẑ_slot5_scene → pred → ẑ_slot7_ans`).

## 6. Pre-Registered Hypotheses
- **H4.1 (Grounded Held-Out Generalization):** `stage4-grounded-objlabel-s0` achieves `>= 80%` on held-out grounded 3D arithmetic (`Eval 4B`, including `>= 80%` area-opposed 2-AFC), beating `stage4-grounded-plain-s0` by `>= 30 pp`.
- **H4.2 (Grounded vs. Symbol-Only on Held-Out Pure Symbolic):** We test whether `stage4-grounded-objlabel-s0` transfers grounded structure to held-out pure symbolic equations (`Eval 4C`, especially `2+3=5`, `4+2=6`, `2+2=4`, `3+3=6`) better than `stage4-symonly-objlabel-s0`.
