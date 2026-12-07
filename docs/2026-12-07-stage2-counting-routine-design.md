# Stage 2 Pre-Registered Design: Visual Counting Routine, Homesigner Control & Give-N

**Date:** 2026-12-07  
**Roadmap link:** Developmental Stage 2 (Nov 20 roadmap) — *Visual counting routine (pointing 1-to-1 + ordered hand signs), Spaepen (2011) scrambled-list homesigner control, and Give-N knower-level progression.*  
**Base models:** Stage-1 `objlabel-100k` (passed Stage 1: 0.99 AUC, 96% moved ID, 0.92/0.93 C10 size-opposed) vs. `plain-100k` (0.56 AUC, size-driven).

---

## 1. Scientific Questions & 2×2 Factorial Design

We test whether a Stage-1 ViT-JEPA world model can acquire symbolic counting from a **100% vision-only counting routine** (no language, no text labels, no hardcoded counters), using a matched **2 × 2 factorial** on identical 3D `v4b` scenes (`N ∈ {1, 2, 3, 4, 5, 6}` visible objects):

| Factor | Arm 1 | Arm 2 |
|---|---|---|
| **Stage-1 Pretraining** | `objlabel-100k` (object sense) | `plain-100k` (no object sense) |
| **Stage-2 Count List** | `ordered` (`S(1) → S(2) → ... → S(N)`) | `scrambled` (random intermediate signs, same final `S(N)`) |

### Pre-Registered Hypotheses
- **H1 (Stage-1 Object Sense Transfers to Symbolic Counting):** `objlabel-100k + ordered` beats `plain-100k + ordered` by **≥ 15 percentage points** on Eval A (predicting cardinal sign `S(N)` from the static opening frame alone, with no pointing shown), and holds on **area-opposed pairs** (`N_high` has *less* pixel area than `N_low`).
- **H2 (Ordered Count List Beats Scrambled Homesigner Control):** `objlabel-100k + ordered` beats `objlabel-100k + scrambled` on **Eval B (successor `S(k) → S(k+1)`)** and on **large-set (`N = 4, 5, 6`) cardinality / Give-N**, mirroring Spaepen et al. (2011) Nicaraguan homesigners.
- **H3 (Developmental Knower Progression):** Across checkpoints (`0k, 2.5k, 5k, 10k, 15k`), small-number Give-N (`N = 1, 2, 3`) emerges before larger counts (`N = 4, 5, 6`).

---

## 2. Anti-Shortcut Video Construction (`src/jepatrain/stage2_data.py`)

Each clip is `32 frames × 128 × 128` (`8` tubelet slots of `4` frames), built from settled 3D `v4b` scenes (`v4b` train for training; completely disjoint `v4b_probe` for evaluation):

1. **Non-iconic, area-equalized visual hand signs `S(1) .. S(6)`:** Six distinct geometric handshapes rendered in a fixed `24 × 24` upper-left signing panel (`y = 2..26, x = 2..26`, never occluding objects). Every sign `S(1)..S(6)` has the **exact same foreground pixel count** (zero pixel-area or iconic finger-count shortcut). `S(0)` is the neutral resting sign.
2. **Randomized pointing order:** The pointing wand visits the `N` visible objects in a **random permutation** (spatial order cannot leak `N`).
3. **Randomized pointing timing:** The `N` pointing events occupy a **random sorted subset of slots `{1..6}`**, with idle pauses in the remaining `6 - N` slots. Stopping frame index does NOT uniquely determine `N`.
4. **Identical `ordered` vs `scrambled` scenes:** Both arms share the exact same 3D base scenes, object visiting order, pointing timing, and final cardinal sign `S(N)` in Slot 7. Only the intermediate signs at steps `1 .. N-1` differ (`S(1)..S(N-1)` vs. a random permutation of `S(1)..S(6)`).
5. **Balanced counts & area-opposed evaluation:** Training and held-out sets are balanced across `N ∈ {1..6}`. Evaluation explicitly reports **area-opposed pairs** where the higher count occupies *less* total foreground pixel area than the lower count.

---

## 3. Pre-Registered Native JEPA Evaluations (`src/jepatrain/stage2_eval.py`)

All three evaluations use the frozen JEPA predictor's **own L2 prediction error** in the signing-panel token region (top-left `3 × 3` patch tokens of the target slot; zero supervised readout trained!):

- **Eval A — Static Cardinality (`Slot 0 → Slot 7`):** Context = Slot 0 only (static objects + neutral sign `S(0)`, no pointing). Predict Slot 7 signing panel and rank candidate signs `S(1)..S(6)` (chance = `16.7%`). Also score **area-opposed pairs** (`chance = 50%`).
- **Eval B — Visual Successor (`S(k) + next point → S(k+1)`):** Context = slots `0 .. t_{k+1} - 1` (plus pointer arriving at object `k+1` or prefix up to `t_{k+1}` with signing panel masked). Predict `S(k+1)` among `S(1)..S(6)` (chance = `16.7%`).
- **Eval C — Give-N Knower Progression (`N = 1..6`):** Given a requested sign `S(N)` and 6 area-matched candidate scenes (`M = 1..6`), select the scene `M` with lowest sign-prediction error for `S(N)` (chance = `16.7%`), tracked at `0k, 2.5k, 5k, 10k, 15k` steps.
